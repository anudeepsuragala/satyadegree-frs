import io
import json
import os
import re
import shutil
import sqlite3
import uuid
from datetime import datetime, date
from functools import wraps

import cv2
import numpy as np
from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, send_file, jsonify, abort,
)
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
from werkzeug.security import generate_password_hash, check_password_hash

from db import (
    APP_DIR, DB_PATH, UPLOAD_DIR, BACKUP_DIR,
    get_db, init_db, get_settings, set_setting, log_audit,
    check_attendance_window, load_or_create_secret,
)
from vision import (
    MODEL_NAME, UNIFORM_PRESETS, models_available,
    decode_data_url, decode_image_bytes,
    encrypt_embedding, decrypt_embedding, cosine_similarity,
    scan_qr_code, extract_student_code_from_qr,
    extract_face_embedding, check_liveness, check_uniform,
    make_qr_png, generate_id_card_png,
)
from reports import (
    parse_student_import_file,
    parse_excel_sheet_students,
    build_attendance_csv, build_attendance_xlsx,
    build_absents_csv, build_absents_xlsx,
    build_monthly_xlsx, build_pdf_report,
)

ABSENTS_CACHE_DIR = os.path.join(APP_DIR, "data", "absents_cache")
os.makedirs(ABSENTS_CACHE_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = load_or_create_secret(".flask_secret", "FRS_SECRET_KEY", is_fernet=False)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload
token_signer = URLSafeTimedSerializer(app.secret_key, salt="kiosk-verify-v1")


def safe_code(code):
    return re.sub(r"[^A-Za-z0-9_\-]", "", code or "")


def login_required(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if not session.get("admin"):
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapped


def admin_only(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if not session.get("admin"):
            return redirect(url_for("login"))
        if session.get("role", "admin") != "admin":
            flash("Administrator role is required for this section.", "error")
            return redirect(url_for("index"))
        return fn(*args, **kwargs)
    return wrapped


@app.context_processor
def inject_globals():
    try:
        settings = get_settings()
    except Exception:
        settings = {"college_name": "College FRS"}
    return {
        "college_name": settings.get("college_name", "College FRS"),
        "current_user": session.get("admin"),
        "current_role": session.get("role", "admin"),
        "models_ok": models_available(),
    }


def _save_student_photo(student_code, image_bgr):
    fname = f"{safe_code(student_code)}_{uuid.uuid4().hex[:8]}.jpg"
    path = os.path.join(UPLOAD_DIR, fname)
    cv2.imwrite(path, image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return fname


def _enroll_face_from_image(con, student_id, student_code, image_bgr):
    res = extract_face_embedding(image_bgr)
    if not res["ok"]:
        return False, res["message"], None
    enc = encrypt_embedding(res["embedding"])
    now = datetime.now().isoformat(timespec="seconds")

    # Average with existing embedding if re-enrolling to strengthen accuracy
    existing = con.execute("SELECT embedding_encrypted, sample_count FROM face_templates WHERE student_id=?", (student_id,)).fetchone()
    sample_count = 1
    if existing:
        try:
            old_vec = decrypt_embedding(existing["embedding_encrypted"])
            old_count = int(existing["sample_count"] or 1)
            combined = (old_vec * min(old_count, 4) + res["embedding"]) / (min(old_count, 4) + 1)
            enc = encrypt_embedding(combined)
            sample_count = old_count + 1
        except Exception:
            sample_count = 1

    con.execute(
        """INSERT INTO face_templates(student_id, embedding_encrypted, model_name, sample_count, updated_at)
           VALUES(?,?,?,?,?)
           ON CONFLICT(student_id) DO UPDATE SET
             embedding_encrypted=excluded.embedding_encrypted,
             model_name=excluded.model_name,
             sample_count=excluded.sample_count,
             updated_at=excluded.updated_at""",
        (student_id, enc, MODEL_NAME, sample_count, now),
    )
    photo_fname = _save_student_photo(student_code, res["image"])
    con.execute("UPDATE students SET photo_filename=?, updated_at=? WHERE id=?", (photo_fname, now, student_id))
    return True, f"Face template encrypted & saved (samples: {sample_count}).", photo_fname


def _query_attendance(date_str=None, group_id=None, year_id=None):
    sql = """
        SELECT a.*, s.student_code, s.full_name, s.section,
               c.name AS course_name, c.id AS course_id,
               y.label AS year_label, y.id AS year_id
        FROM attendance a
        JOIN students s ON s.id = a.student_id
        JOIN courses c ON c.id = s.course_id
        JOIN academic_years y ON y.id = s.academic_year_id
        WHERE 1=1
    """
    params = []
    if date_str:
        sql += " AND a.attendance_date = ?"
        params.append(date_str)
    if group_id:
        sql += " AND s.course_id = ?"
        params.append(int(group_id))
    if year_id:
        sql += " AND s.academic_year_id = ?"
        params.append(int(year_id))
    sql += " ORDER BY a.attendance_date DESC, c.name, s.full_name"
    with get_db() as con:
        return con.execute(sql, params).fetchall()


def _compute_absents(date_str, group_id=None, year_id=None):
    sql = """
        SELECT s.id, s.student_code, s.full_name, s.section,
               c.name AS course_name, c.id AS course_id,
               y.label AS year_label, y.id AS year_id
        FROM students s
        JOIN courses c ON c.id = s.course_id
        JOIN academic_years y ON y.id = s.academic_year_id
        WHERE s.active = 1
          AND s.id NOT IN (
              SELECT student_id FROM attendance
              WHERE attendance_date = ? AND status IN ('Present', 'Late', 'Excused')
          )
    """
    params = [date_str]
    if group_id:
        sql += " AND s.course_id = ?"
        params.append(int(group_id))
    if year_id:
        sql += " AND s.academic_year_id = ?"
        params.append(int(year_id))
    sql += " ORDER BY c.id, y.year_number, s.full_name"
    with get_db() as con:
        rows = con.execute(sql, params).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["attendance_date"] = date_str
        out.append(d)
    return out


def _load_excel_absents_cache(token):
    if not token or not re.match(r"^[a-f0-9]{16,32}$", token):
        return None
    path = os.path.join(ABSENTS_CACHE_DIR, f"{token}.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Auth & Dashboard
# ---------------------------------------------------------------------------

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        with get_db() as con:
            admin = con.execute("SELECT * FROM admins WHERE username=? AND active=1", (username,)).fetchone()
        if admin and check_password_hash(admin["password_hash"], password):
            session["admin"] = admin["username"]
            session["role"] = admin["role"] or "admin"
            session["full_name"] = admin["full_name"] or admin["username"]
            log_audit("Login", admin["username"], "admin", admin["username"])
            return redirect(url_for("index"))
        flash("Incorrect username or password.", "error")
    return render_template("login.html")


@app.route("/logout")
def logout():
    user = session.get("admin")
    if user:
        log_audit("Logout", user, "admin", user)
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    today = date.today().isoformat()
    settings = get_settings()
    win_ok, win_msg, holiday_title = check_attendance_window(settings)
    with get_db() as con:
        total_students = con.execute("SELECT COUNT(*) n FROM students WHERE active=1").fetchone()["n"]
        enrolled_faces = con.execute(
            """SELECT COUNT(*) n FROM face_templates ft
               JOIN students s ON s.id = ft.student_id WHERE s.active=1"""
        ).fetchone()["n"]
        present_today = con.execute(
            "SELECT COUNT(DISTINCT student_id) n FROM attendance WHERE attendance_date=? AND status IN ('Present','Late')",
            (today,),
        ).fetchone()["n"]
        pending_uniform = con.execute(
            "SELECT COUNT(*) n FROM attendance WHERE attendance_date=? AND uniform_status='Pending review'",
            (today,),
        ).fetchone()["n"]
        recent = con.execute(
            """SELECT a.attendance_time, a.status, a.uniform_status, a.face_verified, a.session,
                      s.student_code, s.full_name, c.name AS course_name, y.label AS year_label
               FROM attendance a
               JOIN students s ON s.id = a.student_id
               JOIN courses c ON c.id = s.course_id
               JOIN academic_years y ON y.id = s.academic_year_id
               WHERE a.attendance_date=?
               ORDER BY a.id DESC LIMIT 10""",
            (today,),
        ).fetchall()
        group_stats = con.execute(
            """SELECT c.id, c.name, c.code,
                      COUNT(DISTINCT CASE WHEN s.active=1 THEN s.id END) AS total,
                      COUNT(DISTINCT CASE WHEN a.attendance_date=? AND a.status IN ('Present','Late') THEN a.student_id END) AS present
               FROM courses c
               LEFT JOIN students s ON s.course_id = c.id AND s.active=1
               LEFT JOIN attendance a ON a.student_id = s.id AND a.attendance_date=?
               WHERE c.active=1
               GROUP BY c.id
               ORDER BY c.id""",
            (today, today),
        ).fetchall()
    return render_template(
        "dashboard.html",
        today=today,
        total_students=total_students,
        enrolled_faces=enrolled_faces,
        present_today=present_today,
        pending_uniform=pending_uniform,
        recent=recent,
        group_stats=group_stats,
        win_ok=win_ok,
        win_msg=win_msg,
        holiday_title=holiday_title,
        settings=settings,
    )


# ---------------------------------------------------------------------------
# Student Management
# ---------------------------------------------------------------------------

@app.route("/students")
@login_required
def students():
    q = request.args.get("q", "").strip()
    course_filter = request.args.get("course_id", "").strip()
    year_filter = request.args.get("year_id", "").strip()

    sql = """
        SELECT s.*, c.name AS course_name, y.label AS year_label,
               ft.sample_count, ft.updated_at AS face_updated_at
        FROM students s
        JOIN courses c ON c.id = s.course_id
        JOIN academic_years y ON y.id = s.academic_year_id
        LEFT JOIN face_templates ft ON ft.student_id = s.id
        WHERE s.active = 1
    """
    params = []
    if q:
        sql += " AND (s.student_code LIKE ? OR s.full_name LIKE ?)"
        params.extend([f"%{q}%", f"%{q}%"])
    if course_filter:
        sql += " AND s.course_id = ?"
        params.append(int(course_filter))
    if year_filter:
        sql += " AND s.academic_year_id = ?"
        params.append(int(year_filter))
    sql += " ORDER BY c.id, y.year_number, s.full_name"

    with get_db() as con:
        rows = con.execute(sql, params).fetchall()
        courses = con.execute("SELECT * FROM courses WHERE active=1 ORDER BY id").fetchall()
        years = con.execute("SELECT * FROM academic_years WHERE active=1 ORDER BY year_number").fetchall()
    return render_template(
        "students.html",
        students=rows, courses=courses, years=years,
        q=q, course_filter=course_filter, year_filter=year_filter,
    )


@app.route("/students/add", methods=["POST"])
@login_required
def add_student():
    code = request.form.get("student_code", "").strip().upper()
    name = request.form.get("full_name", "").strip()
    course_id = request.form.get("course_id", "").strip()
    year_id = request.form.get("academic_year_id", "").strip()
    section = request.form.get("section", "A").strip() or "A"
    phone = request.form.get("phone", "").strip()
    id_card_ref = request.form.get("id_card_ref", "").strip() or f"ID-{code}"
    consent = 1 if request.form.get("consent_given") == "on" else 0
    now = datetime.now().isoformat(timespec="seconds")

    if not all([code, name, course_id, year_id]):
        flash("Student ID, name, group, and academic year are required.", "error")
        return redirect(url_for("students"))

    photo_file = request.files.get("photo")
    webcam_photo = request.form.get("webcam_photo", "").strip()
    img_bgr = None
    if webcam_photo:
        img_bgr = decode_data_url(webcam_photo)
    elif photo_file and photo_file.filename:
        img_bgr = decode_image_bytes(photo_file.read())

    try:
        with get_db() as con:
            cur = con.execute(
                """INSERT INTO students
                   (student_code, full_name, course_id, academic_year_id, section, id_card_ref,
                    consent_given, consent_at, phone, active, created_at, updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,1,?,?)""",
                (
                    code, name, int(course_id), int(year_id), section, id_card_ref,
                    consent, now if consent else None, phone, now, now,
                ),
            )
            sid = cur.lastrowid
            face_msg = ""
            if img_bgr is not None:
                if consent:
                    ok, msg, _ = _enroll_face_from_image(con, sid, code, img_bgr)
                    face_msg = f" {msg}"
                    if not ok:
                        # Still save photo for visual ID card
                        fname = _save_student_photo(code, img_bgr)
                        con.execute("UPDATE students SET photo_filename=? WHERE id=?", (fname, sid))
                else:
                    fname = _save_student_photo(code, img_bgr)
                    con.execute("UPDATE students SET photo_filename=? WHERE id=?", (fname, sid))
                    face_msg = " Photo saved for ID card (face template skipped without biometric consent)."
        log_audit("Student registered", session.get("admin"), "student", code, new_value=f"{name} (consent={consent})")
        flash(f"Student {code} added successfully.{face_msg}", "success")
    except sqlite3.IntegrityError:
        flash("That Student ID already exists.", "error")
    return redirect(url_for("students"))


@app.route("/students/<int:student_id>/edit", methods=["GET", "POST"])
@login_required
def edit_student(student_id):
    with get_db() as con:
        student = con.execute(
            """SELECT s.*, ft.sample_count, ft.updated_at AS face_updated_at
               FROM students s
               LEFT JOIN face_templates ft ON ft.student_id = s.id
               WHERE s.id=?""",
            (student_id,),
        ).fetchone()
        if not student:
            abort(404)
        courses = con.execute("SELECT * FROM courses WHERE active=1 ORDER BY id").fetchall()
        years = con.execute("SELECT * FROM academic_years WHERE active=1 ORDER BY year_number").fetchall()

        if request.method == "POST":
            name = request.form.get("full_name", "").strip()
            course_id = int(request.form.get("course_id", student["course_id"]))
            year_id = int(request.form.get("academic_year_id", student["academic_year_id"]))
            section = request.form.get("section", "A").strip() or "A"
            phone = request.form.get("phone", "").strip()
            id_card_ref = request.form.get("id_card_ref", "").strip() or student["id_card_ref"]
            consent = 1 if request.form.get("consent_given") == "on" else 0
            now = datetime.now().isoformat(timespec="seconds")
            consent_at = student["consent_at"] or (now if consent else None)
            if not consent:
                consent_at = None

            con.execute(
                """UPDATE students SET full_name=?, course_id=?, academic_year_id=?, section=?,
                   phone=?, id_card_ref=?, consent_given=?, consent_at=?, updated_at=?
                   WHERE id=?""",
                (name, course_id, year_id, section, phone, id_card_ref, consent, consent_at, now, student_id),
            )
            log_audit(
                "Student updated", session.get("admin"), "student", student["student_code"],
                old_value=student["full_name"], new_value=name,
            )
            flash("Student details updated.", "success")
            return redirect(url_for("edit_student", student_id=student_id))

    return render_template("student_edit.html", student=student, courses=courses, years=years)


@app.route("/students/<int:student_id>/enroll-face", methods=["POST"])
@login_required
def enroll_face(student_id):
    with get_db() as con:
        student = con.execute("SELECT * FROM students WHERE id=?", (student_id,)).fetchone()
        if not student:
            abort(404)
        if not student["consent_given"]:
            flash("Record biometric consent before enrolling a face template.", "error")
            return redirect(url_for("edit_student", student_id=student_id))

        webcam_photo = request.form.get("webcam_photo", "").strip()
        photo_file = request.files.get("photo")
        img_bgr = None
        if webcam_photo:
            img_bgr = decode_data_url(webcam_photo)
        elif photo_file and photo_file.filename:
            img_bgr = decode_image_bytes(photo_file.read())

        if img_bgr is None:
            flash("Please capture a webcam frame or upload a clear JPG/PNG photo.", "error")
            return redirect(url_for("edit_student", student_id=student_id))

        if request.form.get("replace_existing") == "1":
            con.execute("DELETE FROM face_templates WHERE student_id=?", (student_id,))

        ok, msg, _ = _enroll_face_from_image(con, student_id, student["student_code"], img_bgr)
        if ok:
            log_audit("Face enrolled", session.get("admin"), "student", student["student_code"], new_value=msg)
            flash(msg, "success")
        else:
            # Always keep the uploaded photo saved in DB for the ID card even if face extraction fails
            now = datetime.now().isoformat(timespec="seconds")
            fname = _save_student_photo(student["student_code"], img_bgr)
            con.execute("UPDATE students SET photo_filename=?, updated_at=? WHERE id=?", (fname, now, student_id))
            log_audit("Photo updated", session.get("admin"), "student", student["student_code"], new_value=fname, reason=msg)
            flash(f"Photo saved to database, but face template was not updated: {msg}", "warn")
    return redirect(url_for("edit_student", student_id=student_id))


@app.route("/students/<int:student_id>/upload-photo", methods=["POST"])
@login_required
def upload_student_photo(student_id):
    next_url = request.form.get("next", "").strip()
    if not next_url.startswith("/students/"):
        next_url = url_for("edit_student", student_id=student_id)

    with get_db() as con:
        student = con.execute("SELECT * FROM students WHERE id=?", (student_id,)).fetchone()
        if not student:
            abort(404)

        webcam_photo = request.form.get("webcam_photo", "").strip()
        photo_file = request.files.get("photo")
        img_bgr = None
        if webcam_photo:
            img_bgr = decode_data_url(webcam_photo)
        elif photo_file and photo_file.filename:
            img_bgr = decode_image_bytes(photo_file.read())

        if img_bgr is None:
            flash("Please choose a valid image file (JPG/PNG) or capture a webcam photo.", "error")
            return redirect(next_url)

        now = datetime.now().isoformat(timespec="seconds")
        fname = _save_student_photo(student["student_code"], img_bgr)
        con.execute("UPDATE students SET photo_filename=?, updated_at=? WHERE id=?", (fname, now, student_id))

        note = "Student photo saved & updated in database."
        also_enroll = request.form.get("also_enroll") == "on"
        if also_enroll:
            if student["consent_given"]:
                ok, fmsg, _ = _enroll_face_from_image(con, student_id, student["student_code"], img_bgr)
                if ok:
                    note = f"Student photo updated in database. {fmsg}"
                    log_audit("Photo & face updated", session.get("admin"), "student", student["student_code"], new_value=fname)
                    flash(note, "success")
                    return redirect(next_url)
                note = f"Student photo saved to database. (Face template skipped: {fmsg})"
                flash(note, "warn")
            else:
                note = "Student photo saved to database. (Enable biometric consent on Edit page to also enroll face template.)"
                flash(note, "warn")
        else:
            flash(note, "success")

        log_audit("Photo updated", session.get("admin"), "student", student["student_code"], new_value=fname)
    return redirect(next_url)


@app.route("/students/<int:student_id>/delete-face", methods=["POST"])
@login_required
def delete_face(student_id):
    with get_db() as con:
        student = con.execute("SELECT * FROM students WHERE id=?", (student_id,)).fetchone()
        if not student:
            abort(404)
        con.execute("DELETE FROM face_templates WHERE student_id=?", (student_id,))
    log_audit("Biometric template deleted", session.get("admin"), "student", student["student_code"], reason="Privacy/reset request")
    flash("Encrypted face template deleted.", "success")
    return redirect(url_for("edit_student", student_id=student_id))


@app.route("/students/<int:student_id>/deactivate", methods=["POST"])
@admin_only
def deactivate_student(student_id):
    with get_db() as con:
        student = con.execute("SELECT * FROM students WHERE id=?", (student_id,)).fetchone()
        if not student:
            abort(404)
        con.execute("UPDATE students SET active=0 WHERE id=?", (student_id,))
        con.execute("DELETE FROM face_templates WHERE student_id=?", (student_id,))
    log_audit("Student deactivated", session.get("admin"), "student", student["student_code"], reason="Removed by admin")
    flash(f"Student {student['student_code']} deactivated and face template erased.", "success")
    return redirect(url_for("students"))


@app.route("/students/import", methods=["POST"])
@login_required
def import_students():
    file = request.files.get("file")
    if not file or not file.filename:
        flash("Please choose a CSV or Excel (.xlsx) file.", "error")
        return redirect(url_for("students"))
    try:
        rows = parse_student_import_file(file)
    except Exception as e:
        flash(str(e), "error")
        return redirect(url_for("students"))

    added = 0
    skipped = 0
    now = datetime.now().isoformat(timespec="seconds")
    with get_db() as con:
        courses = {r["name"].strip().lower(): r["id"] for r in con.execute("SELECT id, name FROM courses").fetchall()}
        course_codes = {r["code"].strip().lower(): r["id"] for r in con.execute("SELECT id, code FROM courses").fetchall()}
        years = {r["label"].strip().lower(): r["id"] for r in con.execute("SELECT id, label FROM academic_years").fetchall()}
        for row in rows:
            code = (row.get("student_code") or row.get("id") or "").strip().upper()
            name = (row.get("full_name") or row.get("name") or "").strip()
            grp_raw = (row.get("group_name") or row.get("group") or row.get("course") or "").strip().lower()
            yr_raw = (row.get("year_level") or row.get("year") or "").strip().lower()
            section = (row.get("section") or "A").strip() or "A"
            phone = (row.get("phone") or "").strip()

            cid = courses.get(grp_raw) or course_codes.get(grp_raw)
            yid = years.get(yr_raw)
            if not code or not name or not cid or not yid:
                skipped += 1
                continue
            try:
                con.execute(
                    """INSERT INTO students
                       (student_code, full_name, course_id, academic_year_id, section, id_card_ref,
                        phone, consent_given, active, created_at, updated_at)
                       VALUES(?,?,?,?,?,?,?,0,1,?,?)""",
                    (code, name, cid, yid, section, f"ID-{code}", phone, now, now),
                )
                added += 1
            except sqlite3.IntegrityError:
                skipped += 1

    log_audit("Bulk import", session.get("admin"), "students", file.filename, new_value=f"{added} added, {skipped} skipped")
    flash(f"Import complete: {added} added, {skipped} skipped.", "success")
    return redirect(url_for("students"))


@app.route("/students/template.xlsx")
@login_required
def student_import_template():
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "Students"
    ws.append(["student_code", "full_name", "group_name", "year_level", "section", "phone"])
    ws.append(["2026BSC001", "Anudeep Student", "B.Sc Computers", "First Year", "A", "9000000001"])
    ws.append(["2026CHM001", "Sample Chemistry Student", "B.Sc Chemistry", "Second Year", "A", ""])
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return send_file(
        buf,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name="students_import_template.xlsx",
    )


@app.route("/students/<int:student_id>/photo")
@login_required
def student_photo(student_id):
    with get_db() as con:
        s = con.execute("SELECT photo_filename FROM students WHERE id=?", (student_id,)).fetchone()
    if not s or not s["photo_filename"]:
        abort(404)
    path = os.path.join(UPLOAD_DIR, os.path.basename(s["photo_filename"]))
    if not os.path.exists(path):
        abort(404)
    resp = send_file(path, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store, max-age=0"
    return resp


@app.route("/students/<int:student_id>/qr.png")
def student_qr(student_id):
    with get_db() as con:
        s = con.execute("SELECT student_code FROM students WHERE id=?", (student_id,)).fetchone()
    if not s:
        abort(404)
    png = make_qr_png(s["student_code"])
    return send_file(io.BytesIO(png), mimetype="image/png")


@app.route("/students/<int:student_id>/id-card")
@login_required
def student_id_card(student_id):
    with get_db() as con:
        s = con.execute(
            """SELECT s.*, c.name AS course_name, y.label AS year_label
               FROM students s
               JOIN courses c ON c.id = s.course_id
               JOIN academic_years y ON y.id = s.academic_year_id
               WHERE s.id=?""",
            (student_id,),
        ).fetchone()
    if not s:
        abort(404)
    return render_template("id_card.html", student=s)


@app.route("/students/<int:student_id>/id-card.png")
@login_required
def student_id_card_png(student_id):
    settings = get_settings()
    with get_db() as con:
        s = con.execute(
            """SELECT s.*, c.name AS course_name, y.label AS year_label
               FROM students s
               JOIN courses c ON c.id = s.course_id
               JOIN academic_years y ON y.id = s.academic_year_id
               WHERE s.id=?""",
            (student_id,),
        ).fetchone()
    if not s:
        abort(404)
    photo_path = os.path.join(UPLOAD_DIR, os.path.basename(s["photo_filename"])) if s["photo_filename"] else None
    png = generate_id_card_png(dict(s), college_name=settings.get("college_name", "College FRS"), photo_path=photo_path)
    resp = send_file(io.BytesIO(png), mimetype="image/png", download_name=f"id_card_{s['student_code']}.png")
    resp.headers["Cache-Control"] = "no-store, max-age=0"
    return resp


# ---------------------------------------------------------------------------
# Student Self-Service Attendance Kiosk & APIs
# ---------------------------------------------------------------------------

@app.route("/attendance/kiosk")
def kiosk():
    settings = get_settings()
    win_ok, win_msg, holiday_title = check_attendance_window(settings)
    return render_template(
        "kiosk.html",
        today=date.today().strftime("%d %B %Y"),
        today_iso=date.today().isoformat(),
        settings=settings,
        win_ok=win_ok,
        win_msg=win_msg,
        holiday_title=holiday_title,
        uniform_label=UNIFORM_PRESETS.get(settings.get("uniform_preset", "navy_blue"), {}).get("label", "Manual Review"),
    )


def _fetch_student_public(code):
    with get_db() as con:
        s = con.execute(
            """SELECT s.id, s.student_code, s.full_name, s.section, s.photo_filename,
                      c.name AS course_name, y.label AS year_label,
                      ft.id AS template_id
               FROM students s
               JOIN courses c ON c.id = s.course_id
               JOIN academic_years y ON y.id = s.academic_year_id
               LEFT JOIN face_templates ft ON ft.student_id = s.id
               WHERE UPPER(s.student_code) = UPPER(?) AND s.active = 1""",
            (code.strip(),),
        ).fetchone()
        if not s:
            return None, False
        today = date.today().isoformat()
        already = con.execute(
            "SELECT id, attendance_time, status FROM attendance WHERE student_id=? AND attendance_date=?",
            (s["id"], today),
        ).fetchone()
        return s, already


@app.route("/api/kiosk/status")
def api_kiosk_status():
    settings = get_settings()
    win_ok, win_msg, hol = check_attendance_window(settings)
    return jsonify(
        ok=True,
        win_ok=win_ok,
        win_msg=win_msg,
        holiday=hol,
        server_date=date.today().strftime("%d %B %Y"),
        server_time=datetime.now().strftime("%H:%M:%S"),
        models_ok=models_available(),
    )


@app.route("/api/lookup")
def api_lookup():
    code = request.args.get("code", "").strip()
    if not code:
        return jsonify(ok=False, message="Enter your Student ID or scan your QR card.")
    s, already = _fetch_student_public(code)
    if not s:
        return jsonify(ok=False, message="Student ID not found. Please contact the college office.")
    return jsonify(
        ok=True,
        student={
            "id": s["id"],
            "code": s["student_code"],
            "name": s["full_name"],
            "group": s["course_name"],
            "year": s["year_label"],
            "section": s["section"],
            "has_face": bool(s["template_id"]),
            "has_photo": bool(s["photo_filename"]),
            "already_marked": bool(already),
            "already_time": already["attendance_time"] if already else None,
        },
    )


@app.route("/api/scan-qr", methods=["POST"])
def api_scan_qr():
    data = request.get_json(silent=True) or {}
    img = decode_data_url(data.get("image", ""))
    if img is None:
        return jsonify(ok=False, found=False, message="Could not read webcam frame.")
    raw_qr = scan_qr_code(img)
    if not raw_qr:
        return jsonify(ok=True, found=False, message="No QR code detected yet. Hold your ID card steady.")
    code = extract_student_code_from_qr(raw_qr)
    s, already = _fetch_student_public(code)
    if not s:
        return jsonify(ok=False, found=True, raw=raw_qr, message=f"QR read ({code}), but Student ID is not registered.")
    return jsonify(
        ok=True,
        found=True,
        student={
            "id": s["id"],
            "code": s["student_code"],
            "name": s["full_name"],
            "group": s["course_name"],
            "year": s["year_label"],
            "section": s["section"],
            "has_face": bool(s["template_id"]),
            "already_marked": bool(already),
            "already_time": already["attendance_time"] if already else None,
        },
        message=f"QR verified for {s['full_name']} ({s['student_code']}).",
    )


@app.route("/api/verify", methods=["POST"])
def api_verify():
    data = request.get_json(silent=True) or {}
    code = (data.get("student_code") or "").strip()
    frames_raw = data.get("frames") or []
    if not frames_raw and data.get("image"):
        frames_raw = [data.get("image")]
    id_method = "QR Code" if data.get("via_qr") else "Student ID"

    if not code or not frames_raw:
        return jsonify(ok=False, message="Student ID and webcam frames are required.")

    settings = get_settings()
    win_ok, win_msg, _ = check_attendance_window(settings)
    if not win_ok:
        return jsonify(ok=False, message=win_msg)

    with get_db() as con:
        s = con.execute(
            """SELECT s.*, c.name AS course_name, y.label AS year_label,
                      ft.embedding_encrypted
               FROM students s
               JOIN courses c ON c.id = s.course_id
               JOIN academic_years y ON y.id = s.academic_year_id
               LEFT JOIN face_templates ft ON ft.student_id = s.id
               WHERE UPPER(s.student_code) = UPPER(?) AND s.active = 1""",
            (code,),
        ).fetchone()
        if not s:
            return jsonify(ok=False, message="Student ID not found.")
        today = date.today().isoformat()
        already = con.execute(
            "SELECT id, attendance_time FROM attendance WHERE student_id=? AND attendance_date=?",
            (s["id"], today),
        ).fetchone()
        if already:
            return jsonify(ok=False, message=f"Attendance already recorded today at {already['attendance_time']}.")

    frames = [decode_data_url(f) for f in frames_raw]
    frames = [f for f in frames if f is not None]
    if not frames:
        return jsonify(ok=False, message="Invalid webcam image data.")

    # Extract face embedding on primary (latest/clearest) frame
    ext = extract_face_embedding(frames[0])
    if not ext["ok"]:
        return jsonify(
            ok=False,
            message=ext["message"],
            checks={
                "id_status": "Passed",
                "face_status": "Failed",
                "face_message": ext["message"],
                "liveness_status": "Pending",
                "uniform_status": "Pending",
            },
        )

    # Liveness check (multi-frame motion + sharpness)
    require_live = settings.get("require_liveness", "1") == "1"
    if len(frames) >= 2:
        live_ok, live_score, live_msg = check_liveness(frames, ext["face_box"])
    elif require_live:
        live_ok, live_score, live_msg = False, 0.0, "Multiple frames needed for liveness check."
    else:
        live_ok, live_score, live_msg = True, 0.0, "Single-frame check (liveness optional)."

    # Face identity comparison against encrypted SFace template
    threshold = float(settings.get("face_threshold", "0.36"))
    require_match = settings.get("require_face_match", "1") == "1"
    face_verified = False
    face_score = None
    face_status = "Failed"
    face_msg = ""

    if s["embedding_encrypted"]:
        stored_vec = decrypt_embedding(s["embedding_encrypted"])
        face_score = round(cosine_similarity(stored_vec, ext["embedding"]), 3)
        if face_score >= threshold:
            face_verified = True
            face_status = "Passed"
            face_msg = f"Identity matched (score {face_score:.2f} ≥ {threshold:.2f})."
        else:
            face_status = "Failed"
            face_msg = f"Face did not match registered student (score {face_score:.2f} < {threshold:.2f})."
    else:
        if require_match:
            face_status = "Failed"
            face_msg = "No registered face template found. Ask admin to enroll this student's face."
        else:
            face_verified = False
            face_status = "Presence only"
            face_msg = "Face presence detected (no template enrolled yet)."

    # Uniform check (never auto-blocks; uncertain -> Pending review)
    uniform_status, uniform_score, uniform_msg = check_uniform(
        ext["image"],
        ext["face_box"],
        preset_key=settings.get("uniform_preset", "navy_blue"),
        threshold=float(settings.get("uniform_threshold", "0.28")),
        enabled=settings.get("uniform_check_enabled", "1") == "1",
    )

    can_confirm = True
    reasons = []
    if require_match and not face_verified:
        can_confirm = False
        reasons.append(face_msg)
    if require_live and not live_ok:
        can_confirm = False
        reasons.append(live_msg)

    verify_token = None
    if can_confirm:
        verify_token = token_signer.dumps({
            "student_id": s["id"],
            "student_code": s["student_code"],
            "id_method": id_method,
            "face_verified": bool(face_verified),
            "face_score": face_score,
            "liveness_passed": bool(live_ok),
            "uniform_status": uniform_status,
            "uniform_score": uniform_score,
        })

    return jsonify(
        ok=can_confirm,
        ready_to_confirm=can_confirm,
        verify_token=verify_token,
        message="All checks complete! Please confirm your attendance below." if can_confirm else " ".join(reasons),
        student={
            "code": s["student_code"],
            "name": s["full_name"],
            "group": s["course_name"],
            "year": s["year_label"],
            "section": s["section"],
        },
        checks={
            "id_status": "Passed",
            "id_message": f"Verified via {id_method}",
            "face_status": face_status,
            "face_message": face_msg,
            "face_score": face_score,
            "liveness_status": "Passed" if live_ok else "Failed",
            "liveness_message": live_msg,
            "uniform_status": "Passed" if uniform_status == "Verified" else "Manual review",
            "uniform_db_status": uniform_status,
            "uniform_message": uniform_msg,
            "uniform_score": uniform_score,
        },
    )


@app.route("/api/confirm", methods=["POST"])
def api_confirm():
    data = request.get_json(silent=True) or {}
    token = data.get("verify_token", "")
    if not token:
        return jsonify(ok=False, message="Missing verification token. Please run verification again.")
    try:
        payload = token_signer.loads(token, max_age=180)
    except SignatureExpired:
        return jsonify(ok=False, message="Verification expired (3 minutes). Please verify again.")
    except BadSignature:
        return jsonify(ok=False, message="Invalid verification token.")

    settings = get_settings()
    win_ok, win_msg, _ = check_attendance_window(settings)
    if not win_ok:
        return jsonify(ok=False, message=win_msg)

    today = date.today().isoformat()
    now_time = datetime.now().strftime("%H:%M:%S")
    now_iso = datetime.now().isoformat(timespec="seconds")
    method_label = f"{payload.get('id_method', 'ID')} + SFace" + (" + Liveness" if payload.get("liveness_passed") else "")

    with get_db() as con:
        dup = con.execute(
            "SELECT id, attendance_time FROM attendance WHERE student_id=? AND attendance_date=?",
            (payload["student_id"], today),
        ).fetchone()
        if dup:
            return jsonify(ok=False, message=f"Attendance has already been recorded today at {dup['attendance_time']}.")
        try:
            con.execute(
                """INSERT INTO attendance
                   (student_id, attendance_date, attendance_time, session, method,
                    id_verified, face_verified, face_score, liveness_passed,
                    uniform_status, uniform_score, status, confirmed, notes, created_at)
                   VALUES(?,?,?,?,?,1,?,?,?,?,?,'Present',1,'',?)""",
                (
                    payload["student_id"], today, now_time, "Daily", method_label,
                    1 if payload.get("face_verified") else 0,
                    payload.get("face_score"),
                    1 if payload.get("liveness_passed") else 0,
                    payload.get("uniform_status", "Pending review"),
                    payload.get("uniform_score"),
                    now_iso,
                ),
            )
        except sqlite3.IntegrityError:
            return jsonify(ok=False, message="Attendance has already been recorded today.")

    log_audit(
        "Attendance recorded", "kiosk", "attendance", payload["student_code"],
        new_value=f"Present @ {now_time} uniform={payload.get('uniform_status')}",
    )
    return jsonify(
        ok=True,
        message=f"Attendance saved for {payload['student_code']} at {now_time} ({today}).",
        recorded_at=now_time,
        recorded_date=today,
    )


# ---------------------------------------------------------------------------
# Attendance Records, Absents List (Excel-based & Roster), Corrections & Exports
# ---------------------------------------------------------------------------

@app.route("/attendance")
@login_required
def attendance():
    selected = request.args.get("date", date.today().isoformat())
    group_id = request.args.get("course_id", "").strip()
    year_id = request.args.get("year_id", "").strip()
    excel_token = request.args.get("excel_token", "").strip()

    rows = _query_attendance(selected, group_id or None, year_id or None)
    absents = _compute_absents(selected, group_id or None, year_id or None)
    present_count = sum(1 for r in rows if r["status"] in ("Present", "Late", "Excused"))

    excel_report = _load_excel_absents_cache(excel_token) if excel_token else None
    with get_db() as con:
        courses = con.execute("SELECT * FROM courses WHERE active=1 ORDER BY id").fetchall()
        years = con.execute("SELECT * FROM academic_years WHERE active=1 ORDER BY year_number").fetchall()
    return render_template(
        "attendance.html",
        rows=rows, absents=absents, present_count=present_count,
        selected=selected, courses=courses, years=years,
        group_id=group_id, year_id=year_id,
        excel_report=excel_report, excel_token=excel_token if excel_report else "",
    )


@app.route("/attendance/check-excel", methods=["POST"])
@login_required
def check_excel_absents():
    selected = request.form.get("date", date.today().isoformat())
    file = request.files.get("file")
    if not file or not file.filename:
        flash("Please choose an Excel (.xlsx) or CSV student list file.", "error")
        return redirect(url_for("attendance", date=selected))
    try:
        sheet_students = parse_excel_sheet_students(file)
    except Exception as e:
        flash(str(e), "error")
        return redirect(url_for("attendance", date=selected))

    if not sheet_students:
        flash("The uploaded file has no student rows.", "error")
        return redirect(url_for("attendance", date=selected))

    with get_db() as con:
        present_rows = con.execute(
            """SELECT s.id, s.student_code, s.full_name, c.name AS course_name,
                      y.label AS year_label, s.section, a.attendance_time, a.status
               FROM attendance a
               JOIN students s ON s.id = a.student_id
               JOIN courses c ON c.id = s.course_id
               JOIN academic_years y ON y.id = s.academic_year_id
               WHERE a.attendance_date = ? AND a.status IN ('Present', 'Late', 'Excused')""",
            (selected,),
        ).fetchall()
        all_students = con.execute(
            """SELECT s.id, s.student_code, s.full_name, c.name AS course_name,
                      y.label AS year_label, s.section
               FROM students s
               JOIN courses c ON c.id = s.course_id
               JOIN academic_years y ON y.id = s.academic_year_id
               WHERE s.active = 1"""
        ).fetchall()

    present_by_code = {r["student_code"].strip().upper(): dict(r) for r in present_rows}
    present_by_name = {r["full_name"].strip().lower(): dict(r) for r in present_rows}
    reg_by_code = {r["student_code"].strip().upper(): dict(r) for r in all_students}

    excel_absents = []
    excel_present = []
    seen = set()

    for row in sheet_students:
        code_u = (row.get("student_code") or "").strip().upper()
        name_l = (row.get("full_name") or "").strip().lower()
        key = code_u or name_l
        if not key or key in seen:
            continue
        seen.add(key)

        matched_present = present_by_code.get(code_u) if code_u else None
        if not matched_present and name_l:
            matched_present = present_by_name.get(name_l)

        reg = reg_by_code.get(code_u) if code_u else None
        entry = {
            "student_id": reg["id"] if reg else None,
            "student_code": row.get("student_code") or (reg["student_code"] if reg else ""),
            "full_name": row.get("full_name") or (reg["full_name"] if reg else "—"),
            "course_name": row.get("group_name") or (reg["course_name"] if reg else "—"),
            "year_label": row.get("year_level") or (reg["year_label"] if reg else "—"),
            "section": row.get("section") or (reg["section"] if reg else ""),
            "attendance_date": selected,
            "registered": bool(reg),
        }
        if matched_present:
            entry["attendance_time"] = matched_present["attendance_time"]
            entry["status"] = matched_present["status"]
            excel_present.append(entry)
        else:
            excel_absents.append(entry)

    token = uuid.uuid4().hex[:24]
    report = {
        "filename": file.filename,
        "date": selected,
        "total": len(excel_present) + len(excel_absents),
        "present_count": len(excel_present),
        "absent_count": len(excel_absents),
        "absents": excel_absents,
        "present": excel_present,
    }
    with open(os.path.join(ABSENTS_CACHE_DIR, f"{token}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f)

    log_audit(
        "Excel absents check", session.get("admin"), "attendance", file.filename,
        new_value=f"date={selected}, total={report['total']}, present={report['present_count']}, absent={report['absent_count']}",
    )
    flash(f"Checked '{file.filename}' for {selected}: {report['absent_count']} absent, {report['present_count']} present out of {report['total']} students.", "success")
    return redirect(url_for("attendance", date=selected, excel_token=token))


@app.route("/attendance/mark-manual", methods=["POST"])
@login_required
def mark_manual_attendance():
    student_id = request.form.get("student_id", "").strip()
    selected = request.form.get("date", date.today().isoformat())
    reason = request.form.get("reason", "").strip() or "Manual entry from absents list"
    excel_token = request.form.get("excel_token", "").strip()
    if not student_id:
        flash("Student ID missing.", "error")
        return redirect(url_for("attendance", date=selected))

    now_time = datetime.now().strftime("%H:%M:%S")
    now_iso = datetime.now().isoformat(timespec="seconds")
    with get_db() as con:
        s = con.execute("SELECT * FROM students WHERE id=?", (int(student_id),)).fetchone()
        if not s:
            flash("Student not found.", "error")
            return redirect(url_for("attendance", date=selected))
        existing = con.execute(
            "SELECT id FROM attendance WHERE student_id=? AND attendance_date=?",
            (s["id"], selected),
        ).fetchone()
        if existing:
            con.execute(
                "UPDATE attendance SET status='Present', notes=? WHERE id=?",
                (reason, existing["id"]),
            )
        else:
            con.execute(
                """INSERT INTO attendance
                   (student_id, attendance_date, attendance_time, session, method,
                    id_verified, face_verified, liveness_passed,
                    uniform_status, status, confirmed, notes, created_at)
                   VALUES(?,?,?,'Daily','Manual (Admin)',1,0,0,'Pending review','Present',1,?,?)""",
                (s["id"], selected, now_time, reason, now_iso),
            )
    log_audit("Marked present manually", session.get("admin"), "attendance", f"{s['student_code']} ({selected})", reason=reason)
    # Refresh cached Excel report if active so student moves to Present immediately
    if excel_token:
        cache_path = os.path.join(ABSENTS_CACHE_DIR, f"{excel_token}.json")
        rep = _load_excel_absents_cache(excel_token)
        if rep:
            moved = [a for a in rep["absents"] if a.get("student_code", "").upper() == s["student_code"].upper()]
            if moved:
                rep["absents"] = [a for a in rep["absents"] if a.get("student_code", "").upper() != s["student_code"].upper()]
                for m in moved:
                    m["status"] = "Present"
                    m["attendance_time"] = now_time
                    rep["present"].append(m)
                rep["absent_count"] = len(rep["absents"])
                rep["present_count"] = len(rep["present"])
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(rep, f)
    flash(f"Marked {s['full_name']} ({s['student_code']}) as Present for {selected}.", "success")
    return redirect(url_for("attendance", date=selected, excel_token=excel_token or None))


@app.route("/attendance/<int:attendance_id>/edit", methods=["POST"])
@login_required
def edit_attendance(attendance_id):
    new_status = request.form.get("status", "Present")
    new_uniform = request.form.get("uniform_status", "Pending review")
    reason = request.form.get("reason", "").strip()
    notes = request.form.get("notes", "").strip()

    if new_status not in ("Present", "Absent", "Late", "Excused"):
        new_status = "Present"
    if new_uniform not in ("Verified", "Not verified", "Pending review"):
        new_uniform = "Pending review"
    if not reason:
        flash("A reason is required when correcting an attendance record (audit trail).", "error")
        return redirect(request.referrer or url_for("attendance"))

    with get_db() as con:
        old = con.execute(
            """SELECT a.*, s.student_code FROM attendance a
               JOIN students s ON s.id = a.student_id WHERE a.id=?""",
            (attendance_id,),
        ).fetchone()
        if not old:
            abort(404)
        con.execute(
            "UPDATE attendance SET status=?, uniform_status=?, notes=? WHERE id=?",
            (new_status, new_uniform, notes or old["notes"], attendance_id),
        )
    log_audit(
        "Attendance corrected", session.get("admin"), "attendance", f"{old['student_code']} ({old['attendance_date']})",
        reason=reason,
        old_value=f"status={old['status']}, uniform={old['uniform_status']}",
        new_value=f"status={new_status}, uniform={new_uniform}",
    )
    flash("Attendance record updated and logged in audit trail.", "success")
    return redirect(request.referrer or url_for("attendance"))


@app.route("/attendance/export.<fmt>")
@login_required
def export_attendance(fmt):
    selected = request.args.get("date", date.today().isoformat())
    group_id = request.args.get("course_id", "").strip() or None
    year_id = request.args.get("year_id", "").strip() or None
    rows = _query_attendance(selected, group_id, year_id)
    absents = _compute_absents(selected, group_id, year_id)
    settings = get_settings()
    college = settings.get("college_name", "College FRS")

    if fmt == "csv":
        return send_file(
            build_attendance_csv(rows),
            mimetype="text/csv", as_attachment=True,
            download_name=f"attendance_{selected}.csv",
        )
    if fmt == "xlsx":
        return send_file(
            build_attendance_xlsx(rows, title=f"{college} — Daily Attendance", subtitle=f"Date: {selected} · Present: {len(rows)} · Absent: {len(absents)}", absent_rows=absents),
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            as_attachment=True,
            download_name=f"attendance_{selected}.xlsx",
        )
    if fmt == "pdf":
        headers = ["Student ID", "Full Name", "Group", "Year", "Time", "Status", "Face", "Uniform"]
        data = [
            [
                r["student_code"], r["full_name"], r["course_name"], r["year_label"],
                r["attendance_time"], r["status"],
                "Matched" if r["face_verified"] else "Manual", r["uniform_status"],
            ]
            for r in rows
        ]
        buf = build_pdf_report(
            f"{college} — Daily Attendance Report",
            f"Date: {selected} · Records: {len(rows)} · Absent: {len(absents)} · Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            headers, data,
            col_widths=[78, 140, 142, 74, 62, 64, 66, 90],
        )
        return send_file(buf, mimetype="application/pdf", as_attachment=True, download_name=f"attendance_{selected}.pdf")
    abort(404)


@app.route("/attendance/absents/export.<fmt>")
@login_required
def export_absents(fmt):
    selected = request.args.get("date", date.today().isoformat())
    group_id = request.args.get("course_id", "").strip() or None
    year_id = request.args.get("year_id", "").strip() or None
    excel_token = request.args.get("excel_token", "").strip()
    college = get_settings().get("college_name", "College FRS")

    rep = _load_excel_absents_cache(excel_token) if excel_token else None
    if rep:
        absents = rep["absents"]
        source_note = f"Based on Excel sheet: {rep['filename']} · Date: {rep['date']} · Absent: {len(absents)} / {rep['total']}"
        fname_base = f"absents_excel_{rep['date']}"
    else:
        absents = _compute_absents(selected, group_id, year_id)
        source_note = f"Based on registered student roster · Date: {selected} · Absent: {len(absents)}"
        fname_base = f"absents_{selected}"

    if fmt == "csv":
        return send_file(build_absents_csv(absents), mimetype="text/csv", as_attachment=True, download_name=f"{fname_base}.csv")
    if fmt == "xlsx":
        buf = build_absents_xlsx(absents, title=f"{college} — Absents List", subtitle=source_note)
        return send_file(
            buf,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            as_attachment=True, download_name=f"{fname_base}.xlsx",
        )
    if fmt == "pdf":
        headers = ["Student ID", "Full Name", "Group / Course", "Year", "Section", "Status"]
        data = [
            [
                r.get("student_code", ""), r.get("full_name", ""),
                r.get("course_name", ""), r.get("year_label", ""),
                r.get("section", ""), "Absent",
            ]
            for r in absents
        ]
        buf = build_pdf_report(
            f"{college} — Absents List",
            source_note + f" · Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            headers, data,
            col_widths=[90, 170, 180, 96, 66, 80],
        )
        return send_file(buf, mimetype="application/pdf", as_attachment=True, download_name=f"{fname_base}.pdf")
    abort(404)


# ---------------------------------------------------------------------------
# Monthly & Group-wise Reports
# ---------------------------------------------------------------------------

def _monthly_summary(month_str, course_id=None, year_id=None):
    with get_db() as con:
        wd_row = con.execute(
            "SELECT COUNT(DISTINCT attendance_date) n FROM attendance WHERE attendance_date LIKE ?",
            (f"{month_str}%",),
        ).fetchone()
        working_days = max(int(wd_row["n"] or 0), 0)

        sql = """
            SELECT s.id, s.student_code, s.full_name, s.section,
                   c.name AS course_name, y.label AS year_label,
                   COUNT(DISTINCT CASE WHEN a.status IN ('Present','Late') THEN a.attendance_date END) AS present_days,
                   COUNT(DISTINCT CASE WHEN a.status='Late' THEN a.attendance_date END) AS late_days,
                   COUNT(DISTINCT CASE WHEN a.uniform_status='Verified' THEN a.attendance_date END) AS uniform_verified
            FROM students s
            JOIN courses c ON c.id = s.course_id
            JOIN academic_years y ON y.id = s.academic_year_id
            LEFT JOIN attendance a ON a.student_id = s.id AND a.attendance_date LIKE ?
            WHERE s.active = 1
        """
        params = [f"{month_str}%"]
        if course_id:
            sql += " AND s.course_id = ?"
            params.append(int(course_id))
        if year_id:
            sql += " AND s.academic_year_id = ?"
            params.append(int(year_id))
        sql += " GROUP BY s.id ORDER BY c.id, y.year_number, s.full_name"
        rows = con.execute(sql, params).fetchall()

        out = []
        for r in rows:
            pct = (r["present_days"] / working_days * 100.0) if working_days > 0 else 0.0
            d = dict(r)
            d["percent"] = round(pct, 1)
            out.append(d)

        group_rows = con.execute(
            """SELECT c.name,
                      COUNT(DISTINCT CASE WHEN s.active=1 THEN s.id END) AS students,
                      COUNT(DISTINCT CASE WHEN a.status IN ('Present','Late') THEN a.student_id || ':' || a.attendance_date END) AS total_present
               FROM courses c
               LEFT JOIN students s ON s.course_id = c.id AND s.active=1
               LEFT JOIN attendance a ON a.student_id = s.id AND a.attendance_date LIKE ?
               WHERE c.active=1
               GROUP BY c.id ORDER BY c.id""",
            (f"{month_str}%",),
        ).fetchall()
        group_summary = []
        for g in group_rows:
            denom = g["students"] * working_days
            pct = (g["total_present"] / denom * 100.0) if denom > 0 else 0.0
            group_summary.append({"name": g["name"], "students": g["students"], "total_present": g["total_present"], "percent": round(pct, 1)})

        return out, working_days, group_summary


@app.route("/reports")
@login_required
def reports():
    month_str = request.args.get("month", date.today().strftime("%Y-%m"))
    course_id = request.args.get("course_id", "").strip()
    year_id = request.args.get("year_id", "").strip()
    summary, working_days, group_summary = _monthly_summary(month_str, course_id or None, year_id or None)
    with get_db() as con:
        courses = con.execute("SELECT * FROM courses WHERE active=1 ORDER BY id").fetchall()
        years = con.execute("SELECT * FROM academic_years WHERE active=1 ORDER BY year_number").fetchall()
    return render_template(
        "reports.html",
        month_str=month_str, course_id=course_id, year_id=year_id,
        summary=summary, working_days=working_days, group_summary=group_summary,
        courses=courses, years=years,
    )


@app.route("/reports/export.<fmt>")
@login_required
def export_monthly(fmt):
    month_str = request.args.get("month", date.today().strftime("%Y-%m"))
    course_id = request.args.get("course_id", "").strip() or None
    year_id = request.args.get("year_id", "").strip() or None
    summary, working_days, _ = _monthly_summary(month_str, course_id, year_id)
    college = get_settings().get("college_name", "College FRS")

    if fmt == "xlsx":
        buf = build_monthly_xlsx(summary, month_str, working_days, college_name=college)
        return send_file(
            buf,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            as_attachment=True,
            download_name=f"monthly_attendance_{month_str}.xlsx",
        )
    if fmt == "pdf":
        headers = ["Student ID", "Full Name", "Group", "Year", "Sec", "Present", "Late", "Uniform OK", "%"]
        data = [
            [
                r["student_code"], r["full_name"], r["course_name"], r["year_label"],
                r["section"], r["present_days"], r["late_days"], r["uniform_verified"], f"{r['percent']:.1f}%",
            ]
            for r in summary
        ]
        buf = build_pdf_report(
            f"{college} — Monthly Attendance Report ({month_str})",
            f"Recorded attendance days: {working_days} · Students: {len(summary)} · Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            headers, data,
            col_widths=[76, 140, 140, 74, 34, 58, 48, 68, 56],
        )
        return send_file(buf, mimetype="application/pdf", as_attachment=True, download_name=f"monthly_attendance_{month_str}.pdf")
    abort(404)


# ---------------------------------------------------------------------------
# Admin Settings, Groups, Holidays, Users, Backups & Audit Log
# ---------------------------------------------------------------------------

@app.route("/settings")
@admin_only
def settings_page():
    settings = get_settings()
    with get_db() as con:
        courses = con.execute("SELECT * FROM courses ORDER BY id").fetchall()
        years = con.execute("SELECT * FROM academic_years ORDER BY year_number").fetchall()
        holidays = con.execute("SELECT * FROM holidays ORDER BY holiday_date DESC").fetchall()
        admins = con.execute("SELECT id, username, full_name, role, active, created_at FROM admins ORDER BY id").fetchall()
        logs = con.execute("SELECT * FROM attendance_logs ORDER BY id DESC LIMIT 60").fetchall()
    return render_template(
        "settings.html",
        settings=settings, courses=courses, years=years,
        holidays=holidays, admins=admins, logs=logs,
        uniform_presets=UNIFORM_PRESETS,
    )


@app.route("/settings/save", methods=["POST"])
@admin_only
def save_settings():
    keys = [
        "college_name", "window_start", "window_end",
        "face_threshold", "uniform_preset", "uniform_threshold", "retention_days",
    ]
    bool_keys = [
        "enforce_window", "allow_holidays", "require_face_match",
        "require_liveness", "uniform_check_enabled", "allow_unverified_uniform",
    ]
    with get_db() as con:
        for k in keys:
            if k in request.form:
                set_setting(k, request.form.get(k, "").strip(), con=con)
        for bk in bool_keys:
            set_setting(bk, "1" if request.form.get(bk) == "on" else "0", con=con)
        log_audit("Settings updated", session.get("admin"), "settings", "system", con=con)
    flash("System settings saved.", "success")
    return redirect(url_for("settings_page"))


@app.route("/settings/course/<int:course_id>", methods=["POST"])
@admin_only
def update_course(course_id):
    name = request.form.get("name", "").strip()
    code = request.form.get("code", "").strip().upper()
    if not name or not code:
        flash("Group name and code are required.", "error")
        return redirect(url_for("settings_page"))
    try:
        with get_db() as con:
            con.execute("UPDATE courses SET name=?, code=? WHERE id=?", (name, code, course_id))
            log_audit("Group updated", session.get("admin"), "course", str(course_id), new_value=f"{name} ({code})", con=con)
        flash("College group updated.", "success")
    except sqlite3.IntegrityError:
        flash("Group name or code already exists.", "error")
    return redirect(url_for("settings_page"))


@app.route("/settings/course/add", methods=["POST"])
@admin_only
def add_course():
    name = request.form.get("name", "").strip()
    code = request.form.get("code", "").strip().upper()
    if not name or not code:
        flash("Group name and code are required.", "error")
        return redirect(url_for("settings_page"))
    try:
        with get_db() as con:
            con.execute(
                "INSERT INTO courses(name, code, duration_years, active, created_at) VALUES(?,?,2,1,?)",
                (name, code, datetime.now().isoformat(timespec="seconds")),
            )
            log_audit("Group added", session.get("admin"), "course", code, new_value=name, con=con)
        flash("New college group added.", "success")
    except sqlite3.IntegrityError:
        flash("That group name or code already exists.", "error")
    return redirect(url_for("settings_page"))


@app.route("/settings/holiday/add", methods=["POST"])
@admin_only
def add_holiday():
    hdate = request.form.get("holiday_date", "").strip()
    title = request.form.get("title", "").strip()
    if not hdate or not title:
        flash("Holiday date and title are required.", "error")
        return redirect(url_for("settings_page"))
    try:
        with get_db() as con:
            con.execute(
                "INSERT INTO holidays(holiday_date, title, created_at) VALUES(?,?,?)",
                (hdate, title, datetime.now().isoformat(timespec="seconds")),
            )
            log_audit("Holiday added", session.get("admin"), "holiday", hdate, new_value=title, con=con)
        flash("Holiday added.", "success")
    except sqlite3.IntegrityError:
        flash("A holiday is already configured for that date.", "error")
    return redirect(url_for("settings_page"))


@app.route("/settings/holiday/<int:holiday_id>/delete", methods=["POST"])
@admin_only
def delete_holiday(holiday_id):
    with get_db() as con:
        h = con.execute("SELECT * FROM holidays WHERE id=?", (holiday_id,)).fetchone()
        if h:
            con.execute("DELETE FROM holidays WHERE id=?", (holiday_id,))
            log_audit("Holiday removed", session.get("admin"), "holiday", h["holiday_date"], old_value=h["title"], con=con)
    flash("Holiday removed.", "success")
    return redirect(url_for("settings_page"))


@app.route("/settings/user/add", methods=["POST"])
@admin_only
def add_user():
    username = request.form.get("username", "").strip()
    full_name = request.form.get("full_name", "").strip() or username
    role = request.form.get("role", "staff")
    password = request.form.get("password", "")
    if role not in ("admin", "staff"):
        role = "staff"
    if not username or len(password) < 8:
        flash("Username is required and password must be at least 8 characters.", "error")
        return redirect(url_for("settings_page"))
    try:
        with get_db() as con:
            con.execute(
                """INSERT INTO admins(username, password_hash, role, full_name, active, created_at)
                   VALUES(?,?,?,?,1,?)""",
                (username, generate_password_hash(password), role, full_name, datetime.now().isoformat(timespec="seconds")),
            )
            log_audit("User added", session.get("admin"), "admin", username, new_value=f"role={role}", con=con)
        flash(f"User {username} ({role}) created.", "success")
    except sqlite3.IntegrityError:
        flash("Username already exists.", "error")
    return redirect(url_for("settings_page"))


@app.route("/settings/backup")
@admin_only
def download_backup():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(BACKUP_DIR, f"college_frs_backup_{stamp}.db")
    src = sqlite3.connect(DB_PATH)
    dst = sqlite3.connect(backup_path)
    src.backup(dst)
    dst.close()
    src.close()
    log_audit("Database backup downloaded", session.get("admin"), "backup", os.path.basename(backup_path))
    return send_file(backup_path, as_attachment=True, download_name=os.path.basename(backup_path))


@app.route("/admin/password", methods=["GET", "POST"])
@login_required
def change_password():
    if request.method == "POST":
        old = request.form.get("old_password", "")
        new = request.form.get("new_password", "")
        if len(new) < 10:
            flash("Use at least 10 characters for the new password.", "error")
        else:
            with get_db() as con:
                admin = con.execute("SELECT * FROM admins WHERE username=?", (session["admin"],)).fetchone()
                if admin and check_password_hash(admin["password_hash"], old):
                    con.execute("UPDATE admins SET password_hash=? WHERE id=?", (generate_password_hash(new), admin["id"]))
                    log_audit("Password changed", session["admin"], "admin", session["admin"], con=con)
                    flash("Password updated.", "success")
                else:
                    flash("Current password is incorrect.", "error")
    return render_template("password.html")


# Initialize database immediately so both `python app.py` and WSGI runners work cleanly
init_db()

if __name__ == "__main__":
    print(f"College FRS v2 running at http://127.0.0.1:5000 (SFace/YuNet models: {'OK' if models_available() else 'MISSING'})")
    app.run(host="127.0.0.1", port=5000, debug=False)
