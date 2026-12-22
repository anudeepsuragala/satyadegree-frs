import os
import secrets
import sqlite3
from datetime import datetime, date
from werkzeug.security import generate_password_hash

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "college_frs.db")
UPLOAD_DIR = os.path.join(APP_DIR, "data", "photos")
BACKUP_DIR = os.path.join(APP_DIR, "data", "backups")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(BACKUP_DIR, exist_ok=True)

DEFAULT_GROUPS = [
    ("B.Sc Computers", "BSC-CS", 2),
    ("B.Sc Chemistry", "BSC-CHEM", 2),
    ("B.Com Computer Applications", "BCOM-CA", 2),
    ("B.Sc Zoology", "BSC-ZOO", 2),
    ("B.A History", "BA-HIST", 2),
    ("Sixth Group (Rename in Settings)", "GRP-6", 2),
]

DEFAULT_YEARS = [
    ("First Year", 1, "2026-2027"),
    ("Second Year", 2, "2026-2027"),
]

DEFAULT_SETTINGS = {
    "college_name": "College FRS",
    "enforce_window": "0",          # 0 = allow anytime for testing/demo, 1 = enforce window
    "window_start": "08:00",
    "window_end": "17:00",
    "default_session": "Full Day",  # Full Day / Morning / Afternoon
    "allow_holidays": "0",          # 0 = block attendance on configured holidays
    "face_threshold": "0.36",       # OpenCV SFace official cosine threshold is 0.363
    "require_face_match": "1",      # 1 = require enrolled template match; 0 = presence check fallback
    "require_liveness": "1",        # 1 = multi-frame motion liveness check
    "uniform_check_enabled": "1",
    "uniform_preset": "navy_blue",  # navy_blue / light_blue / white / maroon / grey / manual
    "uniform_threshold": "0.28",    # share of torso ROI matching uniform color
    "allow_unverified_uniform": "1",# 1 = mark Pending review instead of blocking
    "retention_days": "730",        # 2 academic years
}


def load_or_create_secret(filename, env_var, is_fernet=False):
    env_val = os.environ.get(env_var)
    if env_val:
        return env_val.encode() if is_fernet else env_val
    path = os.path.join(APP_DIR, filename)
    if os.path.exists(path):
        with open(path, "rb" if is_fernet else "r", encoding=None if is_fernet else "utf-8") as f:
            val = f.read().strip()
            if val:
                return val
    if is_fernet:
        from cryptography.fernet import Fernet
        val = Fernet.generate_key()
        with open(path, "wb") as f:
            f.write(val)
    else:
        val = secrets.token_hex(32)
        with open(path, "w", encoding="utf-8") as f:
            f.write(val)
    return val


def get_db():
    con = sqlite3.connect(DB_PATH, timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    return con


def _table_columns(con, table_name):
    rows = con.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {r["name"] for r in rows}


def init_db():
    now = datetime.now().isoformat(timespec="seconds")
    with get_db() as con:
        # Handle migration from starter schema if an older `students` table lacks `course_id`
        existing_tables = {
            r["name"]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        legacy_students = []
        legacy_attendance = []
        if "students" in existing_tables and "course_id" not in _table_columns(con, "students"):
            legacy_students = [dict(r) for r in con.execute("SELECT * FROM students").fetchall()]
            if "attendance" in existing_tables:
                legacy_attendance = [
                    dict(r)
                    for r in con.execute(
                        """SELECT a.*, s.student_code FROM attendance a
                           JOIN students s ON s.id = a.student_id"""
                    ).fetchall()
                ]
            con.execute("PRAGMA foreign_keys = OFF")
            con.execute("DROP TABLE IF EXISTS attendance")
            con.execute("DROP TABLE IF EXISTS students")
            con.execute("PRAGMA foreign_keys = ON")

        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS admins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'admin',
                full_name TEXT NOT NULL DEFAULT 'Administrator',
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS courses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                code TEXT UNIQUE NOT NULL,
                duration_years INTEGER NOT NULL DEFAULT 2,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS academic_years (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT UNIQUE NOT NULL,
                year_number INTEGER NOT NULL,
                session_span TEXT NOT NULL DEFAULT '2026-2027',
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_code TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                course_id INTEGER NOT NULL,
                academic_year_id INTEGER NOT NULL,
                section TEXT NOT NULL DEFAULT 'A',
                id_card_ref TEXT NOT NULL DEFAULT '',
                photo_filename TEXT NOT NULL DEFAULT '',
                consent_given INTEGER NOT NULL DEFAULT 0,
                consent_at TEXT,
                phone TEXT NOT NULL DEFAULT '',
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (course_id) REFERENCES courses(id),
                FOREIGN KEY (academic_year_id) REFERENCES academic_years(id)
            );

            CREATE TABLE IF NOT EXISTS face_templates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER UNIQUE NOT NULL,
                embedding_encrypted BLOB NOT NULL,
                model_name TEXT NOT NULL,
                sample_count INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                attendance_date TEXT NOT NULL,
                attendance_time TEXT NOT NULL,
                session TEXT NOT NULL DEFAULT 'Full Day',
                method TEXT NOT NULL DEFAULT 'QR/ID + SFace + Uniform check',
                id_verified INTEGER NOT NULL DEFAULT 1,
                face_verified INTEGER NOT NULL DEFAULT 0,
                face_score REAL,
                liveness_passed INTEGER NOT NULL DEFAULT 0,
                uniform_status TEXT NOT NULL DEFAULT 'Pending review',
                uniform_score REAL,
                status TEXT NOT NULL DEFAULT 'Present',
                confirmed INTEGER NOT NULL DEFAULT 1,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id),
                UNIQUE(student_id, attendance_date, session)
            );

            CREATE TABLE IF NOT EXISTS attendance_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                admin_username TEXT,
                action TEXT NOT NULL,
                target_type TEXT NOT NULL DEFAULT '',
                target_id TEXT NOT NULL DEFAULT '',
                reason TEXT NOT NULL DEFAULT '',
                old_value TEXT NOT NULL DEFAULT '',
                new_value TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS holidays (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                holiday_date TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(attendance_date);
            CREATE INDEX IF NOT EXISTS idx_attendance_student ON attendance(student_id);
            CREATE INDEX IF NOT EXISTS idx_students_course ON students(course_id);
            """
        )

        # Ensure admins table has role/full_name/active columns if upgraded from starter
        admin_cols = _table_columns(con, "admins")
        if "role" not in admin_cols:
            con.execute("ALTER TABLE admins ADD COLUMN role TEXT NOT NULL DEFAULT 'admin'")
        if "full_name" not in admin_cols:
            con.execute("ALTER TABLE admins ADD COLUMN full_name TEXT NOT NULL DEFAULT 'Administrator'")
        if "active" not in admin_cols:
            con.execute("ALTER TABLE admins ADD COLUMN active INTEGER NOT NULL DEFAULT 1")

        # Seed default admin if none exists
        if not con.execute("SELECT id FROM admins LIMIT 1").fetchone():
            con.execute(
                """INSERT INTO admins(username, password_hash, role, full_name, active, created_at)
                   VALUES (?, ?, 'admin', 'Chief Administrator', 1, ?)""",
                ("admin", generate_password_hash("ChangeMe123!"), now),
            )

        # Seed 6 courses if empty
        if not con.execute("SELECT id FROM courses LIMIT 1").fetchone():
            for name, code, dur in DEFAULT_GROUPS:
                con.execute(
                    "INSERT INTO courses(name, code, duration_years, active, created_at) VALUES(?,?,?,1,?)",
                    (name, code, dur, now),
                )

        # Seed academic years if empty
        if not con.execute("SELECT id FROM academic_years LIMIT 1").fetchone():
            for label, num, span in DEFAULT_YEARS:
                con.execute(
                    "INSERT INTO academic_years(label, year_number, session_span, active, created_at) VALUES(?,?,?,1,?)",
                    (label, num, span, now),
                )

        # Seed settings
        for k, v in DEFAULT_SETTINGS.items():
            con.execute("INSERT OR IGNORE INTO settings(key, value) VALUES(?, ?)", (k, v))

        # Restore legacy students/attendance if migrated
        if legacy_students:
            course_map = {r["name"]: r["id"] for r in con.execute("SELECT id, name FROM courses").fetchall()}
            year_map = {r["label"]: r["id"] for r in con.execute("SELECT id, label FROM academic_years").fetchall()}
            default_course = next(iter(course_map.values()))
            default_year = next(iter(year_map.values()))
            code_to_id = {}
            for s in legacy_students:
                cid = course_map.get(s.get("group_name"), default_course)
                yid = year_map.get(s.get("year_level"), default_year)
                cur = con.execute(
                    """INSERT OR IGNORE INTO students
                       (student_code, full_name, course_id, academic_year_id, section, id_card_ref, active, created_at, updated_at)
                       VALUES(?,?,?,?,?,?,?,?,?)""",
                    (
                        s["student_code"],
                        s["full_name"],
                        cid,
                        yid,
                        s.get("section") or "A",
                        f"ID-{s['student_code']}",
                        s.get("active", 1),
                        s.get("created_at") or now,
                        now,
                    ),
                )
                row = con.execute("SELECT id FROM students WHERE student_code=?", (s["student_code"],)).fetchone()
                if row:
                    code_to_id[s["student_code"]] = row["id"]
            for a in legacy_attendance:
                sid = code_to_id.get(a.get("student_code"))
                if not sid:
                    continue
                con.execute(
                    """INSERT OR IGNORE INTO attendance
                       (student_id, attendance_date, attendance_time, session, method, uniform_status, status, confirmed, created_at)
                       VALUES(?,?,?,?,?,?,?,?,?)""",
                    (
                        sid,
                        a["attendance_date"],
                        a["attendance_time"],
                        "Full Day",
                        a.get("method") or "Migrated",
                        a.get("uniform_status") or "Pending review",
                        a.get("status") or "Present",
                        a.get("confirmed", 1),
                        now,
                    ),
                )


def get_settings(con=None):
    close = False
    if con is None:
        con = get_db()
        close = True
    try:
        rows = con.execute("SELECT key, value FROM settings").fetchall()
        data = dict(DEFAULT_SETTINGS)
        for r in rows:
            data[r["key"]] = r["value"]
        return data
    finally:
        if close:
            con.close()


def set_setting(key, value, con=None):
    close = False
    if con is None:
        con = get_db()
        close = True
    try:
        con.execute(
            "INSERT INTO settings(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)),
        )
        if close:
            con.commit()
    finally:
        if close:
            con.close()


def log_audit(action, admin_username=None, target_type="", target_id="", reason="", old_value="", new_value="", con=None):
    now = datetime.now().isoformat(timespec="seconds")
    close = False
    if con is None:
        con = get_db()
        close = True
    try:
        con.execute(
            """INSERT INTO attendance_logs
               (admin_username, action, target_type, target_id, reason, old_value, new_value, created_at)
               VALUES(?,?,?,?,?,?,?,?)""",
            (
                admin_username or "system",
                action,
                target_type,
                str(target_id),
                reason,
                str(old_value),
                str(new_value),
                now,
            ),
        )
        if close:
            con.commit()
    finally:
        if close:
            con.close()


def check_attendance_window(settings, check_date=None, check_time=None):
    """Returns (allowed: bool, message: str, holiday_title: str|None)."""
    today_str = (check_date or date.today()).isoformat()
    now_hm = (check_time or datetime.now()).strftime("%H:%M")

    with get_db() as con:
        hol = con.execute("SELECT title FROM holidays WHERE holiday_date=?", (today_str,)).fetchone()
    if hol and settings.get("allow_holidays", "0") != "1":
        return False, f"Today ({today_str}) is configured as a college holiday: {hol['title']}.", hol["title"]

    if settings.get("enforce_window", "0") == "1":
        start = settings.get("window_start", "08:00")
        end = settings.get("window_end", "17:00")
        if not (start <= now_hm <= end):
            return False, f"Attendance window is closed ({start}–{end}). Current time: {now_hm}.", hol["title"] if hol else None

    return True, "Attendance window is open.", hol["title"] if hol else None
