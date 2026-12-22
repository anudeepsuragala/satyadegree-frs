import csv
import io
from datetime import datetime
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer


def parse_student_import_file(file_storage):
    """Reads CSV or XLSX file and returns list of row dicts."""
    filename = (file_storage.filename or "").lower()
    if filename.endswith(".csv"):
        text = file_storage.stream.read().decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        return [{(k or "").strip().lower(): (v or "").strip() for k, v in row.items()} for row in reader]
    if filename.endswith(".xlsx"):
        wb = load_workbook(file_storage.stream, read_only=True, data_only=True)
        ws = wb.active
        rows_iter = ws.iter_rows(values_only=True)
        headers = next(rows_iter, None)
        if not headers:
            return []
        norm_headers = [str(h or "").strip().lower() for h in headers]
        out = []
        for vals in rows_iter:
            if not any(v is not None and str(v).strip() for v in vals):
                continue
            item = {}
            for i, h in enumerate(norm_headers):
                item[h] = str(vals[i]).strip() if i < len(vals) and vals[i] is not None else ""
            out.append(item)
        return out
    raise ValueError("Unsupported file format. Please upload a .csv or .xlsx file.")


def _match_col(headers, candidates):
    for cand in candidates:
        for idx, h in enumerate(headers):
            if h == cand:
                return idx
    for cand in candidates:
        for idx, h in enumerate(headers):
            if cand in h:
                return idx
    return None


def parse_excel_sheet_students(file_storage):
    """Flexibly parses an uploaded .xlsx or .csv student list.
    Returns list of dicts: {student_code, full_name, group_name, year_level, section}.
    Supports varied column headers (e.g. 'Roll No', 'Hall Ticket', 'ID', 'Name', etc.)
    and even a single-column sheet of student IDs.
    """
    filename = (file_storage.filename or "").lower()
    raw_rows = []
    if filename.endswith(".csv"):
        text = file_storage.stream.read().decode("utf-8-sig", errors="replace")
        raw_rows = list(csv.reader(io.StringIO(text)))
    elif filename.endswith(".xlsx"):
        wb = load_workbook(file_storage.stream, read_only=True, data_only=True)
        ws = wb.active
        raw_rows = [list(r) for r in ws.iter_rows(values_only=True)]
    else:
        raise ValueError("Unsupported file format. Please upload a .xlsx or .csv file.")

    raw_rows = [r for r in raw_rows if r and any(v is not None and str(v).strip() for v in r)]
    if not raw_rows:
        return []

    first_row = [str(v or "").strip().lower() for v in raw_rows[0]]
    code_idx = _match_col(first_row, ["student_code", "student id", "hall ticket", "hall_ticket", "roll no", "roll_no", "roll number", "roll", "htno", "code", "id"])
    name_idx = _match_col(first_row, ["full_name", "student name", "student_name", "name"])
    grp_idx = _match_col(first_row, ["group_name", "group", "course", "branch", "department", "program"])
    yr_idx = _match_col(first_row, ["year_level", "academic year", "year", "semester"])
    sec_idx = _match_col(first_row, ["section", "sec"])

    has_header = any(x is not None for x in (code_idx, name_idx, grp_idx, yr_idx))
    data_rows = raw_rows[1:] if has_header else raw_rows
    if not has_header:
        code_idx = 0
        name_idx = 1 if len(raw_rows[0]) > 1 else None

    out = []
    for vals in data_rows:
        def get(i):
            if i is None or i >= len(vals) or vals[i] is None:
                return ""
            return str(vals[i]).strip()

        code = get(code_idx)
        name = get(name_idx)
        if not code and not name:
            continue
        # Remove trailing .0 from numeric Excel IDs (e.g. 7966.0 -> 7966)
        if code.endswith(".0") and code[:-2].isdigit():
            code = code[:-2]
        out.append({
            "student_code": code,
            "full_name": name,
            "group_name": get(grp_idx),
            "year_level": get(yr_idx),
            "section": get(sec_idx),
        })
    return out


def build_attendance_csv(rows):
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([
        "Student ID", "Full Name", "Group", "Year", "Section",
        "Date", "Time", "Status", "Face Verified", "Face Score",
        "Uniform Status", "Method", "Notes",
    ])
    for r in rows:
        writer.writerow([
            r["student_code"], r["full_name"], r["course_name"], r["year_label"], r["section"],
            r["attendance_date"], r["attendance_time"], r["status"],
            "Yes" if r["face_verified"] else "No",
            f"{r['face_score']:.2f}" if r["face_score"] is not None else "",
            r["uniform_status"], r["method"], r["notes"],
        ])
    return io.BytesIO(out.getvalue().encode("utf-8-sig"))


def build_absents_csv(rows):
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["Student ID", "Full Name", "Group", "Year", "Section", "Status", "Date"])
    for r in rows:
        writer.writerow([
            r.get("student_code", ""),
            r.get("full_name", ""),
            r.get("course_name", r.get("group_name", "")),
            r.get("year_label", r.get("year_level", "")),
            r.get("section", ""),
            "Absent",
            r.get("attendance_date", ""),
        ])
    return io.BytesIO(out.getvalue().encode("utf-8-sig"))


def build_absents_xlsx(rows, title="Absents List", subtitle=""):
    wb = Workbook()
    ws = wb.active
    ws.title = "Absents"

    ws.merge_cells("A1:G1")
    ws["A1"] = title
    ws["A1"].font = Font(size=15, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="DC2626")
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[1].height = 28

    if subtitle:
        ws.merge_cells("A2:G2")
        ws["A2"] = subtitle
        ws["A2"].font = Font(size=10, italic=True, color="334155")
        ws.append([])

    headers = ["Student ID", "Full Name", "Group / Course", "Year", "Section", "Date", "Status"]
    ws.append(headers)
    hdr_row = ws.max_row
    fill = PatternFill("solid", fgColor="0F172A")
    for col in range(1, len(headers) + 1):
        c = ws.cell(hdr_row, col)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = fill
        c.alignment = Alignment(horizontal="center")

    for r in rows:
        ws.append([
            r.get("student_code", ""),
            r.get("full_name", ""),
            r.get("course_name", r.get("group_name", "")),
            r.get("year_label", r.get("year_level", "")),
            r.get("section", ""),
            r.get("attendance_date", ""),
            "Absent",
        ])

    widths = [16, 26, 28, 14, 10, 14, 12]
    for idx, w in enumerate(widths, start=1):
        ws.column_dimensions[ws.cell(hdr_row, idx).column_letter].width = w

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


def build_attendance_xlsx(rows, title="Daily Attendance Report", subtitle="", absent_rows=None):
    wb = Workbook()
    ws = wb.active
    ws.title = "Present & Marked"

    ws.merge_cells("A1:K1")
    ws["A1"] = title
    ws["A1"].font = Font(size=15, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="0F172A")
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[1].height = 28

    if subtitle:
        ws.merge_cells("A2:K2")
        ws["A2"] = subtitle
        ws["A2"].font = Font(size=10, italic=True, color="334155")
        ws.append([])

    headers = [
        "Student ID", "Full Name", "Group / Course", "Year", "Section",
        "Date", "Time", "Status", "Face Check", "Uniform Status", "Notes",
    ]
    ws.append(headers)
    hdr_row = ws.max_row
    fill = PatternFill("solid", fgColor="10B981")
    for col in range(1, len(headers) + 1):
        cell = ws.cell(hdr_row, col)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = fill
        cell.alignment = Alignment(horizontal="center")

    for r in rows:
        face_lbl = (
            f"Matched ({r['face_score']:.2f})"
            if r["face_verified"] and r["face_score"] is not None
            else ("Verified" if r["face_verified"] else "Pending/Manual")
        )
        ws.append([
            r["student_code"], r["full_name"], r["course_name"], r["year_label"], r["section"],
            r["attendance_date"], r["attendance_time"], r["status"],
            face_lbl, r["uniform_status"], r["notes"] or "",
        ])

    widths = [14, 24, 26, 13, 9, 12, 10, 11, 16, 16, 24]
    for idx, w in enumerate(widths, start=1):
        ws.column_dimensions[ws.cell(hdr_row, idx).column_letter].width = w

    if absent_rows is not None:
        ws2 = wb.create_sheet("Absents List")
        ws2.merge_cells("A1:F1")
        ws2["A1"] = f"Absents List ({len(absent_rows)})"
        ws2["A1"].font = Font(size=14, bold=True, color="FFFFFF")
        ws2["A1"].fill = PatternFill("solid", fgColor="DC2626")
        ws2.row_dimensions[1].height = 26
        aheaders = ["Student ID", "Full Name", "Group / Course", "Year", "Section", "Status"]
        ws2.append(aheaders)
        for col in range(1, len(aheaders) + 1):
            c = ws2.cell(2, col)
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="0F172A")
        for r in absent_rows:
            ws2.append([
                r.get("student_code", ""),
                r.get("full_name", ""),
                r.get("course_name", r.get("group_name", "")),
                r.get("year_label", r.get("year_level", "")),
                r.get("section", ""),
                "Absent",
            ])
        for idx, w in enumerate([16, 26, 28, 14, 10, 12], start=1):
            ws2.column_dimensions[ws2.cell(2, idx).column_letter].width = w

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


def build_monthly_xlsx(summary_rows, month_label, working_days, college_name="College FRS"):
    wb = Workbook()
    ws = wb.active
    ws.title = f"Monthly {month_label}"

    ws.merge_cells("A1:I1")
    ws["A1"] = f"{college_name} — Monthly Attendance Report ({month_label})"
    ws["A1"].font = Font(size=14, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="0F172A")
    ws.row_dimensions[1].height = 28

    ws.merge_cells("A2:I2")
    ws["A2"] = f"Active attendance days recorded: {working_days} · Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    ws["A2"].font = Font(size=10, italic=True, color="475569")
    ws.append([])

    headers = [
        "Student ID", "Full Name", "Group / Course", "Year", "Section",
        "Present Days", "Late Days", "Uniform Verified", "Attendance %",
    ]
    ws.append(headers)
    hdr_row = ws.max_row
    for col in range(1, len(headers) + 1):
        c = ws.cell(hdr_row, col)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="0284C7")
        c.alignment = Alignment(horizontal="center")

    for r in summary_rows:
        ws.append([
            r["student_code"], r["full_name"], r["course_name"], r["year_label"], r["section"],
            r["present_days"], r["late_days"], r["uniform_verified"], f"{r['percent']:.1f}%",
        ])

    widths = [14, 24, 26, 13, 9, 13, 11, 16, 14]
    for idx, w in enumerate(widths, start=1):
        ws.column_dimensions[ws.cell(hdr_row, idx).column_letter].width = w

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


def build_pdf_report(title, subtitle, headers, table_rows, col_widths=None):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=landscape(A4),
        leftMargin=24, rightMargin=24, topMargin=26, bottomMargin=24,
    )
    styles = getSampleStyleSheet()
    elements = [
        Paragraph(f"<b>{title}</b>", styles["Title"]),
        Paragraph(subtitle, styles["Normal"]),
        Spacer(1, 12),
    ]

    data = [headers] + [[str(c if c is not None else "") for c in row] for row in table_rows]
    if len(data) == 1:
        data.append(["No records found."] + [""] * (len(headers) - 1))

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("FONTSIZE", (0, 1), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.append(tbl)
    doc.build(elements)
    buf.seek(0)
    return buf
