# College FRS — Local College Face Recognition & Automated Attendance System

A 100% local Windows 11 Flask + OpenCV + SQLite attendance system with **QR ID Card Scanning**, **YuNet + SFace 128-D Face Recognition**, **Fernet-encrypted Face Templates**, **Multi-Frame Liveness Check**, **Configurable Uniform Check**, **Excel/PDF Reports**, **Audit Trail**, and **Role-Based Admin Dashboard**.

Runs completely offline after installation. All student data, photos, encrypted templates, and attendance records stay on this computer.

## Run
Double-click `run_frs.bat` or run:
```powershell
cd C:\CollegeFRS
.\.venv\Scripts\python.exe app.py
```

- **Admin Dashboard:** `http://127.0.0.1:5000`
- **Student Self-Service Kiosk:** `http://127.0.0.1:5000/attendance/kiosk`
- **Default Login:** `admin` / `ChangeMe123!` *(change it immediately from **Password**)*

## Key Features
- **6 College Groups & 2 Academic Years:** B.Sc Computers, B.Sc Chemistry, B.Com Computer Applications, B.Sc Zoology, B.A History, and a configurable **Sixth Group** (renameable in **Settings**). Supports **First Year** and **Second Year**.
- **Student Management:** Add/edit students, upload or capture webcam photos, record biometric consent, bulk import `.xlsx` or `.csv`, download Excel template, delete biometric template or deactivate student.
- **Printable QR ID Cards:** Every student automatically gets a unique QR code (`COLLEGEFRS:<ID>`) and printable PNG ID card.
- **Offline Face Recognition & Liveness:**
  - Uses OpenCV **YuNet** (`models/face_detection_yunet_2023mar.onnx`) for face detection and **SFace** (`models/face_recognition_sface_2021dec.onnx`) for 128-D embeddings.
  - Embeddings are encrypted with **Fernet** (`cryptography`) using local key `.frs_key` before storage in SQLite (`face_templates`).
  - Captures 3 webcam frames ~360 ms apart for a basic motion/sharpness liveness check.
- **Uniform Check:** Configurable HSV torso-region color check (`Navy Blue`, `Light Blue`, `White`, `Maroon`, `Grey`, or `Manual Review Only`). Uncertain results are **never** auto-rejected—they are flagged `Pending review` for an admin.
- **Attendance Automation & Audit Trail:**
  - Automatic date/time from this computer.
  - Duplicate prevention per student, date, and session (`Full Day` / `Morning` / `Afternoon`).
  - Configurable attendance window & college holiday calendar.
  - Every attendance correction requires a **mandatory reason**, recorded in `attendance_logs`.
- **Reports & Exports:** Daily and monthly group-wise reports exported to **Excel (.xlsx)**, **PDF (.pdf)**, and **CSV**.
- **Security & Backups:** Role-based access (`admin` / `staff`), persistent session secret (`.flask_secret`), and one-click SQLite database backup download in **Settings**.

## Privacy & Deployment Notes
Before live college deployment—especially for students under 18—review consent and notice obligations under India's **DPDP Act, 2023** and **DPDP Rules, 2025**. Keep a non-biometric manual attendance option available, restrict access to `college_frs.db` and `.frs_key`, and store backups in an access-controlled location.
