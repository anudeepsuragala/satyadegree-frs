import base64
import io
import os
import threading
import cv2
import numpy as np
import qrcode
from cryptography.fernet import Fernet
from PIL import Image, ImageDraw, ImageFont

from db import APP_DIR, load_or_create_secret

MODELS_DIR = os.path.join(APP_DIR, "models")
YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")
MODEL_NAME = "opencv_sface_2021dec"

_FERNET_KEY = load_or_create_secret(".frs_key", "FRS_ENCRYPTION_KEY", is_fernet=True)
_CIPHER = Fernet(_FERNET_KEY)

_model_lock = threading.Lock()
_yunet = None
_sface = None
_qr_detector = cv2.QRCodeDetector()

UNIFORM_PRESETS = {
    "navy_blue": {
        "label": "Navy / Dark Blue",
        "ranges": [((95, 50, 20), (138, 255, 220))],
    },
    "light_blue": {
        "label": "Sky / Light Blue",
        "ranges": [((88, 30, 110), (122, 180, 255))],
    },
    "white": {
        "label": "White Shirt",
        "ranges": [((0, 0, 165), (180, 48, 255))],
    },
    "maroon": {
        "label": "Maroon / Dark Red",
        "ranges": [((0, 60, 25), (12, 255, 190)), ((165, 60, 25), (180, 255, 190))],
    },
    "grey": {
        "label": "Grey / Slate",
        "ranges": [((0, 0, 65), (180, 50, 190))],
    },
    "manual": {
        "label": "Manual Review Only",
        "ranges": [],
    },
}


def models_available():
    return os.path.exists(YUNET_PATH) and os.path.exists(SFACE_PATH)


def _get_models():
    global _yunet, _sface
    if _yunet is None and os.path.exists(YUNET_PATH):
        _yunet = cv2.FaceDetectorYN.create(
            YUNET_PATH,
            "",
            (320, 320),
            score_threshold=0.65,
            nms_threshold=0.3,
            top_k=5000,
        )
    if _sface is None and os.path.exists(SFACE_PATH):
        _sface = cv2.FaceRecognizerSF.create(SFACE_PATH, "")
    return _yunet, _sface


def decode_data_url(data_url):
    if not data_url or not isinstance(data_url, str) or "base64," not in data_url:
        return None
    try:
        raw = base64.b64decode(data_url.split("base64,", 1)[1])
        return decode_image_bytes(raw)
    except Exception:
        return None


def decode_image_bytes(image_bytes):
    if not image_bytes:
        return None
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def resize_for_inference(image, max_dim=960):
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image
    scale = max_dim / float(max(h, w))
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def encrypt_embedding(vec):
    arr = np.asarray(vec, dtype=np.float32).flatten()
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return _CIPHER.encrypt(arr.tobytes())


def decrypt_embedding(blob):
    raw = _CIPHER.decrypt(bytes(blob))
    return np.frombuffer(raw, dtype=np.float32).copy()


def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32).flatten()
    b = np.asarray(b, dtype=np.float32).flatten()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def scan_qr_code(image):
    """Decodes a QR code string from a BGR image using OpenCV QRCodeDetector."""
    if image is None:
        return None
    img = resize_for_inference(image, 1024)
    attempts = [img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)]
    for frame in attempts:
        try:
            data, _, _ = _qr_detector.detectAndDecode(frame)
            if data and data.strip():
                return data.strip()
        except Exception:
            pass
    # Also try detectAndDecodeMulti for frames with smaller QR
    try:
        ok, decoded_info, _, _ = _qr_detector.detectAndDecodeMulti(img)
        if ok:
            for item in decoded_info:
                if item and item.strip():
                    return item.strip()
    except Exception:
        pass
    # Upscale center region as last resort
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        up = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        data, _, _ = _qr_detector.detectAndDecode(up)
        if data and data.strip():
            return data.strip()
    except Exception:
        pass
    return None


def extract_student_code_from_qr(qr_text):
    """Accepts raw code (e.g. BSC001) or structured token (e.g. COLLEGEFRS:BSC001)."""
    if not qr_text:
        return ""
    text = qr_text.strip()
    if text.upper().startswith("COLLEGEFRS:"):
        return text.split(":", 1)[1].strip().split("|")[0].strip()
    return text.split("|")[0].strip()


def detect_faces(image):
    """Returns (faces_array, img_used). Uses YuNet if installed, else Haar fallback."""
    img = resize_for_inference(image, 960)
    h, w = img.shape[:2]
    with _model_lock:
        det, _ = _get_models()
        if det is not None:
            det.setInputSize((w, h))
            _, faces = det.detect(img)
            return faces if faces is not None else np.empty((0, 15)), img, True
    # Haar fallback (detection only, no landmarks/SFace)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(70, 70))
    return rects, img, False


def extract_face_embedding(image):
    """Detects exactly one face and extracts a 128-D SFace embedding.
    Returns dict: {ok, message, embedding, face_box, image, sharpness, model_used}
    """
    if image is None:
        return {"ok": False, "message": "Image could not be read."}

    faces, img, used_yunet = detect_faces(image)
    count = len(faces)
    if count == 0:
        return {"ok": False, "message": "No face detected. Face the camera clearly in good lighting."}
    if count > 1:
        return {"ok": False, "message": f"{count} faces detected. Only one student should be in frame."}

    face = faces[0]
    x, y, fw, fh = int(max(0, face[0])), int(max(0, face[1])), int(face[2]), int(face[3])
    h, w = img.shape[:2]
    x2 = min(w, x + fw)
    y2 = min(h, y + fh)
    crop = img[y:y2, x:x2]
    sharpness = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) if crop.size else 0.0

    if not used_yunet:
        return {
            "ok": False,
            "message": "SFace/YuNet ONNX models are missing in models/. Please restore them.",
            "face_box": (x, y, x2 - x, y2 - y),
        }

    with _model_lock:
        _, rec = _get_models()
        if rec is None:
            return {"ok": False, "message": "SFace recognition model failed to load."}
        aligned = rec.alignCrop(img, face)
        feat = rec.feature(aligned)
        vec = np.asarray(feat, dtype=np.float32).flatten()
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

    return {
        "ok": True,
        "message": "Face extracted successfully.",
        "embedding": vec,
        "face_box": (x, y, x2 - x, y2 - y),
        "image": img,
        "sharpness": sharpness,
        "model_used": MODEL_NAME,
    }


def check_liveness(frames_bgr, primary_box):
    """Basic multi-frame motion + sharpness anti-spoof check.
    Requires 2+ frames captured ~300–500ms apart.
    Returns (passed: bool, score: float, message: str).
    """
    if not frames_bgr or len(frames_bgr) < 2:
        return False, 0.0, "Multiple webcam frames are required for the liveness check."

    x, y, w, h = primary_box
    diffs = []
    base = resize_for_inference(frames_bgr[0], 960)
    bh, bw = base.shape[:2]
    cx1, cy1 = max(0, x), max(0, y)
    cx2, cy2 = min(bw, x + w), min(bh, y + h)
    base_crop = cv2.cvtColor(base[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2GRAY)
    if base_crop.size == 0:
        return False, 0.0, "Face region too small for liveness check."

    sharpness = float(cv2.Laplacian(base_crop, cv2.CV_64F).var())
    if sharpness < 18.0:
        return False, 0.0, "Camera image is too blurry. Hold steady and ensure good lighting."

    for frame in frames_bgr[1:]:
        f = resize_for_inference(frame, 960)
        if f.shape[:2] != base.shape[:2]:
            f = cv2.resize(f, (bw, bh))
        crop = cv2.cvtColor(f[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2GRAY)
        diff = float(np.mean(cv2.absdiff(base_crop, crop)))
        diffs.append(diff)

    motion = max(diffs) if diffs else 0.0
    # Too static => likely still photo held to webcam
    if motion < 0.35:
        return False, round(motion, 2), "Liveness check inconclusive (image appears static). Blink or turn slightly and retry."
    # Extreme sudden jump => possible camera bump / card swap
    if motion > 65.0:
        return False, round(motion, 2), "Too much movement detected. Hold still facing the camera and retry."
    return True, round(motion, 2), f"Basic liveness check passed (motion={motion:.1f}, sharpness={sharpness:.0f})."


def check_uniform(image, face_box, preset_key="navy_blue", threshold=0.28, enabled=True):
    """Heuristic torso-ROI HSV color check directly below the face bounding box.
    Never auto-rejects attendance: returns 'Verified' or 'Pending review'.
    """
    if not enabled or preset_key == "manual" or preset_key not in UNIFORM_PRESETS:
        return "Pending review", None, "Uniform set to manual review."

    h_img, w_img = image.shape[:2]
    fx, fy, fw, fh = face_box

    # Estimate torso region below chin
    tx1 = max(0, int(fx - fw * 0.45))
    tx2 = min(w_img, int(fx + fw * 1.45))
    ty1 = min(h_img - 1, int(fy + fh * 1.15))
    ty2 = min(h_img, int(fy + fh * 2.45))

    if ty2 - ty1 < max(20, int(fh * 0.25)) or tx2 - tx1 < 20:
        return "Pending review", None, "Shoulders/uniform not clearly visible; marked for manual review."

    roi = image[ty1:ty2, tx1:tx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in UNIFORM_PRESETS[preset_key]["ranges"]:
        mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))

    ratio = float(np.count_nonzero(mask)) / float(mask.size)
    label = UNIFORM_PRESETS[preset_key]["label"]
    if ratio >= float(threshold):
        return "Verified", round(ratio, 3), f"Uniform check passed ({label}: {ratio * 100:.0f}% match)."
    return "Pending review", round(ratio, 3), f"Uniform uncertain ({label}: {ratio * 100:.0f}%). Marked for admin review."


def make_qr_png(student_code):
    """Returns PNG bytes of QR encoding COLLEGEFRS:<code>."""
    payload = f"COLLEGEFRS:{student_code}"
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(payload)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0f172a", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def generate_id_card_png(student, college_name="College FRS", photo_path=None):
    """Generates a crisp printable PNG college ID card with QR code and student photo."""
    W, H = 900, 560
    card = Image.new("RGB", (W, H), "#f8fafc")
    draw = ImageDraw.Draw(card)

    # Header bar
    draw.rectangle([0, 0, W, 118], fill="#0f172a")
    draw.rectangle([0, 118, W, 126], fill="#10b981")

    try:
        font_title = ImageFont.truetype("arialbd.ttf", 34)
        font_sub = ImageFont.truetype("arial.ttf", 19)
        font_name = ImageFont.truetype("arialbd.ttf", 32)
        font_label = ImageFont.truetype("arial.ttf", 18)
        font_val = ImageFont.truetype("arialbd.ttf", 22)
        font_small = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font_title = font_sub = font_name = font_label = font_val = font_small = ImageFont.load_default()

    draw.text((34, 24), college_name.upper(), fill="white", font=font_title)
    draw.text((34, 70), "STUDENT IDENTITY CARD · LOCAL FRS VERIFIED", fill="#94a3b8", font=font_sub)

    # Photo box
    px, py, pw, ph = 36, 162, 200, 240
    draw.rounded_rectangle([px - 3, py - 3, px + pw + 3, py + ph + 3], radius=12, fill="#e2e8f0")
    if photo_path and os.path.exists(photo_path):
        try:
            ph_img = Image.open(photo_path).convert("RGB")
            ph_img.thumbnail((pw, ph))
            paste_x = px + (pw - ph_img.width) // 2
            paste_y = py + (ph - ph_img.height) // 2
            card.paste(ph_img, (paste_x, paste_y))
        except Exception:
            draw.text((px + 42, py + 108), "NO PHOTO", fill="#64748b", font=font_label)
    else:
        draw.text((px + 42, py + 108), "NO PHOTO", fill="#64748b", font=font_label)

    # Details
    tx = 272
    draw.text((tx, 162), student["full_name"], fill="#0f172a", font=font_name)
    fields = [
        ("STUDENT ID", student["student_code"]),
        ("GROUP / COURSE", student["course_name"]),
        ("YEAR & SECTION", f"{student['year_label']} · Section {student.get('section') or 'A'}"),
    ]
    y = 222
    for lbl, val in fields:
        draw.text((tx, y), lbl, fill="#64748b", font=font_label)
        draw.text((tx, y + 22), str(val), fill="#1e293b", font=font_val)
        y += 66

    # QR Code on right
    qr_bytes = make_qr_png(student["student_code"])
    qr_img = Image.open(io.BytesIO(qr_bytes)).convert("RGB").resize((190, 190))
    qx, qy = W - 226, 178
    draw.rounded_rectangle([qx - 8, qy - 8, qx + 198, qy + 198], radius=12, fill="white", outline="#cbd5e1", width=2)
    card.paste(qr_img, (qx, qy))
    draw.text((qx + 22, qy + 206), "Scan at Kiosk", fill="#475569", font=font_small)

    # Footer
    draw.rectangle([0, H - 56, W, H], fill="#e2e8f0")
    draw.text((34, H - 38), "Show this QR code and face the webcam to mark attendance.", fill="#334155", font=font_small)
    draw.text((W - 210, H - 38), f"ID REF: {student.get('id_card_ref') or student['student_code']}", fill="#334155", font=font_small)

    buf = io.BytesIO()
    card.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()
