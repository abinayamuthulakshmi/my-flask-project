"""Disease Detection, Multi-Image Analysis, History, Gallery, Comparison & PDF Reports."""

import base64
import io
import uuid
from pathlib import Path
from flask import Blueprint, Response, abort, flash, jsonify, render_template, request, session, url_for
from PIL import Image, ImageOps
from werkzeug.utils import secure_filename
from ai.image_validator import validate_leaf_image
from ai.nutrient_pest_analyzer import screen_nutrient_and_pest_cues
from ai.predictor import is_model_ready, predict_disease
from ai.severity_analyzer import analyze_leaf_severity
from config import Config
from database.db import execute_query, query_all, query_one
from routes.auth_utils import allowed_image_file, get_current_user, login_required, verify_csrf_token
from services.i18n import get_lang
from services.pdf_service import generate_scan_pdf

detect_bp = Blueprint("detect", __name__)


def _save_base64_image(data_url: str, upload_dir: Path) -> Path | None:
    """Decode a base64 camera capture image, normalize via Pillow to RGB JPEG, and save safely."""
    if not data_url or "," not in data_url:
        return None
    header, b64_data = data_url.split(",", 1)
    if "image/" not in header:
        return None
    try:
        raw = base64.b64decode(b64_data)
        if not raw or len(raw) > Config.MAX_CONTENT_LENGTH:
            return None
        with Image.open(io.BytesIO(raw)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            target = upload_dir / f"cam_{uuid.uuid4().hex}.jpg"
            img.save(str(target), format="JPEG", quality=92)
            return target
    except Exception:
        return None


def _lookup_disease_and_crop(class_key: str, predicted_crop_name: str):
    """Find matching disease and crop rows in the database by class_key or crop name."""
    disease = query_one("SELECT * FROM diseases WHERE LOWER(class_key) = LOWER(?)", (class_key,))
    crop = None
    if disease:
        crop = query_one("SELECT * FROM crops WHERE id = ?", (disease["crop_id"],))
    if not crop and predicted_crop_name:
        crop = query_one(
            "SELECT * FROM crops WHERE LOWER(name_en) = LOWER(?) OR LOWER(slug) = LOWER(?)",
            (predicted_crop_name, predicted_crop_name),
        )
    return crop, disease


@detect_bp.route("/detect")
def detect_page():
    """Render the Disease Detection page with crop list and AI model readiness status."""
    crops = query_all("SELECT id, name_en, name_ta, slug, is_supported_ai FROM crops WHERE is_active = 1 ORDER BY is_supported_ai DESC, name_en ASC")
    return render_template("detect.html", crops=crops, model_ready=is_model_ready())


def _save_and_normalize_upload(file_storage, upload_dir: Path) -> Path | None:
    """Decode any valid image format (including extensionless images) and save as RGB JPEG."""
    raw = file_storage.read()
    if not raw or len(raw) > Config.MAX_CONTENT_LENGTH:
        return None
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            stem = Path(secure_filename(file_storage.filename or "leaf")).stem or "leaf"
            dest = upload_dir / f"{uuid.uuid4().hex}_{stem}.jpg"
            img.save(str(dest), format="JPEG", quality=92)
            return dest
    except Exception:
        return None


@detect_bp.route("/detect/analyze", methods=["POST"])
def analyze_images():
    """Analyze one or more uploaded or camera-captured leaf images."""
    if not verify_csrf_token():
        return jsonify({"ok": False, "error": "Invalid CSRF token. Please refresh the page."}), 400

    lang = get_lang()
    selected_crop = (request.form.get("selected_crop") or "auto").strip().lower()
    upload_dir = Path(Config.UPLOAD_FOLDER)
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved_items: list[tuple[str, Path]] = []

    for f in request.files.getlist("images"):
        if not f or not f.filename:
            continue
        if not allowed_image_file(f.filename, getattr(f, "mimetype", None)):
            return jsonify({
                "ok": False,
                "error": f"Unsupported file format: {f.filename}. Please upload a valid image file.",
            }), 400
        dest = _save_and_normalize_upload(f, upload_dir)
        if dest is None:
            return jsonify({
                "ok": False,
                "error": f"Could not decode '{f.filename}' as an image. Please upload a valid leaf image.",
            }), 400
        saved_items.append((f.filename, dest))

    for idx, cam_data in enumerate(request.form.getlist("camera_images")):
        if not cam_data.strip():
            continue
        cam_path = _save_base64_image(cam_data.strip(), upload_dir)
        if cam_path is None:
            return jsonify({"ok": False, "error": "Invalid camera image payload."}), 400
        saved_items.append((f"camera_capture_{idx + 1}.jpg", cam_path))

    if not saved_items:
        return jsonify({
            "ok": False,
            "error": "Please upload or capture at least one leaf image."
            if lang == "en"
            else "குறைந்தது ஒரு இலைப் படத்தையாவது பதிவேற்றவும் அல்லது கேமராவில் பிடிக்கவும்.",
        }), 400

    user = get_current_user()
    batch_id = uuid.uuid4().hex[:12] if len(saved_items) > 1 else None
    results = []
    guest_ids = list(session.get("guest_scan_ids", []))

    for orig_name, img_path in saved_items:
        rel_web_path = f"/static/uploads/{img_path.name}"
        validation = validate_leaf_image(img_path)
        if not validation["valid"]:
            img_path.unlink(missing_ok=True)
            results.append({
                "filename": orig_name,
                "status": "invalid_image",
                "reason_code": validation.get("reason_code"),
                "message_en": validation.get("message_en"),
                "message_ta": validation.get("message_ta"),
                "message_hi": validation.get("message_hi") or validation.get("message_en"),
            })
            continue

        prefer_offline = request.form.get("offline_mode") == "1"
        severity = analyze_leaf_severity(img_path, save_overlay=True)
        crop_hint = selected_crop if selected_crop != "auto" else "auto"
        nutrient_pest = screen_nutrient_and_pest_cues(img_path, crop_slug=crop_hint)

        prediction = predict_disease(img_path, selected_crop=selected_crop, prefer_offline=prefer_offline)
        if not prediction.get("model_available"):
            results.append({
                "filename": orig_name,
                "status": "offline_screen",
                "image_url": rel_web_path,
                "overlay_url": severity.get("overlay_url"),
                "severity": severity,
                "nutrient_pest": nutrient_pest,
                "quality": {
                    "blur_score": validation.get("blur_score"),
                    "resolution": f"{validation.get('width')}x{validation.get('height')}",
                },
                "message_en": (
                    "OpenCV Offline Leaf Severity & Nutrient Screening completed. "
                    "Species-level disease classification requires placing trained 'agrismart_mobilenetv2.keras' (or '.tflite') and 'class_indices.json' in 'models/'."
                ),
                "message_ta": (
                    "OpenCV ஆஃப்லைன் இலை தீவிரம் & சத்து குறைபாடு பரிசோதனை முடிந்தது. "
                    "முழுமையான நோய் பெயர் கணிப்பிற்கு 'models/' கோப்புறையில் பயிற்சி பெற்ற மாதிரி கோப்புகளைச் சேர்க்கவும்."
                ),
            })
            continue

        crop_row, disease_row = _lookup_disease_and_crop(
            prediction["predicted_class_key"],
            prediction["predicted_crop_name"],
        )
        resolved_crop_slug = crop_row["slug"] if crop_row else crop_hint
        nutrient_pest = screen_nutrient_and_pest_cues(img_path, crop_slug=resolved_crop_slug)
        sev_label = severity.get("severity_label_en") if severity.get("available") else prediction.get("severity_assessment")

        scan_id = execute_query(
            """INSERT INTO detection_history (
                user_id, crop_id, disease_id, selected_crop_mode,
                predicted_crop_name, predicted_disease_name, predicted_class_key,
                confidence_score, is_healthy, is_low_confidence, is_unsupported,
                severity_assessment, image_path, batch_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                user["id"] if user else None,
                crop_row["id"] if crop_row else None,
                disease_row["id"] if disease_row else None,
                selected_crop,
                crop_row["name_en"] if crop_row else prediction["predicted_crop_name"],
                disease_row["name_en"] if disease_row else prediction["predicted_disease_name"],
                prediction["predicted_class_key"],
                prediction["confidence_score"],
                1 if prediction["is_healthy"] else 0,
                1 if prediction["is_low_confidence"] else 0,
                1 if prediction["is_unsupported"] else 0,
                sev_label,
                rel_web_path,
                batch_id,
            ),
        )
        if not user:
            guest_ids.append(scan_id)

        results.append({
            "scan_id": scan_id,
            "filename": orig_name,
            "status": "ok",
            "image_url": rel_web_path,
            "overlay_url": severity.get("overlay_url"),
            "severity": severity,
            "nutrient_pest": nutrient_pest,
            "pdf_url": url_for("detect.download_report_pdf", scan_id=scan_id),
            "crop_name_en": crop_row["name_en"] if crop_row else prediction["predicted_crop_name"],
            "crop_name_ta": crop_row["name_ta"] if crop_row else prediction["predicted_crop_name"],
            "disease_name_en": disease_row["name_en"] if disease_row else prediction["predicted_disease_name"],
            "disease_name_ta": disease_row["name_ta"] if disease_row else prediction["predicted_disease_name"],
            "class_key": prediction["predicted_class_key"],
            "confidence_score": prediction["confidence_score"],
            "confidence_pct": round(prediction["confidence_score"] * 100, 2),
            "is_healthy": prediction["is_healthy"],
            "is_low_confidence": prediction["is_low_confidence"],
            "is_unsupported": prediction["is_unsupported"],
            "crop_mismatch_warning": prediction.get("crop_mismatch_warning", False),
            "severity_assessment": sev_label,
            "top_predictions": prediction.get("top_predictions", []),
            "quality": {
                "blur_score": validation.get("blur_score"),
                "resolution": f"{validation.get('width')}x{validation.get('height')}",
            },
            "details": {
                "description_en": disease_row["description_en"] if disease_row else "No detailed description in database for this class.",
                "description_ta": disease_row["description_ta"] if disease_row else "இந்த வகையின் விரிவான விளக்கம் தரவுத்தளத்தில் இல்லை.",
                "symptoms_en": disease_row["symptoms_en"] if disease_row else "",
                "symptoms_ta": disease_row["symptoms_ta"] if disease_row else "",
                "causes_en": disease_row["causes_en"] if disease_row else "",
                "causes_ta": disease_row["causes_ta"] if disease_row else "",
                "severity_note_en": disease_row["severity_note_en"] if disease_row else "",
                "severity_note_ta": disease_row["severity_note_ta"] if disease_row else "",
                "prevention_en": disease_row["prevention_en"] if disease_row else "",
                "prevention_ta": disease_row["prevention_ta"] if disease_row else "",
                "treatment_en": disease_row["treatment_en"] if disease_row else "",
                "treatment_ta": disease_row["treatment_ta"] if disease_row else "",
                "expert_guidance_en": disease_row["expert_guidance_en"] if disease_row else "Consult your local KVK or State Agriculture Officer for field verification.",
                "expert_guidance_ta": disease_row["expert_guidance_ta"] if disease_row else "உங்கள் அருகிலுள்ள வேளாண் அறிவியல் நிலையத்தை (KVK) அணுகவும்.",
                "weather_risk_en": disease_row["weather_risk_en"] if disease_row else "",
                "weather_risk_ta": disease_row["weather_risk_ta"] if disease_row else "",
            },
        })

    if not user:
        session["guest_scan_ids"] = guest_ids[-20:]

    return jsonify({"ok": True, "results": results})


@detect_bp.route("/history")
@login_required
def scan_history():
    """Show the logged-in farmer's disease detection history."""
    user = get_current_user()
    crop_filter = (request.args.get("crop") or "").strip()
    status_filter = (request.args.get("status") or "").strip()

    sql = """SELECT h.*, c.name_ta AS crop_name_ta, d.name_ta AS disease_name_ta
             FROM detection_history h
             LEFT JOIN crops c ON c.id = h.crop_id
             LEFT JOIN diseases d ON d.id = h.disease_id
             WHERE h.user_id = ?"""
    params: list = [user["id"]]

    if crop_filter:
        sql += " AND LOWER(h.predicted_crop_name) = LOWER(?)"
        params.append(crop_filter)
    if status_filter == "healthy":
        sql += " AND h.is_healthy = 1"
    elif status_filter == "diseased":
        sql += " AND h.is_healthy = 0 AND h.is_unsupported = 0"

    sql += " ORDER BY h.created_at DESC, h.id DESC"
    scans = query_all(sql, tuple(params))
    crops = query_all("SELECT name_en, name_ta FROM crops WHERE is_active = 1 ORDER BY name_en ASC")
    return render_template("history.html", scans=scans, crops=crops, crop_filter=crop_filter, status_filter=status_filter)


@detect_bp.route("/gallery")
@login_required
def scan_gallery():
    """Display an image gallery of previous leaf scans for the logged-in farmer."""
    user = get_current_user()
    scans = query_all(
        """SELECT h.*, c.name_ta AS crop_name_ta, d.name_ta AS disease_name_ta
           FROM detection_history h
           LEFT JOIN crops c ON c.id = h.crop_id
           LEFT JOIN diseases d ON d.id = h.disease_id
           WHERE h.user_id = ?
           ORDER BY h.created_at DESC, h.id DESC""",
        (user["id"],),
    )
    return render_template("gallery.html", scans=scans)


@detect_bp.route("/compare")
def compare_crops():
    """Compare multiple crops side by side (soil, irrigation, fertilizer, season, diseases)."""
    all_crops = query_all("SELECT * FROM crops WHERE is_active = 1 ORDER BY name_en ASC")
    selected_slugs = request.args.getlist("crops")
    if not selected_slugs:
        selected_slugs = [c["slug"] for c in all_crops[:3]]

    compared = []
    for slug in selected_slugs[:4]:
        crop = next((c for c in all_crops if c["slug"] == slug), None)
        if crop:
            dis = query_all("SELECT name_en, name_ta, is_healthy FROM diseases WHERE crop_id = ?", (crop["id"],))
            compared.append({"crop": crop, "diseases": dis})

    return render_template("compare.html", all_crops=all_crops, compared=compared, selected_slugs=selected_slugs)


@detect_bp.route("/report/<int:scan_id>/pdf")
def download_report_pdf(scan_id: int):
    """Download a ReportLab PDF disease analysis report for an authorized scan."""
    scan = query_one("SELECT * FROM detection_history WHERE id = ?", (scan_id,))
    if not scan:
        abort(404)

    user = get_current_user()
    guest_ids = session.get("guest_scan_ids", [])
    is_owner = user and (scan["user_id"] == user["id"] or user["role"] == "admin")
    is_guest_owner = scan["user_id"] is None and scan_id in guest_ids
    if not (is_owner or is_guest_owner):
        abort(403)

    disease = query_one("SELECT * FROM diseases WHERE id = ?", (scan["disease_id"],)) if scan["disease_id"] else None
    pdf_bytes = generate_scan_pdf(scan, disease)

    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=AgriSmart_Report_{scan_id}.pdf"},
    )

