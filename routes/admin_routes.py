"""Admin Panel routes: analytics, crops, diseases, users, detection history, and feedback."""

import csv
import io
import re
from flask import Blueprint, Response, flash, redirect, render_template, request, url_for
from database.db import execute_query, query_all, query_one
from routes.auth_utils import admin_required, get_current_user, verify_csrf_token

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


@admin_bp.route("/")
@admin_required
def dashboard():
    """Render Admin Control Center with platform KPIs and Chart.js analytics."""
    farmers_row = query_one("SELECT COUNT(*) AS cnt FROM users WHERE role = 'farmer'")
    scans_row = query_one(
        """SELECT
             COUNT(*) AS total_scans,
             SUM(CASE WHEN is_healthy = 1 THEN 1 ELSE 0 END) AS healthy_scans,
             SUM(CASE WHEN is_healthy = 0 AND is_unsupported = 0 THEN 1 ELSE 0 END) AS diseased_scans
           FROM detection_history"""
    )
    crops_row = query_one("SELECT COUNT(*) AS cnt FROM crops")
    diseases_row = query_one("SELECT COUNT(*) AS cnt FROM diseases")
    pending_fb_row = query_one("SELECT COUNT(*) AS cnt FROM feedback WHERE status = 'pending'")

    crop_chart = query_all(
        """SELECT predicted_crop_name AS label, COUNT(*) AS cnt
           FROM detection_history
           GROUP BY predicted_crop_name
           ORDER BY cnt DESC LIMIT 10"""
    )
    disease_chart = query_all(
        """SELECT predicted_disease_name AS label, COUNT(*) AS cnt
           FROM detection_history
           GROUP BY predicted_disease_name
           ORDER BY cnt DESC LIMIT 10"""
    )
    recent_scans = query_all(
        """SELECT h.*, u.full_name AS farmer_name
           FROM detection_history h
           LEFT JOIN users u ON u.id = h.user_id
           ORDER BY h.created_at DESC, h.id DESC LIMIT 12"""
    )

    kpis = {
        "total_farmers": int(farmers_row["cnt"] if farmers_row else 0),
        "total_detections": int((scans_row or {}).get("total_scans") or 0),
        "healthy_detections": int((scans_row or {}).get("healthy_scans") or 0),
        "diseased_detections": int((scans_row or {}).get("diseased_scans") or 0),
        "total_crops": int(crops_row["cnt"] if crops_row else 0),
        "total_diseases": int(diseases_row["cnt"] if diseases_row else 0),
        "pending_feedback": int(pending_fb_row["cnt"] if pending_fb_row else 0),
    }
    return render_template(
        "admin/dashboard.html",
        kpis=kpis,
        crop_chart=crop_chart,
        disease_chart=disease_chart,
        recent_scans=recent_scans,
    )


@admin_bp.route("/crops", methods=["GET", "POST"])
@admin_required
def manage_crops():
    """List, add, or toggle supported crops (expandable to 20+ crops)."""
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token.", "danger")
            return redirect(url_for("admin.manage_crops"))

        action = request.form.get("action", "add")
        if action == "toggle":
            crop_id = int(request.form.get("crop_id", 0))
            crop = query_one("SELECT is_active FROM crops WHERE id = ?", (crop_id,))
            if crop:
                execute_query("UPDATE crops SET is_active = ? WHERE id = ?", (0 if crop["is_active"] else 1, crop_id))
                flash("Crop status updated.", "success")
            return redirect(url_for("admin.manage_crops"))

        name_en = (request.form.get("name_en") or "").strip()
        name_ta = (request.form.get("name_ta") or "").strip() or name_en
        scientific_name = (request.form.get("scientific_name") or "").strip()
        category = (request.form.get("category") or "Field Crop").strip()
        season_en = (request.form.get("season_en") or "").strip()
        season_ta = (request.form.get("season_ta") or "").strip() or season_en
        soil_guide_en = (request.form.get("soil_guide_en") or "").strip()
        soil_guide_ta = (request.form.get("soil_guide_ta") or "").strip() or soil_guide_en
        irrigation_guide_en = (request.form.get("irrigation_guide_en") or "").strip()
        irrigation_guide_ta = (request.form.get("irrigation_guide_ta") or "").strip() or irrigation_guide_en
        fertilizer_guide_en = (request.form.get("fertilizer_guide_en") or "").strip()
        fertilizer_guide_ta = (request.form.get("fertilizer_guide_ta") or "").strip() or fertilizer_guide_en
        growing_guide_en = (request.form.get("growing_guide_en") or "").strip()
        growing_guide_ta = (request.form.get("growing_guide_ta") or "").strip() or growing_guide_en
        is_supported_ai = 1 if request.form.get("is_supported_ai") == "on" else 0

        if not name_en:
            flash("Crop English name is required.", "danger")
            return redirect(url_for("admin.manage_crops"))

        slug = re.sub(r"[^a-z0-9]+", "-", name_en.lower()).strip("-")
        if query_one("SELECT id FROM crops WHERE slug = ?", (slug,)):
            flash(f"Crop '{name_en}' already exists.", "warning")
            return redirect(url_for("admin.manage_crops"))

        execute_query(
            """INSERT INTO crops (
                name_en, name_ta, scientific_name, slug, category,
                season_en, season_ta, soil_guide_en, soil_guide_ta,
                irrigation_guide_en, irrigation_guide_ta,
                fertilizer_guide_en, fertilizer_guide_ta,
                growing_guide_en, growing_guide_ta, is_supported_ai
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                name_en, name_ta, scientific_name, slug, category,
                season_en, season_ta, soil_guide_en, soil_guide_ta,
                irrigation_guide_en, irrigation_guide_ta,
                fertilizer_guide_en, fertilizer_guide_ta,
                growing_guide_en, growing_guide_ta, is_supported_ai,
            ),
        )
        flash(f"Crop '{name_en}' added successfully.", "success")
        return redirect(url_for("admin.manage_crops"))

    crops = query_all("SELECT * FROM crops ORDER BY is_supported_ai DESC, name_en ASC")
    return render_template("admin/crops.html", crops=crops)


@admin_bp.route("/diseases", methods=["GET", "POST"])
@admin_required
def manage_diseases():
    """List and add agricultural disease information entries."""
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token.", "danger")
            return redirect(url_for("admin.manage_diseases"))

        crop_id = int(request.form.get("crop_id", 0))
        class_key = (request.form.get("class_key") or "").strip()
        name_en = (request.form.get("name_en") or "").strip()
        name_ta = (request.form.get("name_ta") or "").strip() or name_en
        is_healthy = 1 if request.form.get("is_healthy") == "on" else 0
        description_en = (request.form.get("description_en") or "").strip()
        description_ta = (request.form.get("description_ta") or "").strip() or description_en
        symptoms_en = (request.form.get("symptoms_en") or "").strip()
        symptoms_ta = (request.form.get("symptoms_ta") or "").strip() or symptoms_en
        causes_en = (request.form.get("causes_en") or "").strip()
        causes_ta = (request.form.get("causes_ta") or "").strip() or causes_en
        prevention_en = (request.form.get("prevention_en") or "").strip()
        prevention_ta = (request.form.get("prevention_ta") or "").strip() or prevention_en
        treatment_en = (request.form.get("treatment_en") or "").strip()
        treatment_ta = (request.form.get("treatment_ta") or "").strip() or treatment_en
        expert_guidance_en = (request.form.get("expert_guidance_en") or "Consult your local KVK or Agriculture Officer.").strip()
        expert_guidance_ta = (request.form.get("expert_guidance_ta") or expert_guidance_en).strip()

        if not crop_id or not class_key or not name_en or not description_en:
            flash("Crop, class key, name, and description are required.", "danger")
            return redirect(url_for("admin.manage_diseases"))

        if query_one("SELECT id FROM diseases WHERE class_key = ?", (class_key,)):
            flash(f"Class key '{class_key}' already exists.", "warning")
            return redirect(url_for("admin.manage_diseases"))

        execute_query(
            """INSERT INTO diseases (
                crop_id, class_key, name_en, name_ta, is_healthy,
                description_en, description_ta, symptoms_en, symptoms_ta,
                causes_en, causes_ta, prevention_en, prevention_ta,
                treatment_en, treatment_ta, expert_guidance_en, expert_guidance_ta
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                crop_id, class_key, name_en, name_ta, is_healthy,
                description_en, description_ta, symptoms_en, symptoms_ta,
                causes_en, causes_ta, prevention_en, prevention_ta,
                treatment_en, treatment_ta, expert_guidance_en, expert_guidance_ta,
            ),
        )
        flash(f"Disease entry '{name_en}' added.", "success")
        return redirect(url_for("admin.manage_diseases"))

    crops = query_all("SELECT id, name_en FROM crops ORDER BY name_en ASC")
    diseases = query_all(
        """SELECT d.*, c.name_en AS crop_name
           FROM diseases d JOIN crops c ON c.id = d.crop_id
           ORDER BY c.name_en ASC, d.is_healthy DESC, d.name_en ASC"""
    )
    return render_template("admin/diseases.html", crops=crops, diseases=diseases)


@admin_bp.route("/users", methods=["GET", "POST"])
@admin_required
def manage_users():
    """View farmers/admins and toggle account activation status."""
    current = get_current_user()
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token.", "danger")
            return redirect(url_for("admin.manage_users"))
        target_id = int(request.form.get("user_id", 0))
        if target_id == current["id"]:
            flash("You cannot deactivate your own admin account.", "warning")
            return redirect(url_for("admin.manage_users"))
        target = query_one("SELECT is_active FROM users WHERE id = ?", (target_id,))
        if target:
            execute_query("UPDATE users SET is_active = ? WHERE id = ?", (0 if target["is_active"] else 1, target_id))
            flash("User account status updated.", "success")
        return redirect(url_for("admin.manage_users"))

    users = query_all(
        """SELECT u.id, u.full_name, u.email, u.role, u.preferred_lang, u.is_active, u.created_at,
                  fp.district, fp.phone,
                  (SELECT COUNT(*) FROM detection_history dh WHERE dh.user_id = u.id) AS scan_count
           FROM users u
           LEFT JOIN farmer_profiles fp ON fp.user_id = u.id
           ORDER BY u.created_at DESC"""
    )
    return render_template("admin/users.html", users=users)


@admin_bp.route("/detections")
@admin_required
def manage_detections():
    """View all platform disease detection records and export CSV reports."""
    scans = query_all(
        """SELECT h.*, u.full_name AS farmer_name, u.email AS farmer_email
           FROM detection_history h
           LEFT JOIN users u ON u.id = h.user_id
           ORDER BY h.created_at DESC, h.id DESC"""
    )
    return render_template("admin/detections.html", scans=scans)


@admin_bp.route("/detections/export-csv")
@admin_required
def export_detections_csv():
    """Export all disease detection history rows as a downloadable CSV report."""
    scans = query_all(
        """SELECT h.id, h.created_at, COALESCE(u.full_name, 'Guest') AS farmer,
                  h.predicted_crop_name, h.predicted_disease_name, h.confidence_score,
                  h.is_healthy, h.is_low_confidence, h.is_unsupported, h.selected_crop_mode
           FROM detection_history h
           LEFT JOIN users u ON u.id = h.user_id
           ORDER BY h.created_at DESC"""
    )
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Timestamp", "Farmer", "Crop", "Diagnosis", "Confidence", "Healthy", "LowConfidence", "Unsupported", "Mode"])
    for s in scans:
        writer.writerow([
            s["id"], s["created_at"], s["farmer"], s["predicted_crop_name"],
            s["predicted_disease_name"], s["confidence_score"], s["is_healthy"],
            s["is_low_confidence"], s["is_unsupported"], s["selected_crop_mode"],
        ])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=AgriSmart_Detections_Report.csv"},
    )


@admin_bp.route("/feedback", methods=["GET", "POST"])
@admin_required
def manage_feedback():
    """Review farmer feedback and send expert responses."""
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token.", "danger")
            return redirect(url_for("admin.manage_feedback"))

        action = request.form.get("action", "reply")
        if action == "broadcast_notification":
            title_en = (request.form.get("title_en") or "").strip()
            title_ta = (request.form.get("title_ta") or "").strip() or title_en
            msg_en = (request.form.get("message_en") or "").strip()
            msg_ta = (request.form.get("message_ta") or "").strip() or msg_en
            category = request.form.get("category", "info")
            if title_en and msg_en:
                execute_query(
                    "INSERT INTO notifications (user_id, title_en, title_ta, message_en, message_ta, category) VALUES (NULL, ?, ?, ?, ?, ?)",
                    (title_en, title_ta, msg_en, msg_ta, category),
                )
                flash("Broadcast notification sent to all farmers.", "success")
            return redirect(url_for("admin.manage_feedback"))

        fb_id = int(request.form.get("feedback_id", 0))
        status = request.form.get("status", "reviewed")
        if status not in ("pending", "reviewed", "resolved"):
            status = "reviewed"
        reply = (request.form.get("admin_reply") or "").strip()
        execute_query(
            "UPDATE feedback SET status = ?, admin_reply = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (status, reply, fb_id),
        )
        flash("Feedback updated.", "success")
        return redirect(url_for("admin.manage_feedback"))

    feedbacks = query_all("SELECT * FROM feedback ORDER BY created_at DESC")
    return render_template("admin/feedback.html", feedbacks=feedbacks)

