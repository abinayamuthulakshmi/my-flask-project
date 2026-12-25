"""Farmer Dashboard, Smart AI Assistant, Weather Dashboard, Crop Calendar & Notifications."""

import json
from flask import Blueprint, jsonify, redirect, render_template, request, url_for
from database.db import execute_query, query_all, query_one
from routes.auth_utils import get_current_user, login_required, verify_csrf_token
from services.assistant_service import answer_farmer_query
from services.i18n import get_lang
from services.weather_service import DEFAULT_DISTRICTS, fetch_weather

farmer_bp = Blueprint("farmer", __name__)


@farmer_bp.route("/dashboard")
@login_required
def dashboard():
    """Render the Farmer Dashboard with KPI cards, charts, recent scans, and notifications."""
    user = get_current_user()

    totals = query_one(
        """SELECT
             COUNT(*) AS total_scans,
             SUM(CASE WHEN is_healthy = 1 THEN 1 ELSE 0 END) AS healthy_scans,
             SUM(CASE WHEN is_healthy = 0 AND is_unsupported = 0 THEN 1 ELSE 0 END) AS diseased_scans
           FROM detection_history
           WHERE user_id = ?""",
        (user["id"],),
    ) or {"total_scans": 0, "healthy_scans": 0, "diseased_scans": 0}

    recent_scans = query_all(
        """SELECT h.*, c.name_ta AS crop_name_ta, d.name_ta AS disease_name_ta
           FROM detection_history h
           LEFT JOIN crops c ON c.id = h.crop_id
           LEFT JOIN diseases d ON d.id = h.disease_id
           WHERE h.user_id = ?
           ORDER BY h.created_at DESC, h.id DESC
           LIMIT 8""",
        (user["id"],),
    )

    crop_stats = query_all(
        """SELECT predicted_crop_name AS label, COUNT(*) AS cnt
           FROM detection_history
           WHERE user_id = ?
           GROUP BY predicted_crop_name
           ORDER BY cnt DESC""",
        (user["id"],),
    )

    disease_stats = query_all(
        """SELECT predicted_disease_name AS label, COUNT(*) AS cnt
           FROM detection_history
           WHERE user_id = ?
           GROUP BY predicted_disease_name
           ORDER BY cnt DESC
           LIMIT 8""",
        (user["id"],),
    )

    notifications = query_all(
        """SELECT * FROM notifications
           WHERE user_id IS NULL OR user_id = ?
           ORDER BY is_read ASC, created_at DESC
           LIMIT 6""",
        (user["id"],),
    )

    profile = query_one("SELECT district FROM farmer_profiles WHERE user_id = ?", (user["id"],))
    district = profile["district"] if profile and profile["district"] else "Thanjavur"
    recent_predictions = query_all(
        """SELECT id, module_type, summary_title, created_at
           FROM agri_predictions
           WHERE user_id = ?
           ORDER BY created_at DESC, id DESC
           LIMIT 6""",
        (user["id"],),
    )
    weather_snapshot = fetch_weather(district)
    return render_template(
        "dashboard.html",
        user=user,
        totals={
            "total": int(totals["total_scans"] or 0),
            "healthy": int(totals["healthy_scans"] or 0),
            "diseased": int(totals["diseased_scans"] or 0),
        },
        recent_scans=recent_scans,
        recent_predictions=recent_predictions,
        weather_snapshot=weather_snapshot,
        crop_stats=crop_stats,
        disease_stats=disease_stats,
        notifications=notifications,
        district=district,
    )


@farmer_bp.route("/notifications/mark-read", methods=["POST"])
@login_required
def mark_notifications_read():
    """Mark user-specific notifications as read."""
    if verify_csrf_token():
        user = get_current_user()
        execute_query("UPDATE notifications SET is_read = 1 WHERE user_id = ?", (user["id"],))
    return redirect(url_for("farmer.dashboard"))


@farmer_bp.route("/assistant")
def assistant_page():
    """Render the Bilingual AI Farming Assistant page with Tamil voice support."""
    crops = query_all("SELECT name_en, name_ta, slug FROM crops WHERE is_active = 1 ORDER BY name_en ASC")
    return render_template("assistant.html", crops=crops)


@farmer_bp.route("/api/assistant", methods=["POST"])
def assistant_api():
    """JSON API endpoint for the bilingual AI farming chatbot."""
    if not verify_csrf_token():
        return jsonify({"ok": False, "error": "Invalid CSRF token."}), 400
    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or request.form.get("message") or "").strip()
    lang = payload.get("lang") or get_lang()
    result = answer_farmer_query(message, lang=lang)
    return jsonify({"ok": True, **result})


@farmer_bp.route("/weather")
def weather_dashboard():
    """Render live Open-Meteo weather forecast and agricultural disease risk alerts."""
    user = get_current_user()
    default_loc = "Thanjavur"
    if user:
        prof = query_one("SELECT district FROM farmer_profiles WHERE user_id = ?", (user["id"],))
        if prof and prof["district"]:
            default_loc = prof["district"]

    location = (request.args.get("location") or default_loc).strip()
    weather = fetch_weather(location)
    return render_template(
        "weather.html",
        weather=weather,
        location=location,
        districts=list(DEFAULT_DISTRICTS.keys()),
    )


@farmer_bp.route("/calendar")
def crop_calendar():
    """Render interactive crop calendar, growth-stage guidance, and farming activity tracker."""
    crops = query_all("SELECT * FROM crops WHERE is_active = 1 ORDER BY name_en ASC")
    parsed_crops = []
    for c in crops:
        try:
            stages = json.loads(c.get("calendar_json") or "[]")
        except Exception:
            stages = []
        parsed_crops.append({**c, "stages": stages})

    user = get_current_user()
    activities = []
    if user:
        activities = query_all(
            "SELECT * FROM farming_activities WHERE user_id = ? ORDER BY activity_date ASC, id DESC",
            (user["id"],),
        )
    return render_template("calendar.html", crops=parsed_crops, activities=activities)

