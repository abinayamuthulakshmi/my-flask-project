"""Public pages: Homepage, About, Crops Directory, Contact, and Language Toggle."""

import json
from flask import Blueprint, flash, redirect, render_template, request, session, url_for
from config import Config
from database.db import execute_query, query_all, query_one
from routes.auth_utils import get_current_user, verify_csrf_token
from services.i18n import get_lang

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    """Render the AgriSmart AI professional homepage."""
    crops = query_all("SELECT * FROM crops WHERE is_active = 1 ORDER BY is_supported_ai DESC, id ASC")
    crop_count_row = query_one("SELECT COUNT(*) AS cnt FROM crops WHERE is_active = 1")
    disease_count_row = query_one("SELECT COUNT(*) AS cnt FROM diseases")
    scan_count_row = query_one("SELECT COUNT(*) AS cnt FROM detection_history")

    stats = {
        "crops": crop_count_row["cnt"] if crop_count_row else 0,
        "diseases": disease_count_row["cnt"] if disease_count_row else 0,
        "scans": scan_count_row["cnt"] if scan_count_row else 0,
    }
    return render_template("index.html", crops=crops, stats=stats)


@main_bp.route("/set-lang/<lang>")
def set_language(lang: str):
    """Switch active UI language between English ('en') and Tamil ('ta')."""
    chosen = lang if lang in Config.SUPPORTED_LANGUAGES else "en"
    session["lang"] = chosen
    user = get_current_user()
    if user:
        execute_query("UPDATE users SET preferred_lang = ? WHERE id = ?", (chosen, user["id"]))
    next_url = request.referrer or url_for("main.index")
    return redirect(next_url)


@main_bp.route("/about")
def about():
    """Render the About AgriSmart AI page."""
    return render_template("about.html")


@main_bp.route("/crops")
def crops_list():
    """Render all active crops with search/filter support."""
    q = (request.args.get("q") or "").strip().lower()
    crops = query_all("SELECT * FROM crops WHERE is_active = 1 ORDER BY is_supported_ai DESC, name_en ASC")
    if q:
        crops = [
            c for c in crops
            if q in c["name_en"].lower() or q in c["name_ta"] or q in c["category"].lower()
        ]
    return render_template("crops.html", crops=crops, search_query=q)


@main_bp.route("/crops/<slug>")
def crop_detail(slug: str):
    """Render detailed soil, fertilizer, irrigation, calendar, and disease guide for a crop."""
    crop = query_one("SELECT * FROM crops WHERE slug = ? AND is_active = 1", (slug,))
    if not crop:
        flash("Selected crop guide was not found.", "warning")
        return redirect(url_for("main.crops_list"))

    diseases = query_all("SELECT * FROM diseases WHERE crop_id = ? ORDER BY is_healthy DESC, name_en ASC", (crop["id"],))
    try:
        calendar_stages = json.loads(crop.get("calendar_json") or "[]")
    except Exception:
        calendar_stages = []

    return render_template("crop_detail.html", crop=crop, diseases=diseases, calendar_stages=calendar_stages)


@main_bp.route("/contact", methods=["GET", "POST"])
def contact():
    """Display contact details and handle farmer inquiry/feedback submission."""
    lang = get_lang()
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token. Please try again.", "danger")
            return redirect(url_for("main.contact"))

        name = (request.form.get("name") or "").strip()
        email = (request.form.get("email") or "").strip()
        subject = (request.form.get("subject") or "").strip()
        message = (request.form.get("message") or "").strip()
        crop_name = (request.form.get("crop_name") or "").strip()
        rating_raw = request.form.get("rating", "5")
        try:
            rating = max(1, min(5, int(rating_raw)))
        except ValueError:
            rating = 5

        if not name or not email or not subject or not message:
            flash("Please complete all required fields." if lang == "en" else "தயவுசெய்து அனைத்து கட்டாய விவரங்களையும் நிரப்பவும்.", "danger")
            return redirect(url_for("main.contact"))

        user = get_current_user()
        execute_query(
            """INSERT INTO feedback (user_id, name, email, subject, message, crop_name, rating)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (user["id"] if user else None, name, email, subject, message, crop_name, rating),
        )
        flash(
            "Thank you! Your message and feedback have been submitted to our agricultural team."
            if lang == "en"
            else "நன்றி! உங்கள் கருத்து எங்கள் வேளாண் குழுவிற்கு அனுப்பப்பட்டது.",
            "success",
        )
        return redirect(url_for("main.contact"))

    return render_template("contact.html")

