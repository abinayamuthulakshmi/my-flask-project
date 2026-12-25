"""Public pages: Homepage, About, Crops Directory, Contact, and Language Toggle."""

import json
from flask import Blueprint, flash, redirect, render_template, request, session, url_for
from ai.nutrient_pest_analyzer import CROP_PEST_CATALOG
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
    """Switch active UI language between English ('en'), Tamil ('ta'), and Hindi ('hi')."""
    chosen = lang if lang in Config.SUPPORTED_LANGUAGES else "en"
    session["lang"] = chosen
    user = get_current_user()
    if user and chosen in Config.SUPPORTED_LANGUAGES:
        try:
            execute_query("UPDATE users SET preferred_lang = ? WHERE id = ?", (chosen, user["id"]))
        except Exception:
            pass
    next_url = request.referrer or url_for("main.index")
    return redirect(next_url)


@main_bp.route("/about")
def about():
    """Render the About AgriSmart AI page."""
    return render_template("about.html")


def _build_dynamic_plant_guide(plant_name: str) -> dict:
    """Generate a structured agronomic growing guide for any searched crop or plant not in the DB."""
    clean = plant_name.strip().title()
    lower = clean.lower()

    if any(k in lower for k in ("ginger", "garlic", "cardamom", "pepper", "clove", "coriander", "cumin", "fenugreek", "mint", "tulsi")):
        cat, season = "Spice / Herb", "Monsoon / Cool Season (May–Aug or Oct–Nov)"
        soil = "Well-drained loamy or sandy loam soil rich in organic humus (pH 5.5–6.8); avoid waterlogging."
        irrig = "Light, frequent drip or sprinkler irrigation; mulch beds to conserve moisture."
        fert = "Apply well-decomposed compost/FYM, vermicompost, neem cake, and balanced NPK based on a Soil Health Card."
    elif any(k in lower for k in ("papaya", "guava", "pomegranate", "watermelon", "muskmelon", "lemon", "citrus", "orange", "pineapple", "jackfruit", "sapota")):
        cat, season = "Fruit Crop", "Best planted at onset of monsoon (Jun–Aug) or spring (Feb–Mar)"
        soil = "Deep, well-drained sandy loam to red loam (pH 6.0–7.5) with zero standing water."
        irrig = "Drip irrigation around the root basin; reduce water slightly near fruit ripening to improve sweetness."
        fert = "Incorporate FYM/compost in planting pits and apply split NPK + boron/zinc micronutrients."
    elif any(k in lower for k in ("carrot", "beetroot", "radish", "cabbage", "cauliflower", "spinach", "cucumber", "pumpkin", "gourd", "beans", "pea", "moringa", "drumstick")):
        cat, season = "Vegetable", "Kharif (Jun–Aug), Rabi (Oct–Nov), and Summer (Jan–Feb)"
        soil = "Loose, friable, fertile sandy loam or loamy soil (pH 6.0–7.0) on raised beds."
        irrig = "Consistent drip or furrow irrigation every 4–6 days; water at the root zone in the morning."
        fert = "Mix compost/FYM into beds before sowing and split balanced NPK with foliar micronutrients as needed."
    elif any(k in lower for k in ("gram", "lentil", "chickpea", "pigeon", "cowpea", "sesame", "mustard", "castor")):
        cat, season = "Pulse / Oilseed", "Kharif (Jun–Jul) & Rabi (Oct–Nov)"
        soil = "Well-drained loamy to black/red loam soil (pH 6.0–7.5)."
        irrig = "Irrigate at critical branching, flowering, and pod-filling stages."
        fert = "Treat seeds with Rhizobium/bio-fertilizer and apply basal phosphorus + sulphur per soil test."
    else:
        cat, season = "Crop / Plant Guide", "Regional Monsoon (Kharif) or Post-Monsoon (Rabi) Season"
        soil = "Well-drained loamy soil rich in organic matter (pH 6.0–7.5) with good aeration."
        irrig = "Irrigate in the morning at the root zone; avoid evening overhead wetting to reduce fungal risk."
        fert = "Combine well-decomposed FYM/compost with Soil Health Card NPK recommendations."

    return {
        "name_en": clean,
        "name_ta": clean,
        "scientific_name": "Dynamic Agronomic Guide",
        "slug": "custom",
        "category": cat,
        "season_en": season,
        "season_ta": season,
        "soil_guide_en": soil,
        "soil_guide_ta": soil,
        "irrigation_guide_en": irrig,
        "irrigation_guide_ta": irrig,
        "fertilizer_guide_en": fert,
        "fertilizer_guide_ta": fert,
        "growing_guide_en": f"For {clean}, start with certified disease-free seed or planting material, maintain proper spacing for airflow, mulch beds, and scout leaves weekly. Upload a leaf photo on Detect Disease for OpenCV severity & nutrient screening.",
        "growing_guide_ta": f"{clean} சாகுபடிக்கு நோயற்ற தரமான விதை/கன்றுகளைப் பயன்படுத்தி, சரியான இடைவெளி மற்றும் வடிகால் அமைத்து வாரந்தோறும் இலைகளைப் பரிசோதிக்கவும்.",
        "disease_count": 0,
        "is_supported_ai": 0,
        "is_dynamic": True,
    }


@main_bp.route("/crops")
def crops_list():
    """Render all active crops with disease counts, alias matching, and dynamic fallback for any plant."""
    q = (request.args.get("q") or "").strip().lower()
    crops = query_all(
        """SELECT c.*, COUNT(d.id) AS disease_count
           FROM crops c
           LEFT JOIN diseases d ON d.crop_id = c.id
           WHERE c.is_active = 1
           GROUP BY c.id
           ORDER BY c.is_supported_ai DESC, c.name_en ASC"""
    )
    if q:
        alias_map = {
            "maize": "corn makkacholam मक्का",
            "rice": "paddy nel धान",
            "groundnut": "peanut nilakkadalai मूँगफली",
            "chilli": "chili pepper milagai मिर्च",
            "tomato": "thakkali टमाटर",
            "potato": "urulai आलू",
            "wheat": "kothumai गेहूँ",
            "cotton": "paruthi कपास",
            "banana": "vazhai केला",
            "grape": "grapes thiratchai अंगूर",
            "apple": "सेब",
            "sugarcane": "cane karumbu गन्ना",
            "turmeric": "manjal हल्दी",
            "onion": "vengayam प्याज",
            "coconut": "thengai नारियल",
            "brinjal": "eggplant aubergine kathirikai बैंगन",
            "okra": "bhindi ladysfinger vendakkai भिंडी",
            "mango": "mampazham आम",
            "soybean": "soya सोयाबीन",
            "ragi": "finger millet kelvaragu रागी",
            "sorghum": "jowar cholam ज्वार",
            "sunflower": "sooriyakanthi सूरजमुखी",
        }
        crops = [
            c for c in crops
            if q in c["name_en"].lower()
            or q in c["name_ta"]
            or q in c["category"].lower()
            or q in (c["scientific_name"] or "").lower()
            or q in alias_map.get(c["slug"].lower(), "")
        ]
        if not crops:
            crops = [_build_dynamic_plant_guide(q)]
    return render_template("crops.html", crops=crops, search_query=q)


@main_bp.route("/crops/custom")
def custom_crop_detail():
    """Render a full dynamic growing guide page for any user-searched crop or plant."""
    name = (request.args.get("name") or "Plant").strip()
    crop = _build_dynamic_plant_guide(name)
    return render_template("crop_detail.html", crop=crop, diseases=[], calendar_stages=[], pests=[])


@main_bp.route("/crops/<slug>")
def crop_detail(slug: str):
    """Render detailed soil, fertilizer, irrigation, calendar, pests, and multi-disease guide for a crop."""
    crop = query_one("SELECT * FROM crops WHERE slug = ? AND is_active = 1", (slug,))
    if not crop:
        flash("Selected crop guide was not found.", "warning")
        return redirect(url_for("main.crops_list"))

    diseases = query_all("SELECT * FROM diseases WHERE crop_id = ? ORDER BY is_healthy ASC, name_en ASC", (crop["id"],))
    try:
        calendar_stages = json.loads(crop.get("calendar_json") or "[]")
    except Exception:
        calendar_stages = []

    pests = CROP_PEST_CATALOG.get(slug.lower(), [])
    return render_template("crop_detail.html", crop=crop, diseases=diseases, calendar_stages=calendar_stages, pests=pests)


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

