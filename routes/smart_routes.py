"""Smart Agriculture AI & Advisory Blueprint: Soil, Yield, Fertilizer, Irrigation, Risk, Water, Growth, Profit & Schemes."""

import json
from flask import Blueprint, flash, redirect, render_template, request, send_from_directory, url_for
from ai.agri_ml_models import (
    CROP_PROFILES,
    SOIL_TYPES,
    get_ml_models,
    predict_crop_yield,
    predict_fertilizer_plan,
    predict_soil_health,
)
from ai.chatbot_nlp import get_chatbot_nlp
from ai.predictor import is_model_ready
from config import Config
from database.db import execute_query, query_all
from routes.auth_utils import get_current_user, login_required, verify_csrf_token
from services.smart_agri_service import (
    CROP_AGRONOMY,
    analyze_water_quality,
    estimate_cost_profit_and_market,
    predict_early_disease_risk,
    predict_growth_and_harvest,
    recommend_crops_by_location,
    recommend_irrigation,
)
from services.weather_service import DEFAULT_DISTRICTS

smart_bp = Blueprint("smart", __name__)


def _save_prediction(module_type: str, title: str, inputs: dict, result: dict) -> None:
    """Persist structured AI prediction inputs & results to agri_predictions."""
    user = get_current_user()
    execute_query(
        "INSERT INTO agri_predictions (user_id, module_type, summary_title, input_json, result_json) VALUES (?, ?, ?, ?, ?)",
        (user["id"] if user else None, module_type, title, json.dumps(inputs), json.dumps(result)),
    )


def _float_field(name: str, default: float, min_val: float = 0.0, max_val: float = 100000.0) -> float:
    """Parse and clamp a numeric form field safely."""
    try:
        val = float(request.form.get(name, default))
        return max(min_val, min(max_val, val))
    except (TypeError, ValueError):
        return default


@smart_bp.route("/sw.js")
def service_worker():
    """Serve the PWA Service Worker at root scope for offline caching."""
    return send_from_directory(str(Config.BASE_DIR / "static"), "sw.js", mimetype="application/javascript")


@smart_bp.route("/soil-health", methods=["GET", "POST"])
def soil_health():
    """AI Soil Health Prediction page using RandomForestClassifier."""
    result = None
    form_vals = {"n": 260, "p": 24, "k": 185, "ph": 6.6, "oc": 0.62, "ec": 0.45, "moisture": 40}
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token.", "danger")
            return redirect(url_for("smart.soil_health"))
        form_vals = {
            "n": _float_field("n", 260, 0, 1000),
            "p": _float_field("p", 24, 0, 300),
            "k": _float_field("k", 185, 0, 1000),
            "ph": _float_field("ph", 6.6, 3.0, 11.0),
            "oc": _float_field("oc", 0.62, 0.0, 5.0),
            "ec": _float_field("ec", 0.45, 0.0, 10.0),
            "moisture": _float_field("moisture", 40, 0, 100),
        }
        result = predict_soil_health(**form_vals)
        _save_prediction("soil_health", f"Soil Health: {result['grade']}", form_vals, result)
    return render_template("smart/soil_health.html", result=result, form_vals=form_vals)


@smart_bp.route("/yield-prediction", methods=["GET", "POST"])
def yield_prediction():
    """AI Crop Yield Prediction page using RandomForestRegressor."""
    result = None
    form_vals = {"crop_name": "Rice", "area_ha": 2.0, "rainfall_mm": 180.0, "temp_c": 28.0, "fert_kg_ha": 120.0, "soil_quality_score": 0.85}
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token.", "danger")
            return redirect(url_for("smart.yield_prediction"))
        crop_name = request.form.get("crop_name", "Rice")
        if crop_name not in CROP_PROFILES:
            crop_name = "Rice"
        form_vals = {
            "crop_name": crop_name,
            "area_ha": _float_field("area_ha", 2.0, 0.1, 5000.0),
            "rainfall_mm": _float_field("rainfall_mm", 180.0, 10.0, 1000.0),
            "temp_c": _float_field("temp_c", 28.0, 0.0, 50.0),
            "fert_kg_ha": _float_field("fert_kg_ha", 120.0, 0.0, 500.0),
            "soil_quality_score": _float_field("soil_quality_score", 0.85, 0.4, 1.1),
        }
        result = predict_crop_yield(**form_vals)
        _save_prediction("yield", f"{crop_name} Yield: {result['yield_tonnes_per_ha']} t/ha", form_vals, result)
    return render_template("smart/yield_prediction.html", result=result, form_vals=form_vals, crops=CROP_PROFILES)


@smart_bp.route("/fertilizer-recommendation", methods=["GET", "POST"])
def fertilizer_recommendation():
    """AI Fertilizer Recommendation page using RandomForestClassifier."""
    result = None
    form_vals = {"n": 42, "p": 38, "k": 45, "ph": 6.5, "moisture": 42, "soil_type": "Alluvial / Loam", "crop_name": "Rice"}
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token.", "danger")
            return redirect(url_for("smart.fertilizer_recommendation"))
        crop_name = request.form.get("crop_name", "Rice")
        soil_type = request.form.get("soil_type", "Alluvial / Loam")
        form_vals = {
            "n": _float_field("n", 42, 0, 500),
            "p": _float_field("p", 38, 0, 300),
            "k": _float_field("k", 45, 0, 500),
            "ph": _float_field("ph", 6.5, 3.0, 11.0),
            "moisture": _float_field("moisture", 42, 0, 100),
            "soil_type": soil_type if soil_type in SOIL_TYPES else "Alluvial / Loam",
            "crop_name": crop_name if crop_name in CROP_PROFILES else "Rice",
        }
        result = predict_fertilizer_plan(**form_vals)
        _save_prediction("fertilizer", f"{form_vals['crop_name']}: {result['strategy']}", form_vals, result)
    return render_template("smart/fertilizer.html", result=result, form_vals=form_vals, crops=CROP_PROFILES, soil_types=list(SOIL_TYPES.keys()))


@smart_bp.route("/smart-irrigation", methods=["GET", "POST"])
def smart_irrigation():
    """Smart Irrigation Recommendation using live weather + soil moisture."""
    result = None
    form_vals = {"crop_slug": "rice", "soil_moisture_pct": 32.0, "soil_type": "Alluvial / Loam", "growth_stage": "Vegetative", "location": "Thanjavur"}
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token.", "danger")
            return redirect(url_for("smart.smart_irrigation"))
        form_vals = {
            "crop_slug": request.form.get("crop_slug", "rice").lower(),
            "soil_moisture_pct": _float_field("soil_moisture_pct", 32.0, 0.0, 100.0),
            "soil_type": request.form.get("soil_type", "Alluvial / Loam"),
            "growth_stage": request.form.get("growth_stage", "Vegetative"),
            "location": (request.form.get("location") or "Thanjavur").strip(),
        }
        result = recommend_irrigation(**form_vals)
        _save_prediction("irrigation", f"{form_vals['crop_slug'].title()} Irrigation: {result['status']}", form_vals, result)
    return render_template("smart/irrigation.html", result=result, form_vals=form_vals, crops=CROP_AGRONOMY, soil_types=list(SOIL_TYPES.keys()), districts=list(DEFAULT_DISTRICTS.keys()))


@smart_bp.route("/early-risk", methods=["GET", "POST"])
def early_disease_risk():
    """5-Day Early Disease Risk Prediction from Open-Meteo weather forecast."""
    form_vals = {
        "crop_slug": (request.values.get("crop_slug") or "tomato").lower(),
        "location": (request.values.get("location") or "Thanjavur").strip(),
        "growth_stage": request.values.get("growth_stage") or "Vegetative",
    }
    result = predict_early_disease_risk(**form_vals)
    if request.method == "POST" and verify_csrf_token():
        _save_prediction("early_risk", f"{form_vals['crop_slug'].title()} Early Risk: {result['overall_level']}", form_vals, result)
    return render_template("smart/early_risk.html", result=result, form_vals=form_vals, crops=CROP_AGRONOMY, districts=list(DEFAULT_DISTRICTS.keys()))


@smart_bp.route("/location-crops", methods=["GET", "POST"])
def location_crops():
    """Location-Based & Soil/Climate Crop Recommendation."""
    result = None
    form_vals = {"location": "Thanjavur", "soil_type": "Alluvial / Loam", "water_level": "Moderate (Borewell/Drip)", "n": 85.0, "p": 45.0, "k": 45.0, "ph": 6.5}
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token.", "danger")
            return redirect(url_for("smart.location_crops"))
        form_vals = {
            "location": (request.form.get("location") or "Thanjavur").strip(),
            "soil_type": request.form.get("soil_type", "Alluvial / Loam"),
            "water_level": request.form.get("water_level", "Moderate (Borewell/Drip)"),
            "n": _float_field("n", 85.0, 0, 500),
            "p": _float_field("p", 45.0, 0, 300),
            "k": _float_field("k", 45.0, 0, 500),
            "ph": _float_field("ph", 6.5, 3.0, 11.0),
        }
        result = recommend_crops_by_location(**form_vals)
        top_crop = result["recommendations"][0]["crop_en"] if result.get("recommendations") else "Unknown"
        _save_prediction("crop_recommendation", f"{form_vals['location']}: Top {top_crop}", form_vals, result)
    return render_template("smart/location_crops.html", result=result, form_vals=form_vals, soil_types=list(SOIL_TYPES.keys()), districts=list(DEFAULT_DISTRICTS.keys()))


@smart_bp.route("/water-quality", methods=["GET", "POST"])
def water_quality():
    """Irrigation Water Quality Analysis page."""
    result = None
    form_vals = {"ph": 7.2, "tds_ppm": 450.0, "ec_ds_m": 0.7, "hardness_ppm": 180.0, "chloride_ppm": 65.0}
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token.", "danger")
            return redirect(url_for("smart.water_quality"))
        form_vals = {
            "ph": _float_field("ph", 7.2, 3.0, 12.0),
            "tds_ppm": _float_field("tds_ppm", 450.0, 0.0, 10000.0),
            "ec_ds_m": _float_field("ec_ds_m", 0.7, 0.0, 15.0),
            "hardness_ppm": _float_field("hardness_ppm", 180.0, 0.0, 3000.0),
            "chloride_ppm": _float_field("chloride_ppm", 65.0, 0.0, 2000.0),
        }
        result = analyze_water_quality(**form_vals)
        _save_prediction("water_quality", f"Water Quality: {result['grade']}", form_vals, result)
    return render_template("smart/water_quality.html", result=result, form_vals=form_vals)


@smart_bp.route("/growth-harvest", methods=["GET", "POST"])
def growth_harvest():
    """Plant Growth Monitoring & Harvest Time Prediction."""
    result = None
    form_vals = {"crop_slug": "rice", "sowing_date_str": "2026-10-15", "avg_temp_c": 28.0}
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token.", "danger")
            return redirect(url_for("smart.growth_harvest"))
        form_vals = {
            "crop_slug": request.form.get("crop_slug", "rice").lower(),
            "sowing_date_str": (request.form.get("sowing_date_str") or "2026-10-15").strip(),
            "avg_temp_c": _float_field("avg_temp_c", 28.0, 5.0, 48.0),
        }
        result = predict_growth_and_harvest(**form_vals)
        _save_prediction("growth_harvest", f"{form_vals['crop_slug'].title()}: {result['stage_en']}", form_vals, result)
    return render_template("smart/growth_harvest.html", result=result, form_vals=form_vals, crops=CROP_AGRONOMY)


@smart_bp.route("/market-profit", methods=["GET", "POST"])
def market_profit():
    """Market Price Reference & Farming Cost/Profit Estimator."""
    result = None
    form_vals = {
        "crop_slug": "rice",
        "area_acres": 2.0,
        "expected_yield_t_ha": 4.8,
        "seed_cost": 3000.0,
        "fertilizer_cost": 4500.0,
        "labor_cost": 12000.0,
        "irrigation_cost": 2000.0,
        "other_cost": 2500.0,
        "selling_price_quintal": 2350.0,
    }
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token.", "danger")
            return redirect(url_for("smart.market_profit"))
        form_vals = {
            "crop_slug": request.form.get("crop_slug", "rice").lower(),
            "area_acres": _float_field("area_acres", 2.0, 0.1, 5000.0),
            "expected_yield_t_ha": _float_field("expected_yield_t_ha", 4.8, 0.1, 100.0),
            "seed_cost": _float_field("seed_cost", 3000.0, 0, 10000000),
            "fertilizer_cost": _float_field("fertilizer_cost", 4500.0, 0, 10000000),
            "labor_cost": _float_field("labor_cost", 12000.0, 0, 10000000),
            "irrigation_cost": _float_field("irrigation_cost", 2000.0, 0, 10000000),
            "other_cost": _float_field("other_cost", 2500.0, 0, 10000000),
            "selling_price_quintal": _float_field("selling_price_quintal", 2350.0, 0, 1000000),
        }
        result = estimate_cost_profit_and_market(**form_vals)
        _save_prediction("market_profit", f"{form_vals['crop_slug'].title()} Net Profit: Rs {result['net_profit']}", form_vals, result)
    return render_template("smart/market_profit.html", result=result, form_vals=form_vals, crops=CROP_AGRONOMY)


@smart_bp.route("/schemes")
def govt_schemes():
    """Government Agricultural Scheme Recommendation filtered by category & state."""
    category = (request.args.get("category") or "").strip()
    state = (request.args.get("state") or "").strip()
    q = (request.args.get("q") or "").strip().lower()

    schemes = query_all("SELECT * FROM govt_schemes ORDER BY id ASC")
    if category:
        schemes = [s for s in schemes if s["category"].lower() == category.lower()]
    if state:
        schemes = [s for s in schemes if state.lower() in s["state_scope"].lower() or "all india" in s["state_scope"].lower()]
    if q:
        schemes = [s for s in schemes if q in s["title_en"].lower() or q in s["title_ta"] or q in s["benefit_en"].lower()]

    all_categories = sorted({s["category"] for s in query_all("SELECT DISTINCT category FROM govt_schemes")})
    return render_template("smart/schemes.html", schemes=schemes, categories=all_categories, selected_cat=category, selected_state=state, q=q)


@smart_bp.route("/activities/add", methods=["POST"])
@login_required
def add_activity():
    """Save a farming activity on the Crop Calendar & Activity Tracker."""
    if not verify_csrf_token():
        flash("Invalid security token.", "danger")
        return redirect(url_for("farmer.crop_calendar"))
    user = get_current_user()
    crop_name = (request.form.get("crop_name") or "").strip()
    activity_type = (request.form.get("activity_type") or "").strip()
    activity_date = (request.form.get("activity_date") or "").strip()
    notes = (request.form.get("notes") or "").strip()
    if crop_name and activity_type and activity_date:
        execute_query(
            "INSERT INTO farming_activities (user_id, crop_name, activity_type, activity_date, notes) VALUES (?, ?, ?, ?, ?)",
            (user["id"], crop_name, activity_type, activity_date, notes),
        )
        flash("Farming activity saved.", "success")
    return redirect(url_for("farmer.crop_calendar"))


@smart_bp.route("/activities/toggle/<int:act_id>", methods=["POST"])
@login_required
def toggle_activity(act_id: int):
    """Toggle a farming activity between planned and completed."""
    if verify_csrf_token():
        user = get_current_user()
        row = query_all("SELECT status FROM farming_activities WHERE id = ? AND user_id = ?", (act_id, user["id"]))
        if row:
            new_status = "completed" if row[0]["status"] == "planned" else "planned"
            execute_query("UPDATE farming_activities SET status = ? WHERE id = ? AND user_id = ?", (new_status, act_id, user["id"]))
    return redirect(url_for("farmer.crop_calendar"))


@smart_bp.route("/ai-models")
def ai_models_registry():
    """Show live status, algorithms, and real evaluation metrics for every AgriSmart AI model."""
    bundle = get_ml_models()
    nlp_bundle = get_chatbot_nlp()
    metrics = bundle["metrics"]

    vision_metric = "Trained via ai/train_colab.ipynb (PlantVillage / PlantDoc)"
    eval_path = Config.MODELS_DIR / "evaluation_metrics.json"
    if eval_path.is_file():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        vision_metric = (
            f"Classes: {len(ev.get('classes', []))} | "
            f"Accuracy: {round(ev.get('accuracy', 0) * 100, 1)}% | "
            f"Precision: {round(ev.get('weighted_precision', 0) * 100, 1)}% | "
            f"F1: {round(ev.get('weighted_f1', 0) * 100, 1)}%"
        )

    models_catalog = [
        {
            "name": "Crop Disease Vision Classifier",
            "algorithm": "MobileNetV2 Transfer Learning (.keras + Offline .tflite)",
            "file": "models/agrismart_mobilenetv2.keras / .tflite",
            "status": "Ready" if is_model_ready() else "Colab Training Pending",
            "metric": vision_metric,
            "link": url_for("detect.detect_page"),
        },
        {
            "name": "Plant Disease Severity & Nutrient Screener",
            "algorithm": "OpenCV HSV Leaf Segmentation + Morphological Masking",
            "file": "ai/severity_analyzer.py & ai/nutrient_pest_analyzer.py",
            "status": "Active",
            "metric": "Pixel-level % Affected Area + Visual Overlay",
            "link": url_for("detect.detect_page"),
        },
        {
            "name": "Bilingual Smart Farming Chatbot",
            "algorithm": "TF-IDF (Word + Char N-gram) + LogisticRegression + Cosine Similarity",
            "file": "models/chatbot_nlp_model.joblib",
            "status": "Active",
            "metric": f"5-Fold CV Intent Accuracy: {round(nlp_bundle['accuracy'] * 100, 1)}%",
            "link": url_for("farmer.assistant_page"),
        },
        {
            "name": "Soil Health Prediction",
            "algorithm": "RandomForestClassifier (120 trees)",
            "file": "models/soil_health_model.joblib",
            "status": "Active",
            "metric": f"Test Accuracy: {round(metrics['soil_health_accuracy'] * 100, 1)}%",
            "link": url_for("smart.soil_health"),
        },
        {
            "name": "Location & Climate Crop Recommendation",
            "algorithm": "RandomForestClassifier (140 trees) + Open-Meteo",
            "file": "models/crop_rec_model.joblib",
            "status": "Active",
            "metric": f"Test Accuracy: {round(metrics['crop_recommendation_accuracy'] * 100, 1)}%",
            "link": url_for("smart.location_crops"),
        },
        {
            "name": "Crop Yield Prediction",
            "algorithm": "RandomForestRegressor (120 trees)",
            "file": "models/yield_model.joblib",
            "status": "Active",
            "metric": f"Test R² Score: {metrics['yield_prediction_r2']}",
            "link": url_for("smart.yield_prediction"),
        },
        {
            "name": "Fertilizer Recommendation",
            "algorithm": "RandomForestClassifier (120 trees)",
            "file": "models/fertilizer_model.joblib",
            "status": "Active",
            "metric": f"Test Accuracy: {round(metrics['fertilizer_recommendation_accuracy'] * 100, 1)}%",
            "link": url_for("smart.fertilizer_recommendation"),
        },
        {
            "name": "Early Disease Risk Prediction",
            "algorithm": "GradientBoostingClassifier + 5-Day Open-Meteo Forecast",
            "file": "models/early_risk_model.joblib",
            "status": "Active",
            "metric": f"Test Accuracy: {round(metrics['early_risk_accuracy'] * 100, 1)}%",
            "link": url_for("smart.early_disease_risk"),
        },
        {
            "name": "Smart Irrigation Recommendation",
            "algorithm": "RandomForestClassifier + FAO-56 ETc + Rain Forecast",
            "file": "models/irrigation_model.joblib",
            "status": "Active",
            "metric": f"Test Accuracy: {round(metrics['irrigation_accuracy'] * 100, 1)}%",
            "link": url_for("smart.smart_irrigation"),
        },
        {
            "name": "Irrigation Water Quality Classifier",
            "algorithm": "RandomForestClassifier + FAO Salinity Thresholds",
            "file": "models/water_quality_model.joblib",
            "status": "Active",
            "metric": f"Test Accuracy: {round(metrics['water_quality_accuracy'] * 100, 1)}%",
            "link": url_for("smart.water_quality"),
        },
    ]
    return render_template("smart/ai_models.html", models_catalog=models_catalog)
