"""Smart Agriculture agronomic & weather-integrated decision engines."""

from datetime import date, datetime, timedelta
from typing import Any
from ai.agri_ml_models import (
    CROP_PROFILES,
    predict_crop_recommendations,
    predict_early_risk_ml,
    predict_irrigation_ml,
    predict_water_quality_ml,
)
from services.weather_service import fetch_weather

CROP_AGRONOMY: dict[str, dict[str, Any]] = {
    "rice":      {"duration_days": 120, "base_temp": 10.0, "kc": {"Initial": 1.05, "Vegetative": 1.15, "Flowering": 1.20, "Maturity": 0.90}, "msp_quintal": 2300, "market_range": "2,150–2,550", "ta": "நெல்"},
    "wheat":     {"duration_days": 125, "base_temp": 5.0,  "kc": {"Initial": 0.40, "Vegetative": 0.85, "Flowering": 1.15, "Maturity": 0.40}, "msp_quintal": 2425, "market_range": "2,350–2,700", "ta": "கோதுமை"},
    "maize":     {"duration_days": 100, "base_temp": 10.0, "kc": {"Initial": 0.45, "Vegetative": 0.85, "Flowering": 1.20, "Maturity": 0.60}, "msp_quintal": 2225, "market_range": "2,050–2,450", "ta": "மக்காச்சோளம்"},
    "cotton":    {"duration_days": 160, "base_temp": 12.0, "kc": {"Initial": 0.45, "Vegetative": 0.80, "Flowering": 1.15, "Maturity": 0.65}, "msp_quintal": 7121, "market_range": "6,800–7,600", "ta": "பருத்தி"},
    "tomato":    {"duration_days": 110, "base_temp": 10.0, "kc": {"Initial": 0.60, "Vegetative": 0.90, "Flowering": 1.15, "Maturity": 0.80}, "msp_quintal": 1800, "market_range": "1,400–3,200", "ta": "தக்காளி"},
    "potato":    {"duration_days": 100, "base_temp": 7.0,  "kc": {"Initial": 0.50, "Vegetative": 0.85, "Flowering": 1.15, "Maturity": 0.75}, "msp_quintal": 1600, "market_range": "1,400–2,400", "ta": "உருளைக்கிழங்கு"},
    "chilli":    {"duration_days": 150, "base_temp": 12.0, "kc": {"Initial": 0.60, "Vegetative": 0.85, "Flowering": 1.05, "Maturity": 0.85}, "msp_quintal": 12000, "market_range": "10,000–16,500", "ta": "மிளகாய்"},
    "groundnut": {"duration_days": 110, "base_temp": 12.0, "kc": {"Initial": 0.45, "Vegetative": 0.80, "Flowering": 1.10, "Maturity": 0.60}, "msp_quintal": 6783, "market_range": "6,200–7,400", "ta": "நிலக்கடலை"},
    "banana":    {"duration_days": 330, "base_temp": 14.0, "kc": {"Initial": 0.55, "Vegetative": 0.90, "Flowering": 1.15, "Maturity": 0.95}, "msp_quintal": 2000, "market_range": "1,600–2,800", "ta": "வாழை"},
    "grape":     {"duration_days": 135, "base_temp": 10.0, "kc": {"Initial": 0.40, "Vegetative": 0.70, "Flowering": 0.85, "Maturity": 0.55}, "msp_quintal": 4500, "market_range": "3,800–6,500", "ta": "திராட்சை"},
    "apple":     {"duration_days": 170, "base_temp": 7.0,  "kc": {"Initial": 0.50, "Vegetative": 0.80, "Flowering": 0.95, "Maturity": 0.75}, "msp_quintal": 5500, "market_range": "4,500–8,000", "ta": "ஆப்பிள்"},
}


def recommend_irrigation(
    crop_slug: str,
    soil_moisture_pct: float,
    soil_type: str,
    growth_stage: str,
    location: str = "Thanjavur",
    manual_temp: float | None = None,
    manual_rain: float | None = None,
) -> dict[str, Any]:
    """Compute FAO-56 inspired Smart Irrigation Schedule using live weather + soil moisture."""
    weather = fetch_weather(location)
    if weather["available"] and weather["current"]:
        temp_c = float(weather["current"]["temperature_c"])
        humidity = float(weather["current"]["humidity_pct"])
        next_24h_rain = float(weather["forecast"][0]["rain_mm"] or 0.0) if weather["forecast"] else 0.0
    else:
        temp_c = manual_temp if manual_temp is not None else 30.0
        humidity = 65.0
        next_24h_rain = manual_rain if manual_rain is not None else 0.0

    agro = CROP_AGRONOMY.get(crop_slug.lower(), CROP_AGRONOMY["rice"])
    kc = agro["kc"].get(growth_stage, 0.95)
    # Blaney-Criddle / Hargreaves simplified ET0 approximation (mm/day)
    et0 = max(2.0, round(0.18 * temp_c * (1.0 - humidity / 220.0), 2))
    etc = round(et0 * kc, 2)

    soil_threshold = {"Sandy Loam": 45.0, "Red Loam": 40.0, "Alluvial / Loam": 38.0, "Black Cotton": 35.0, "Clay": 32.0}.get(soil_type, 38.0)

    ml_irr = predict_irrigation_ml(soil_moisture_pct, soil_threshold, temp_c, humidity, next_24h_rain, etc)
    status = ml_irr["status"]

    if status == "skip":
        decision_en = "Skip Irrigation Today — Significant Rain Forecast"
        decision_ta = "இன்று பாசனம் தேவையில்லை — மழை வாய்ப்பு உள்ளது"
        depth_mm = 0.0
        next_days = 2
    elif status == "irrigate":
        deficit_factor = max(0.5, (soil_threshold - soil_moisture_pct) / 20.0)
        depth_mm = round(max(12.0, min(48.0, etc * 3.5 * deficit_factor)), 1)
        decision_en = f"Irrigate Today (~{depth_mm} mm / {round(depth_mm * 10000 / 1000, 0):.0f} m³/ha)"
        decision_ta = f"இன்று நீர் பாய்ச்சவும் (~{depth_mm} மி.மீ)"
        next_days = 3 if soil_type == "Sandy Loam" else 4
    else:
        depth_mm = 0.0
        decision_en = "Moisture Optimal — Monitor and Irrigate in 2–3 Days"
        decision_ta = "மண் ஈரப்பதம் போதுமானது — 2–3 நாட்களுக்குப் பின் பாய்ச்சவும்"
        next_days = 2

    return {
        "status": status,
        "decision_en": decision_en,
        "decision_ta": decision_ta,
        "confidence_pct": ml_irr["confidence_pct"],
        "model_accuracy_pct": ml_irr["model_accuracy_pct"],
        "et0_mm_day": et0,
        "etc_mm_day": etc,
        "recommended_depth_mm": depth_mm,
        "next_irrigation_days": next_days,
        "weather_used": {"location": weather["location"]["name"], "temp_c": temp_c, "humidity_pct": humidity, "rain_24h_mm": next_24h_rain, "live": weather["available"]},
    }


def predict_early_disease_risk(crop_slug: str, location: str = "Thanjavur", growth_stage: str = "Vegetative") -> dict[str, Any]:
    """Forecast 5-day early disease outbreak risk using Open-Meteo + GradientBoosting ML model."""
    weather = fetch_weather(location)
    slug = crop_slug.lower()

    daily_outlook = []
    model_acc = 0.0
    if weather["available"] and weather["forecast"]:
        curr_rh = float((weather.get("current") or {}).get("humidity_pct") or 72.0)
        for day in weather["forecast"]:
            tmax = float(day.get("temp_max") or 30.0)
            tmin = float(day.get("temp_min") or 22.0)
            rain = float(day.get("rain_mm") or 0.0)
            tavg = (tmax + tmin) / 2.0
            hum_proxy = min(98.0, curr_rh + (12.0 if rain >= 3.0 else 0.0))

            ml_risk = predict_early_risk_ml(tavg, rain, hum_proxy, slug, growth_stage)
            model_acc = ml_risk["model_accuracy_pct"]
            daily_outlook.append({
                "date": day["date"],
                "temp_range": f"{tmin:.0f}–{tmax:.0f}°C",
                "rain_mm": rain,
                "risk_score": ml_risk["risk_score"],
                "level": ml_risk["level"],
                "confidence_pct": ml_risk["confidence_pct"],
            })

    target_disease_map = {
        "rice": ("Rice Leaf Blast & Bacterial Blight", "நெல் குலை நோய் & பாக்டீரியா கருகல்"),
        "tomato": ("Tomato Early & Late Blight", "தக்காளி இலைக்கருகல்"),
        "potato": ("Potato Late Blight & Wilt", "உருளைக்கிழங்கு தாமத இலைக்கருகல்"),
        "chilli": ("Chilli Leaf Curl Vector & Anthracnose", "மிளகாய் இலை சுருள் & பழ அழுகல்"),
        "cotton": ("Cotton Bacterial Blight & Leaf Curl", "பருத்தி பாக்டீரியா கருகல் & சுருள்"),
        "wheat": ("Wheat Leaf & Yellow Stripe Rust", "கோதுமை இலை & மஞ்சள் துரு"),
        "maize": ("Maize Northern Leaf Blight & Rust", "மக்காச்சோள இலைக்கருகல் & துரு"),
        "grape": ("Grape Black Rot & Downy Mildew", "திராட்சை கருப்பு அழுகல் & சாம்பல்"),
        "apple": ("Apple Scab & Cedar Rust", "ஆப்பிள் சொறி & துரு நோய்"),
        "banana": ("Banana Sigatoka & Panama Wilt", "வாழை சிகடோகா & பனாமா வாடல்"),
        "groundnut": ("Groundnut Tikka Spot & Rust", "நிலக்கடலை டிக்கா & துரு நோய்"),
    }
    d_en, d_ta = target_disease_map.get(slug, ("Fungal & Vector Stress", "பூஞ்சை & பூச்சி ஆபத்து"))
    peak_risk = max((d["risk_score"] for d in daily_outlook), default=35)
    overall_level = "High" if peak_risk >= 65 else ("Moderate" if peak_risk >= 42 else "Low")

    return {
        "weather_available": weather["available"],
        "location": weather["location"]["name"],
        "target_disease_en": d_en,
        "target_disease_ta": d_ta,
        "peak_risk_pct": peak_risk,
        "overall_level": overall_level,
        "model_accuracy_pct": model_acc,
        "daily_outlook": daily_outlook,
    }


def analyze_water_quality(ph: float, tds_ppm: float, ec_ds_m: float, hardness_ppm: float, chloride_ppm: float) -> dict[str, Any]:
    """Evaluate irrigation water suitability using RandomForestClassifier + FAO thresholds."""
    ml_wq = predict_water_quality_ml(ph, tds_ppm, ec_ds_m, hardness_ppm, chloride_ppm)
    issues_en, issues_ta = [], []

    if ph < 6.0 or ph > 8.4:
        issues_en.append(f"Water pH ({ph:.1f}) is outside the optimal 6.5–8.0 irrigation range.")
        issues_ta.append(f"நீரின் pH ({ph:.1f}) உகந்த 6.5–8.0 அளவுக்கு வெளியே உள்ளது.")
    if ec_ds_m > 3.0 or tds_ppm > 2000:
        issues_en.append(f"High salinity (EC {ec_ds_m:.2f} dS/m, TDS {tds_ppm:.0f} ppm) poses severe root osmotic stress.")
        issues_ta.append(f"அதிக உப்புத்தன்மை (EC {ec_ds_m:.2f}, TDS {tds_ppm:.0f} ppm) வேர் வளர்ச்சியைப் பாதிக்கும்.")
    elif ec_ds_m > 0.75 or tds_ppm > 500:
        issues_en.append(f"Moderate salinity (EC {ec_ds_m:.2f} dS/m). Use salt-tolerant crops or leaching irrigation.")
        issues_ta.append(f"மிதமான உப்புத்தன்மை (EC {ec_ds_m:.2f}). உப்பு தாங்கும் பயிர்களைத் தேர்வு செய்க.")
    if chloride_ppm > 140:
        issues_en.append(f"Elevated chloride ({chloride_ppm:.0f} ppm) can cause leaf-margin burn in sensitive crops like Grape/Chilli.")
        issues_ta.append(f"அதிக குளோரைடு ({chloride_ppm:.0f} ppm) திராட்சை/மிளகாய் இலை ஓரங்களைக் கருக்கலாம்.")
    if hardness_ppm > 300:
        issues_en.append(f"Hard water ({hardness_ppm:.0f} ppm) may clog drip emitters; flush drip lines periodically with weak acid.")
        issues_ta.append(f"கடின நீர் ({hardness_ppm:.0f} ppm) சொட்டுநீர் குழாய்களை அடைக்கலாம்; அவ்வப்போது சுத்தம் செய்யவும்.")

    grade = ml_wq["grade"]
    grade_meta = {
        "Severe Restriction": ("கடுமையான கட்டுப்பாடு (அதிக உப்பு)", "danger"),
        "Moderate Restriction": ("மிதமான கட்டுப்பாடு", "warning"),
        "Safe for All Crops": ("அனைத்துப் பயிர்களுக்கும் பாதுகாப்பானது", "success"),
    }
    grade_ta, badge = grade_meta.get(grade, (grade, "info"))

    if not issues_en:
        issues_en.append("Water quality is well within safe FAO irrigation guidelines.")
        issues_ta.append("பாசன நீர் FAO தரநிலைப்படி மிகவும் பாதுகாப்பாக உள்ளது.")

    return {
        "grade": grade,
        "grade_ta": grade_ta,
        "badge": badge,
        "confidence_pct": ml_wq["confidence_pct"],
        "model_accuracy_pct": ml_wq["model_accuracy_pct"],
        "issues_en": issues_en,
        "issues_ta": issues_ta,
    }


def predict_growth_and_harvest(crop_slug: str, sowing_date_str: str, avg_temp_c: float = 28.0) -> dict[str, Any]:
    """Estimate crop growth stage and harvest window from sowing date & Growing Degree Days."""
    agro = CROP_AGRONOMY.get(crop_slug.lower(), CROP_AGRONOMY["rice"])
    try:
        sow_dt = datetime.strptime(sowing_date_str, "%Y-%m-%d").date()
    except Exception:
        sow_dt = date.today() - timedelta(days=30)

    days_elapsed = max(0, (date.today() - sow_dt).days)
    duration = agro["duration_days"]
    gdd_daily = max(1.0, avg_temp_c - agro["base_temp"])
    # Adjust total duration slightly for thermal speed relative to 18 GDD/day reference
    thermal_factor = max(0.85, min(1.15, 18.0 / gdd_daily))
    adjusted_duration = int(round(duration * thermal_factor))

    progress_pct = min(100, round((days_elapsed / max(1, adjusted_duration)) * 100))
    if progress_pct < 20:
        stage_en, stage_ta = "Initial / Establishment", "ஆரம்ப / நாற்றுப் பருவம்"
    elif progress_pct < 55:
        stage_en, stage_ta = "Vegetative Growth", "வளர்ச்சிப் பருவம்"
    elif progress_pct < 85:
        stage_en, stage_ta = "Flowering & Yield Formation", "பூக்கும் & மணி/காய் பிடிப்பு"
    elif progress_pct < 100:
        stage_en, stage_ta = "Ripening / Pre-Harvest", "முதிர்ச்சி / அறுவடைக்குத் தயார்"
    else:
        stage_en, stage_ta = "Harvest Ready", "அறுவடை பருவம்"

    est_harvest = sow_dt + timedelta(days=adjusted_duration)
    days_remaining = max(0, (est_harvest - date.today()).days)

    return {
        "sowing_date": sow_dt.isoformat(),
        "days_elapsed": days_elapsed,
        "estimated_duration_days": adjusted_duration,
        "progress_pct": progress_pct,
        "stage_en": stage_en,
        "stage_ta": stage_ta,
        "estimated_harvest_date": est_harvest.isoformat(),
        "harvest_window": f"{(est_harvest - timedelta(days=5)).isoformat()} to {(est_harvest + timedelta(days=5)).isoformat()}",
        "days_remaining": days_remaining,
    }


def estimate_cost_profit_and_market(
    crop_slug: str,
    area_acres: float,
    expected_yield_t_ha: float,
    seed_cost: float,
    fertilizer_cost: float,
    labor_cost: float,
    irrigation_cost: float,
    other_cost: float,
    selling_price_quintal: float | None = None,
) -> dict[str, Any]:
    """Calculate total farming cost, expected market revenue, net profit & break-even price."""
    agro = CROP_AGRONOMY.get(crop_slug.lower(), CROP_AGRONOMY["rice"])
    area_ha = area_acres * 0.404686
    total_yield_tonnes = round(expected_yield_t_ha * area_ha, 2)
    total_quintals = round(total_yield_tonnes * 10.0, 2)

    price_q = selling_price_quintal if (selling_price_quintal and selling_price_quintal > 0) else float(agro["msp_quintal"])
    total_cost = round(seed_cost + fertilizer_cost + labor_cost + irrigation_cost + other_cost, 2)
    gross_revenue = round(total_quintals * price_q, 2)
    net_profit = round(gross_revenue - total_cost, 2)
    roi_pct = round((net_profit / total_cost) * 100.0, 1) if total_cost > 0 else 0.0
    breakeven_q = round(total_cost / total_quintals, 2) if total_quintals > 0 else 0.0

    return {
        "area_acres": area_acres,
        "total_quintals": total_quintals,
        "price_per_quintal": price_q,
        "reference_msp": agro["msp_quintal"],
        "market_range": agro["market_range"],
        "total_cost": total_cost,
        "gross_revenue": gross_revenue,
        "net_profit": net_profit,
        "roi_pct": roi_pct,
        "breakeven_per_quintal": breakeven_q,
    }


def recommend_crops_by_location(location: str, soil_type: str, water_level: str, n: float, p: float, k: float, ph: float) -> dict[str, Any]:
    """Combine live Open-Meteo location climate with the trained Crop Recommendation ML model."""
    weather = fetch_weather(location)
    if weather["available"] and weather["current"]:
        temp = float(weather["current"]["temperature_c"])
        hum = float(weather["current"]["humidity_pct"])
        forecast_rain = sum(float(d.get("rain_mm") or 0.0) for d in weather["forecast"])
        # Approximate monthly seasonal rainfall index from water availability + forecast rain
        base_rain = {"High (Canal/Abundant)": 185.0, "Moderate (Borewell/Drip)": 95.0, "Low (Rainfed/Dryland)": 55.0}.get(water_level, 95.0)
        rain_val = base_rain + min(45.0, forecast_rain)
    else:
        temp, hum, rain_val = 28.0, 70.0, 100.0

    ml_res = predict_crop_recommendations(n, p, k, temp, hum, ph, rain_val)
    return {
        "location": weather["location"],
        "live_weather": weather["available"],
        "climate_used": {"temp_c": temp, "humidity_pct": hum, "effective_rain_mm": round(rain_val, 1), "soil_type": soil_type},
        **ml_res,
    }
