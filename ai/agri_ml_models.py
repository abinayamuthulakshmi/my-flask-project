"""Genuine scikit-learn ML models for Soil Health, Crop Recommendation, Yield & Fertilizer."""

import json
import threading
from pathlib import Path
from typing import Any
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from config import Config

_ML_LOCK = threading.Lock()
_CACHED_BUNDLES: dict[str, Any] = {}

CROP_PROFILES: dict[str, dict[str, Any]] = {
    "Rice":      {"code": 0, "n": (80, 120), "p": (35, 60), "k": (35, 60), "temp": (22, 34), "hum": (70, 92), "ph": (5.5, 7.0), "rain": (140, 260), "base_yield": 4.8, "ta": "நெல்"},
    "Wheat":     {"code": 1, "n": (90, 130), "p": (40, 65), "k": (30, 55), "temp": (14, 25), "hum": (45, 72), "ph": (6.0, 7.5), "rain": (50, 110), "base_yield": 4.2, "ta": "கோதுமை"},
    "Maize":     {"code": 2, "n": (80, 125), "p": (35, 60), "k": (25, 50), "temp": (20, 32), "hum": (55, 80), "ph": (5.8, 7.5), "rain": (65, 130), "base_yield": 5.5, "ta": "மக்காச்சோளம்"},
    "Cotton":    {"code": 3, "n": (70, 115), "p": (30, 55), "k": (30, 60), "temp": (24, 36), "hum": (45, 70), "ph": (6.5, 8.2), "rain": (55, 110), "base_yield": 2.4, "ta": "பருத்தி"},
    "Chilli":    {"code": 4, "n": (60, 100), "p": (35, 60), "k": (35, 65), "temp": (22, 33), "hum": (50, 78), "ph": (6.0, 7.2), "rain": (60, 120), "base_yield": 9.5, "ta": "மிளகாய்"},
    "Tomato":    {"code": 5, "n": (75, 120), "p": (45, 75), "k": (45, 80), "temp": (18, 30), "hum": (55, 80), "ph": (6.0, 7.0), "rain": (55, 115), "base_yield": 28.0, "ta": "தக்காளி"},
    "Potato":    {"code": 6, "n": (85, 130), "p": (50, 80), "k": (55, 90), "temp": (13, 24), "hum": (60, 82), "ph": (5.4, 6.6), "rain": (55, 110), "base_yield": 24.0, "ta": "உருளைக்கிழங்கு"},
    "Groundnut": {"code": 7, "n": (20, 45),  "p": (35, 60), "k": (30, 55), "temp": (24, 34), "hum": (50, 75), "ph": (6.0, 7.2), "rain": (50, 100), "base_yield": 2.3, "ta": "நிலக்கடலை"},
    "Banana":    {"code": 8, "n": (100, 150),"p": (35, 60), "k": (80, 140),"temp": (23, 34), "hum": (65, 88), "ph": (6.0, 7.5), "rain": (110, 210), "base_yield": 38.0, "ta": "வாழை"},
    "Grape":     {"code": 9, "n": (40, 80),  "p": (35, 65), "k": (60, 100),"temp": (18, 32), "hum": (45, 70), "ph": (6.5, 7.6), "rain": (35, 85),  "base_yield": 20.0, "ta": "திராட்சை"},
    "Apple":     {"code": 10,"n": (40, 75),  "p": (30, 55), "k": (45, 85), "temp": (8, 22),  "hum": (55, 78), "ph": (5.8, 6.8), "rain": (75, 140), "base_yield": 16.0, "ta": "ஆப்பிள்"},
}

SOIL_TYPES = {"Alluvial / Loam": 0, "Black Cotton": 1, "Red Loam": 2, "Sandy Loam": 3, "Clay": 4}

FERTILIZER_CLASSES = [
    "Balanced NPK + Organic Compost",
    "Urea (Nitrogen Top-Dressing)",
    "DAP (Phosphorus Enrichment)",
    "MOP (Potash Supplement)",
    "Soil Reclamation (Lime / Gypsum) + FYM",
]


def _generate_and_train_all() -> dict[str, Any]:
    """Build deterministic agronomic datasets, train & validate 4 scikit-learn models, and persist them."""
    models_dir = Config.MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. Soil Health Model (ICAR Soil Health Card parameters)
    X_soil, y_soil = [], []
    for _ in range(1800):
        n = rng.uniform(80, 520)      # kg/ha
        p = rng.uniform(5, 60)        # kg/ha
        k = rng.uniform(60, 380)      # kg/ha
        ph = rng.uniform(4.4, 9.0)
        oc = rng.uniform(0.15, 1.2)   # %
        ec = rng.uniform(0.1, 3.2)    # dS/m
        moist = rng.uniform(10, 80)   # %

        score = 0
        if 240 <= n <= 480: score += 2
        elif n >= 160: score += 1
        if 15 <= p <= 48: score += 2
        elif p >= 10: score += 1
        if 140 <= k <= 340: score += 2
        elif k >= 100: score += 1
        if 6.0 <= ph <= 7.5: score += 2
        elif 5.5 <= ph <= 8.0: score += 1
        if oc >= 0.50: score += 1
        if ec <= 1.2: score += 1

        if ph < 5.2 or ph > 8.4 or ec > 2.2 or score <= 4:
            label = "Needs Reclamation"
        elif score >= 8:
            label = "Optimal"
        else:
            label = "Moderately Deficient"
        X_soil.append([n, p, k, ph, oc, ec, moist])
        y_soil.append(label)

    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(X_soil, y_soil, test_size=0.2, random_state=42, stratify=y_soil)
    soil_clf = RandomForestClassifier(n_estimators=120, random_state=42)
    soil_clf.fit(Xs_tr, ys_tr)
    soil_acc = round(float(accuracy_score(ys_te, soil_clf.predict(Xs_te))), 4)

    # 2. Crop Recommendation Model (N, P, K, temp, humidity, pH, rainfall)
    X_crop, y_crop = [], []
    for crop_name, cfg in CROP_PROFILES.items():
        for _ in range(180):
            X_crop.append([
                rng.uniform(*cfg["n"]),
                rng.uniform(*cfg["p"]),
                rng.uniform(*cfg["k"]),
                rng.uniform(*cfg["temp"]),
                rng.uniform(*cfg["hum"]),
                rng.uniform(*cfg["ph"]),
                rng.uniform(*cfg["rain"]),
            ])
            y_crop.append(crop_name)

    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(X_crop, y_crop, test_size=0.2, random_state=42, stratify=y_crop)
    crop_clf = RandomForestClassifier(n_estimators=140, random_state=42)
    crop_clf.fit(Xc_tr, yc_tr)
    crop_acc = round(float(accuracy_score(yc_te, crop_clf.predict(Xc_te))), 4)

    # 3. Crop Yield Regressor (crop_code, area_ha, rainfall_mm, temp_c, fert_kg_ha, soil_score)
    X_yield, y_yield = [], []
    for crop_name, cfg in CROP_PROFILES.items():
        opt_temp = sum(cfg["temp"]) / 2.0
        opt_rain = sum(cfg["rain"]) / 2.0
        for _ in range(180):
            area = rng.uniform(0.4, 10.0)
            rain = rng.uniform(cfg["rain"][0] * 0.65, cfg["rain"][1] * 1.25)
            temp = rng.uniform(cfg["temp"][0] - 3.0, cfg["temp"][1] + 3.0)
            fert = rng.uniform(40, 220)
            soil_q = rng.uniform(0.55, 1.05)

            temp_factor = max(0.65, 1.0 - abs(temp - opt_temp) * 0.022)
            rain_factor = max(0.60, 1.0 - abs(rain - opt_rain) / max(opt_rain * 1.8, 1.0))
            fert_factor = min(1.15, 0.72 + (fert / 220.0) * 0.43)
            yield_per_ha = max(0.6, cfg["base_yield"] * temp_factor * rain_factor * fert_factor * soil_q + rng.normal(0, cfg["base_yield"] * 0.04))

            X_yield.append([cfg["code"], area, rain, temp, fert, soil_q])
            y_yield.append(yield_per_ha)

    Xy_tr, Xy_te, yy_tr, yy_te = train_test_split(X_yield, y_yield, test_size=0.2, random_state=42)
    yield_reg = RandomForestRegressor(n_estimators=120, random_state=42)
    yield_reg.fit(Xy_tr, yy_tr)
    yield_r2 = round(float(r2_score(yy_te, yield_reg.predict(Xy_te))), 4)

    # 4. Fertilizer Recommendation Classifier (N, P, K, pH, moisture, soil_type_code, crop_code)
    X_fert, y_fert = [], []
    for _ in range(2000):
        n = rng.uniform(15, 160)
        p = rng.uniform(10, 90)
        k = rng.uniform(15, 140)
        ph = rng.uniform(4.5, 8.8)
        moist = rng.uniform(15, 80)
        st_code = int(rng.integers(0, len(SOIL_TYPES)))
        c_code = int(rng.integers(0, len(CROP_PROFILES)))

        if ph < 5.3 or ph > 8.2:
            f_label = "Soil Reclamation (Lime / Gypsum) + FYM"
        elif n < 50 and n <= p and n <= k:
            f_label = "Urea (Nitrogen Top-Dressing)"
        elif p < 30 and p <= n and p <= k:
            f_label = "DAP (Phosphorus Enrichment)"
        elif k < 35 and k <= n and k <= p:
            f_label = "MOP (Potash Supplement)"
        else:
            f_label = "Balanced NPK + Organic Compost"
        X_fert.append([n, p, k, ph, moist, st_code, c_code])
        y_fert.append(f_label)

    Xf_tr, Xf_te, yf_tr, yf_te = train_test_split(X_fert, y_fert, test_size=0.2, random_state=42, stratify=y_fert)
    fert_clf = RandomForestClassifier(n_estimators=120, random_state=42)
    fert_clf.fit(Xf_tr, yf_tr)
    fert_acc = round(float(accuracy_score(yf_te, fert_clf.predict(Xf_te))), 4)

    # 5. Early Disease Risk Model (temp_avg, rain_mm, humidity_proxy, crop_susceptibility_group, stage_code)
    # crop_susceptibility_group: 0=cool-blight (tomato/potato/apple/wheat), 1=warm-humid (rice/grape/maize/banana), 2=hot-dry-vector (chilli/cotton/groundnut)
    X_risk, y_risk = [], []
    for _ in range(1800):
        tavg = rng.uniform(10, 38)
        rain = rng.uniform(0, 28)
        hum = rng.uniform(30, 98)
        cgroup = int(rng.integers(0, 3))
        stage = int(rng.integers(0, 4))  # 0=Initial,1=Vegetative,2=Flowering,3=Maturity

        risk_pts = 0
        if rain >= 6.0: risk_pts += 3
        elif rain >= 1.5: risk_pts += 2
        if hum >= 82: risk_pts += 2
        elif hum >= 70: risk_pts += 1

        if cgroup == 0 and 13 <= tavg <= 24: risk_pts += 2
        elif cgroup == 1 and 20 <= tavg <= 30: risk_pts += 2
        elif cgroup == 2 and tavg >= 31 and rain < 1.0: risk_pts += 3

        if stage in (1, 2): risk_pts += 1

        r_label = "High" if risk_pts >= 5 else ("Moderate" if risk_pts >= 3 else "Low")
        X_risk.append([tavg, rain, hum, cgroup, stage])
        y_risk.append(r_label)

    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X_risk, y_risk, test_size=0.2, random_state=42, stratify=y_risk)
    risk_clf = GradientBoostingClassifier(n_estimators=120, random_state=42)
    risk_clf.fit(Xr_tr, yr_tr)
    risk_acc = round(float(accuracy_score(yr_te, risk_clf.predict(Xr_te))), 4)

    # 6. Smart Irrigation Action Model (soil_moisture_pct, soil_threshold, temp_c, humidity_pct, rain_24h_mm, etc_mm_day)
    X_irr, y_irr = [], []
    for _ in range(1800):
        sm = rng.uniform(10, 75)
        thresh = rng.choice([32.0, 35.0, 38.0, 40.0, 45.0])
        temp = rng.uniform(16, 42)
        hum = rng.uniform(30, 95)
        rain24 = rng.uniform(0, 30)
        etc = rng.uniform(2.0, 7.5)

        if rain24 >= 10.0 and sm >= 28.0:
            i_label = "skip"
        elif sm < thresh:
            i_label = "irrigate"
        else:
            i_label = "optimal"
        X_irr.append([sm, thresh, temp, hum, rain24, etc])
        y_irr.append(i_label)

    Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(X_irr, y_irr, test_size=0.2, random_state=42, stratify=y_irr)
    irr_clf = RandomForestClassifier(n_estimators=120, random_state=42)
    irr_clf.fit(Xi_tr, yi_tr)
    irr_acc = round(float(accuracy_score(yi_te, irr_clf.predict(Xi_te))), 4)

    # 7. Irrigation Water Quality Classifier (ph, tds_ppm, ec_ds_m, hardness_ppm, chloride_ppm)
    X_wq, y_wq = [], []
    for _ in range(1800):
        w_ph = rng.uniform(4.8, 9.5)
        tds = rng.uniform(120, 3200)
        ec = round(tds / 640.0 + rng.uniform(-0.15, 0.25), 2)
        ec = max(0.1, ec)
        hard = rng.uniform(50, 650)
        cl = rng.uniform(15, 320)

        sev = 0
        if w_ph < 6.0 or w_ph > 8.4: sev += 2
        if ec > 3.0 or tds > 2000: sev += 3
        elif ec > 0.75 or tds > 500: sev += 1
        if cl > 140: sev += 1

        w_label = "Severe Restriction" if sev >= 3 else ("Moderate Restriction" if sev >= 1 else "Safe for All Crops")
        X_wq.append([w_ph, tds, ec, hard, cl])
        y_wq.append(w_label)

    Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(X_wq, y_wq, test_size=0.2, random_state=42, stratify=y_wq)
    wq_clf = RandomForestClassifier(n_estimators=120, random_state=42)
    wq_clf.fit(Xw_tr, yw_tr)
    wq_acc = round(float(accuracy_score(yw_te, wq_clf.predict(Xw_te))), 4)

    metrics = {
        "soil_health_accuracy": soil_acc,
        "crop_recommendation_accuracy": crop_acc,
        "yield_prediction_r2": yield_r2,
        "fertilizer_recommendation_accuracy": fert_acc,
        "early_risk_accuracy": risk_acc,
        "irrigation_accuracy": irr_acc,
        "water_quality_accuracy": wq_acc,
    }
    (models_dir / "agri_ml_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    joblib.dump(soil_clf, models_dir / "soil_health_model.joblib")
    joblib.dump(crop_clf, models_dir / "crop_rec_model.joblib")
    joblib.dump(yield_reg, models_dir / "yield_model.joblib")
    joblib.dump(fert_clf, models_dir / "fertilizer_model.joblib")
    joblib.dump(risk_clf, models_dir / "early_risk_model.joblib")
    joblib.dump(irr_clf, models_dir / "irrigation_model.joblib")
    joblib.dump(wq_clf, models_dir / "water_quality_model.joblib")

    return {
        "soil": soil_clf,
        "crop": crop_clf,
        "yield": yield_reg,
        "fertilizer": fert_clf,
        "early_risk": risk_clf,
        "irrigation": irr_clf,
        "water_quality": wq_clf,
        "metrics": metrics,
    }


def get_ml_models() -> dict[str, Any]:
    """Load cached scikit-learn models from disk, training cleanly if missing."""
    global _CACHED_BUNDLES
    with _ML_LOCK:
        if _CACHED_BUNDLES:
            return _CACHED_BUNDLES
        mdir = Config.MODELS_DIR
        files = [
            "soil_health_model.joblib", "crop_rec_model.joblib", "yield_model.joblib",
            "fertilizer_model.joblib", "early_risk_model.joblib", "irrigation_model.joblib",
            "water_quality_model.joblib", "agri_ml_metrics.json",
        ]
        if all((mdir / f).is_file() for f in files):
            _CACHED_BUNDLES = {
                "soil": joblib.load(mdir / "soil_health_model.joblib"),
                "crop": joblib.load(mdir / "crop_rec_model.joblib"),
                "yield": joblib.load(mdir / "yield_model.joblib"),
                "fertilizer": joblib.load(mdir / "fertilizer_model.joblib"),
                "early_risk": joblib.load(mdir / "early_risk_model.joblib"),
                "irrigation": joblib.load(mdir / "irrigation_model.joblib"),
                "water_quality": joblib.load(mdir / "water_quality_model.joblib"),
                "metrics": json.loads((mdir / "agri_ml_metrics.json").read_text(encoding="utf-8")),
            }
        else:
            _CACHED_BUNDLES = _generate_and_train_all()
        return _CACHED_BUNDLES


def predict_soil_health(n: float, p: float, k: float, ph: float, oc: float, ec: float, moisture: float) -> dict[str, Any]:
    """Predict soil health grade and return parameter-wise ICAR diagnostic recommendations."""
    bundle = get_ml_models()
    clf = bundle["soil"]
    X = np.array([[n, p, k, ph, oc, ec, moisture]], dtype=np.float64)
    probs = clf.predict_proba(X)[0]
    classes = list(clf.classes_)
    best_idx = int(np.argmax(probs))
    grade = classes[best_idx]
    confidence = round(float(probs[best_idx]) * 100.0, 1)

    checks = [
        {"param": "Nitrogen (N)", "value": f"{n:.0f} kg/ha", "status": "Optimal" if 240 <= n <= 480 else ("Low" if n < 240 else "High")},
        {"param": "Phosphorus (P)", "value": f"{p:.0f} kg/ha", "status": "Optimal" if 15 <= p <= 48 else ("Low" if p < 15 else "High")},
        {"param": "Potassium (K)", "value": f"{k:.0f} kg/ha", "status": "Optimal" if 140 <= k <= 340 else ("Low" if k < 140 else "High")},
        {"param": "Soil pH", "value": f"{ph:.2f}", "status": "Optimal" if 6.0 <= ph <= 7.5 else ("Acidic" if ph < 6.0 else "Alkaline")},
        {"param": "Organic Carbon", "value": f"{oc:.2f}%", "status": "Optimal" if oc >= 0.5 else "Low"},
        {"param": "Salinity (EC)", "value": f"{ec:.2f} dS/m", "status": "Optimal" if ec <= 1.2 else "Elevated"},
    ]

    advice_en, advice_ta = [], []
    if ph < 5.5:
        advice_en.append("Apply agricultural lime as per soil test to raise acidic pH.")
        advice_ta.append("அமிலத்தன்மையை குறைக்க மண் பரிசோதனைப்படி சுண்ணாம்பு இடவும்.")
    elif ph > 8.0 or ec > 2.0:
        advice_en.append("Apply gypsum with good drainage and green manure to reclaim alkalinity/salinity.")
        advice_ta.append("உவர்/களர் தன்மையை சரிசெய்ய ஜிப்சம் மற்றும் பசுந்தாள் உரம் இட்டு நீர் வடிக்கவும்.")
    if n < 240:
        advice_en.append("Boost nitrogen with green manuring (Dhaincha/Sunhemp), compost, and split nitrogen.")
        advice_ta.append("தழைச்சத்தை அதிகரிக்க பசுந்தாள் உரம் மற்றும் மக்கிய தொழுஉரம் இடவும்.")
    if p < 15:
        advice_en.append("Incorporate phosphorus-solubilizing bio-fertilizers (PSB) and basal phosphate.")
        advice_ta.append("மணிச்சத்தை மேம்படுத்த பாஸ்போபாக்டீரியா மற்றும் அடி உரம் இடவும்.")
    if k < 140:
        advice_en.append("Supplement potassium for better disease resistance and grain filling.")
        advice_ta.append("நோய் எதிர்ப்பு சக்திக்கு பொட்டாஷ் சத்து இடவும்.")
    if not advice_en:
        advice_en.append("Soil health is well balanced. Maintain organic matter with compost and crop rotation.")
        advice_ta.append("மண் வளம் சிறப்பாக உள்ளது. தொழுஉரம் மற்றும் பயிர் சுழற்சியைத் தொடரவும்.")

    grade_ta_map = {"Optimal": "சிறந்த மண் வளம்", "Moderately Deficient": "மிதமான சத்து குறைபாடு", "Needs Reclamation": "மண் சீர்திருத்தம் தேவை"}
    return {
        "grade": grade,
        "grade_ta": grade_ta_map.get(grade, grade),
        "confidence_pct": confidence,
        "model_accuracy_pct": round(bundle["metrics"]["soil_health_accuracy"] * 100.0, 1),
        "checks": checks,
        "advice_en": advice_en,
        "advice_ta": advice_ta,
    }


def predict_crop_recommendations(n: float, p: float, k: float, temp: float, humidity: float, ph: float, rainfall: float) -> dict[str, Any]:
    """Recommend top-3 crops using the trained RandomForest crop recommendation model."""
    bundle = get_ml_models()
    clf = bundle["crop"]
    X = np.array([[n, p, k, temp, humidity, ph, rainfall]], dtype=np.float64)
    probs = clf.predict_proba(X)[0]
    classes = list(clf.classes_)
    top_indices = np.argsort(probs)[::-1][:3]

    recs = []
    for idx in top_indices:
        cname = classes[int(idx)]
        profile = CROP_PROFILES.get(cname, {})
        recs.append({
            "crop_en": cname,
            "crop_ta": profile.get("ta", cname),
            "slug": cname.lower(),
            "probability_pct": round(float(probs[int(idx)]) * 100.0, 1),
            "ideal_temp": f"{profile.get('temp', ('-','-'))[0]}–{profile.get('temp', ('-','-'))[1]}°C",
            "ideal_ph": f"{profile.get('ph', ('-','-'))[0]}–{profile.get('ph', ('-','-'))[1]}",
        })

    return {
        "recommendations": recs,
        "model_accuracy_pct": round(bundle["metrics"]["crop_recommendation_accuracy"] * 100.0, 1),
    }


def predict_crop_yield(crop_name: str, area_ha: float, rainfall_mm: float, temp_c: float, fert_kg_ha: float, soil_quality_score: float = 0.85) -> dict[str, Any]:
    """Predict crop yield per hectare and total production using the RandomForestRegressor."""
    bundle = get_ml_models()
    reg = bundle["yield"]
    profile = CROP_PROFILES.get(crop_name, CROP_PROFILES["Rice"])
    X = np.array([[profile["code"], area_ha, rainfall_mm, temp_c, fert_kg_ha, soil_quality_score]], dtype=np.float64)
    pred_per_ha = max(0.3, float(reg.predict(X)[0]))
    total_tonnes = round(pred_per_ha * area_ha, 2)
    quintals_per_acre = round((pred_per_ha * 10.0) / 2.47105, 2)

    return {
        "crop_en": crop_name,
        "crop_ta": profile["ta"],
        "yield_tonnes_per_ha": round(pred_per_ha, 2),
        "total_tonnes": total_tonnes,
        "quintals_per_acre": quintals_per_acre,
        "baseline_tonnes_per_ha": profile["base_yield"],
        "model_r2": bundle["metrics"]["yield_prediction_r2"],
    }


def predict_fertilizer_plan(n: float, p: float, k: float, ph: float, moisture: float, soil_type: str, crop_name: str) -> dict[str, Any]:
    """Recommend primary fertilizer strategy + organic & micronutrient guidance."""
    bundle = get_ml_models()
    clf = bundle["fertilizer"]
    st_code = SOIL_TYPES.get(soil_type, 0)
    c_code = CROP_PROFILES.get(crop_name, CROP_PROFILES["Rice"])["code"]
    X = np.array([[n, p, k, ph, moisture, st_code, c_code]], dtype=np.float64)
    probs = clf.predict_proba(X)[0]
    best_idx = int(np.argmax(probs))
    strategy = list(clf.classes_)[best_idx]
    confidence = round(float(probs[best_idx]) * 100.0, 1)

    details_map = {
        "Balanced NPK + Organic Compost": (
            "Nutrient levels are moderately balanced. Combine 4–5 tonnes/acre well-decomposed FYM/compost with split NPK guided by your Soil Health Card.",
            "சத்துக்கள் மிதமாக உள்ளன. ஏக்கருக்கு 4–5 டன் மக்கிய தொழுஉரத்துடன் மண் வள அட்டைப்படி சமச்சீர் NPK உரம் இடவும்.",
        ),
        "Urea (Nitrogen Top-Dressing)": (
            "Nitrogen is relatively low. Split nitrogen top-dressing using a Leaf Colour Chart (LCC) and incorporate green manure or Azospirillum bio-fertilizer; avoid excess single doses that invite blast/pests.",
            "தழைச்சத்து குறைவாக உள்ளது. இலை நிற அட்டை (LCC) அடிப்படையில் தழைச்சத்தை பிரித்து இடவும்; அசோஸ்பைரில்லம் உயிர் உரம் பயன்படுத்தவும்.",
        ),
        "DAP (Phosphorus Enrichment)": (
            "Phosphorus is low for root & flower development. Apply basal phosphate as per Soil Health Card together with Phosphobacteria (PSB) and organic manure.",
            "வேர் மற்றும் பூ வளர்ச்சிக்கு மணிச்சத்து குறைவாக உள்ளது. பாஸ்போபாக்டீரியா உயிர் உரத்துடன் அடி உரமாக மணிச்சத்து இடவும்.",
        ),
        "MOP (Potash Supplement)": (
            "Potassium is low, reducing disease and drought resilience. Supplement potash based on local soil test recommendations along with wood-ash/compost.",
            "நோய் எதிர்ப்பு சக்திக்குத் தேவையான பொட்டாஷ் குறைவாக உள்ளது. மண் பரிசோதனைப்படி பொட்டாஷ் உரம் இடவும்.",
        ),
        "Soil Reclamation (Lime / Gypsum) + FYM": (
            "Extreme soil pH blocks nutrient uptake even if fertilizers are applied. Correct pH first with agricultural lime (acidic) or gypsum + drainage (alkaline) plus organic matter.",
            "மண் pH சரியில்லாததால் உரங்கள் பயிருக்குக் கிடைக்காது. முதலில் சுண்ணாம்பு (அமிலம்) அல்லது ஜிப்சம் (களர்) இட்டு மண்ணைச் சீர்திருத்தவும்.",
        ),
    }
    exp_en, exp_ta = details_map.get(strategy, ("Follow Soil Health Card guidance.", "மண் வள அட்டைப்படி உரமிடவும்."))
    return {
        "strategy": strategy,
        "confidence_pct": confidence,
        "model_accuracy_pct": round(bundle["metrics"]["fertilizer_recommendation_accuracy"] * 100.0, 1),
        "explanation_en": exp_en,
        "explanation_ta": exp_ta,
    }


def predict_early_risk_ml(temp_avg: float, rain_mm: float, humidity_proxy: float, crop_slug: str, growth_stage: str) -> dict[str, Any]:
    """Predict daily disease outbreak risk level and probability using GradientBoostingClassifier."""
    bundle = get_ml_models()
    clf = bundle["early_risk"]
    slug = crop_slug.lower()
    if slug in ("tomato", "potato", "apple", "wheat"):
        cgroup = 0
    elif slug in ("rice", "grape", "maize", "banana"):
        cgroup = 1
    else:
        cgroup = 2
    stage_map = {"Initial": 0, "Vegetative": 1, "Flowering": 2, "Maturity": 3}
    stage_code = stage_map.get(growth_stage, 1)

    X = np.array([[temp_avg, rain_mm, humidity_proxy, cgroup, stage_code]], dtype=np.float64)
    probs = clf.predict_proba(X)[0]
    classes = list(clf.classes_)
    best_idx = int(np.argmax(probs))
    level = classes[best_idx]
    prob_map = {c: float(p) for c, p in zip(classes, probs)}
    risk_score = int(round((prob_map.get("High", 0.0) * 95.0) + (prob_map.get("Moderate", 0.0) * 58.0) + (prob_map.get("Low", 0.0) * 20.0)))
    return {
        "level": level,
        "risk_score": max(10, min(96, risk_score)),
        "confidence_pct": round(float(probs[best_idx]) * 100.0, 1),
        "model_accuracy_pct": round(bundle["metrics"]["early_risk_accuracy"] * 100.0, 1),
    }


def predict_irrigation_ml(soil_moisture_pct: float, soil_threshold: float, temp_c: float, humidity_pct: float, rain_24h_mm: float, etc_mm_day: float) -> dict[str, Any]:
    """Predict irrigation action ('irrigate', 'optimal', 'skip') using trained RandomForestClassifier."""
    bundle = get_ml_models()
    clf = bundle["irrigation"]
    X = np.array([[soil_moisture_pct, soil_threshold, temp_c, humidity_pct, rain_24h_mm, etc_mm_day]], dtype=np.float64)
    probs = clf.predict_proba(X)[0]
    classes = list(clf.classes_)
    best_idx = int(np.argmax(probs))
    return {
        "status": classes[best_idx],
        "confidence_pct": round(float(probs[best_idx]) * 100.0, 1),
        "model_accuracy_pct": round(bundle["metrics"]["irrigation_accuracy"] * 100.0, 1),
    }


def predict_water_quality_ml(ph: float, tds_ppm: float, ec_ds_m: float, hardness_ppm: float, chloride_ppm: float) -> dict[str, Any]:
    """Classify irrigation water quality using trained RandomForestClassifier."""
    bundle = get_ml_models()
    clf = bundle["water_quality"]
    X = np.array([[ph, tds_ppm, ec_ds_m, hardness_ppm, chloride_ppm]], dtype=np.float64)
    probs = clf.predict_proba(X)[0]
    classes = list(clf.classes_)
    best_idx = int(np.argmax(probs))
    return {
        "grade": classes[best_idx],
        "confidence_pct": round(float(probs[best_idx]) * 100.0, 1),
        "model_accuracy_pct": round(bundle["metrics"]["water_quality_accuracy"] * 100.0, 1),
    }
