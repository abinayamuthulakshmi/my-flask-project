"""Bilingual (English & Tamil) smart farming assistant powered by verified DB guides."""

import re
from database.db import query_all


def _contains_tamil(text: str) -> bool:
    """Return True if the message contains Tamil Unicode characters."""
    return bool(re.search(r"[\u0B80-\u0BFF]", text or ""))


def _match_crop(message_lower: str, crops: list[dict]) -> dict | None:
    """Find a crop mentioned in English, Tamil, or common Tanglish aliases."""
    aliases = {
        "rice": ["rice", "paddy", "nel", "நெல்"],
        "tomato": ["tomato", "thakkali", "தக்காளி"],
        "potato": ["potato", "urulai", "உருளைக்கிழங்கு", "உருளை"],
        "maize": ["maize", "corn", "makkacholam", "மக்காச்சோளம்"],
        "cotton": ["cotton", "paruthi", "பருத்தி"],
        "chilli": ["chilli", "chili", "pepper", "milagai", "மிளகாய்"],
        "grape": ["grape", "grapes", "thiratchai", "திராட்சை"],
        "apple": ["apple", "ஆப்பிள்"],
        "banana": ["banana", "vazhai", "வாழை"],
        "groundnut": ["groundnut", "peanut", "nilakkadalai", "நிலக்கடலை"],
        "wheat": ["wheat", "kothumai", "கோதுமை"],
    }
    for crop in crops:
        slug = crop["slug"].lower()
        terms = aliases.get(slug, [slug, crop["name_en"].lower(), crop["name_ta"]])
        if any(term in message_lower for term in terms):
            return crop
    return None


def _match_disease(message_lower: str, diseases: list[dict]) -> dict | None:
    """Match a specific disease name or symptom phrase from the DB."""
    for dis in diseases:
        name_en = dis["name_en"].lower()
        name_ta = dis["name_ta"]
        if name_en in message_lower or name_ta in message_lower:
            return dis
        # Partial keyword match for disease terms like 'blast', 'blight', 'scab', 'curl', 'rot'
        keywords = [w for w in re.split(r"\s+", name_en) if len(w) > 4 and w not in ("healthy", "tomato", "potato", "maize", "cotton", "chilli", "grape", "apple", "leaf")]
        if any(kw in message_lower for kw in keywords):
            return dis
    return None


def answer_farmer_query(message: str, lang: str = "en") -> dict[str, str]:
    """Generate a reliable bilingual response grounded in the AgriSmart AI database."""
    raw = (message or "").strip()
    if not raw:
        return {
            "reply": "Please type or speak your farming question." if lang == "en" else "உங்கள் விவசாயக் கேள்வியை தட்டச்சு செய்யவும் அல்லது பேசவும்.",
            "lang": lang,
        }

    reply_lang = "ta" if (_contains_tamil(raw) or lang == "ta") else "en"
    msg = raw.lower()

    crops = query_all("SELECT * FROM crops WHERE is_active = 1")
    diseases = query_all(
        """SELECT d.*, c.name_en AS crop_name_en, c.name_ta AS crop_name_ta
           FROM diseases d JOIN crops c ON c.id = d.crop_id"""
    )

    matched_crop = _match_crop(msg, crops)
    matched_disease = _match_disease(msg, diseases)

    wants_fertilizer = any(k in msg for k in ("fertilizer", "urea", "npk", "manure", "compost", "nutrient", "உரம்", "சத்து", "uram"))
    wants_irrigation = any(k in msg for k in ("water", "irrigat", "drip", "moisture", "நீர்", "பாசனம்", "thanni"))
    wants_soil = any(k in msg for k in ("soil", "ph", "loam", "clay", "மண்", "mann"))
    wants_weather = any(k in msg for k in ("weather", "rain", "humidity", "dew", "climate", "வானிலை", "மழை", "ஈரப்பதம்"))
    wants_season = any(k in msg for k in ("season", "when to plant", "sow", "calendar", "பருவம்", "நடவு", "விதை"))
    wants_expert = any(k in msg for k in ("expert", "kvk", "officer", "helpline", "dosage", "pesticide", "மருந்து", "நிபுணர்"))

    # 1. Specific Disease inquiry
    if matched_disease and not matched_disease["is_healthy"]:
        if reply_lang == "ta":
            reply = (
                f"**{matched_disease['name_ta']} ({matched_disease['crop_name_ta']})**\n"
                f"• **அறிகுறிகள்:** {matched_disease['symptoms_ta']}\n"
                f"• **காரணங்கள்:** {matched_disease['causes_ta']}\n"
                f"• **தடுப்பு முறைகள்:** {matched_disease['prevention_ta']}\n"
                f"• **சிகிச்சை & மேலாண்மை:** {matched_disease['treatment_ta']}\n"
                f"• **நிபுணர் ஆலோசனை:** {matched_disease['expert_guidance_ta']}"
            )
        else:
            reply = (
                f"**{matched_disease['name_en']} ({matched_disease['crop_name_en']})**\n"
                f"• **Symptoms:** {matched_disease['symptoms_en']}\n"
                f"• **Causes:** {matched_disease['causes_en']}\n"
                f"• **Prevention:** {matched_disease['prevention_en']}\n"
                f"• **Management:** {matched_disease['treatment_en']}\n"
                f"• **Expert Guidance:** {matched_disease['expert_guidance_en']}"
            )
        return {"reply": reply, "lang": reply_lang}

    # 2. Specific Crop inquiry (fertilizer / irrigation / soil / season / general guide)
    if matched_crop:
        c = matched_crop
        if reply_lang == "ta":
            parts = [f"**{c['name_ta']} ({c['name_en']}) வழிகாட்டி**"]
            if wants_soil:
                parts.append(f"• **மண் மேலாண்மை:** {c['soil_guide_ta']}")
            if wants_irrigation:
                parts.append(f"• **நீர் பாசனம்:** {c['irrigation_guide_ta']}")
            if wants_fertilizer:
                parts.append(f"• **உர மேலாண்மை:** {c['fertilizer_guide_ta']}")
            if wants_season:
                parts.append(f"• **சாகுபடி பருவம்:** {c['season_ta']}")
            if len(parts) == 1:
                parts.extend([
                    f"• **பருவம்:** {c['season_ta']}",
                    f"• **மண்:** {c['soil_guide_ta']}",
                    f"• **நீர் பாசனம்:** {c['irrigation_guide_ta']}",
                    f"• **உரம்:** {c['fertilizer_guide_ta']}",
                    f"• **வளர்ப்பு வழிகாட்டி:** {c['growing_guide_ta']}",
                ])
            return {"reply": "\n".join(parts), "lang": "ta"}

        parts = [f"**{c['name_en']} ({c['name_ta']}) Growing Guide**"]
        if wants_soil:
            parts.append(f"• **Soil Management:** {c['soil_guide_en']}")
        if wants_irrigation:
            parts.append(f"• **Irrigation:** {c['irrigation_guide_en']}")
        if wants_fertilizer:
            parts.append(f"• **Fertilizer Guidance:** {c['fertilizer_guide_en']}")
        if wants_season:
            parts.append(f"• **Best Season:** {c['season_en']}")
        if len(parts) == 1:
            parts.extend([
                f"• **Season:** {c['season_en']}",
                f"• **Soil:** {c['soil_guide_en']}",
                f"• **Irrigation:** {c['irrigation_guide_en']}",
                f"• **Fertilizer:** {c['fertilizer_guide_en']}",
                f"• **Cultivation Tip:** {c['growing_guide_en']}",
            ])
        return {"reply": "\n".join(parts), "lang": "en"}

    # 3. Topic-specific general guidance
    if wants_fertilizer:
        return {
            "lang": reply_lang,
            "reply": (
                "மண் வள அட்டை (Soil Health Card) பரிசோதனை அடிப்படையில் தொழுஉரம்/கம்போஸ்ட் உடன் சமச்சீர் NPK உரங்களைப் பிரித்து இடவும். நெல்லுக்கு இலை நிற அட்டை (LCC) பயன்படுத்தி கூடுதல் யூரியாவைத் தவிர்க்கலாம்."
                if reply_lang == "ta"
                else "Base fertilizer doses on a Soil Health Card test. Combine well-decomposed compost/FYM with split NPK applications, and use a Leaf Colour Chart (LCC) for rice nitrogen to prevent blast susceptibility."
            ),
        }

    if wants_irrigation:
        return {
            "lang": reply_lang,
            "reply": (
                "காலை வேளையில் சொட்டுநீர் அல்லது வேர்ப்பகுதி பாசனம் செய்யவும். மாலையில் இலைகள் நனையாமல் பார்த்துக்கொள்வது பூஞ்சை நோய்களைக் குறைக்கும்."
                if reply_lang == "ta"
                else "Irrigate at the root zone (preferably drip or furrow) in the morning. Avoid overhead watering late in the evening so leaves dry quickly and fungal blight risk stays low."
            ),
        }

    if wants_soil:
        return {
            "lang": reply_lang,
            "reply": (
                "பெரும்பாலான பயிர்களுக்கு 6.0–7.0 pH கொண்ட நல்ல வடிகால் வசதியுள்ள மண் சிறந்தது. பயிர் சுழற்சி மற்றும் பசுந்தாள் உரம் மண் வளத்தையும் நோய் எதிர்ப்பு சக்தியையும் மேம்படுத்தும்."
                if reply_lang == "ta"
                else "Most field and vegetable crops thrive in well-drained loam with pH 6.0–7.0. Practice 2–3 year crop rotation, add organic compost, and ensure field drainage to prevent root rot."
            ),
        }

    if wants_weather:
        return {
            "lang": reply_lang,
            "reply": (
                "80%-க்கு மேல் ஈரப்பதம் மற்றும் மழை காலங்களில் இலைக்கருகல் மற்றும் குலை நோய் ஆபத்து அதிகம். உங்கள் மாவட்டத்தின் நேரடி வானிலை எச்சரிக்கைகளைப் பார்க்க 'வானிலை' பக்கத்தைத் திறக்கவும்."
                if reply_lang == "ta"
                else "High humidity (>80% RH) and rain increase fungal blight and rice blast risks, while hot dry spells favor whiteflies/thrips. Open the Weather Dashboard for live district alerts."
            ),
        }

    if wants_expert:
        return {
            "lang": reply_lang,
            "reply": (
                "ரசாயன மருந்து அளவுகளை (dosage) எப்போதும் உங்கள் அருகிலுள்ள வேளாண் அறிவியல் நிலையம் (KVK) அல்லது அரசு வேளாண் அலுவலரின் பரிந்துரைப்படி மட்டுமே பயன்படுத்தவும்."
                if reply_lang == "ta"
                else "AgriSmart AI intentionally avoids prescribing unverified chemical pesticide dosages. For exact chemical prescriptions, consult your local Krishi Vigyan Kendra (KVK), State Agriculture Officer, or Kisan Call Centre (1800-180-1551)."
            ),
        }

    # 4. Friendly fallback showing supported topics
    crop_list = ", ".join(c["name_ta" if reply_lang == "ta" else "name_en"] for c in crops[:8])
    if reply_lang == "ta":
        return {
            "lang": "ta",
            "reply": f"வணக்கம்! நீங்கள் {crop_list} போன்ற பயிர்களின் வளர்ப்பு, மண், நீர் பாசனம், உரம், வானிலை அல்லது இலை நோய்கள் (எ.கா. 'தக்காளி இலைக்கருகல்' அல்லது 'நெல் உரம்') பற்றி கேட்கலாம். இலைப் படத்தை ஆய்வு செய்ய 'நோய் கண்டறிதல்' பக்கத்தைப் பயன்படுத்தவும்.",
        }
    return {
        "lang": "en",
        "reply": f"Hello! Ask me about growing guides, soil, irrigation, fertilizers, weather risks, or diseases for {crop_list} (for example: 'Tomato Early Blight symptoms' or 'Rice fertilizer guide'). You can also upload a leaf photo on the Detect Disease page.",
    }

