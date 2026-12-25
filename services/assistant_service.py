"""NLP-powered trilingual (English, Tamil, Hindi) smart farming assistant backed by TF-IDF + LogisticRegression."""

import re
from typing import Any
from ai.chatbot_nlp import classify_intent, semantic_retrieve
from ai.nutrient_pest_analyzer import CROP_PEST_CATALOG
from database.db import query_all


def _detect_reply_language(text: str, preferred_lang: str) -> str:
    """Detect Tamil or Hindi script automatically, falling back to session language."""
    if re.search(r"[\u0B80-\u0BFF]", text or ""):
        return "ta"
    if re.search(r"[\u0900-\u097F]", text or ""):
        return "hi"
    return preferred_lang if preferred_lang in ("en", "ta", "hi") else "en"


INTENT_TOOL_LINKS: dict[str, tuple[str, str, str, str]] = {
    "soil_health": ("/soil-health", "Open AI Soil Health Predictor", "AI மண் வள கணிப்பைத் திற", "AI मृदा स्वास्थ्य टूल खोलें"),
    "yield_profit": ("/yield-prediction", "Open Yield & Profit AI", "விளைச்சல் & லாப AI-ஐ திற", "उपज व लाभ AI खोलें"),
    "fertilizer_advice": ("/fertilizer-recommendation", "Open Fertilizer AI", "AI உரப் பரிந்துரையைத் திற", "AI उर्वरक सलाह खोलें"),
    "irrigation_schedule": ("/smart-irrigation", "Open Smart Irrigation AI", "ஸ்மார்ட் பாசனத்தைத் திற", "स्मार्ट सिंचाई टूल खोलें"),
    "weather_risk": ("/early-risk", "Open 5-Day Early Disease Risk", "முன்கூட்டிய நோய் ஆபத்தைத் திற", "5-दिन रोग जोखिम देखें"),
    "crop_recommendation": ("/location-crops", "Open Location Crop AI", "இடம் சார்ந்த பயிர் AI-ஐ திற", "स्थान आधारित फसल AI खोलें"),
    "water_quality": ("/water-quality", "Open Water Quality Analyzer", "நீர் தர ஆய்வைத் திற", "जल गुणवत्ता जाँच खोलें"),
    "govt_schemes": ("/schemes", "Browse Government Schemes", "அரசுத் திட்டங்களைப் பார்க்க", "सरकारी योजनाएँ देखें"),
    "disease_diagnosis": ("/detect", "Scan Leaf Image", "இலைப் படத்தை ஆய்வு செய்", "पत्ती की फोटो जाँचें"),
    "pest_management": ("/detect", "Open Leaf & Pest Screening", "இலை & பூச்சி ஆய்வைத் திற", "पत्ती व कीट जाँच खोलें"),
}

HINDI_CROP_NAMES = {
    "rice": "धान", "wheat": "गेहूँ", "maize": "मक्का", "cotton": "कपास",
    "chilli": "मिर्च", "tomato": "टमाटर", "potato": "आलू", "groundnut": "मूँगफली",
    "banana": "केला", "grape": "अंगूर", "apple": "सेब",
}

HINDI_TOPIC_ADVICE: dict[str, str] = {
    "soil_health": "आपका प्रश्न **मृदा स्वास्थ्य (Soil Health)** से जुड़ा है। N, P, K, pH, EC और जैविक कार्बन की जाँच के लिए AI मृदा स्वास्थ्य टूल खोलें। अम्लीय मिट्टी (pH < 5.5) में चूना और क्षारीय मिट्टी (pH > 8) में जिप्सम व गोबर खाद प्रयोग करें।",
    "yield_profit": "आपका प्रश्न **फसल उपज और मुनाफ़े** से जुड़ा है। RandomForest उपज अनुमान टूल और बाज़ार लागत/लाभ कैलकुलेटर में क्षेत्रफल व खर्च डालकर शुद्ध लाभ जानें।",
    "water_quality": "आपका प्रश्न **सिंचाई जल गुणवत्ता** से जुड़ा है। बोरवेल पानी का pH, TDS, EC और क्लोराइड स्तर FAO मानकों के अनुसार जल गुणवत्ता जाँच पेज पर जांचें।",
    "weather_risk": "आपका प्रश्न **मौसम व प्रारंभिक रोग जोखिम** से जुड़ा है। अधिक नमी (>80%) व बारिश में झुलसा/ब्लास्ट रोग बढ़ते हैं — अपने जिले का 5-दिन का रोग जोखिम पूर्वानुमान देखें।",
    "crop_recommendation": "आपका प्रश्न **फसल सुझाव** से जुड़ा है। स्थान आधारित फसल AI टूल में अपने जिले और मिट्टी के NPK, pH मान भरकर शीर्ष 3 उपयुक्त फसलें जानें।",
    "fertilizer_advice": "आपका प्रश्न **उर्वरक प्रबंधन** से जुड़ा है। मृदा स्वास्थ्य कार्ड (Soil Health Card) के अनुसार संतुलित NPK व जैविक खाद प्रयोग करें और उर्वरक AI सलाह टूल चलाएँ।",
    "irrigation_schedule": "आपका प्रश्न **स्मार्ट सिंचाई** से जुड़ा है। मिट्टी की नमी और मौसम पूर्वानुमान के आधार पर स्मार्ट सिंचाई सलाह टूल से पानी देने का सही समय जानें।",
    "disease_diagnosis": "पत्ती पर धब्बे, झुलसा या मरोड़ के लिए **रोग पहचान (/detect)** पेज पर साफ़ फोटो अपलोड करें और फसल के बहु-रोग गाइड देखें।",
    "pest_management": "सफेद मक्खी, थ्रिप्स व तना छेदक नियंत्रण के लिए पीले/नीले चिपचिपे ट्रैप, फेरोमोन ट्रैप और फसल गाइड की IPM सलाह अपनाएँ।",
    "govt_schemes": "किसान भाइयों के लिए **PM-KISAN**, **फसल बीमा (PMFBY)**, **PMKSY ड्रिप सब्सिडी** और **KCC** योजनाएँ सरकारी योजनाएँ पेज पर उपलब्ध हैं।",
}


def answer_farmer_query(message: str, lang: str = "en") -> dict[str, Any]:
    """Classify farmer intent via TF-IDF + LogisticRegression and retrieve top matching DB knowledge."""
    raw = (message or "").strip()
    if not raw:
        empty_msgs = {
            "ta": "உங்கள் விவசாயக் கேள்வியை தட்டச்சு செய்யவும் அல்லது பேசவும்.",
            "hi": "कृपया अपना कृषि प्रश्न लिखें या बोलें।",
            "en": "Please type or speak your farming question.",
        }
        return {
            "reply": empty_msgs.get(lang, empty_msgs["en"]),
            "lang": lang,
            "intent": "none",
            "intent_confidence_pct": 0.0,
        }

    reply_lang = _detect_reply_language(raw, lang)
    intent, intent_conf = classify_intent(raw)

    crops = query_all("SELECT * FROM crops WHERE is_active = 1")
    diseases = query_all(
        """SELECT d.*, c.name_en AS crop_name_en, c.name_ta AS crop_name_ta, c.slug AS crop_slug
           FROM diseases d JOIN crops c ON c.id = d.crop_id"""
    )
    schemes = query_all("SELECT * FROM govt_schemes")

    docs: list[dict[str, Any]] = []
    for d in diseases:
        if d["is_healthy"]:
            continue
        hi_crop = HINDI_CROP_NAMES.get(d["crop_slug"], d["crop_name_en"])
        docs.append({
            "kind": "disease",
            "obj": d,
            "search_text": f"{d['crop_name_en']} {d['crop_name_ta']} {hi_crop} {d['name_en']} {d['name_ta']} {d['description_en']} {d['symptoms_en']} {d['symptoms_ta']}",
        })
    for c in crops:
        hi_crop = HINDI_CROP_NAMES.get(c["slug"], c["name_en"])
        docs.append({
            "kind": "crop",
            "obj": c,
            "search_text": f"{c['name_en']} {c['name_ta']} {hi_crop} {c['slug']} {c['season_en']} {c['soil_guide_en']} {c['irrigation_guide_en']} {c['fertilizer_guide_en']} {c['growing_guide_en']}",
        })
    for s in schemes:
        docs.append({
            "kind": "scheme",
            "obj": s,
            "search_text": f"{s['code']} {s['title_en']} {s['title_ta']} {s['category']} {s['benefit_en']} {s['eligibility_en']}",
        })
    for slug, pest_list in CROP_PEST_CATALOG.items():
        for p in pest_list:
            docs.append({
                "kind": "pest",
                "crop_slug": slug,
                "obj": p,
                "search_text": f"{slug} {HINDI_CROP_NAMES.get(slug, slug)} {p['name_en']} {p['name_ta']} {p['signs_en']} {p['signs_ta']} {p['management_en']}",
            })

    hits = semantic_retrieve(raw, docs, top_k=5)
    preferred_kind = {"disease_diagnosis": "disease", "govt_schemes": "scheme", "pest_management": "pest"}.get(intent)

    chosen_doc, sim_score = (hits[0] if hits else (None, 0.0))
    if preferred_kind and hits:
        for doc, sc in hits:
            if doc["kind"] == preferred_kind and sc >= sim_score * 0.78:
                chosen_doc, sim_score = doc, sc
                break

    tool_url, tool_en, tool_ta, tool_hi = INTENT_TOOL_LINKS.get(
        intent, ("/detect", "Open Disease Detection", "நோய் கண்டறிதலைத் திற", "रोग पहचान खोलें")
    )

    if reply_lang == "hi":
        # Hindi responses grounded in matched DB items or Hindi agronomic advice
        if intent == "disease_diagnosis" and chosen_doc and chosen_doc["kind"] == "disease":
            d = chosen_doc["obj"]
            hi_crop = HINDI_CROP_NAMES.get(d["crop_slug"], d["crop_name_en"])
            tool_url = f"/crops/{d['crop_slug']}"
            tool_hi = f"{hi_crop} रोग गाइड खोलें"
            reply = (
                f"**{hi_crop} — {d['name_en']}**\n"
                f"• **लक्षण:** {d['symptoms_en']}\n"
                f"• **रोकथाम:** {d['prevention_en']}\n"
                f"• **प्रबंधन:** {d['treatment_en']}\n"
                f"• **विशेषज्ञ सलाह:** अपने नजदीकी कृषि विज्ञान केंद्र (KVK) या कृषि अधिकारी से परामर्श लें।"
            )
        elif chosen_doc and chosen_doc["kind"] == "scheme" and (intent == "govt_schemes" or sim_score >= 0.20):
            s = chosen_doc["obj"]
            reply = f"**{s['title_en']}**\n• **लाभ:** {s['benefit_en']}\n• **पात्रता:** {s['eligibility_en']}\n• **आवेदन:** {s['how_to_apply_en']}"
        else:
            reply = HINDI_TOPIC_ADVICE.get(intent, HINDI_TOPIC_ADVICE["crop_recommendation"])
    elif intent == "govt_schemes" or (chosen_doc and chosen_doc["kind"] == "scheme" and sim_score >= 0.20):
        s = chosen_doc["obj"] if (chosen_doc and chosen_doc["kind"] == "scheme") else schemes[0]
        reply = (
            f"**{s['title_ta']}**\n• **நன்மை:** {s['benefit_ta']}\n• **தகுதி:** {s['eligibility_ta']}\n• **விண்ணப்பிக்கும் முறை:** {s['how_to_apply_ta']}"
            if reply_lang == "ta"
            else f"**{s['title_en']}**\n• **Benefit:** {s['benefit_en']}\n• **Eligibility:** {s['eligibility_en']}\n• **How to Apply:** {s['how_to_apply_en']}"
        )
    elif intent == "pest_management" or (chosen_doc and chosen_doc["kind"] == "pest" and sim_score >= 0.20):
        p = chosen_doc["obj"] if (chosen_doc and chosen_doc["kind"] == "pest") else CROP_PEST_CATALOG["rice"][0]
        reply = (
            f"**{p['name_ta']}**\n• **அறிகுறிகள்:** {p['signs_ta']}\n• **மேலாண்மை:** {p['management_ta']}"
            if reply_lang == "ta"
            else f"**{p['name_en']}**\n• **Signs:** {p['signs_en']}\n• **IPM Management:** {p['management_en']}"
        )
    elif intent == "disease_diagnosis" and chosen_doc and chosen_doc["kind"] == "disease":
        d = chosen_doc["obj"]
        tool_url = f"/crops/{d['crop_slug']}"
        tool_en, tool_ta = f"Open {d['crop_name_en']} Multi-Disease Guide", f"{d['crop_name_ta']} நோய் வழிகாட்டியைத் திற"
        reply = (
            f"**{d['name_ta']} ({d['crop_name_ta']})**\n"
            f"• **அறிகுறிகள்:** {d['symptoms_ta']}\n"
            f"• **காரணங்கள்:** {d['causes_ta']}\n"
            f"• **தடுப்பு:** {d['prevention_ta']}\n"
            f"• **மேலாண்மை:** {d['treatment_ta']}\n"
            f"• **நிபுணர் ஆலோசனை:** {d['expert_guidance_ta']}"
            if reply_lang == "ta"
            else f"**{d['name_en']} ({d['crop_name_en']})**\n"
            f"• **Symptoms:** {d['symptoms_en']}\n"
            f"• **Causes:** {d['causes_en']}\n"
            f"• **Prevention:** {d['prevention_en']}\n"
            f"• **Management:** {d['treatment_en']}\n"
            f"• **Expert Guidance:** {d['expert_guidance_en']}"
        )
    elif chosen_doc and chosen_doc["kind"] == "crop" and (
        sim_score >= 0.20 and intent in ("crop_recommendation", "fertilizer_advice", "irrigation_schedule", "soil_health")
    ):
        c = chosen_doc["obj"]
        tool_url = f"/crops/{c['slug']}"
        tool_en, tool_ta = f"Open {c['name_en']} Guide", f"{c['name_ta']} வழிகாட்டியைத் திற"
        if intent == "fertilizer_advice":
            reply = f"**{c['name_ta']} உர வழிகாட்டி:** {c['fertilizer_guide_ta']}" if reply_lang == "ta" else f"**{c['name_en']} Fertilizer Guide:** {c['fertilizer_guide_en']}"
        elif intent == "irrigation_schedule":
            reply = f"**{c['name_ta']} நீர் பாசனம்:** {c['irrigation_guide_ta']}" if reply_lang == "ta" else f"**{c['name_en']} Irrigation Guide:** {c['irrigation_guide_en']}"
        elif intent == "soil_health":
            reply = f"**{c['name_ta']} மண் மேலாண்மை:** {c['soil_guide_ta']}" if reply_lang == "ta" else f"**{c['name_en']} Soil Guide:** {c['soil_guide_en']}"
        else:
            reply = (
                f"**{c['name_ta']} ({c['name_en']})**\n• **பருவம்:** {c['season_ta']}\n• **மண்:** {c['soil_guide_ta']}\n• **நீர்:** {c['irrigation_guide_ta']}\n• **உரம்:** {c['fertilizer_guide_ta']}"
                if reply_lang == "ta"
                else f"**{c['name_en']} ({c['name_ta']})**\n• **Season:** {c['season_en']}\n• **Soil:** {c['soil_guide_en']}\n• **Irrigation:** {c['irrigation_guide_en']}\n• **Fertilizer:** {c['fertilizer_guide_en']}"
            )
    else:
        topic_advice = {
            "soil_health": (
                "Your question relates to **Soil Health**. Use our RandomForest Soil Health Predictor to test N, P, K, pH, Organic Carbon & EC.",
                "உங்கள் கேள்வி **மண் வளம்** பற்றியது. N, P, K, pH, EC அளவுகளைச் சோதிக்க AI மண் வள கணிப்பைப் பயன்படுத்தவும்.",
            ),
            "yield_profit": (
                "Your question relates to **Crop Yield, Market Price & Profit**. Open our RandomForest Yield Predictor or Cost/Profit Estimator.",
                "உங்கள் கேள்வி **விளைச்சல் & லாபம்** பற்றியது. விளைச்சல் மற்றும் சந்தை லாபக் கணக்கீட்டுக் கருவியைத் திறக்கவும்.",
            ),
            "water_quality": (
                "Your question relates to **Irrigation Water Quality**. Test pH, TDS, EC, Hardness, and Chloride against FAO safety thresholds.",
                "உங்கள் கேள்வி **பாசன நீர் தரம்** பற்றியது. TDS, EC, pH அளவுகளை நீர் தர ஆய்வில் சரிபார்க்கவும்.",
            ),
            "weather_risk": (
                "Your question relates to **Weather & Early Disease Risk**. Check the 5-day GradientBoosting Early Risk Predictor for your district.",
                "உங்கள் கேள்வி **வானிலை & முன்கூட்டிய நோய் ஆபத்து** பற்றியது. 5-நாள் நோய் ஆபத்து கணிப்பைப் பார்க்கவும்.",
            ),
            "crop_recommendation": (
                "Your question relates to **Crop Recommendation**. Use our Location-Based Crop AI combining live weather and soil NPK.",
                "உங்கள் கேள்வி **பயிர் பரிந்துரை** பற்றியது. உங்கள் மாவட்ட வானிலை மற்றும் மண்ணுக்கு ஏற்ற பயிர் AI-ஐ திறக்கவும்.",
            ),
            "fertilizer_advice": (
                "Your question relates to **Fertilizer Planning**. Base NPK doses on your Soil Health Card and run our Fertilizer AI Classifier.",
                "உங்கள் கேள்வி **உர மேலாண்மை** பற்றியது. மண் வள அட்டைப்படி சமச்சீர் உரப் பரிந்துரையைப் பெறவும்.",
            ),
            "irrigation_schedule": (
                "Your question relates to **Smart Irrigation**. Use our moisture + Open-Meteo rain-aware irrigation scheduler.",
                "உங்கள் கேள்வி **ஸ்மார்ட் நீர் பாசனம்** பற்றியது. மண் ஈரப்பதம் மற்றும் மழைக்கேற்ற பாசன அளவைக் கணிக்கவும்.",
            ),
        }
        en_msg, ta_msg = topic_advice.get(
            intent,
            (
                "Ask about any of our 11 crops, 38 diseases, pests, soil health, fertilizers, irrigation, weather risks, or government schemes.",
                "எங்கள் 11 பயிர்கள், 38 நோய்கள், பூச்சிகள், மண் வளம், உரம், பாசனம், வானிலை அல்லது அரசுத் திட்டங்கள் குறித்து கேளுங்கள்.",
            ),
        )
        reply = ta_msg if reply_lang == "ta" else en_msg

    label_map = {"en": tool_en, "ta": tool_ta, "hi": tool_hi}
    return {
        "reply": reply,
        "lang": reply_lang,
        "intent": intent,
        "intent_confidence_pct": intent_conf,
        "similarity_score": sim_score,
        "suggested_url": tool_url,
        "suggested_label": label_map.get(reply_lang, tool_en),
    }
