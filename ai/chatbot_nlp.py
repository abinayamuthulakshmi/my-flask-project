"""Genuine NLP/ML Agricultural Chatbot Engine (TF-IDF + Calibrated Intent Classifier + Cosine Semantic Retrieval)."""

import json
import threading
from typing import Any
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline
from config import Config

_NLP_LOCK = threading.Lock()
_CACHED_NLP: dict[str, Any] | None = None

INTENT_TRAINING_SAMPLES: list[tuple[str, str]] = [
    # 1. disease_diagnosis
    ("my tomato leaves have brown concentric spots", "disease_diagnosis"),
    ("rice leaf blast diamond shaped grey spots", "disease_diagnosis"),
    ("potato leaves turning black and rotting after rain", "disease_diagnosis"),
    ("chilli leaves curling upward and stunted", "disease_diagnosis"),
    ("how to identify leaf blight symptoms on crop", "disease_diagnosis"),
    ("cotton angular water soaked spots on leaves", "disease_diagnosis"),
    ("grape black rot circular brown lesions", "disease_diagnosis"),
    ("apple scab olive velvety spots on leaf", "disease_diagnosis"),
    ("wheat orange rust pustules on leaf blade", "disease_diagnosis"),
    ("banana yellow streaks sigatoka leaf spot", "disease_diagnosis"),
    ("groundnut tikka dark spots with yellow halo", "disease_diagnosis"),
    ("early blight late blight fungal infection treatment", "disease_diagnosis"),
    ("sheath blight bacterial leaf blight symptoms", "disease_diagnosis"),
    ("what disease is causing yellow halo spots on leaf", "disease_diagnosis"),
    ("தக்காளி இலையில் கருப்பு வளையம் தெரிகிறது நோய்", "disease_diagnosis"),
    ("நெல் இலையில் வைர வடிவ புள்ளிகள் குலை நோய்", "disease_diagnosis"),
    ("மிளகாய் இலை சுருள் நோய் அறிகுறிகள் என்ன", "disease_diagnosis"),
    ("உருளைக்கிழங்கு இலைக்கருகல் நோய் சிகிச்சை என்ன", "disease_diagnosis"),
    ("பயிர் இலை நோய் அறிகுறி மற்றும் தடுப்பு முறை", "disease_diagnosis"),
    ("நிலக்கடலை டிக்கா இலைப்புள்ளி நோய் கட்டுப்பாடு", "disease_diagnosis"),

    # 2. fertilizer_advice
    ("which fertilizer should i apply for rice crop", "fertilizer_advice"),
    ("nitrogen phosphorus potassium npk dose for tomato", "fertilizer_advice"),
    ("how much urea dap mop compost to apply", "fertilizer_advice"),
    ("organic manure and bio fertilizer schedule", "fertilizer_advice"),
    ("potash deficiency leaf burn fertilizer plan", "fertilizer_advice"),
    ("recommend best fertilizer for cotton and maize", "fertilizer_advice"),
    ("top dressing nitrogen schedule using leaf colour chart", "fertilizer_advice"),
    ("basal dose phosphate and farm yard manure", "fertilizer_advice"),
    ("azospirillum phosphobacteria bio fertilizer advice", "fertilizer_advice"),
    ("how to boost nitrogen and potassium fertilizer", "fertilizer_advice"),
    ("நெல் பயிருக்கு என்ன உரம் இட வேண்டும்", "fertilizer_advice"),
    ("தக்காளிக்கு உரம் மற்றும் தொழுஉரம் அளவு", "fertilizer_advice"),
    ("மக்காச்சோளம் யூரியா பொட்டாஷ் உர மேலாண்மை", "fertilizer_advice"),
    ("பயிருக்கு அடி உரம் மேலுரம் எப்போது போட வேண்டும்", "fertilizer_advice"),
    ("இயற்கை உரம் மற்றும் உயிர் உரம் பரிந்துரை", "fertilizer_advice"),

    # 3. irrigation_schedule
    ("when should i irrigate my paddy field today", "irrigation_schedule"),
    ("drip irrigation schedule for tomato and chilli", "irrigation_schedule"),
    ("how much water does cotton crop need", "irrigation_schedule"),
    ("alternate wetting and drying irrigation method", "irrigation_schedule"),
    ("soil moisture is low should i water today", "irrigation_schedule"),
    ("smart irrigation timing and water depth mm", "irrigation_schedule"),
    ("how many days between irrigations for wheat", "irrigation_schedule"),
    ("avoid overhead watering in the evening", "irrigation_schedule"),
    ("skip irrigation if heavy rain is expected", "irrigation_schedule"),
    ("critical stages for crop watering and moisture", "irrigation_schedule"),
    ("நெல்லுக்கு நீர் பாசனம் எப்போது செய்ய வேண்டும்", "irrigation_schedule"),
    ("சொட்டுநீர் பாசனம் எத்தனை நாட்களுக்கு ஒருமுறை", "irrigation_schedule"),
    ("மண் ஈரப்பதம் குறைவாக உள்ளது தண்ணீர் பாய்ச்சலாமா", "irrigation_schedule"),
    ("தக்காளி செடிக்கு எவ்வளவு தண்ணீர் விட வேண்டும்", "irrigation_schedule"),
    ("பாசன நீர் அளவு மற்றும் அட்டவணை", "irrigation_schedule"),

    # 4. soil_health
    ("my soil ph is 5.2 acidic how to reclaim", "soil_health"),
    ("check soil health card npk and ec salinity", "soil_health"),
    ("best soil type for groundnut and potato cultivation", "soil_health"),
    ("alkaline soil gypsum reclamation and organic carbon", "soil_health"),
    ("is my soil healthy or nutrient deficient", "soil_health"),
    ("soil electrical conductivity and ph balance guide", "soil_health"),
    ("how to improve organic carbon in clay loam soil", "soil_health"),
    ("lime application for acidic soil pH correction", "soil_health"),
    ("red loam alluvial black cotton soil fertility", "soil_health"),
    ("soil testing lab parameters nitrogen phosphorus potassium", "soil_health"),
    ("மண் வளம் மற்றும் pH அளவு பரிசோதனை", "soil_health"),
    ("களர் நிலத்தை சரிசெய்ய ஜிப்சம் மற்றும் மண் மேலாண்மை", "soil_health"),
    ("மண் பரிசோதனை சத்து குறைபாடு தீர்வு", "soil_health"),
    ("மண்ணின் அமில கார தன்மை pH எப்படி சரிசெய்வது", "soil_health"),
    ("அங்கக கரிம சத்து மற்றும் மண் வள பாதுகாப்பு", "soil_health"),

    # 5. crop_recommendation
    ("which crop is best to grow in thanjavur", "crop_recommendation"),
    ("recommend crops for clay loam and high water", "crop_recommendation"),
    ("what is the best season to plant maize or rice", "crop_recommendation"),
    ("location based crop suggestion for coimbatore district", "crop_recommendation"),
    ("suitable crops for my soil npk and climate", "crop_recommendation"),
    ("which crop grows well in sandy loam rainfed land", "crop_recommendation"),
    ("suggest kharif and rabi crops for madurai", "crop_recommendation"),
    ("best profitable crop to plant this season", "crop_recommendation"),
    ("crop selection based on temperature humidity and rainfall", "crop_recommendation"),
    ("sowing season and crop growing guide", "crop_recommendation"),
    ("எந்த பயிர் சாகுபடி செய்ய சிறந்தது", "crop_recommendation"),
    ("எங்கள் மாவட்டத்திற்கு ஏற்ற பயிர் பரிந்துரை", "crop_recommendation"),
    ("சம்பா குறுவை பருவத்தில் என்ன பயிர் நடலாம்", "crop_recommendation"),
    ("எங்கள் நிலத்திற்கு எந்த பயிர் நன்றாக வளரும்", "crop_recommendation"),
    ("தஞ்சாவூர் கோவை மாவட்டத்திற்கு ஏற்ற பயிர்", "crop_recommendation"),

    # 6. yield_profit
    ("predict rice yield per acre and expected profit", "yield_profit"),
    ("what is the msp market price for paddy cotton groundnut", "yield_profit"),
    ("calculate farming cost and net profit roi", "yield_profit"),
    ("when is harvest time after sowing date", "yield_profit"),
    ("estimate crop production tonnes per hectare", "yield_profit"),
    ("break even market price and gross revenue", "yield_profit"),
    ("how many days until wheat or tomato harvest", "yield_profit"),
    ("compare seed labor cost against crop income", "yield_profit"),
    ("expected harvest window and plant growth stage", "yield_profit"),
    ("market price range for chilli and banana", "yield_profit"),
    ("விளைச்சல் மற்றும் சந்தை விலை எவ்வளவு கிடைக்கும்", "yield_profit"),
    ("விவசாய செலவு மற்றும் நிகர லாபம் கணக்கீடு", "yield_profit"),
    ("அறுவடை நாள் மற்றும் மகசூல் கணிப்பு", "yield_profit"),
    ("நெல் பருத்தி குறைந்தபட்ச ஆதார விலை மற்றும் வருமானம்", "yield_profit"),
    ("பயிர் வளர்ச்சி நிலை மற்றும் அறுவடை காலம்", "yield_profit"),

    # 7. weather_risk
    ("will high humidity and rain cause fungal blast", "weather_risk"),
    ("5 day early disease risk forecast for tomato", "weather_risk"),
    ("today weather alert for spraying crops", "weather_risk"),
    ("how does rain and dew trigger late blight outbreak", "weather_risk"),
    ("check temperature and humidity forecast before spraying", "weather_risk"),
    ("predict disease outbreak probability from weather", "weather_risk"),
    ("weather related crop disease risk awareness", "weather_risk"),
    ("cool misty weather risk for potato blight", "weather_risk"),
    ("hot dry weather vector disease risk alert", "weather_risk"),
    ("5 day weather forecast for agriculture", "weather_risk"),
    ("மழை மற்றும் அதிக ஈரப்பதத்தால் நோய் ஆபத்து வருமா", "weather_risk"),
    ("இன்றைய வானிலை மற்றும் நோய் எச்சரிக்கை", "weather_risk"),
    ("அடுத்த 5 நாள் வானிலை முன்னறிவிப்பு மற்றும் பூஞ்சை ஆபத்து", "weather_risk"),
    ("பனி மற்றும் ஈரப்பதத்தால் பயிர் நோய் பரவுமா", "weather_risk"),
    ("மருந்து தெளிக்க உகந்த வானிலை உள்ளதா", "weather_risk"),

    # 8. pest_management
    ("how to control whitefly thrips mites on chilli", "pest_management"),
    ("rice stem borer dead heart and brown planthopper", "pest_management"),
    ("maize fall armyworm control inside whorl", "pest_management"),
    ("cotton pink bollworm pheromone traps ipm", "pest_management"),
    ("yellow and blue sticky traps for sucking pests", "pest_management"),
    ("tomato fruit borer caterpillar management", "pest_management"),
    ("integrated pest management without excess spraying", "pest_management"),
    ("insects sucking sap under crop leaves", "pest_management"),
    ("hopperburn and white ear damage in paddy", "pest_management"),
    ("neem spray and bird perches for pest control", "pest_management"),
    ("பூச்சி தாக்குதல் வெள்ளை ஈ புகையான் கட்டுப்பாடு", "pest_management"),
    ("நெல் தண்டு துளைப்பான் மற்றும் இலைப்பேன் தடுப்பு", "pest_management"),
    ("மக்காச்சோளம் படைப்புழு கட்டுப்பாட்டு முறை", "pest_management"),
    ("பருத்தி காய்ப்புழு இனக்கவர்ச்சி பொறி", "pest_management"),
    ("சாறு உறிஞ்சும் பூச்சிகளைக் கட்டுப்படுத்த மஞ்சள் ஒட்டும் பொறி", "pest_management"),

    # 9. govt_schemes
    ("pm kisan yojana eligibility and how to apply", "govt_schemes"),
    ("drip irrigation subsidy scheme in tamil nadu", "govt_schemes"),
    ("pmfby crop insurance and kisan credit card", "govt_schemes"),
    ("government agricultural schemes for farmers", "govt_schemes"),
    ("soil health card government scheme registration", "govt_schemes"),
    ("pmksy per drop more crop subsidy details", "govt_schemes"),
    ("low interest crop loan under kcc scheme", "govt_schemes"),
    ("uzhavan app and tamil nadu agriculture subsidy", "govt_schemes"),
    ("crop loss insurance enrollment and documents", "govt_schemes"),
    ("central and state subsidy benefits for small farmers", "govt_schemes"),
    ("விவசாயிகளுக்கு அரசு மானியம் மற்றும் திட்டங்கள்", "govt_schemes"),
    ("சொட்டுநீர் பாசன மானியம் மற்றும் பயிர் காப்பீடு", "govt_schemes"),
    ("பிஎம் கிசான் திட்டம் விண்ணப்பிப்பது எப்படி", "govt_schemes"),
    ("உழவன் செயலி மற்றும் தமிழ்நாடு விவசாய திட்டங்கள்", "govt_schemes"),
    ("கிசான் கடன் அட்டை குறைந்த வட்டி பயிர்க்கடன்", "govt_schemes"),

    # 10. water_quality
    ("borewell water tds is 1800 ppm is it safe for crops", "water_quality"),
    ("water ph ec salinity chloride drip clogging check", "water_quality"),
    ("high electrical conductivity in irrigation water", "water_quality"),
    ("hard water clogging drip irrigation emitters", "water_quality"),
    ("is salty borewell water safe for tomato or grape", "water_quality"),
    ("fao irrigation water quality guidelines tds ec", "water_quality"),
    ("chloride toxicity leaf tip burn from irrigation water", "water_quality"),
    ("test well water salinity and hardness before drip", "water_quality"),
    ("acceptable ph range for agricultural irrigation water", "water_quality"),
    ("leaching salt buildup from saline water", "water_quality"),
    ("பாசன நீர் உப்புத்தன்மை TDS தர ஆய்வு", "water_quality"),
    ("போர்வெல் தண்ணீர் பயிருக்கு பாதுகாப்பானதா", "water_quality"),
    ("கடின நீர் சொட்டுநீர் குழாய் அடைப்பு மற்றும் EC அளவு", "water_quality"),
    ("தண்ணீரில் உப்பு அதிகமாக இருந்தால் என்ன செய்வது", "water_quality"),
    ("கிணற்று நீரின் pH மற்றும் குளோரைடு பரிசோதனை", "water_quality"),

    # Hindi (हिन्दी) Multilingual Training Utterances across all 10 Intents
    ("टमाटर की पत्ती पर भूरे धब्बे और रोग के लक्षण क्या हैं", "disease_diagnosis"),
    ("धान के पत्तों में झुलसा रोग की पहचान कैसे करें", "disease_diagnosis"),
    ("आलू में पछेती झुलसा रोग और रोकथाम के उपाय", "disease_diagnosis"),
    ("मिर्च की पत्ती मरोड़ रोग का उपचार बताइए", "disease_diagnosis"),
    ("धान की फसल के लिए कौन सा खाद और उर्वरक डालें", "fertilizer_advice"),
    ("टमाटर में यूरिया डीएपी और पोटाश की सलाह", "fertilizer_advice"),
    ("फसल के लिए जैविक खाद और एनपीके संतुलन", "fertilizer_advice"),
    ("धान के खेत में सिंचाई कब और कितनी करें", "irrigation_schedule"),
    ("टमाटर और मिर्च के लिए ड्रिप सिंचाई समय सारणी", "irrigation_schedule"),
    ("मिट्टी की नमी कम है आज पानी देना चाहिए या नहीं", "irrigation_schedule"),
    ("मेरी मिट्टी का पीएच 5.2 है मृदा स्वास्थ्य सुधार कैसे करें", "soil_health"),
    ("मिट्टी जांच एनपीके और कार्बन स्वास्थ्य रिपोर्ट", "soil_health"),
    ("क्षारीय मिट्टी में जिप्सम और गोबर खाद प्रयोग", "soil_health"),
    ("हमारे जिले और मिट्टी के लिए कौन सी फसल सबसे अच्छी है", "crop_recommendation"),
    ("कम पानी वाली मिट्टी में कौन सी फसल उगाएं", "crop_recommendation"),
    ("खरीफ और रबी मौसम के लिए उपयुक्त फसल सुझाव", "crop_recommendation"),
    ("धान और गेहूं की प्रति एकड़ उपज और लाभ अनुमान", "yield_profit"),
    ("फसल का बाजार भाव एमएसपी और शुद्ध मुनाफा कितना होगा", "yield_profit"),
    ("बुवाई के बाद फसल कटाई का समय कब आएगा", "yield_profit"),
    ("बारिश और अधिक नमी से फफूंद रोग का खतरा रहेगा क्या", "weather_risk"),
    ("अगले 5 दिनों का मौसम और रोग जोखिम पूर्वानुमान", "weather_risk"),
    ("सफेद मक्खी थ्रिप्स और तना छेदक कीट नियंत्रण कैसे करें", "pest_management"),
    ("मक्का में फॉल आर्मीवर्म और कपास बॉलवर्म की रोकथाम", "pest_management"),
    ("पीएम किसान सम्मान निधि और फसल बीमा योजना कैसे आवेदन करें", "govt_schemes"),
    ("ड्रिप सिंचाई सब्सिडी और किसान क्रेडिट कार्ड सरकारी योजना", "govt_schemes"),
    ("बोरवेल के पानी का टीडीएस 1800 है सिंचाई के लिए सुरक्षित है", "water_quality"),
    ("सिंचाई जल की ईसी लवणता और पीएच जांच", "water_quality"),
]


def _train_chatbot_nlp() -> dict[str, Any]:
    """Train TF-IDF (word + char_wb) + LogisticRegression Intent Classifier with 5-fold CV."""
    texts = [t for t, _ in INTENT_TRAINING_SAMPLES]
    labels = [y for _, y in INTENT_TRAINING_SAMPLES]

    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, lowercase=True)),
    ])
    pipe = Pipeline([
        ("vec", features),
        ("clf", LogisticRegression(max_iter=2000, C=12.0, random_state=42)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, texts, labels, cv=cv, scoring="accuracy")
    acc = round(float(np.mean(cv_scores)), 4)

    pipe.fit(texts, labels)
    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, Config.MODELS_DIR / "chatbot_nlp_model.joblib")

    metrics_path = Config.MODELS_DIR / "agri_ml_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    metrics["chatbot_nlp_intent_accuracy"] = acc
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return {"pipeline": pipe, "accuracy": acc}


def get_chatbot_nlp() -> dict[str, Any]:
    """Load cached TF-IDF Intent model, training cleanly if absent."""
    global _CACHED_NLP
    with _NLP_LOCK:
        if _CACHED_NLP is not None:
            return _CACHED_NLP
        model_path = Config.MODELS_DIR / "chatbot_nlp_model.joblib"
        metrics_path = Config.MODELS_DIR / "agri_ml_metrics.json"
        if model_path.is_file() and metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if "chatbot_nlp_intent_accuracy" in metrics:
                _CACHED_NLP = {
                    "pipeline": joblib.load(model_path),
                    "accuracy": metrics["chatbot_nlp_intent_accuracy"],
                }
                return _CACHED_NLP
        _CACHED_NLP = _train_chatbot_nlp()
        return _CACHED_NLP


def classify_intent(query: str) -> tuple[str, float]:
    """Predict intent label and probability using the trained TF-IDF + LogisticRegression model."""
    bundle = get_chatbot_nlp()
    pipe = bundle["pipeline"]
    probs = pipe.predict_proba([query])[0]
    classes = list(pipe.classes_)
    best_idx = int(np.argmax(probs))
    return classes[best_idx], round(float(probs[best_idx]) * 100.0, 1)


def semantic_retrieve(query: str, docs: list[dict[str, Any]], top_k: int = 3) -> list[tuple[dict[str, Any], float]]:
    """Rank database knowledge documents against user query using char+word TF-IDF cosine similarity."""
    if not docs or not query.strip():
        return []
    corpus = [d["search_text"] for d in docs]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
    mat = vec.fit_transform(corpus + [query])
    sims = cosine_similarity(mat[-1:], mat[:-1])[0]
    order = np.argsort(sims)[::-1][:top_k]
    return [(docs[int(i)], round(float(sims[int(i)]), 3)) for i in order if sims[int(i)] > 0.08]
