"""OpenCV foliar color-pattern screening for Nutrient Deficiency & Pest Risk indicators."""

from pathlib import Path
from typing import Any
import cv2
import numpy as np


CROP_PEST_CATALOG: dict[str, list[dict[str, str]]] = {
    "rice": [
        {
            "name_en": "Brown Planthopper (BPH)",
            "name_ta": "புகையான் (பழுப்புத் தத்துப்பூச்சி)",
            "signs_en": "Sap sucking at stem base causing circular yellowing and drying patches ('hopperburn').",
            "signs_ta": "தூர் பகுதியில் சாறு உறிஞ்சுவதால் பயிர் வட்டமாக காய்ந்து ('ஹாப்பர்பர்ன்') கருகும்.",
            "management_en": "Drain standing water for 3–4 days, avoid excess urea, use light traps, and consult KVK for threshold-based IPM.",
            "management_ta": "3–4 நாட்களுக்கு நீரை வடித்து, அதிக யூரியாவைத் தவிர்த்து, விளக்குப் பொறி அமைத்து KVK ஆலோசனைப்படி கட்டுப்படுத்தவும்.",
        },
        {
            "name_en": "Rice Yellow Stem Borer",
            "name_ta": "நெல் மஞ்சள் தண்டு துளைப்பான்",
            "signs_en": "Drying of central shoot ('dead heart') in vegetative stage and empty white panicles ('white ear') at flowering.",
            "signs_ta": "நடுக்குருத்து காய்ந்து ('டெட் ஹார்ட்') அல்லது வெண்கதிர் ('ஒயிட் இயர்') தோன்றும்.",
            "management_en": "Clip seedling tips before transplanting, install pheromone traps (5/acre), and conserve Trichogramma egg parasitoids.",
            "management_ta": "நடவுக்கு முன் நாற்று நுனியைக் கிள்ளி நடவும்; ஏக்கருக்கு 5 இனக்கவர்ச்சி பொறிகள் வைக்கவும்.",
        },
    ],
    "tomato": [
        {
            "name_en": "Whitefly & Tomato Fruit Borer",
            "name_ta": "வெள்ளை ஈ & காய்ப்புழு",
            "signs_en": "Tiny white flies under leaves spreading leaf curl virus; circular boreholes on developing fruits.",
            "signs_ta": "இலை அடியில் வெள்ளை ஈக்கள் மற்றும் காய்களில் வட்டத் துளைகள்.",
            "management_en": "Grow marigold trap crop border, install yellow sticky traps, and hand-pick bored fruits.",
            "management_ta": "வரப்புப் பயிராக செண்டுமல்லி நட்டு, மஞ்சள் ஒட்டும் பொறிகளை அமைக்கவும்.",
        },
    ],
    "cotton": [
        {
            "name_en": "Pink Bollworm & Whitefly",
            "name_ta": "இளஞ்சிவப்பு காய்ப்புழு & வெள்ளை ஈ",
            "signs_en": "Rosette flowers, damaged lint inside bolls, and sticky honeydew with sooty mold on leaves.",
            "signs_ta": "ரோஜாப்பூ போல் சுருண்ட பூக்கள், காய்களில் புழு துளை மற்றும் இலைகளில் பிசுபிசுப்பு.",
            "management_en": "Install pheromone traps for monitoring, maintain timely crop termination, and avoid synthetic pyrethroid overuse.",
            "management_ta": "இனக்கவர்ச்சி பொறிகள் அமைத்து பருத்திப் பருவம் முடிந்தவுடன் தட்டைகளை அழிக்கவும்.",
        },
    ],
    "chilli": [
        {
            "name_en": "Chilli Thrips & Yellow Mites",
            "name_ta": "மிளகாய் இலைப்பேன் & மஞ்சள் சிலந்தி",
            "signs_en": "Upward boat-shaped curling (thrips) or downward curling with bronzing underneath (mites).",
            "signs_ta": "இலைகள் மேல்நோக்கி படகு போல் சுருளுதல் (இலைப்பேன்) அல்லது கீழ்நோக்கி சுருளுதல் (சிலந்தி).",
            "management_en": "Use blue/yellow sticky traps, border barrier crops, and neem-based bio-sprays per horticulture advisory.",
            "management_ta": "நீல/மஞ்சள் ஒட்டும் பொறிகள் மற்றும் வேளாண் அலுவலர் ஆலோசனைப்படி வேப்ப எண்ணெய் மேலாண்மை.",
        },
    ],
    "maize": [
        {
            "name_en": "Fall Armyworm (Spodoptera frugiperda)",
            "name_ta": "படைப்புழு (Fall Armyworm)",
            "signs_en": "Ragged windowpane leaf feeding and wet sawdust-like frass inside maize whorls.",
            "signs_ta": "குருத்து இலைகளில் துளைகள் மற்றும் மரத்தூள் போன்ற கழிவுகள்.",
            "management_en": "Install pheromone traps early, encourage bird perches, and apply recommended Metarhizium/bio-control into whorls.",
            "management_ta": "ஆரம்பத்திலேயே இனக்கவர்ச்சி பொறிகள் மற்றும் பறவை தாங்கிகள் அமைத்து உயிரியல் கட்டுப்பாடு செய்யவும்.",
        },
    ],
}


GENERAL_PEST_ADVISORIES = [
    {
        "name_en": "General Foliar Scouting Advisory",
        "name_ta": "பொதுவான இலைப் பூச்சி கண்காணிப்பு",
        "signs_en": "Check leaf undersides for sap-sucking pests (aphids, whiteflies, thrips, mites) or chewing damage.",
        "signs_ta": "இலை அடியில் அசுவினி, வெள்ளை ஈ, இலைப்பேன் மற்றும் கடித்தல் சேதங்களை ஆய்வு செய்யவும்.",
        "management_en": "Install yellow/blue sticky traps and consult your local KVK for threshold-based IPM before spraying.",
        "management_ta": "மஞ்சள்/நீல ஒட்டும் பொறிகளை அமைத்து KVK ஆலோசனைப்படி IPM முறையைப் பின்பற்றவும்.",
    }
]


def screen_nutrient_and_pest_cues(image_path: str | Path, crop_slug: str = "auto") -> dict[str, Any]:
    """
    Screen leaf HSV color ratios for visual nutrient stress cues and pair with crop pest guidance.

    Note: Visual leaf screening is an indicator only; confirm soil nutrients via a Soil Health Test.
    """
    path = Path(image_path)
    img = cv2.imread(str(path))
    if img is None or img.size == 0:
        return {"available": False}

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h_img, w_img = img.shape[:2]

    green_mask = cv2.inRange(hsv, np.array([36, 30, 30], dtype=np.uint8), np.array([90, 255, 255], dtype=np.uint8))
    yellow_mask = cv2.inRange(hsv, np.array([18, 40, 60], dtype=np.uint8), np.array([35, 255, 255], dtype=np.uint8))
    brown_mask = cv2.inRange(hsv, np.array([5, 35, 20], dtype=np.uint8), np.array([17, 255, 190], dtype=np.uint8))

    leaf_pixels = max(1, int(np.count_nonzero(cv2.bitwise_or(green_mask, cv2.bitwise_or(yellow_mask, brown_mask)))))
    yellow_pct = round(float(np.count_nonzero(yellow_mask)) / leaf_pixels * 100.0, 2)
    brown_pct = round(float(np.count_nonzero(brown_mask)) / leaf_pixels * 100.0, 2)

    # Check border / margin scorch (outer 15% of leaf bounding box)
    border_mask = np.zeros((h_img, w_img), dtype=np.uint8)
    m_h, m_w = max(1, int(h_img * 0.18)), max(1, int(w_img * 0.18))
    border_mask[:m_h, :] = 255
    border_mask[-m_h:, :] = 255
    border_mask[:, :m_w] = 255
    border_mask[:, -m_w:] = 255
    edge_scorch_pct = round(float(np.count_nonzero(cv2.bitwise_and(brown_mask, border_mask))) / max(1, int(np.count_nonzero(brown_mask))) * 100.0, 1)

    nutrient_cues: list[dict[str, str]] = []
    if yellow_pct >= 18.0:
        nutrient_cues.append({
            "nutrient": "Nitrogen (N) / Iron (Fe) Chlorosis Cue",
            "nutrient_ta": "தழைச்சத்து (N) / இரும்புச்சத்து (Fe) பச்சைய சோகை அறிகுறி",
            "detail_en": f"Elevated leaf yellowing ({yellow_pct}% chlorotic tissue). Uniform yellowing on older leaves suggests Nitrogen deficiency; interveinal yellowing on young leaves suggests Iron/Zinc.",
            "detail_ta": f"இலையில் மஞ்சள் நிறம் அதிகமாக ({yellow_pct}%) உள்ளது. பழைய இலைகள் மஞ்சளானால் தழைச்சத்து குறைபாடு இருக்கலாம்; மண் பரிசோதனை மூலம் உறுதி செய்யவும்.",
        })
    if brown_pct >= 12.0 and edge_scorch_pct >= 35.0:
        nutrient_cues.append({
            "nutrient": "Potassium (K) Marginal Scorch / Tip Burn Cue",
            "nutrient_ta": "பொட்டாஷ் (K) இலை ஓரக் கருகல் அறிகுறி",
            "detail_en": f"Browning/necrosis ({brown_pct}%) concentrated near leaf margins may indicate Potassium deficiency or fungal blight overlap.",
            "detail_ta": f"இலை ஓரங்களில் பழுப்பு நிறக் கருகல் ({brown_pct}%) பொட்டாஷ் குறைபாடு அல்லது இலைக்கருகல் நோயால் ஏற்படலாம்.",
        })
    if not nutrient_cues:
        nutrient_cues.append({
            "nutrient": "Balanced Foliar Color",
            "nutrient_ta": "சீரான பசுமை நிறம்",
            "detail_en": f"No strong visual chlorosis ({yellow_pct}%) or marginal scorch ({brown_pct}%) cues detected.",
            "detail_ta": "கடுமையான சத்து குறைபாடு நிற மாற்றம் தென்படவில்லை.",
        })

    pests = CROP_PEST_CATALOG.get((crop_slug or "").lower(), GENERAL_PEST_ADVISORIES)
    return {
        "available": True,
        "yellow_pct": yellow_pct,
        "brown_pct": brown_pct,
        "nutrient_cues": nutrient_cues,
        "pest_advisories": pests,
    }
