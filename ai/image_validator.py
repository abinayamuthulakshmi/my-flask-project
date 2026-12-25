"""OpenCV + ImageNet MobileNetV2 validation for blurry, invalid, or non-leaf/non-plant images."""

import threading
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from config import Config

_GATE_LOCK = threading.Lock()
_IMAGENET_GATE = None

INVALID_LEAF_MSG_EN = "Invalid Image! Please upload a valid plant leaf image."
INVALID_LEAF_MSG_TA = "தவறான படம்! சரியான தாவர இலைப் படத்தைப் பதிவேற்றவும்."
INVALID_LEAF_MSG_HI = "अमान्य छवि! कृपया एक मान्य पौधे की पत्ती की छवि अपलोड करें।"

# ImageNet-1k non-plant keywords covering humans/clothing, vehicles, buildings,
# indoor scenes, furniture, electronics, food/everyday items (excluding leaves/plants/produce).
HUMAN_AND_APPAREL_KEYWORDS = {
    "suit", "gown", "vestment", "academic_gown", "kimono", "sarong", "jersey",
    "sweatshirt", "trench_coat", "lab_coat", "miniskirt", "jean",
    "bikini", "maillot", "poncho", "cloak", "fur_coat", "pajama",
    "brassiere", "wig", "lipstick", "sunglass", "sunglasses", "neck_brace",
    "bowtie", "windsor_tie", "sombrero", "cowboy_hat", "military_uniform",
    "mortarboard", "apron", "swimming_trunks", "groom", "ballplayer", "scuba_diver",
    "hair_spray", "mask", "oxygen_mask", "backpack", "shower_cap",
    "cowboy_boot", "running_shoe", "sandal", "loafer",
}

VEHICLE_KEYWORDS = {
    "sports_car", "convertible", "minivan", "cab", "ambulance", "fire_engine",
    "pickup", "limousine", "school_bus", "motorcycle", "moped", "motor_scooter",
    "bicycle", "mountain_bike", "car_wheel", "tractor", "harvester", "thresher",
    "trailer_truck", "moving_van", "garbage_truck", "jeep", "racer", "go-kart",
    "golfcart", "trolleybus", "passenger_car", "bullet_train", "steam_locomotive",
    "airliner", "warplane", "helicopter", "container_ship", "speedboat", "lifeboat",
    "canoe", "gondola", "snowmobile", "snowplow", "forklift", "tow_truck",
    "recreational_vehicle", "beach_wagon", "police_van", "model_t", "freight_car",
}

BUILDING_AND_SCENE_KEYWORDS = {
    "church", "palace", "monastery", "mosque", "castle", "cinema", "restaurant",
    "library", "lighthouse", "suspension_bridge", "steel_arch_bridge", "viaduct",
    "mobile_home", "patio", "boathouse", "barbershop", "bakery", "grocery_store",
    "toyshop", "shoe_shop", "bookshop", "butcher_shop", "confectionery", "barn",
    "tile_roof", "dome", "stupa", "bannister", "prison", "triumphal_arch",
    "fountain", "obelisk", "bell_cote", "megalith", "cliff_dwelling", "dam",
    "dock", "pier", "water_tower", "solar_dish", "street_sign", "traffic_light",
}

INDOOR_AND_OBJECT_KEYWORDS = {
    "monitor", "laptop", "notebook", "cellular_telephone", "desktop_computer",
    "television", "keyboard", "mouse", "remote_control", "ipod", "printer",
    "photocopier", "refrigerator", "microwave", "washer", "vacuum",
    "dining_table", "desk", "sofa", "studio_couch", "wardrobe", "bookcase",
    "throne", "stage", "theater_curtain", "rocking_chair", "folding_chair",
    "barber_chair", "four-poster", "cradle", "crib", "entertainment_center",
}

STRICT_NON_PLANT_KEYWORDS = (
    HUMAN_AND_APPAREL_KEYWORDS
    | VEHICLE_KEYWORDS
    | BUILDING_AND_SCENE_KEYWORDS
    | INDOOR_AND_OBJECT_KEYWORDS
)


def _is_animal_index(class_idx: int) -> bool:
    """Return True for vertebrate/vertebrate-animal ImageNet classes (fish, birds, dogs, cats, livestock, wildlife)."""
    if 0 <= class_idx <= 24:
        return True
    if 80 <= class_idx <= 100:
        return True
    if 127 <= class_idx <= 299:
        return True
    if 330 <= class_idx <= 397:
        return True
    if class_idx in (101, 102, 103, 104, 105, 106):  # tusker, echidna, platypus, wallaby, koala, wombat
        return True
    return False


def _get_imagenet_gate():
    """Lazy-load pretrained ImageNet MobileNetV2 once for non-plant subject rejection."""
    global _IMAGENET_GATE
    with _GATE_LOCK:
        if _IMAGENET_GATE is not None:
            return _IMAGENET_GATE
        import tensorflow as tf
        _IMAGENET_GATE = tf.keras.applications.MobileNetV2(weights="imagenet", include_top=True)
        return _IMAGENET_GATE


def _detect_non_plant_subject(
    img_bgr: np.ndarray, green_ratio: float, exg_ratio: float
) -> tuple[bool, str]:
    """
    Use ImageNet MobileNetV2 on both the full image and center ROI to reject
    humans, animals, vehicles, buildings, and indoor/unrelated objects.
    """
    try:
        import tensorflow as tf

        gate = _get_imagenet_gate()
        h, w = img_bgr.shape[:2]
        center = img_bgr[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
        views = [img_bgr]
        if center.size > 0 and center.shape[0] >= 32 and center.shape[1] >= 32:
            views.append(center)

        batch_arr = np.stack([
            cv2.cvtColor(cv2.resize(v, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32)
            for v in views
        ])
        batch = tf.keras.applications.mobilenet_v2.preprocess_input(batch_arr)
        preds_batch = gate.predict(batch, verbose=0)

        decoded_batch = tf.keras.applications.mobilenet_v2.decode_predictions(preds_batch, top=5)
        strong_foliage = green_ratio >= 0.42 and exg_ratio >= 0.42

        for preds, top5 in zip(preds_batch, decoded_batch):
            top5_indices = np.argsort(preds)[::-1][:5]
            for rank_idx, (_, label, prob) in enumerate(top5):
                cls_idx = int(top5_indices[rank_idx])
                lbl = label.lower()
                p = float(prob)

                is_animal = _is_animal_index(cls_idx)
                is_strict_kw = lbl in STRICT_NON_PLANT_KEYWORDS

                if not (is_animal or is_strict_kw):
                    continue

                if strong_foliage:
                    # Only reject strong-foliage scenes when a dominant person/clothing/animal/vehicle/building is clear
                    if p >= 0.22:
                        return True, label.replace("_", " ")
                else:
                    if p >= 0.08:
                        return True, label.replace("_", " ")
    except Exception:
        pass
    return False, ""


def validate_leaf_image(image_path: str | Path) -> dict[str, Any]:
    """
    Validate an uploaded image before AI crop/disease classification.

    Checks:
    1. Readable, non-corrupted image via OpenCV.
    2. Minimum width & height resolution.
    3. Brightness bounds (too dark or washed out) & minimum contrast (non-blank).
    4. Blur detection using Variance of Laplacian.
    5. Chlorophyll green HSV + Excess Green (ExG = 2G - R - B) foliage presence.
    6. ImageNet MobileNetV2 gate rejecting humans, animals, vehicles, buildings, and objects.
    """
    path = Path(image_path)
    if not path.is_file():
        return {
            "valid": False,
            "reason_code": "file_missing",
            "message_en": INVALID_LEAF_MSG_EN,
            "message_ta": INVALID_LEAF_MSG_TA,
            "message_hi": INVALID_LEAF_MSG_HI,
        }

    img = cv2.imread(str(path))
    if img is None or img.size == 0:
        return {
            "valid": False,
            "reason_code": "invalid_image",
            "message_en": f"{INVALID_LEAF_MSG_EN} (Unreadable or corrupted file.)",
            "message_ta": f"{INVALID_LEAF_MSG_TA} (சேதமடைந்த கோப்பு.)",
            "message_hi": f"{INVALID_LEAF_MSG_HI} (फ़ाइल क्षतिग्रस्त है।)",
        }

    height, width = img.shape[:2]
    if width < Config.MIN_IMAGE_WIDTH or height < Config.MIN_IMAGE_HEIGHT:
        return {
            "valid": False,
            "reason_code": "low_resolution",
            "message_en": f"Invalid Image! Image resolution ({width}x{height}) is too small. Please upload a valid plant leaf image (min {Config.MIN_IMAGE_WIDTH}x{Config.MIN_IMAGE_HEIGHT}).",
            "message_ta": f"தவறான படம்! படத்தின் அளவு ({width}x{height}) மிகவும் சிறியது. குறைந்தது {Config.MIN_IMAGE_WIDTH}x{Config.MIN_IMAGE_HEIGHT} அளவுள்ள தாவர இலைப் படத்தைப் பதிவேற்றவும்.",
            "message_hi": f"अमान्य छवि! रिज़ॉल्यूशन ({width}x{height}) बहुत छोटा है। कृपया स्पष्ट पौधे की पत्ती की छवि अपलोड करें।",
        }

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    if mean_brightness < 22.0 or mean_brightness > 245.0 or contrast_std < 12.0:
        return {
            "valid": False,
            "reason_code": "unclear_lighting",
            "message_en": f"Invalid Image! Lighting or contrast is unclear (brightness {mean_brightness:.0f}). Please upload a valid plant leaf image taken in clear daylight.",
            "message_ta": "தவறான படம்! வெளிச்சம் தெளிவாக இல்லை. நல்ல பகல் வெளிச்சத்தில் எடுக்கப்பட்ட தாவர இலைப் படத்தைப் பதிவேற்றவும்.",
            "message_hi": "अमान्य छवि! रोशनी या स्पष्टता बहुत कम है। कृपया दिन के उजाले में ली गई पत्ती की स्पष्ट छवि अपलोड करें।",
        }

    # Chlorophyll green HSV + Excess Green (ExG = 2G - R - B) foliage check
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(
        hsv,
        np.array([25, 25, 25], dtype=np.uint8),
        np.array([95, 255, 255], dtype=np.uint8),
    )
    total_px = float(height * width)
    green_ratio = float(np.count_nonzero(green_mask)) / total_px

    b, g, r = cv2.split(img.astype(np.int16))
    exg_ratio = float(np.count_nonzero((2 * g - r - b) > 10)) / total_px

    lap_map = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(lap_map.var())
    fg_mask = green_mask > 0
    fg_lap_var = float(lap_map[fg_mask].var()) if int(np.count_nonzero(fg_mask)) > 100 else 0.0
    effective_sharpness = max(lap_var, fg_lap_var)

    # Reject blurry/unclear images (e.g. out-of-focus uploads); allow isolated studio leaves if leaf ROI is crisp
    if effective_sharpness < min(Config.BLUR_LAPLACIAN_THRESHOLD, 12.0) or (
        lap_var < Config.BLUR_LAPLACIAN_THRESHOLD and fg_lap_var < 60.0 and green_ratio < 0.85
    ):
        return {
            "valid": False,
            "reason_code": "blurry",
            "blur_score": round(lap_var, 2),
            "message_en": f"Invalid Image! Photo is too blurry (sharpness {lap_var:.1f} < {Config.BLUR_LAPLACIAN_THRESHOLD:.0f}). Please upload a sharp, valid plant leaf image.",
            "message_ta": f"தவறான படம்! படம் மிகவும் மங்கலாக உள்ளது ({lap_var:.1f}). தெளிவான தாவர இலைப் படத்தைப் பதிவேற்றவும்.",
            "message_hi": f"अमान्य छवि! फोटो बहुत धुंधली है (तीव्रता {lap_var:.1f})। कृपया साफ़ और केंद्रित पत्ती की छवि अपलोड करें।",
        }

    # Allow narrow blades (e.g., Rice on clean studio backgrounds >= 4.5%) ONLY when leaf pixels are crisp
    min_foliage = 0.045 if fg_lap_var >= 150.0 else 0.14
    if green_ratio < min_foliage and exg_ratio < (0.045 if fg_lap_var >= 150.0 else 0.12):
        return {
            "valid": False,
            "reason_code": "non_leaf",
            "foliage_ratio": round(green_ratio, 4),
            "message_en": INVALID_LEAF_MSG_EN,
            "message_ta": INVALID_LEAF_MSG_TA,
            "message_hi": INVALID_LEAF_MSG_HI,
        }

    is_non_plant, detected_obj = _detect_non_plant_subject(img, green_ratio, exg_ratio)
    if is_non_plant:
        return {
            "valid": False,
            "reason_code": "non_leaf_object",
            "detected_subject": detected_obj,
            "message_en": f"{INVALID_LEAF_MSG_EN} (Detected non-plant subject: '{detected_obj}'.)",
            "message_ta": f"{INVALID_LEAF_MSG_TA} ('{detected_obj}' போன்ற பிற பொருள் கண்டறியப்பட்டது.)",
            "message_hi": f"{INVALID_LEAF_MSG_HI} (गैर-पौधा विषय '{detected_obj}' पाया गया।)",
        }

    return {
        "valid": True,
        "width": width,
        "height": height,
        "blur_score": round(lap_var, 2),
        "brightness": round(mean_brightness, 2),
        "foliage_ratio": round(green_ratio, 4),
        "exg_ratio": round(exg_ratio, 4),
    }
