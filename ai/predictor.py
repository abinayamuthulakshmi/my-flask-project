"""Real TensorFlow/Keras MobileNetV2 inference engine for crop disease detection."""

import json
import threading
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image, ImageOps
from config import Config

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL = None
_CACHED_BACKEND: str | None = None
_CACHED_CLASSES: list[str] | None = None


def is_model_ready() -> bool:
    """Return True if class_indices.json and either a .keras or offline .tflite model exist."""
    has_classes = Path(Config.CLASS_INDICES_PATH).is_file()
    has_keras = Path(Config.MODEL_PATH).is_file()
    has_tflite = Path(Config.TFLITE_MODEL_PATH).is_file()
    return has_classes and (has_keras or has_tflite)


def _load_model_and_classes(prefer_tflite: bool = False):
    """Thread-safe lazy loader for Keras (.keras) or offline TFLite (.tflite) model."""
    global _CACHED_MODEL, _CACHED_BACKEND, _CACHED_CLASSES
    with _MODEL_LOCK:
        wanted = "tflite" if (prefer_tflite and Path(Config.TFLITE_MODEL_PATH).is_file()) else (
            "keras" if Path(Config.MODEL_PATH).is_file() else "tflite"
        )
        if _CACHED_MODEL is not None and _CACHED_CLASSES is not None and _CACHED_BACKEND == wanted:
            return _CACHED_MODEL, _CACHED_BACKEND, _CACHED_CLASSES

        if not is_model_ready():
            return None, None, None

        import tensorflow as tf

        raw_indices = json.loads(Path(Config.CLASS_INDICES_PATH).read_text(encoding="utf-8"))
        if raw_indices and all(str(k).isdigit() for k in raw_indices.keys()):
            ordered = [raw_indices[str(i)] for i in range(len(raw_indices))]
        else:
            ordered = [k for k, _ in sorted(raw_indices.items(), key=lambda kv: int(kv[1]))]

        if wanted == "tflite":
            interpreter = tf.lite.Interpreter(model_path=Config.TFLITE_MODEL_PATH)
            interpreter.allocate_tensors()
            _CACHED_MODEL = interpreter
            _CACHED_BACKEND = "tflite"
        else:
            _CACHED_MODEL = tf.keras.models.load_model(Config.MODEL_PATH, compile=False)
            _CACHED_BACKEND = "keras"

        _CACHED_CLASSES = ordered
        return _CACHED_MODEL, _CACHED_BACKEND, _CACHED_CLASSES


def reload_model_cache() -> bool:
    """Clear cached model so an updated model file on disk is loaded on next scan."""
    global _CACHED_MODEL, _CACHED_BACKEND, _CACHED_CLASSES
    with _MODEL_LOCK:
        _CACHED_MODEL = None
        _CACHED_BACKEND = None
        _CACHED_CLASSES = None
    return is_model_ready()


def _preprocess_image(image_path: str | Path) -> np.ndarray:
    """Load an upright RGB image resized to 224x224 in [0, 255] float32 expected by the model graph.

    Note: `build_mobilenetv2_model` in `ai/train_model.py` applies `mobilenet_v2.preprocess_input`
    inside the model layers themselves, matching `tf.keras.utils.image_dataset_from_directory`.
    Passing raw [0, 255] floats here avoids double-scaling pixels to [-1, -1].
    """
    with Image.open(image_path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB").resize(
            Config.IMAGE_SIZE, Image.Resampling.BILINEAR
        )
        arr = np.asarray(rgb, dtype=np.float32)

    return np.expand_dims(arr, axis=0)


def _split_class_key(class_key: str) -> tuple[str, str]:
    """Split 'Crop___Disease_Name' into human-readable crop and disease names."""
    if "___" in class_key:
        crop_part, disease_part = class_key.split("___", 1)
    else:
        crop_part, disease_part = "Unknown", class_key
    return crop_part.replace("_", " ").strip(), disease_part.replace("_", " ").strip()


def predict_disease(image_path: str | Path, selected_crop: str = "auto", prefer_offline: bool = False) -> dict[str, Any]:
    """
    Run real MobileNetV2 (.keras or offline .tflite) inference on a validated leaf image.

    Never fabricates random or hardcoded predictions when the model is absent.
    """
    if not is_model_ready():
        return {
            "model_available": False,
            "error_en": (
                "Trained MobileNetV2 model file was not found in 'models/'. "
                "Please train the real model using 'ai/train_colab.ipynb' (Google Colab) or 'ai/train_model.py' "
                "and place 'agrismart_mobilenetv2.keras' (or offline '.tflite') and 'class_indices.json' in 'models/'."
            ),
            "error_ta": (
                "'models/' கோப்புறையில் பயிற்சி பெற்ற MobileNetV2 மாதிரி கோப்பு இல்லை. "
                "'ai/train_colab.ipynb' அல்லது 'ai/train_model.py' மூலம் மாதிரியைப் பயிற்சி செய்து 'models/' கோப்புறையில் சேர்க்கவும்."
            ),
        }

    model, backend, class_names = _load_model_and_classes(prefer_tflite=prefer_offline)
    if model is None or not class_names:
        return {
            "model_available": False,
            "error_en": "Model could not be loaded. Verify the .keras/.tflite model and class_indices.json files.",
            "error_ta": "AI மாதிரியை ஏற்ற முடியவில்லை. மாதிரி கோப்புகளைச் சரிபார்க்கவும்.",
        }

    batch = _preprocess_image(image_path)
    if backend == "tflite":
        input_details = model.get_input_details()
        output_details = model.get_output_details()
        model.set_tensor(input_details[0]["index"], batch.astype(np.float32))
        model.invoke()
        probs = np.asarray(model.get_tensor(output_details[0]["index"])[0], dtype=np.float64)
    else:
        preds = model.predict(batch, verbose=0)
        probs = np.asarray(preds[0] if isinstance(preds, (list, tuple)) else preds)[0]
        probs = np.asarray(probs, dtype=np.float64)

    if probs.shape[0] != len(class_names):
        return {
            "model_available": False,
            "error_en": f"Model output classes ({probs.shape[0]}) do not match class_indices.json ({len(class_names)}).",
            "error_ta": "மாதிரி வெளியீடு மற்றும் class_indices.json பொருந்தவில்லை.",
        }

    # Global top-3 predictions
    sorted_idx = np.argsort(probs)[::-1]
    top_predictions = []
    for idx in sorted_idx[:3]:
        ck = class_names[int(idx)]
        crop_n, dis_n = _split_class_key(ck)
        top_predictions.append({
            "class_key": ck,
            "crop_name": crop_n,
            "disease_name": dis_n,
            "confidence": round(float(probs[int(idx)]), 4),
        })

    global_best_idx = int(sorted_idx[0])
    chosen_idx = global_best_idx
    crop_mismatch_warning = False

    if selected_crop and selected_crop != "auto":
        alias_map = {
            "corn": "maize",
            "paddy": "rice",
            "brinjal": "eggplant",
            "pepper": "chilli",
        }
        crop_prefix = alias_map.get(selected_crop.strip().lower(), selected_crop.strip().lower())
        matching_indices = [
            i for i, ck in enumerate(class_names)
            if ck.lower().startswith(f"{crop_prefix}___") or ck.lower().startswith(f"{crop_prefix}_")
        ]
        if not matching_indices:
            g_conf = float(probs[global_best_idx])
            g_crop, g_dis = _split_class_key(class_names[global_best_idx])
            return {
                "model_available": True,
                "backend": backend,
                "predicted_class_key": class_names[global_best_idx],
                "predicted_crop_name": g_crop,
                "predicted_disease_name": g_dis,
                "confidence_score": round(g_conf, 4),
                "is_healthy": "healthy" in class_names[global_best_idx].lower() and g_conf >= Config.CONFIDENCE_THRESHOLD,
                "is_low_confidence": True,
                "is_unsupported": True,
                "crop_mismatch_warning": True,
                "severity_assessment": None,
                "top_predictions": top_predictions,
            }

        chosen_idx = max(matching_indices, key=lambda i: float(probs[i]))
        global_crop = _split_class_key(class_names[global_best_idx])[0].lower()
        if global_crop != crop_prefix and float(probs[global_best_idx]) >= Config.CONFIDENCE_THRESHOLD:
            crop_mismatch_warning = True

    chosen_key = class_names[chosen_idx]
    confidence = float(probs[chosen_idx])
    crop_name, disease_name = _split_class_key(chosen_key)

    is_unsupported = confidence < Config.CONFIDENCE_THRESHOLD
    is_low_confidence = confidence < Config.LOW_CONFIDENCE_THRESHOLD
    is_healthy = "healthy" in chosen_key.lower() and not is_unsupported

    return {
        "model_available": True,
        "backend": backend,
        "predicted_class_key": chosen_key,
        "predicted_crop_name": crop_name,
        "predicted_disease_name": disease_name,
        "confidence_score": round(confidence, 4),
        "is_healthy": is_healthy,
        "is_low_confidence": is_low_confidence,
        "is_unsupported": is_unsupported,
        "crop_mismatch_warning": crop_mismatch_warning,
        "severity_assessment": None,  # Single-label classifier does not output severity
        "top_predictions": top_predictions,
    }

