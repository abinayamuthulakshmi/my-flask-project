"""OpenCV-based validation for blurry, invalid, dark, or non-leaf images."""

from pathlib import Path
from typing import Any
import cv2
import numpy as np
from config import Config


def validate_leaf_image(image_path: str | Path) -> dict[str, Any]:
    """
    Validate an uploaded image before AI disease classification.

    Checks:
    1. Readable image via OpenCV (catches corrupt/invalid files).
    2. Minimum width & height resolution.
    3. Brightness bounds (too dark or washed out).
    4. Blur detection using Variance of Laplacian.
    5. Foliar color check (green/yellow-brown leaf hues) to flag obvious non-plant images.
    """
    path = Path(image_path)
    if not path.is_file():
        return {
            "valid": False,
            "reason_code": "file_missing",
            "message_en": "Uploaded image file could not be found.",
            "message_ta": "பதிவேற்றிய படக் கோப்பு கிடைக்கவில்லை.",
        }

    img = cv2.imread(str(path))
    if img is None or img.size == 0:
        return {
            "valid": False,
            "reason_code": "invalid_image",
            "message_en": "Invalid or corrupted image file. Please upload a valid JPG, PNG, or WEBP photo.",
            "message_ta": "தவறான அல்லது சேதமடைந்த படக் கோப்பு. சரியான JPG, PNG அல்லது WEBP படத்தைப் பதிவேற்றவும்.",
        }

    height, width = img.shape[:2]
    if width < Config.MIN_IMAGE_WIDTH or height < Config.MIN_IMAGE_HEIGHT:
        return {
            "valid": False,
            "reason_code": "low_resolution",
            "message_en": f"Image resolution ({width}x{height}) is too small. Minimum required is {Config.MIN_IMAGE_WIDTH}x{Config.MIN_IMAGE_HEIGHT}.",
            "message_ta": f"படத்தின் அளவு ({width}x{height}) மிகவும் சிறியது. குறைந்தது {Config.MIN_IMAGE_WIDTH}x{Config.MIN_IMAGE_HEIGHT} தேவை.",
        }

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))
    if mean_brightness < 22.0:
        return {
            "valid": False,
            "reason_code": "too_dark",
            "message_en": "Image is too dark for reliable leaf inspection. Please take the photo in better daylight.",
            "message_ta": "படம் மிகவும் இருட்டாக உள்ளது. நல்ல வெளிச்சத்தில் படம் எடுத்துப் பதிவேற்றவும்.",
        }
    if mean_brightness > 245.0:
        return {
            "valid": False,
            "reason_code": "overexposed",
            "message_en": "Image is overly bright/washed out. Avoid direct glare and retake the photo.",
            "message_ta": "படம் அதிக வெளிச்சமாக உள்ளது. நேரடி ஒளி பிரதிபலிப்பு இல்லாமல் படம் எடுக்கவும்.",
        }

    # Blur detection via Laplacian variance
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < Config.BLUR_LAPLACIAN_THRESHOLD:
        return {
            "valid": False,
            "reason_code": "blurry",
            "blur_score": round(lap_var, 2),
            "message_en": f"Image appears blurry (sharpness score {lap_var:.1f} < {Config.BLUR_LAPLACIAN_THRESHOLD:.0f}). Hold the camera steady and focus closely on the leaf.",
            "message_ta": f"படம் மங்கலாக உள்ளது (தெளிவு மதிப்பெண் {lap_var:.1f}). கேமராவை அசைக்காமல் இலையை அருகில் தெளிவாகப் படம் பிடிக்கவும்.",
        }

    # Check for plant/foliage hues (green + diseased yellow/brown hues in HSV)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # OpenCV Hue range is 0..179; plant greens & yellow-brown lesions fall mostly within H: 10..95, S >= 25, V >= 25
    foliage_mask = cv2.inRange(
        hsv,
        np.array([10, 25, 25], dtype=np.uint8),
        np.array([95, 255, 255], dtype=np.uint8),
    )
    foliage_ratio = float(np.count_nonzero(foliage_mask)) / float(height * width)

    if foliage_ratio < Config.MIN_GREEN_RATIO:
        return {
            "valid": False,
            "reason_code": "non_leaf",
            "foliage_ratio": round(foliage_ratio, 4),
            "message_en": "No clear plant leaf foliage detected in this image. Please upload a close-up photo of a crop leaf.",
            "message_ta": "இந்தப் படத்தில் பயிர் இலை தெளிவாகத் தெரியவில்லை. பயிர் இலையின் நெருக்கமான படத்தைப் பதிவேற்றவும்.",
        }

    return {
        "valid": True,
        "width": width,
        "height": height,
        "blur_score": round(lap_var, 2),
        "brightness": round(mean_brightness, 2),
        "foliage_ratio": round(foliage_ratio, 4),
    }

