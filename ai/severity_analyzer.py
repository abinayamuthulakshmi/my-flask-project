"""OpenCV HSV leaf segmentation & quantitative Plant Disease Severity analyzer."""

from pathlib import Path
from typing import Any
import cv2
import numpy as np


def analyze_leaf_severity(image_path: str | Path, save_overlay: bool = True) -> dict[str, Any]:
    """
    Segment leaf tissue vs chlorotic/necrotic lesions using HSV color thresholds.

    Computes real pixel-level affected leaf area percentage and optionally saves
    an annotated visual overlay image alongside the input file.
    """
    path = Path(image_path)
    img = cv2.imread(str(path))
    if img is None or img.size == 0:
        return {"available": False, "affected_pct": 0.0, "severity_level": "Unknown"}

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Healthy green foliage mask
    healthy_mask = cv2.inRange(
        hsv,
        np.array([36, 30, 30], dtype=np.uint8),
        np.array([90, 255, 255], dtype=np.uint8),
    )

    # Chlorotic yellow / rust / brown blight lesion mask
    lesion_color_mask = cv2.inRange(
        hsv,
        np.array([8, 35, 25], dtype=np.uint8),
        np.array([35, 255, 255], dtype=np.uint8),
    )

    # Combine green + lesion hues and apply morphological closing to form the leaf region
    leaf_region = cv2.bitwise_or(healthy_mask, lesion_color_mask)
    kernel = np.ones((5, 5), np.uint8)
    leaf_region = cv2.morphologyEx(leaf_region, cv2.MORPH_CLOSE, kernel)

    # Dark necrotic spots enclosed inside the leaf silhouette (low Value inside leaf hull)
    dark_spots = cv2.inRange(
        hsv,
        np.array([0, 20, 10], dtype=np.uint8),
        np.array([180, 255, 65], dtype=np.uint8),
    )
    leaf_hull = cv2.dilate(leaf_region, kernel, iterations=2)
    necrotic_mask = cv2.bitwise_and(dark_spots, leaf_hull)

    diseased_mask = cv2.bitwise_or(lesion_color_mask, necrotic_mask)
    total_leaf_mask = cv2.bitwise_or(healthy_mask, diseased_mask)

    total_pixels = int(np.count_nonzero(total_leaf_mask))
    if total_pixels < 100:
        return {
            "available": False,
            "affected_pct": 0.0,
            "severity_level": "Not enough leaf pixels",
            "severity_label_en": "Unable to isolate leaf boundaries clearly",
            "severity_label_ta": "இலைப் பகுதியைத் தெளிவாகப் பிரிக்க முடியவில்லை",
            "overlay_url": None,
        }

    diseased_pixels = int(np.count_nonzero(diseased_mask))
    affected_pct = round((diseased_pixels / total_pixels) * 100.0, 2)

    if affected_pct < 5.0:
        level = "Minimal"
        label_en = f"Minimal / Healthy ({affected_pct:.1f}% discolored area)"
        label_ta = f"மிகக் குறைவு / ஆரோக்கியம் ({affected_pct:.1f}% பாதிப்பு)"
    elif affected_pct < 20.0:
        level = "Mild"
        label_en = f"Mild Severity ({affected_pct:.1f}% leaf area affected)"
        label_ta = f"லேசான தீவிரம் ({affected_pct:.1f}% இலைப் பகுதி பாதிப்பு)"
    elif affected_pct < 45.0:
        level = "Moderate"
        label_en = f"Moderate Severity ({affected_pct:.1f}% leaf area affected)"
        label_ta = f"மிதமான தீவிரம் ({affected_pct:.1f}% இலைப் பகுதி பாதிப்பு)"
    else:
        level = "Severe"
        label_en = f"Severe Infection ({affected_pct:.1f}% leaf area affected)"
        label_ta = f"தீவிர பாதிப்பு ({affected_pct:.1f}% இலைப் பகுதி பாதிப்பு)"

    overlay_url = None
    if save_overlay:
        overlay = img.copy()
        # Tint diseased lesion pixels bright coral-red for visual inspection
        highlight = np.zeros_like(img)
        highlight[diseased_mask > 0] = (30, 40, 235)
        blended = cv2.addWeighted(overlay, 0.72, highlight, 0.28, 0)
        mask_bool = diseased_mask > 0
        overlay[mask_bool] = blended[mask_bool]
        overlay_path = path.parent / f"sev_{path.name}"
        cv2.imwrite(str(overlay_path), overlay)
        overlay_url = f"/static/uploads/{overlay_path.name}"

    return {
        "available": True,
        "affected_pct": affected_pct,
        "severity_level": level,
        "severity_label_en": label_en,
        "severity_label_ta": label_ta,
        "overlay_url": overlay_url,
    }
