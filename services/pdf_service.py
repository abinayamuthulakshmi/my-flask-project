"""ReportLab PDF generator for crop disease detection reports."""

import io
from pathlib import Path
from typing import Any
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from config import Config


def generate_scan_pdf(scan: dict[str, Any], disease: dict[str, Any] | None) -> bytes:
    """Build a clean, structured PDF report for a disease detection record."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AgriTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#14532d"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "AgriSub",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#4b5563"),
        spaceAfter=14,
    )
    section_style = ParagraphStyle(
        "AgriSection",
        parent=styles["Heading3"],
        fontSize=12,
        textColor=colors.HexColor("#166534"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "AgriBody",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#1f2937"),
    )

    story = [
        Paragraph("AgriSmart AI — Crop Disease Analysis Report", title_style),
        Paragraph("AI-Based Multi-Crop Disease Detection & Smart Farmer Assistance System", subtitle_style),
    ]

    # Summary Table
    confidence_pct = f"{float(scan.get('confidence_score', 0.0)) * 100:.2f}%"
    status_label = "Healthy" if scan.get("is_healthy") else "Disease Detected"
    if scan.get("is_unsupported"):
        status_label = "Uncertain / Unsupported Crop"
    elif scan.get("is_low_confidence"):
        status_label = f"{status_label} (Low Confidence Warning)"

    summary_rows = [
        ["Scan ID", f"#{scan.get('id', '-')}"],
        ["Scan Date", str(scan.get("created_at", "-"))],
        ["Crop", str(scan.get("predicted_crop_name", "-"))],
        ["Diagnosis", str(scan.get("predicted_disease_name", "-"))],
        ["Status", status_label],
        ["AI Confidence Score", confidence_pct],
        ["Crop Selection Mode", str(scan.get("selected_crop_mode", "auto"))],
        ["Severity Assessment", str(scan.get("severity_assessment") or "Not assessed by model")],
    ]

    table = Table(summary_rows, colWidths=[5.2 * cm, 11.8 * cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#ecfdf5")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#14532d")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbf7d0")),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(table)
    story.append(Spacer(1, 12))

    # Leaf Image Preview if file exists
    rel_img = str(scan.get("image_path") or "").lstrip("/")
    img_path = Config.BASE_DIR / rel_img
    if img_path.is_file():
        try:
            story.append(Paragraph("Analyzed Leaf Sample", section_style))
            story.append(Image(str(img_path), width=6.5 * cm, height=5.0 * cm, kind="proportional"))
            story.append(Spacer(1, 10))
        except Exception:
            pass

    if disease:
        sections = [
            ("Disease Description", disease.get("description_en", "")),
            ("Observed Symptoms", disease.get("symptoms_en", "")),
            ("Possible Causes", disease.get("causes_en", "")),
            ("Prevention Methods", disease.get("prevention_en", "")),
            ("Treatment & Crop Management", disease.get("treatment_en", "")),
            ("Weather Risk Awareness", disease.get("weather_risk_en", "")),
            ("Expert Consultation Guidance", disease.get("expert_guidance_en", "")),
        ]
        for heading, text in sections:
            if text:
                story.append(Paragraph(heading, section_style))
                story.append(Paragraph(text, body_style))

    story.append(Spacer(1, 14))
    story.append(
        Paragraph(
            "Advisory Note: AI predictions assist scouting and are not a substitute for field verification. "
            "Consult a certified Krishi Vigyan Kendra (KVK) or State Agriculture Officer before applying chemical treatments or dosages.",
            subtitle_style,
        )
    )

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes

