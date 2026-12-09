"""Export building damage predictions to GeoJSON, CSV, and PDF assessment reports."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.app.models.entities import AssessmentJob, BuildingFeature, Event

DECISION_SUPPORT_DISCLAIMER = (
    "DECISION SUPPORT ONLY: Outputs are image-derived estimates from overhead imagery and "
    "require validation by qualified analysts or field teams. A 'no_damage' prediction does not "
    "certify structural safety, and 'destroyed' is not an official engineering inspection."
)


def build_geojson_export(
    event: Event,
    features: list[BuildingFeature],
    imagery_dates: dict[str, str | None],
) -> dict[str, Any]:
    geojson_features = []
    for f in features:
        geojson_features.append(
            {
                "type": "Feature",
                "id": f.id,
                "geometry": f.geom_geojson,
                "properties": {
                    "feature_id": f.id,
                    "event_id": f.event_id,
                    "job_id": f.job_id,
                    "damage_class": f.damage_class,
                    "confidence": round(float(f.confidence), 4),
                    "probabilities": f.probabilities_json,
                    "review_status": f.review_status,
                    "area_sq_m": round(float(f.area_sq_m), 2),
                    "source_tile": f.source_tile,
                    "model_version": f.model_version,
                    "pre_acquisition_time": imagery_dates.get("pre"),
                    "post_acquisition_time": imagery_dates.get("post"),
                    "created_at": f.created_at.isoformat() if f.created_at else None,
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "name": f"{event.title}_damage_assessment",
        "metadata": {
            "event_id": event.id,
            "event_title": event.title,
            "hazard_type": event.hazard_type,
            "event_date": event.event_date,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "imagery_dates": imagery_dates,
            "disclaimer": DECISION_SUPPORT_DISCLAIMER,
        },
        "features": geojson_features,
    }


def build_csv_export(
    event: Event,
    features: list[BuildingFeature],
    imagery_dates: dict[str, str | None],
) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "feature_id",
            "event_id",
            "event_title",
            "damage_class",
            "confidence",
            "review_status",
            "area_sq_m",
            "centroid_lon",
            "centroid_lat",
            "source_tile",
            "model_version",
            "pre_acquisition_time",
            "post_acquisition_time",
        ]
    )
    for f in features:
        c_lon = (f.min_lon + f.max_lon) / 2.0
        c_lat = (f.min_lat + f.max_lat) / 2.0
        writer.writerow(
            [
                f.id,
                f.event_id,
                event.title,
                f.damage_class,
                round(float(f.confidence), 4),
                f.review_status,
                round(float(f.area_sq_m), 2),
                round(c_lon, 6),
                round(c_lat, 6),
                f.source_tile or "",
                f.model_version,
                imagery_dates.get("pre") or "",
                imagery_dates.get("post") or "",
            ]
        )
    return buf.getvalue()


def build_pdf_export(
    event: Event,
    summary: dict[str, Any],
    latest_job: AssessmentJob | None,
) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title=f"Damage Assessment - {event.title}")
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Geospatial AI Disaster Damage Assessment Report", styles["Title"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(f"<b>Event:</b> {event.title}", styles["Normal"]))
    story.append(
        Paragraph(
            f"<b>Hazard Type:</b> {event.hazard_type.title()} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Event Date:</b> {event.event_date}",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"<b>AOI Area:</b> {summary['aoi_area_sq_km']:.3f} sq km &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Model Version:</b> {summary.get('latest_model_version') or 'N/A'}",
            styles["Normal"],
        )
    )
    img_dates = summary.get("imagery_dates", {})
    story.append(
        Paragraph(
            f"<b>Pre-Event Imagery:</b> {img_dates.get('pre') or 'N/A'} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Post-Event Imagery:</b> {img_dates.get('post') or 'N/A'}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 12))

    # Disclaimer Box
    disclaimer_style = styles["BodyText"]
    story.append(Paragraph(f"<b>Important Notice:</b> {DECISION_SUPPORT_DISCLAIMER}", disclaimer_style))
    story.append(Spacer(1, 14))

    # Summary counts table
    counts = summary["counts_by_class"]
    total = max(1, summary["total_buildings"])
    table_data = [
        ["Damage Class", "Building Count", "Share (%)"],
        ["No Damage", str(counts.get("no_damage", 0)), f"{100 * counts.get('no_damage', 0) / total:.1f}%"],
        ["Minor Damage", str(counts.get("minor_damage", 0)), f"{100 * counts.get('minor_damage', 0) / total:.1f}%"],
        ["Major Damage", str(counts.get("major_damage", 0)), f"{100 * counts.get('major_damage', 0) / total:.1f}%"],
        ["Destroyed", str(counts.get("destroyed", 0)), f"{100 * counts.get('destroyed', 0) / total:.1f}%"],
        ["Unknown / Review", str(counts.get("unknown_review", 0)), f"{100 * counts.get('unknown_review', 0) / total:.1f}%"],
        ["Total Detected", str(summary["total_buildings"]), "100.0%"],
    ]

    tbl = Table(table_data, colWidths=[180, 120, 120])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.whitesmoke, colors.white]),
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#e8eef5")),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
            ]
        )
    )
    story.append(Paragraph("<b>Damage Severity Summary</b>", styles["Heading2"]))
    story.append(tbl)
    story.append(Spacer(1, 14))

    story.append(Paragraph("<b>Quality & Review Status</b>", styles["Heading2"]))
    story.append(
        Paragraph(
            f"Affected Ratio (Minor+): {summary['affected_ratio']:.1%} | "
            f"Severe Ratio (Major/Destroyed): {summary['severe_ratio']:.1%} | "
            f"Pending Review: {summary['unreviewed_count']} | "
            f"Low-Confidence Predictions: {summary['low_confidence_count']}",
            styles["Normal"],
        )
    )
    if latest_job and latest_job.alignment_info_json:
        align = latest_job.alignment_info_json
        story.append(
            Paragraph(
                f"Co-registration: {align.get('alignment_method', 'N/A')} | "
                f"Residual Error: {align.get('residual_error_px', 'N/A')} px | "
                f"Tiles Processed: {latest_job.tiles_completed}/{latest_job.tiles_total}",
                styles["Normal"],
            )
        )

    warnings = summary.get("warnings") or []
    if warnings:
        story.append(Spacer(1, 10))
        story.append(Paragraph("<b>Data Quality Warnings</b>", styles["Heading3"]))
        for w in warnings:
            story.append(Paragraph(f"- {w}", styles["Normal"]))

    doc.build(story)
    return buf.getvalue()
