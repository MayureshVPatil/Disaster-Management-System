"""Disaster event, AOI, summary, hotspot, and export routes."""

from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.security import get_current_user, require_roles
from backend.app.models.db import get_db, is_postgres
from backend.app.models.entities import (
    AreaOfInterest,
    AssessmentJob,
    AuditLog,
    BuildingFeature,
    Event,
    ImageryAsset,
    User,
)
from backend.app.schemas.schemas import AOICreateRequest, EventCreateRequest, EventOut, EventSummaryOut
from backend.app.services.audit import record_audit_log
from backend.app.services.export_service import (
    DECISION_SUPPORT_DISCLAIMER,
    build_csv_export,
    build_geojson_export,
    build_pdf_export,
)
from geospatial.hotspots import compute_damage_hotspots
from geospatial.preprocessing import compute_area_sq_km

router = APIRouter(prefix="/api/v1/events", tags=["events"])


def _normalize_aoi_geometry(geojson_obj: dict):
    """Parse Polygon/MultiPolygon/Feature/FeatureCollection GeoJSON into a WGS84 MultiPolygon."""
    gtype = geojson_obj.get("type")
    if gtype == "Feature":
        geom = shape(geojson_obj["geometry"])
    elif gtype == "FeatureCollection":
        feats = geojson_obj.get("features") or []
        if not feats:
            raise HTTPException(status_code=400, detail="FeatureCollection contains no features.")
        geom = shape(feats[0]["geometry"])
    else:
        geom = shape(geojson_obj)

    if isinstance(geom, Polygon):
        geom = MultiPolygon([geom])
    elif not isinstance(geom, MultiPolygon):
        raise HTTPException(status_code=400, detail="AOI must be a Polygon or MultiPolygon.")
    if not geom.is_valid or geom.is_empty:
        raise HTTPException(status_code=400, detail="AOI geometry is invalid or empty.")
    return geom


def _save_aoi(db: Session, event_id: str, geojson_obj: dict) -> AreaOfInterest:
    geom = _normalize_aoi_geometry(geojson_obj)
    area_sq_km = round(compute_area_sq_km(geom), 4)
    minx, miny, maxx, maxy = geom.bounds

    # Replace existing AOI for event if present
    db.query(AreaOfInterest).filter(AreaOfInterest.event_id == event_id).delete()

    aoi = AreaOfInterest(
        event_id=event_id,
        geom=f"SRID=4326;{geom.wkt}" if is_postgres() else geom.wkt,
        geom_geojson=mapping(geom),
        srid=4326,
        area_sq_km=area_sq_km,
        min_lon=float(minx),
        min_lat=float(miny),
        max_lon=float(maxx),
        max_lat=float(maxy),
    )
    db.add(aoi)
    db.commit()
    db.refresh(aoi)
    return aoi


def _event_to_out(db: Session, ev: Event) -> EventOut:
    aoi = db.query(AreaOfInterest).filter(AreaOfInterest.event_id == ev.id).first()
    img_count = db.query(ImageryAsset).filter(ImageryAsset.event_id == ev.id).count()
    latest_job = (
        db.query(AssessmentJob)
        .filter(AssessmentJob.event_id == ev.id)
        .order_by(AssessmentJob.created_at.desc())
        .first()
    )
    bldg_count = db.query(BuildingFeature).filter(BuildingFeature.event_id == ev.id).count()
    return EventOut(
        id=ev.id,
        title=ev.title,
        hazard_type=ev.hazard_type,
        event_date=ev.event_date,
        description=ev.description,
        status=ev.status,
        created_at=ev.created_at,
        aoi_area_sq_km=aoi.area_sq_km if aoi else 0.0,
        aoi_bounds=[aoi.min_lon, aoi.min_lat, aoi.max_lon, aoi.max_lat] if aoi else None,
        imagery_count=img_count,
        latest_job_status=latest_job.status if latest_job else None,
        building_count=bldg_count,
    )


@router.post("", response_model=EventOut, status_code=201)
def create_event(
    req: EventCreateRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(require_roles("admin", "coordinator", "analyst")),
):
    ev = Event(
        title=req.title,
        hazard_type=req.hazard_type,
        event_date=req.event_date,
        description=req.description,
        created_by=user.id if user else None,
        status="created",
    )
    db.add(ev)
    db.commit()
    db.refresh(ev)

    if req.aoi_geojson:
        _save_aoi(db, ev.id, req.aoi_geojson)

    record_audit_log(
        db,
        action="event_created",
        entity_type="event",
        entity_id=ev.id,
        user_id=user.id if user else None,
        metadata={"title": ev.title, "hazard_type": ev.hazard_type},
    )
    return _event_to_out(db, ev)


@router.get("", response_model=list[EventOut])
def list_events(
    db: Session = Depends(get_db),
    _user: Optional[User] = Depends(get_current_user),
):
    events = db.query(Event).order_by(Event.created_at.desc()).all()
    return [_event_to_out(db, ev) for ev in events]


@router.get("/{event_id}")
def get_event(
    event_id: str,
    db: Session = Depends(get_db),
    _user: Optional[User] = Depends(get_current_user),
):
    ev = db.query(Event).filter(Event.id == event_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found.")
    aoi = db.query(AreaOfInterest).filter(AreaOfInterest.event_id == ev.id).first()
    out = _event_to_out(db, ev).model_dump()
    out["aoi_geojson"] = aoi.geom_geojson if aoi else None
    return out


@router.post("/{event_id}/aoi")
def upsert_aoi(
    event_id: str,
    req: AOICreateRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(require_roles("admin", "coordinator", "analyst")),
):
    ev = db.query(Event).filter(Event.id == event_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found.")
    aoi = _save_aoi(db, event_id, req.geojson)
    record_audit_log(
        db,
        action="aoi_updated",
        entity_type="area_of_interest",
        entity_id=aoi.id,
        user_id=user.id if user else None,
        metadata={"event_id": event_id, "area_sq_km": aoi.area_sq_km},
    )
    return {
        "id": aoi.id,
        "event_id": aoi.event_id,
        "area_sq_km": aoi.area_sq_km,
        "bounds": [aoi.min_lon, aoi.min_lat, aoi.max_lon, aoi.max_lat],
        "geom_geojson": aoi.geom_geojson,
    }


def _compute_summary(db: Session, event: Event) -> tuple[dict, AssessmentJob | None, dict[str, str | None]]:
    settings = get_settings()
    aoi = db.query(AreaOfInterest).filter(AreaOfInterest.event_id == event.id).first()
    features = db.query(BuildingFeature).filter(BuildingFeature.event_id == event.id).all()
    latest_job = (
        db.query(AssessmentJob)
        .filter(AssessmentJob.event_id == event.id)
        .order_by(AssessmentJob.created_at.desc())
        .first()
    )
    pre_asset = (
        db.query(ImageryAsset)
        .filter(ImageryAsset.event_id == event.id, ImageryAsset.asset_role == "pre")
        .order_by(ImageryAsset.created_at.desc())
        .first()
    )
    post_asset = (
        db.query(ImageryAsset)
        .filter(ImageryAsset.event_id == event.id, ImageryAsset.asset_role == "post")
        .order_by(ImageryAsset.created_at.desc())
        .first()
    )

    counts = {
        "no_damage": 0,
        "minor_damage": 0,
        "major_damage": 0,
        "destroyed": 0,
        "unknown_review": 0,
    }
    unreviewed = 0
    low_conf = 0
    for f in features:
        counts[f.damage_class] = counts.get(f.damage_class, 0) + 1
        if f.review_status == "pending":
            unreviewed += 1
        if f.confidence < settings.REVIEW_THRESHOLD or f.damage_class == "unknown_review":
            low_conf += 1

    total = len(features)
    affected = counts["minor_damage"] + counts["major_damage"] + counts["destroyed"]
    severe = counts["major_damage"] + counts["destroyed"]
    imagery_dates = {
        "pre": pre_asset.acquisition_time if pre_asset else None,
        "post": post_asset.acquisition_time if post_asset else None,
    }

    duration_sec = None
    if latest_job and latest_job.alignment_info_json:
        duration_sec = latest_job.alignment_info_json.get("duration_sec")

    summary = {
        "event_id": event.id,
        "event_title": event.title,
        "hazard_type": event.hazard_type,
        "event_date": event.event_date,
        "aoi_area_sq_km": aoi.area_sq_km if aoi else 0.0,
        "total_buildings": total,
        "counts_by_class": counts,
        "affected_ratio": round(affected / total, 4) if total else 0.0,
        "severe_ratio": round(severe / total, 4) if total else 0.0,
        "unreviewed_count": unreviewed,
        "low_confidence_count": low_conf,
        "imagery_dates": imagery_dates,
        "latest_model_version": latest_job.model_version if latest_job else None,
        "processing_duration_sec": duration_sec,
        "warnings": (latest_job.warnings_json or []) if latest_job else [],
        "disclaimer": DECISION_SUPPORT_DISCLAIMER,
    }
    return summary, latest_job, imagery_dates


@router.get("/{event_id}/summary", response_model=EventSummaryOut)
def get_summary(
    event_id: str,
    db: Session = Depends(get_db),
    _user: Optional[User] = Depends(get_current_user),
):
    ev = db.query(Event).filter(Event.id == event_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found.")
    summary, _, _ = _compute_summary(db, ev)
    return summary


@router.get("/{event_id}/hotspots")
def get_hotspots(
    event_id: str,
    cell_size_m: float = Query(250.0, ge=50.0, le=5000.0),
    db: Session = Depends(get_db),
    _user: Optional[User] = Depends(get_current_user),
):
    ev = db.query(Event).filter(Event.id == event_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found.")
    features = db.query(BuildingFeature).filter(BuildingFeature.event_id == event_id).all()
    items = [
        {
            "geometry": shape(f.geom_geojson),
            "damage_class": f.damage_class,
        }
        for f in features
    ]
    return compute_damage_hotspots(items, cell_size_m=cell_size_m)


@router.get("/{event_id}/export")
def export_event(
    event_id: str,
    format: str = Query("geojson", pattern="^(geojson|csv|pdf)$"),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    ev = db.query(Event).filter(Event.id == event_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found.")
    features = db.query(BuildingFeature).filter(BuildingFeature.event_id == event_id).all()
    summary, latest_job, imagery_dates = _compute_summary(db, ev)

    record_audit_log(
        db,
        action="export_generated",
        entity_type="event",
        entity_id=event_id,
        user_id=user.id if user else None,
        metadata={"format": format, "feature_count": len(features)},
    )

    if format == "geojson":
        payload = build_geojson_export(ev, features, imagery_dates)
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/geo+json",
            headers={
                "Content-Disposition": f'attachment; filename="event_{event_id[:8]}.geojson"'
            },
        )
    if format == "csv":
        csv_text = build_csv_export(ev, features, imagery_dates)
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="event_{event_id[:8]}.csv"'},
        )
    pdf_bytes = build_pdf_export(ev, summary, latest_job)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="event_{event_id[:8]}_report.pdf"'},
    )


@router.get("/{event_id}/audit-logs")
def get_event_audit_logs(
    event_id: str,
    db: Session = Depends(get_db),
    _user: Optional[User] = Depends(get_current_user),
):
    logs = (
        db.query(AuditLog)
        .order_by(AuditLog.timestamp.desc())
        .limit(100)
        .all()
    )
    filtered = [
        {
            "id": l.id,
            "action": l.action,
            "entity_type": l.entity_type,
            "entity_id": l.entity_id,
            "timestamp": l.timestamp,
            "metadata": l.metadata_json,
        }
        for l in logs
        if l.entity_id == event_id or (l.metadata_json or {}).get("event_id") == event_id
    ]
    return filtered
