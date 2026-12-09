"""Building prediction queries (viewport/class/review filters), crop previews, and analyst review."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.orm import Session

from backend.app.core.security import get_current_user, require_roles
from backend.app.models.db import get_db
from backend.app.models.entities import AnalystReview, BuildingFeature, ImageryAsset, User
from backend.app.schemas.schemas import BuildingReviewRequest
from backend.app.services.audit import record_audit_log
from backend.app.services.storage import get_storage_path

router = APIRouter(tags=["buildings"])


@router.get("/api/v1/events/{event_id}/buildings")
def query_buildings(
    event_id: str,
    west: Optional[float] = Query(None),
    south: Optional[float] = Query(None),
    east: Optional[float] = Query(None),
    north: Optional[float] = Query(None),
    damage_class: Optional[str] = Query(None),
    review_status: Optional[str] = Query(None),
    max_confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    limit: int = Query(2000, ge=1, le=10000),
    db: Session = Depends(get_db),
    _user: Optional[User] = Depends(get_current_user),
):
    q = db.query(BuildingFeature).filter(BuildingFeature.event_id == event_id)
    if None not in (west, south, east, north):
        q = q.filter(
            BuildingFeature.max_lon >= west,
            BuildingFeature.min_lon <= east,
            BuildingFeature.max_lat >= south,
            BuildingFeature.min_lat <= north,
        )
    if damage_class:
        classes = [c.strip() for c in damage_class.split(",") if c.strip()]
        if classes:
            q = q.filter(BuildingFeature.damage_class.in_(classes))
    if review_status:
        q = q.filter(BuildingFeature.review_status == review_status)
    if max_confidence is not None:
        q = q.filter(BuildingFeature.confidence <= max_confidence)

    rows = q.limit(limit).all()

    pre_asset = (
        db.query(ImageryAsset)
        .filter(ImageryAsset.event_id == event_id, ImageryAsset.asset_role == "pre")
        .order_by(ImageryAsset.created_at.desc())
        .first()
    )
    post_asset = (
        db.query(ImageryAsset)
        .filter(ImageryAsset.event_id == event_id, ImageryAsset.asset_role == "post")
        .order_by(ImageryAsset.created_at.desc())
        .first()
    )
    pre_date = pre_asset.acquisition_time if pre_asset else None
    post_date = post_asset.acquisition_time if post_asset else None

    return {
        "type": "FeatureCollection",
        "count": len(rows),
        "features": [
            {
                "type": "Feature",
                "id": r.id,
                "geometry": r.geom_geojson,
                "properties": {
                    "id": r.id,
                    "event_id": r.event_id,
                    "job_id": r.job_id,
                    "damage_class": r.damage_class,
                    "confidence": round(float(r.confidence), 4),
                    "probabilities": r.probabilities_json,
                    "review_status": r.review_status,
                    "area_sq_m": round(float(r.area_sq_m), 2),
                    "source_tile": r.source_tile,
                    "model_version": r.model_version,
                    "pre_date": pre_date,
                    "post_date": post_date,
                    "has_crops": bool(r.pre_crop_key and r.post_crop_key),
                },
            }
            for r in rows
        ],
    }


@router.get("/api/v1/buildings/{feature_id}/crops/{role}")
def get_building_crop(
    feature_id: int,
    role: str,
    db: Session = Depends(get_db),
):
    if role not in ("pre", "post"):
        raise HTTPException(status_code=400, detail="Crop role must be 'pre' or 'post'.")
    feat = db.query(BuildingFeature).filter(BuildingFeature.id == feature_id).first()
    if not feat:
        raise HTTPException(status_code=404, detail="Building feature not found.")
    key = feat.pre_crop_key if role == "pre" else feat.post_crop_key
    if not key:
        raise HTTPException(status_code=404, detail="Crop image not available.")
    path = get_storage_path(key)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Crop file missing.")
    return Response(content=path.read_bytes(), media_type="image/png")


@router.patch("/api/v1/buildings/{feature_id}/review")
def review_building(
    feature_id: int,
    req: BuildingReviewRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(require_roles("admin", "coordinator", "analyst")),
):
    feat = db.query(BuildingFeature).filter(BuildingFeature.id == feature_id).first()
    if not feat:
        raise HTTPException(status_code=404, detail="Building feature not found.")

    original_class = feat.damage_class
    feat.damage_class = req.reviewed_class
    feat.review_status = req.review_status
    review = AnalystReview(
        feature_id=feat.id,
        reviewer_id=user.id if user else None,
        original_class=original_class,
        reviewed_class=req.reviewed_class,
        notes=req.notes,
    )
    db.add(review)
    db.commit()
    db.refresh(feat)

    record_audit_log(
        db,
        action="building_reviewed",
        entity_type="building_feature",
        entity_id=str(feat.id),
        user_id=user.id if user else None,
        metadata={
            "event_id": feat.event_id,
            "original_class": original_class,
            "reviewed_class": req.reviewed_class,
            "review_status": req.review_status,
        },
    )

    return {
        "id": feat.id,
        "event_id": feat.event_id,
        "original_class": original_class,
        "damage_class": feat.damage_class,
        "review_status": feat.review_status,
        "reviewed_at": review.reviewed_at,
    }
