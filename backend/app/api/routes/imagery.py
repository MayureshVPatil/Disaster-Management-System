"""Imagery upload, metadata inspection, and web map preview routes."""

from __future__ import annotations

import io
from typing import Optional

import numpy as np
import rasterio
from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from PIL import Image
from rasterio.enums import Resampling
from sqlalchemy.orm import Session

from backend.app.core.security import get_current_user, require_roles
from backend.app.models.db import get_db
from backend.app.models.entities import Event, ImageryAsset, User
from backend.app.services.audit import record_audit_log
from backend.app.services.storage import get_storage_path, save_uploaded_raster
from geospatial.preprocessing import inspect_raster

router = APIRouter(prefix="/api/v1/events", tags=["imagery"])


@router.post("/{event_id}/imagery", status_code=201)
def upload_imagery(
    event_id: str,
    asset_role: str = Form(..., pattern="^(pre|post)$"),
    acquisition_time: str = Form(...),
    source: str = Form("uploaded_geotiff"),
    license: str = Form("User-provided / Research"),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(require_roles("admin", "coordinator", "analyst")),
):
    ev = db.query(Event).filter(Event.id == event_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found.")

    rel_key, saved_path = save_uploaded_raster(event_id, asset_role, file.filename or "image.tif", file.file)
    try:
        meta = inspect_raster(saved_path)
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid GeoTIFF: {exc}") from exc

    asset = ImageryAsset(
        event_id=event_id,
        asset_role=asset_role,
        source=source,
        acquisition_time=acquisition_time,
        crs=meta.crs,
        resolution_m=round(meta.resolution_m, 4),
        bands=meta.bands,
        width=meta.width,
        height=meta.height,
        bounds_4326=list(meta.bounds_4326),
        object_key=rel_key,
        license=license,
    )
    db.add(asset)
    db.commit()
    db.refresh(asset)

    record_audit_log(
        db,
        action="imagery_uploaded",
        entity_type="imagery_asset",
        entity_id=asset.id,
        user_id=user.id if user else None,
        metadata={
            "event_id": event_id,
            "asset_role": asset_role,
            "crs": meta.crs,
            "resolution_m": meta.resolution_m,
        },
    )

    return {
        "id": asset.id,
        "event_id": asset.event_id,
        "asset_role": asset.asset_role,
        "source": asset.source,
        "acquisition_time": asset.acquisition_time,
        "crs": asset.crs,
        "resolution_m": asset.resolution_m,
        "bands": asset.bands,
        "width": asset.width,
        "height": asset.height,
        "bounds_4326": asset.bounds_4326,
        "license": asset.license,
    }


@router.get("/{event_id}/imagery")
def list_imagery(
    event_id: str,
    db: Session = Depends(get_db),
    _user: Optional[User] = Depends(get_current_user),
):
    assets = (
        db.query(ImageryAsset)
        .filter(ImageryAsset.event_id == event_id)
        .order_by(ImageryAsset.created_at.desc())
        .all()
    )
    return [
        {
            "id": a.id,
            "event_id": a.event_id,
            "asset_role": a.asset_role,
            "source": a.source,
            "acquisition_time": a.acquisition_time,
            "crs": a.crs,
            "resolution_m": a.resolution_m,
            "bands": a.bands,
            "width": a.width,
            "height": a.height,
            "bounds_4326": a.bounds_4326,
            "license": a.license,
            "created_at": a.created_at,
        }
        for a in assets
    ]


@router.get("/{event_id}/imagery/{asset_id}/preview")
def imagery_preview(
    event_id: str,
    asset_id: str,
    max_dim: int = 800,
    db: Session = Depends(get_db),
):
    asset = (
        db.query(ImageryAsset)
        .filter(ImageryAsset.id == asset_id, ImageryAsset.event_id == event_id)
        .first()
    )
    if not asset:
        raise HTTPException(status_code=404, detail="Imagery asset not found.")
    path = get_storage_path(asset.object_key)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Raster file missing from storage.")

    with rasterio.open(path) as src:
        scale = min(1.0, max_dim / max(src.width, src.height))
        out_h = max(1, int(src.height * scale))
        out_w = max(1, int(src.width * scale))
        arr = src.read([1, 2, 3], out_shape=(3, out_h, out_w), resampling=Resampling.bilinear)

    img = np.transpose(arr, (1, 2, 0))
    if img.dtype == np.uint16 or img.max() > 255:
        img = np.clip(img / 256.0, 0, 255).astype(np.uint8)
    else:
        img = np.clip(img, 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")
