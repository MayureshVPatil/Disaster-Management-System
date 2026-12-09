"""Safe local/object storage abstraction with path traversal and file type checks."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import BinaryIO

from fastapi import HTTPException, status

from backend.app.core.config import get_settings

ALLOWED_RASTER_EXTS = {".tif", ".tiff"}


def _safe_resolve(rel_key: str) -> Path:
    root = Path(get_settings().STORAGE_ROOT).resolve()
    candidate = (root / rel_key).resolve()
    if root != candidate and root not in candidate.parents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid storage key path.",
        )
    return candidate


def save_uploaded_raster(
    event_id: str,
    asset_role: str,
    filename: str,
    file_stream: BinaryIO,
) -> tuple[str, Path]:
    """Validate extension/size and store an uploaded GeoTIFF safely under storage/."""
    safe_name = Path(filename or "raster.tif").name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_RASTER_EXTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported raster format '{ext}'. Upload a GeoTIFF (.tif or .tiff).",
        )

    rel_key = f"events/{event_id}/imagery/{asset_role}_{safe_name}"
    dest = _safe_resolve(rel_key)
    dest.parent.mkdir(parents=True, exist_ok=True)

    max_bytes = get_settings().MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    with open(dest, "wb") as out:
        while chunk := file_stream.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Upload exceeds limit of {get_settings().MAX_UPLOAD_MB} MB.",
                )
            out.write(chunk)

    return rel_key, dest


def copy_local_raster(event_id: str, asset_role: str, src_path: Path) -> tuple[str, Path]:
    """Copy a local GeoTIFF (e.g. seeded demo asset) into event storage."""
    rel_key = f"events/{event_id}/imagery/{asset_role}_{src_path.name}"
    dest = _safe_resolve(rel_key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dest)
    return rel_key, dest


def get_storage_path(rel_key: str) -> Path:
    return _safe_resolve(rel_key)
