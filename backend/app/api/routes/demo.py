"""Demo event seeder producing a georeferenced pre/post GeoTIFF pair for instant E2E verification."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pyproj
import rasterio
from fastapi import APIRouter, Depends
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from shapely.geometry import MultiPolygon, box, mapping
from shapely.ops import transform as shapely_transform
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.security import get_current_user
from backend.app.models.db import get_db, is_postgres
from backend.app.models.entities import AreaOfInterest, Event, ImageryAsset, User
from backend.app.services.audit import record_audit_log
from geospatial.preprocessing import compute_area_sq_km, inspect_raster

router = APIRouter(prefix="/api/v1/demo", tags=["demo"])


def create_georeferenced_demo_pair(
    out_dir: Path,
    size: int = 640,
    seed: int = 2026,
) -> tuple[Path, Path, dict]:
    """Generate a georeferenced pre/post GeoTIFF pair (0.35m GSD in UTM) and matching AOI GeoJSON."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    pre_path = out_dir / "demo_pre_2026_10_01.tif"
    post_path = out_dir / "demo_post_2026_10_05.tif"

    # Urban block in UTM Zone 43N (EPSG:32643), 0.35 m/pixel
    crs = "EPSG:32643"
    origin_x, origin_y = 378500.0, 2049200.0
    gsd = 0.35
    transform = from_origin(origin_x, origin_y, gsd, gsd)

    pre_img = np.zeros((size, size, 3), dtype=np.uint8)
    pre_img[:, :, 0] = rng.integers(58, 82, size=(size, size), dtype=np.uint8)
    pre_img[:, :, 1] = rng.integers(78, 108, size=(size, size), dtype=np.uint8)
    pre_img[:, :, 2] = rng.integers(52, 74, size=(size, size), dtype=np.uint8)

    # Road network
    for road_pos in (160, 320, 480):
        pre_img[road_pos - 8 : road_pos + 8, :] = [98, 98, 102]
        pre_img[:, road_pos - 8 : road_pos + 8] = [98, 98, 102]

    post_img = pre_img.copy()

    # Place buildings across grid blocks
    placed: list[tuple[int, int, int, int]] = []
    for _ in range(42):
        bw = int(rng.integers(26, 48))
        bh = int(rng.integers(26, 48))
        x0 = int(rng.integers(18, size - bw - 18))
        y0 = int(rng.integers(18, size - bh - 18))
        x1, y1 = x0 + bw, y0 + bh
        # Keep clear of roads and existing buildings
        if any(abs((x0 + x1) / 2 - rp) < (bw / 2 + 12) for rp in (160, 320, 480)):
            continue
        if any(abs((y0 + y1) / 2 - rp) < (bh / 2 + 12) for rp in (160, 320, 480)):
            continue
        if any(
            not (x1 + 8 < px0 or x0 - 8 > px1 or y1 + 8 < py0 or y0 - 8 > py1)
            for px0, py0, px1, py1 in placed
        ):
            continue
        placed.append((x0, y0, x1, y1))

        roof = tuple(int(c) for c in rng.integers(150, 228, size=3))
        cv2.rectangle(pre_img, (x0, y0), (x1, y1), roof, -1)
        cv2.rectangle(pre_img, (x0, y0), (x1, y1), (65, 65, 70), 1)

        # Assign spatial damage gradient (higher damage near centre/right)
        dist_epicenter = np.hypot((x0 - 380) / size, (y0 - 280) / size)
        if dist_epicenter < 0.22:
            dmg = int(rng.choice([2, 3, 3]))
        elif dist_epicenter < 0.38:
            dmg = int(rng.choice([1, 2, 2, 3]))
        else:
            dmg = int(rng.choice([0, 0, 0, 1]))

        if dmg == 0:
            cv2.rectangle(post_img, (x0, y0), (x1, y1), roof, -1)
            cv2.rectangle(post_img, (x0, y0), (x1, y1), (65, 65, 70), 1)
        elif dmg == 1:
            cv2.rectangle(post_img, (x0, y0), (x1, y1), roof, -1)
            cv2.rectangle(post_img, (x0 + 2, y0 + 2), (x0 + bw // 2, y0 + bh // 2), (125, 95, 70), -1)
        elif dmg == 2:
            cv2.rectangle(post_img, (x0, y0), (x1, y1), (112, 92, 78), -1)
            noise = rng.integers(60, 180, size=(bh, bw, 3), dtype=np.uint8)
            post_img[y0:y1, x0:x1] = (0.5 * post_img[y0:y1, x0:x1] + 0.5 * noise).astype(np.uint8)
        else:
            noise = rng.integers(32, 128, size=(bh, bw, 3), dtype=np.uint8)
            post_img[y0:y1, x0:x1] = noise
            cv2.line(post_img, (x0, y0), (x1, y1), (42, 36, 34), 2)
            cv2.line(post_img, (x0, y1), (x1, y0), (42, 36, 34), 2)

    profile = {
        "driver": "GTiff",
        "height": size,
        "width": size,
        "count": 3,
        "dtype": "uint8",
        "crs": crs,
        "transform": transform,
        "compress": "LZW",
    }
    with rasterio.open(pre_path, "w", **profile) as dst:
        dst.write(np.transpose(pre_img, (2, 0, 1)))
    with rasterio.open(post_path, "w", **profile) as dst:
        dst.write(np.transpose(post_img, (2, 0, 1)))

    b4326 = transform_bounds(
        crs,
        "EPSG:4326",
        origin_x,
        origin_y - size * gsd,
        origin_x + size * gsd,
        origin_y,
    )
    aoi_poly = MultiPolygon([box(*b4326)])
    return pre_path, post_path, mapping(aoi_poly)


@router.post("/seed", status_code=201)
def seed_demo_event(
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    """Create a sample earthquake event with georeferenced pre/post GeoTIFFs ready for assessment."""
    settings = get_settings()
    ev = Event(
        title="Sample Earthquake Assessment (Urban Sector 4)",
        hazard_type="earthquake",
        event_date="2026-10-05",
        description=(
            "Pre-packaged georeferenced pre/post disaster imagery pair for end-to-end "
            "pipeline demonstration (0.35m GSD, UTM Zone 43N)."
        ),
        created_by=user.id if user else None,
        status="created",
    )
    db.add(ev)
    db.commit()
    db.refresh(ev)

    img_dir = Path(settings.STORAGE_ROOT) / "events" / ev.id / "imagery"
    pre_path, post_path, aoi_geojson = create_georeferenced_demo_pair(img_dir)

    from shapely.geometry import shape

    aoi_geom = shape(aoi_geojson)
    minx, miny, maxx, maxy = aoi_geom.bounds
    aoi = AreaOfInterest(
        event_id=ev.id,
        geom=f"SRID=4326;{aoi_geom.wkt}" if is_postgres() else aoi_geom.wkt,
        geom_geojson=aoi_geojson,
        srid=4326,
        area_sq_km=round(compute_area_sq_km(aoi_geom), 4),
        min_lon=float(minx),
        min_lat=float(miny),
        max_lon=float(maxx),
        max_lat=float(maxy),
    )
    db.add(aoi)

    pre_meta = inspect_raster(pre_path)
    post_meta = inspect_raster(post_path)
    storage_root = Path(settings.STORAGE_ROOT).resolve()

    pre_asset = ImageryAsset(
        event_id=ev.id,
        asset_role="pre",
        source="demo_synthetic_vhr",
        acquisition_time="2026-10-01T09:15:00Z",
        crs=pre_meta.crs,
        resolution_m=round(pre_meta.resolution_m, 4),
        bands=pre_meta.bands,
        width=pre_meta.width,
        height=pre_meta.height,
        bounds_4326=list(pre_meta.bounds_4326),
        object_key=str(pre_path.resolve().relative_to(storage_root)).replace("\\", "/"),
        license="MIT / Academic Demo",
    )
    post_asset = ImageryAsset(
        event_id=ev.id,
        asset_role="post",
        source="demo_synthetic_vhr",
        acquisition_time="2026-10-05T11:30:00Z",
        crs=post_meta.crs,
        resolution_m=round(post_meta.resolution_m, 4),
        bands=post_meta.bands,
        width=post_meta.width,
        height=post_meta.height,
        bounds_4326=list(post_meta.bounds_4326),
        object_key=str(post_path.resolve().relative_to(storage_root)).replace("\\", "/"),
        license="MIT / Academic Demo",
    )
    db.add(pre_asset)
    db.add(post_asset)
    db.commit()
    db.refresh(pre_asset)
    db.refresh(post_asset)

    record_audit_log(
        db,
        action="demo_event_seeded",
        entity_type="event",
        entity_id=ev.id,
        user_id=user.id if user else None,
        metadata={"pre_image_id": pre_asset.id, "post_image_id": post_asset.id},
    )

    return {
        "event_id": ev.id,
        "title": ev.title,
        "pre_image_id": pre_asset.id,
        "post_image_id": post_asset.id,
    }
