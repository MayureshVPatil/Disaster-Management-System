"""Vectorization, geometry cleanup, overlap deduplication, and building patch extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyproj
import rasterio
from affine import Affine
from rasterio.features import shapes
from rasterio.windows import from_bounds
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform
from shapely.strtree import STRtree
from shapely.validation import make_valid

from geospatial.preprocessing import get_local_utm_crs


@dataclass
class BuildingInstance:
    """Vectorized building footprint ready for classification and export."""

    geometry_4326: MultiPolygon
    area_sq_m: float
    mask_confidence: float
    tile_id: str


def _ensure_multipolygon(geom: BaseGeometry) -> MultiPolygon | None:
    """Repair invalid geometries and coerce polygons/collections into a MultiPolygon."""
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    if geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return MultiPolygon([geom]) if geom.area > 0 else None
    if isinstance(geom, MultiPolygon):
        polys = [p for p in geom.geoms if p.area > 0]
        return MultiPolygon(polys) if polys else None
    if hasattr(geom, "geoms"):
        polys = [g for g in geom.geoms if isinstance(g, Polygon) and g.area > 0]
        return MultiPolygon(polys) if polys else None
    return None


def polygonize_buildings(
    prob_mask: np.ndarray,
    transform: Affine,
    crs: str,
    threshold: float = 0.5,
    min_area_sq_m: float = 15.0,
    simplify_tol_m: float = 0.4,
    valid_height: int | None = None,
    valid_width: int | None = None,
    tile_id: str = "tile",
) -> list[BuildingInstance]:
    """Convert a 2D probability mask into cleaned EPSG:4326 MultiPolygon building instances."""
    mask_h, mask_w = prob_mask.shape[:2]
    crop_h = valid_height if valid_height is not None else mask_h
    crop_w = valid_width if valid_width is not None else mask_w
    prob = prob_mask[:crop_h, :crop_w]
    binary = (prob >= threshold).astype(np.uint8)

    if binary.sum() == 0:
        return []

    to_4326 = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    instances: list[BuildingInstance] = []

    for geom_dict, val in shapes(binary, mask=binary == 1, transform=transform):
        if int(val) != 1:
            continue
        raw_geom = shape(geom_dict)
        if raw_geom.is_empty:
            continue

        # Estimate mask confidence inside bounding region
        minx, miny, maxx, maxy = raw_geom.bounds
        inv_t = ~transform
        c0, r0 = [int(np.floor(v)) for v in inv_t @ (minx, maxy)]
        c1, r1 = [int(np.ceil(v)) for v in inv_t @ (maxx, miny)]
        r0, r1 = max(0, min(r0, crop_h - 1)), max(1, min(r1, crop_h))
        c0, c1 = max(0, min(c0, crop_w - 1)), max(1, min(c1, crop_w))
        patch_probs = prob[r0:r1, c0:c1]
        mask_conf = float(np.mean(patch_probs[patch_probs >= threshold])) if patch_probs.size else 0.7

        geom_4326 = shapely_transform(to_4326.transform, raw_geom)
        if not geom_4326.is_valid:
            geom_4326 = make_valid(geom_4326)
        if geom_4326.is_empty:
            continue

        centroid = geom_4326.centroid
        utm_crs = get_local_utm_crs(centroid.x, centroid.y)
        to_utm = pyproj.Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
        from_utm = pyproj.Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True)

        geom_utm = shapely_transform(to_utm.transform, geom_4326)
        area_sq_m = float(geom_utm.area)
        if area_sq_m < min_area_sq_m:
            continue

        if simplify_tol_m > 0:
            geom_utm = geom_utm.simplify(simplify_tol_m, preserve_topology=True)
        cleaned_4326 = _ensure_multipolygon(shapely_transform(from_utm.transform, geom_utm))
        if cleaned_4326 is None:
            continue

        instances.append(
            BuildingInstance(
                geometry_4326=cleaned_4326,
                area_sq_m=round(area_sq_m, 2),
                mask_confidence=round(mask_conf, 4),
                tile_id=tile_id,
            )
        )

    return instances


def merge_overlapping_predictions(
    predictions: list[dict[str, Any]],
    iou_threshold: float = 0.45,
) -> tuple[list[dict[str, Any]], int]:
    """Suppress duplicate building predictions across overlapping tiles using spatial NMS.

    Each prediction dict must include 'geometry' (Shapely geometry) and 'confidence'.
    Returns (deduplicated_predictions, duplicates_removed_count).
    """
    if not predictions:
        return [], 0

    ordered = sorted(
        predictions,
        key=lambda p: (float(p.get("confidence", 0.0)), float(p.get("area_sq_m", 0.0))),
        reverse=True,
    )
    geoms = [p["geometry"] for p in ordered]
    tree = STRtree(geoms)
    suppressed = np.zeros(len(ordered), dtype=bool)
    kept: list[dict[str, Any]] = []

    for idx, pred in enumerate(ordered):
        if suppressed[idx]:
            continue
        kept.append(pred)
        geom_i = geoms[idx]
        area_i = geom_i.area
        if area_i <= 0:
            continue
        for cand_idx in tree.query(geom_i):
            if cand_idx <= idx or suppressed[cand_idx]:
                continue
            geom_j = geoms[cand_idx]
            inter = geom_i.intersection(geom_j).area
            if inter <= 0:
                continue
            union = area_i + geom_j.area - inter
            iou = inter / union if union > 0 else 0.0
            containment = inter / min(area_i, geom_j.area) if min(area_i, geom_j.area) > 0 else 0.0
            if iou >= iou_threshold or containment >= 0.75:
                suppressed[cand_idx] = True

    duplicates_removed = len(ordered) - len(kept)
    return kept, duplicates_removed


def crop_building_patch(
    geom_4326: BaseGeometry,
    raster_path: str | Path,
    patch_size: int = 128,
    context_scale: float = 1.6,
) -> np.ndarray:
    """Crop an RGB patch centered on a building polygon from a georeferenced raster."""
    with rasterio.open(raster_path) as src:
        to_src = pyproj.Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        geom_src = shapely_transform(to_src.transform, geom_4326)
        minx, miny, maxx, maxy = geom_src.bounds
        cx = (minx + maxx) / 2.0
        cy = (miny + maxy) / 2.0
        span = max(maxx - minx, maxy - miny, abs(src.res[0]) * 32.0) * context_scale
        half = span / 2.0

        win = from_bounds(cx - half, cy - half, cx + half, cy + half, transform=src.transform)
        arr = src.read([1, 2, 3], window=win, boundless=True, fill_value=0)

    img = np.transpose(arr, (1, 2, 0))
    if img.dtype == np.uint16 or img.max() > 255:
        img = np.clip(img / 256.0, 0, 255).astype(np.uint8)
    else:
        img = np.clip(img, 0, 255).astype(np.uint8)

    if img.shape[0] == 0 or img.shape[1] == 0:
        return np.zeros((patch_size, patch_size, 3), dtype=np.uint8)

    resized = cv2.resize(img, (patch_size, patch_size), interpolation=cv2.INTER_LINEAR)
    return resized


def validate_geometries(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Repair invalid geometries in-place and return geospatial quality summary metrics."""
    invalid_before = 0
    valid_after = 0
    for pred in predictions:
        geom = pred["geometry"]
        if not geom.is_valid:
            invalid_before += 1
            repaired = _ensure_multipolygon(geom)
            if repaired is not None:
                pred["geometry"] = repaired
        if pred["geometry"].is_valid and not pred["geometry"].is_empty:
            valid_after += 1

    total = len(predictions)
    return {
        "total_features": total,
        "invalid_repaired": invalid_before,
        "validity_rate": round(valid_after / total, 4) if total else 1.0,
    }
