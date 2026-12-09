"""Geospatial pipeline unit and integration tests."""

from __future__ import annotations

import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, box

from geospatial.hotspots import compute_damage_hotspots
from geospatial.preprocessing import (
    co_register,
    compute_area_sq_km,
    get_local_utm_crs,
    normalize_tile,
    validate_raster_pair,
)
from geospatial.tiling import make_overlapping_tiles, read_tile_pair
from geospatial.vectorize import (
    merge_overlapping_predictions,
    polygonize_buildings,
    validate_geometries,
)


def _write_test_tif(path, arr_chw: np.ndarray, origin_x=378500.0, origin_y=2049200.0, crs="EPSG:32643"):
    profile = {
        "driver": "GTiff",
        "height": arr_chw.shape[1],
        "width": arr_chw.shape[2],
        "count": 3,
        "dtype": str(arr_chw.dtype),
        "crs": crs,
        "transform": from_origin(origin_x, origin_y, 0.5, 0.5),
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr_chw)


def test_utm_and_area_projection():
    assert get_local_utm_crs(73.85, 18.52) == "EPSG:32643"
    assert get_local_utm_crs(-156.68, 20.87) == "EPSG:32604"
    # ~111m x 111m near equator (~0.0123 sq km)
    poly = box(0.0, 0.0, 0.001, 0.001)
    area_km2 = compute_area_sq_km(poly)
    assert 0.010 < area_km2 < 0.015


def test_validate_and_coregister_shifted_pair(tmp_path):
    rng = np.random.default_rng(7)
    base = rng.integers(40, 210, size=(3, 128, 128), dtype=np.uint8)
    # Create post image shifted by 3 pixels in x and 2 pixels in y
    shifted = np.roll(base, shift=(2, 3), axis=(1, 2))

    pre_path = tmp_path / "pre.tif"
    post_path = tmp_path / "post.tif"
    _write_test_tif(pre_path, base)
    _write_test_tif(post_path, shifted)

    val = validate_raster_pair(pre_path, post_path, pre_date="2026-01-01", post_date="2026-01-05")
    assert val["valid"] is True
    assert val["overlap_ratio"] > 0.99

    report = co_register(pre_path, post_path, tmp_path / "aligned")
    assert report.alignment_method in ("phase_correlation_translation", "orthorectified_grid_match")
    assert report.residual_error_px < 1.5


def test_tiling_vectorization_and_dedup(tmp_path):
    arr = np.full((3, 600, 600), 120, dtype=np.uint8)
    pre_path = tmp_path / "pre.tif"
    post_path = tmp_path / "post.tif"
    _write_test_tif(pre_path, arr)
    _write_test_tif(post_path, arr)

    tiles = make_overlapping_tiles(pre_path, post_path, tile_size=512, overlap=64)
    assert len(tiles) == 4
    pre_tile, post_tile = read_tile_pair(pre_path, post_path, tiles[0], tile_size=512)
    assert pre_tile.shape == (3, 512, 512)
    assert post_tile.shape == (3, 512, 512)

    norm, valid = normalize_tile(pre_tile)
    assert norm.dtype == np.float32
    assert valid.all()

    mask = np.zeros((512, 512), dtype=np.float32)
    mask[50:90, 50:90] = 0.92
    instances = polygonize_buildings(
        mask,
        transform=tiles[0].transform,
        crs=tiles[0].crs,
        min_area_sq_m=10.0,
        tile_id=tiles[0].tile_id,
    )
    assert len(instances) == 1
    assert isinstance(instances[0].geometry_4326, MultiPolygon)
    assert instances[0].area_sq_m > 300.0

    # Duplicate predictions across overlapping tiles should be merged
    g = instances[0].geometry_4326
    preds = [
        {"geometry": g, "confidence": 0.91, "area_sq_m": 400.0, "damage_class": "destroyed"},
        {"geometry": g, "confidence": 0.65, "area_sq_m": 400.0, "damage_class": "major_damage"},
    ]
    deduped, removed = merge_overlapping_predictions(preds, iou_threshold=0.45)
    assert len(deduped) == 1
    assert removed == 1
    assert deduped[0]["confidence"] == 0.91
    qual = validate_geometries(deduped)
    assert qual["validity_rate"] == 1.0

    spots = compute_damage_hotspots(deduped, cell_size_m=250.0)
    assert len(spots["features"]) == 1
    assert spots["features"][0]["properties"]["destroyed_count"] == 1
