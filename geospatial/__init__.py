"""Geospatial processing pipeline for disaster damage assessment."""

from geospatial.hotspots import compute_damage_hotspots
from geospatial.preprocessing import (
    co_register,
    compute_area_sq_km,
    get_local_utm_crs,
    normalize_tile,
    validate_raster_pair,
)
from geospatial.tiling import TileSpec, make_overlapping_tiles, read_tile_pair
from geospatial.vectorize import (
    crop_building_patch,
    merge_overlapping_predictions,
    polygonize_buildings,
    validate_geometries,
)

__all__ = [
    "TileSpec",
    "co_register",
    "compute_area_sq_km",
    "compute_damage_hotspots",
    "crop_building_patch",
    "get_local_utm_crs",
    "make_overlapping_tiles",
    "merge_overlapping_predictions",
    "normalize_tile",
    "polygonize_buildings",
    "read_tile_pair",
    "validate_geometries",
    "validate_raster_pair",
]
