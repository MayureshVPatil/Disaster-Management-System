"""Spatial aggregation and damage hotspot grid generation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyproj
from shapely.geometry import box, mapping
from shapely.ops import transform as shapely_transform

from geospatial.preprocessing import get_local_utm_crs

SEVERITY_WEIGHTS = {
    "no_damage": 0.0,
    "minor_damage": 1.0,
    "major_damage": 2.5,
    "destroyed": 4.0,
    "unknown_review": 0.5,
}


def compute_damage_hotspots(
    features: list[dict[str, Any]],
    cell_size_m: float = 250.0,
) -> dict[str, Any]:
    """Aggregate building predictions onto a metric grid in local UTM and export GeoJSON.

    Hotspot scores are prioritization aids based on visual damage proxies, not direct
    measures of human need or structural safety.
    """
    if not features:
        return {
            "type": "FeatureCollection",
            "metadata": {
                "cell_size_m": cell_size_m,
                "disclaimer": (
                    "Hotspot density and priority scores are prioritization aids derived from "
                    "imagery estimates, not direct measures of structural safety or human need."
                ),
            },
            "features": [],
        }

    # Determine local UTM zone from median centroid
    lons = [f["geometry"].centroid.x for f in features]
    lats = [f["geometry"].centroid.y for f in features]
    utm_crs = get_local_utm_crs(float(np.median(lons)), float(np.median(lats)))
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
    from_utm = pyproj.Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True)

    proj_items = []
    xs, ys = [], []
    for feat in features:
        c_utm = shapely_transform(to_utm.transform, feat["geometry"].centroid)
        xs.append(c_utm.x)
        ys.append(c_utm.y)
        proj_items.append((c_utm.x, c_utm.y, feat))

    min_x = float(np.floor(min(xs) / cell_size_m) * cell_size_m)
    min_y = float(np.floor(min(ys) / cell_size_m) * cell_size_m)
    cell_area_sq_km = (cell_size_m * cell_size_m) / 1_000_000.0

    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for x, y, feat in proj_items:
        gx = int(np.floor((x - min_x) / cell_size_m))
        gy = int(np.floor((y - min_y) / cell_size_m))
        buckets.setdefault((gx, gy), []).append(feat)

    hotspot_features = []
    for (gx, gy), items in buckets.items():
        x0 = min_x + gx * cell_size_m
        y0 = min_y + gy * cell_size_m
        cell_box_4326 = shapely_transform(
            from_utm.transform, box(x0, y0, x0 + cell_size_m, y0 + cell_size_m)
        )

        counts = {
            "no_damage": 0,
            "minor_damage": 0,
            "major_damage": 0,
            "destroyed": 0,
            "unknown_review": 0,
        }
        weighted_sum = 0.0
        for item in items:
            cls = item.get("damage_class", "unknown_review")
            counts[cls] = counts.get(cls, 0) + 1
            weighted_sum += SEVERITY_WEIGHTS.get(cls, 0.5)

        total = len(items)
        major_or_destroyed = counts["major_damage"] + counts["destroyed"]
        affected = counts["minor_damage"] + major_or_destroyed
        affected_ratio = affected / total if total else 0.0
        density_sq_km = major_or_destroyed / cell_area_sq_km if cell_area_sq_km > 0 else 0.0

        hotspot_features.append(
            {
                "type": "Feature",
                "geometry": mapping(cell_box_4326),
                "properties": {
                    "grid_id": f"{gx}_{gy}",
                    "total_buildings": total,
                    "no_damage_count": counts["no_damage"],
                    "minor_damage_count": counts["minor_damage"],
                    "major_damage_count": counts["major_damage"],
                    "destroyed_count": counts["destroyed"],
                    "unknown_review_count": counts["unknown_review"],
                    "major_or_destroyed_count": major_or_destroyed,
                    "affected_ratio": round(affected_ratio, 4),
                    "severe_density_per_sq_km": round(density_sq_km, 2),
                    "priority_score": round(weighted_sum, 2),
                },
            }
        )

    hotspot_features.sort(key=lambda f: f["properties"]["priority_score"], reverse=True)
    return {
        "type": "FeatureCollection",
        "metadata": {
            "cell_size_m": cell_size_m,
            "utm_crs": utm_crs,
            "disclaimer": (
                "Hotspot density and priority scores are prioritization aids derived from "
                "imagery estimates, not direct measures of structural safety or human need."
            ),
        },
        "features": hotspot_features,
    }
