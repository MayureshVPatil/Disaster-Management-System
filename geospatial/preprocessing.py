"""Raster validation, CRS projection, co-registration, and consistent normalization."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyproj
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import Resampling as WarpResampling
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform

logger = logging.getLogger(__name__)


@dataclass
class RasterMetadata:
    """Extracted metadata for a single georeferenced raster asset."""

    path: str
    crs: str
    width: int
    height: int
    bands: int
    dtype: str
    bounds_native: tuple[float, float, float, float]
    bounds_4326: tuple[float, float, float, float]
    resolution_m: float
    nodata: float | None
    driver: str


@dataclass
class AlignmentReport:
    """Result of validating and co-registering a pre/post raster pair."""

    pre_path: str
    post_path: str
    aligned_pre_path: str
    aligned_post_path: str
    crs: str
    bounds_4326: tuple[float, float, float, float]
    overlap_ratio: float
    alignment_method: str
    residual_error_px: float
    shift_x_px: float
    shift_y_px: float
    warnings: list[str] = field(default_factory=list)
    pre_meta: RasterMetadata | None = None
    post_meta: RasterMetadata | None = None


def get_local_utm_crs(lon: float, lat: float) -> str:
    """Return an EPSG code for the local UTM zone containing (lon, lat)."""
    zone = int((lon + 180.0) / 6.0) + 1
    zone = max(1, min(60, zone))
    epsg = (32600 if lat >= 0 else 32700) + zone
    return f"EPSG:{epsg}"


def compute_area_sq_km(geom_wgs84: BaseGeometry) -> float:
    """Compute area in square kilometres by projecting WGS84 geometry to local UTM."""
    if geom_wgs84.is_empty:
        return 0.0
    centroid = geom_wgs84.centroid
    target_crs = get_local_utm_crs(centroid.x, centroid.y)
    transformer = pyproj.Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    projected = shapely_transform(transformer.transform, geom_wgs84)
    return float(projected.area / 1_000_000.0)


def compute_area_sq_m(geom_wgs84: BaseGeometry) -> float:
    """Compute area in square metres by projecting WGS84 geometry to local UTM."""
    return compute_area_sq_km(geom_wgs84) * 1_000_000.0


def _estimate_resolution_m(src: rasterio.DatasetReader) -> float:
    """Estimate ground sample distance in metres from raster transform and CRS."""
    rx, ry = abs(src.res[0]), abs(src.res[1])
    if src.crs is None:
        return float((rx + ry) / 2.0)
    if src.crs.is_geographic:
        # Approximate metres per degree at scene centre latitude
        bounds = src.bounds
        mid_lat = (bounds.bottom + bounds.top) / 2.0
        m_per_deg_lat = 111_320.0
        m_per_deg_lon = 111_320.0 * max(0.1, float(np.cos(np.radians(mid_lat))))
        return float(((rx * m_per_deg_lon) + (ry * m_per_deg_lat)) / 2.0)
    return float((rx + ry) / 2.0)


def inspect_raster(path: str | Path) -> RasterMetadata:
    """Inspect a GeoTIFF/COG and return structured geospatial metadata."""
    raster_path = str(path)
    with rasterio.open(raster_path) as src:
        if src.crs is None:
            raise ValueError(f"Raster '{raster_path}' has no coordinate reference system (CRS).")
        if src.count < 3:
            raise ValueError(
                f"Raster '{raster_path}' has {src.count} band(s); at least 3 RGB bands are required."
            )
        bounds_native = (
            float(src.bounds.left),
            float(src.bounds.bottom),
            float(src.bounds.right),
            float(src.bounds.top),
        )
        b4326 = transform_bounds(src.crs, "EPSG:4326", *bounds_native, densify_pts=21)
        return RasterMetadata(
            path=raster_path,
            crs=src.crs.to_string(),
            width=int(src.width),
            height=int(src.height),
            bands=int(src.count),
            dtype=str(src.dtypes[0]),
            bounds_native=bounds_native,
            bounds_4326=(float(b4326[0]), float(b4326[1]), float(b4326[2]), float(b4326[3])),
            resolution_m=_estimate_resolution_m(src),
            nodata=float(src.nodata) if src.nodata is not None else None,
            driver=str(src.driver),
        )


def validate_raster_pair(
    pre_path: str | Path,
    post_path: str | Path,
    pre_date: str | None = None,
    post_date: str | None = None,
    aoi_bounds_4326: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Validate pre-event and post-event imagery for CRS, spatial overlap, resolution, and dates."""
    pre_meta = inspect_raster(pre_path)
    post_meta = inspect_raster(post_path)
    warnings: list[str] = []

    pre_box = box(*pre_meta.bounds_4326)
    post_box = box(*post_meta.bounds_4326)
    intersection = pre_box.intersection(post_box)
    if intersection.is_empty or intersection.area <= 0:
        raise ValueError("Pre-event and post-event rasters do not spatially overlap.")

    union_area = pre_box.union(post_box).area
    overlap_ratio = float(intersection.area / union_area) if union_area > 0 else 0.0
    if overlap_ratio < 0.25:
        warnings.append(
            f"Low spatial overlap between pre and post imagery ({overlap_ratio:.1%})."
        )

    if pre_meta.crs != post_meta.crs:
        warnings.append(
            f"CRS mismatch ({pre_meta.crs} vs {post_meta.crs}); post image will be reprojected."
        )

    res_ratio = max(pre_meta.resolution_m, post_meta.resolution_m) / max(
        1e-6, min(pre_meta.resolution_m, post_meta.resolution_m)
    )
    if res_ratio > 1.5:
        warnings.append(
            f"Resolution mismatch ({pre_meta.resolution_m:.2f}m vs {post_meta.resolution_m:.2f}m)."
        )

    if max(pre_meta.resolution_m, post_meta.resolution_m) > 3.0:
        warnings.append(
            "Coarse spatial resolution (>3m GSD); small building damage predictions may be unreliable."
        )

    if pre_date and post_date and pre_date > post_date:
        raise ValueError(
            f"Pre-event acquisition date ({pre_date}) must precede post-event date ({post_date})."
        )

    if aoi_bounds_4326 is not None:
        aoi_box = box(*aoi_bounds_4326)
        if not intersection.intersects(aoi_box):
            warnings.append("AOI boundary does not intersect the overlapping imagery extent.")

    return {
        "valid": True,
        "pre_meta": pre_meta,
        "post_meta": post_meta,
        "overlap_bounds_4326": tuple(float(v) for v in intersection.bounds),
        "overlap_ratio": overlap_ratio,
        "warnings": warnings,
    }


def _to_uint8_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert CHW array to grayscale float32 image scaled to [0, 255]."""
    img = np.transpose(rgb[:3], (1, 2, 0)).astype(np.float32)
    if img.max() > 255.0:
        img = img / 256.0
    if img.max() <= 1.0 and img.max() > 0:
        img = img * 255.0
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)


def _write_matched_geotiff(
    out_path: Path,
    array_chw: np.ndarray,
    profile: dict[str, Any],
) -> None:
    """Write a CHW array to a GeoTIFF preserving geospatial profile."""
    out_profile = profile.copy()
    out_profile.update(
        driver="GTiff",
        count=array_chw.shape[0],
        height=array_chw.shape[1],
        width=array_chw.shape[2],
        dtype=str(array_chw.dtype),
        compress="LZW",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **out_profile) as dst:
        dst.write(array_chw)


def co_register(
    pre_path: str | Path,
    post_path: str | Path,
    output_dir: str | Path,
    max_shift_px: float = 24.0,
) -> AlignmentReport:
    """Align pre- and post-event imagery onto a common grid and refine residual shift.

    Steps:
    1. Validate spatial overlap and metadata.
    2. Reproject post-event raster onto the pre-event CRS/resolution/grid over the
       intersecting extent if CRS, resolution, or bounds differ.
    3. Estimate residual sub-pixel/pixel shift with phase correlation on overlapping
       grayscale chips and apply an affine translation correction if needed.
    4. Record alignment method and residual pixel error estimate.
    """
    validation = validate_raster_pair(pre_path, post_path)
    pre_meta: RasterMetadata = validation["pre_meta"]
    post_meta: RasterMetadata = validation["post_meta"]
    warnings: list[str] = list(validation["warnings"])

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    aligned_pre_path = out_dir / "aligned_pre.tif"
    aligned_post_path = out_dir / "aligned_post.tif"

    with rasterio.open(pre_path) as pre_src, rasterio.open(post_path) as post_src:
        # Compute overlap window in pre_src coordinates
        post_bounds_in_pre = transform_bounds(
            post_src.crs, pre_src.crs, *post_src.bounds, densify_pts=21
        )
        left = max(pre_src.bounds.left, post_bounds_in_pre[0])
        bottom = max(pre_src.bounds.bottom, post_bounds_in_pre[1])
        right = min(pre_src.bounds.right, post_bounds_in_pre[2])
        top = min(pre_src.bounds.top, post_bounds_in_pre[3])

        win = rasterio.windows.from_bounds(left, bottom, right, top, transform=pre_src.transform)
        win = win.round_offsets().round_lengths()
        col_off = max(0, int(win.col_off))
        row_off = max(0, int(win.row_off))
        width = min(pre_src.width - col_off, max(1, int(win.width)))
        height = min(pre_src.height - row_off, max(1, int(win.height)))
        clipped_win = rasterio.windows.Window(col_off, row_off, width, height)
        target_transform = rasterio.windows.transform(clipped_win, pre_src.transform)

        pre_arr = pre_src.read([1, 2, 3], window=clipped_win)
        pre_profile = pre_src.profile.copy()
        pre_profile.update(
            width=width,
            height=height,
            transform=target_transform,
            crs=pre_src.crs,
            count=3,
        )

        # Reproject post image directly onto the pre overlap grid
        post_arr = np.zeros((3, height, width), dtype=pre_arr.dtype)
        for idx in range(3):
            reproject(
                source=rasterio.band(post_src, idx + 1),
                destination=post_arr[idx],
                src_transform=post_src.transform,
                src_crs=post_src.crs,
                dst_transform=target_transform,
                dst_crs=pre_src.crs,
                resampling=WarpResampling.bilinear,
            )

        # Estimate residual alignment shift using phase cross-correlation on central crop
        alignment_method = "orthorectified_grid_match"
        shift_x, shift_y, residual_err = 0.0, 0.0, 0.0

        sample_h = min(height, 1024)
        sample_w = min(width, 1024)
        y0 = max(0, (height - sample_h) // 2)
        x0 = max(0, (width - sample_w) // 2)
        g_pre = _to_uint8_gray(pre_arr[:, y0 : y0 + sample_h, x0 : x0 + sample_w])
        g_post = _to_uint8_gray(post_arr[:, y0 : y0 + sample_h, x0 : x0 + sample_w])

        if g_pre.std() > 1.0 and g_post.std() > 1.0:
            hann = cv2.createHanningWindow((sample_w, sample_h), cv2.CV_32F)
            (dx, dy), response = cv2.phaseCorrelate(g_post, g_pre, hann)
            mag = float(np.hypot(dx, dy))
            if 0.5 <= mag <= max_shift_px and response > 0.08:
                alignment_method = "phase_correlation_translation"
                shift_x, shift_y = float(dx), float(dy)
                warp_mat = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
                for c in range(3):
                    post_arr[c] = cv2.warpAffine(
                        post_arr[c],
                        warp_mat,
                        (width, height),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                # Re-measure residual error after alignment
                g_post_aligned = _to_uint8_gray(
                    post_arr[:, y0 : y0 + sample_h, x0 : x0 + sample_w]
                )
                (rdx, rdy), _ = cv2.phaseCorrelate(g_post_aligned, g_pre, hann)
                residual_err = float(np.hypot(rdx, rdy))
            else:
                residual_err = float(mag if mag < max_shift_px else 0.0)
                if mag > max_shift_px:
                    warnings.append(
                        f"Large estimated shift ({mag:.1f}px) exceeded safety cap; kept orthorectified alignment."
                    )

        _write_matched_geotiff(aligned_pre_path, pre_arr, pre_profile)
        _write_matched_geotiff(aligned_post_path, post_arr, pre_profile)

        aligned_bounds_4326 = transform_bounds(
            pre_src.crs,
            "EPSG:4326",
            *rasterio.windows.bounds(clipped_win, pre_src.transform),
            densify_pts=21,
        )

    return AlignmentReport(
        pre_path=str(pre_path),
        post_path=str(post_path),
        aligned_pre_path=str(aligned_pre_path),
        aligned_post_path=str(aligned_post_path),
        crs=pre_meta.crs,
        bounds_4326=tuple(float(v) for v in aligned_bounds_4326),
        overlap_ratio=float(validation["overlap_ratio"]),
        alignment_method=alignment_method,
        residual_error_px=round(residual_err, 3),
        shift_x_px=round(shift_x, 3),
        shift_y_px=round(shift_y, 3),
        warnings=warnings,
        pre_meta=pre_meta,
        post_meta=post_meta,
    )


def normalize_tile(
    rgb_chw: np.ndarray,
    means: tuple[float, float, float] = (0.485, 0.456, 0.406),
    stds: tuple[float, float, float] = (0.229, 0.224, 0.225),
    nodata_value: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale and normalize a CHW RGB tile identically to training without per-image contrast stretching.

    Returns (normalized_chw_float32, valid_hw_bool_mask).
    """
    arr = rgb_chw[:3].astype(np.float32)
    valid_mask = np.all(np.isfinite(arr), axis=0)
    if nodata_value is not None:
        valid_mask &= ~np.all(arr == nodata_value, axis=0)
    else:
        # Treat exact all-zero border padding pixels as nodata only if uniform zero
        valid_mask &= np.any(arr != 0, axis=0)

    if rgb_chw.dtype == np.uint16 or arr.max() > 255.0:
        arr = np.clip(arr / 65535.0, 0.0, 1.0)
    elif arr.max() > 1.0:
        arr = np.clip(arr / 255.0, 0.0, 1.0)

    mean_arr = np.asarray(means, dtype=np.float32)[:, None, None]
    std_arr = np.asarray(stds, dtype=np.float32)[:, None, None]
    norm = (arr - mean_arr) / std_arr
    norm[:, ~valid_mask] = 0.0
    return norm.astype(np.float32), valid_mask
