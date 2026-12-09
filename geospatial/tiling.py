"""Overlapping raster tiling preserving affine transforms, CRS, and tile bounds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import transform_bounds
from rasterio.windows import Window


@dataclass
class TileSpec:
    """Descriptor for an overlapping tile chip derived from an aligned raster pair."""

    tile_id: str
    row: int
    col: int
    col_off: int
    row_off: int
    width: int
    height: int
    pad_right: int
    pad_bottom: int
    transform: Affine
    crs: str
    bounds_4326: tuple[float, float, float, float]
    pre_source_id: str
    post_source_id: str


def _axis_offsets(total_size: int, tile_size: int, overlap: int) -> list[int]:
    """Compute starting pixel offsets along one axis with guaranteed edge coverage."""
    if total_size <= tile_size:
        return [0]
    stride = max(1, tile_size - overlap)
    offsets = list(range(0, total_size - tile_size + 1, stride))
    last = total_size - tile_size
    if offsets[-1] != last:
        offsets.append(last)
    return offsets


def make_overlapping_tiles(
    pre_path: str | Path,
    post_path: str | Path,
    tile_size: int = 512,
    overlap: int = 64,
    pre_source_id: str = "pre",
    post_source_id: str = "post",
) -> list[TileSpec]:
    """Divide aligned pre/post rasters into fixed-size overlapping chips."""
    if overlap >= tile_size:
        raise ValueError("Tile overlap must be strictly smaller than tile_size.")

    tiles: list[TileSpec] = []
    with rasterio.open(pre_path) as src:
        crs_str = src.crs.to_string() if src.crs else "EPSG:4326"
        row_offsets = _axis_offsets(src.height, tile_size, overlap)
        col_offsets = _axis_offsets(src.width, tile_size, overlap)

        for r_idx, row_off in enumerate(row_offsets):
            read_h = min(tile_size, src.height - row_off)
            pad_bottom = tile_size - read_h
            for c_idx, col_off in enumerate(col_offsets):
                read_w = min(tile_size, src.width - col_off)
                pad_right = tile_size - read_w
                win = Window(col_off, row_off, read_w, read_h)
                tile_transform = rasterio.windows.transform(win, src.transform)
                bounds_native = rasterio.windows.bounds(win, src.transform)
                bounds_4326 = transform_bounds(src.crs, "EPSG:4326", *bounds_native, densify_pts=11)
                tiles.append(
                    TileSpec(
                        tile_id=f"tile_r{r_idx:03d}_c{c_idx:03d}",
                        row=r_idx,
                        col=c_idx,
                        col_off=col_off,
                        row_off=row_off,
                        width=read_w,
                        height=read_h,
                        pad_right=pad_right,
                        pad_bottom=pad_bottom,
                        transform=tile_transform,
                        crs=crs_str,
                        bounds_4326=tuple(float(v) for v in bounds_4326),
                        pre_source_id=pre_source_id,
                        post_source_id=post_source_id,
                    )
                )
    return tiles


def read_tile_pair(
    pre_path: str | Path,
    post_path: str | Path,
    tile: TileSpec,
    tile_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a pre/post RGB tile pair and zero-pad right/bottom edges to tile_size."""
    win = Window(tile.col_off, tile.row_off, tile.width, tile.height)
    with rasterio.open(pre_path) as pre_src, rasterio.open(post_path) as post_src:
        pre_arr = pre_src.read([1, 2, 3], window=win)
        post_arr = post_src.read([1, 2, 3], window=win)

    if tile.pad_right > 0 or tile.pad_bottom > 0:
        pre_arr = np.pad(
            pre_arr,
            ((0, 0), (0, tile.pad_bottom), (0, tile.pad_right)),
            mode="constant",
            constant_values=0,
        )
        post_arr = np.pad(
            post_arr,
            ((0, 0), (0, tile.pad_bottom), (0, tile.pad_right)),
            mode="constant",
            constant_values=0,
        )
    return pre_arr, post_arr
