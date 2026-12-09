"""Inference pipeline combining Stage 1 segmentation, Stage 2 Siamese classification, and geospatial vectorization."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import yaml
from PIL import Image

from geospatial.preprocessing import co_register, normalize_tile
from geospatial.tiling import TileSpec, make_overlapping_tiles, read_tile_pair
from geospatial.vectorize import (
    crop_building_patch,
    merge_overlapping_predictions,
    polygonize_buildings,
    validate_geometries,
)
from ml.src.models import (
    DAMAGE_CLASSES,
    SiameseDamageClassifier,
    build_segmentation_model,
    decide_label,
)

logger = logging.getLogger(__name__)


class DamageAssessmentPredictor:
    """Loaded two-stage PyTorch model runner adhering to training preprocessing settings."""

    def __init__(
        self,
        config_path: str | Path = "ml/configs/default.yaml",
        seg_checkpoint: str | Path | None = "ml/checkpoints/seg_baseline.pt",
        damage_checkpoint: str | Path | None = "ml/checkpoints/damage_baseline.pt",
    ) -> None:
        self.config_path = Path(config_path)
        self.cfg = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model_version: str = self.cfg["project"]["model_version"]
        self.tile_size: int = int(self.cfg["project"]["tile_size"])
        self.overlap: int = int(self.cfg["project"]["overlap"])
        self.review_threshold: float = float(self.cfg["project"]["review_threshold"])
        self.means = tuple(self.cfg["preprocessing"]["normalization_means"])
        self.stds = tuple(self.cfg["preprocessing"]["normalization_stds"])
        self.patch_size: int = int(self.cfg["preprocessing"]["patch_size"])
        self.context_scale: float = float(self.cfg["preprocessing"]["patch_context_scale"])
        self.min_area_sq_m: float = float(self.cfg["preprocessing"]["min_building_area_sq_m"])
        self.simplify_tol_m: float = float(self.cfg["preprocessing"]["simplify_tolerance_m"])
        self.seg_threshold: float = float(self.cfg["segmentation"]["threshold"])
        self.dedup_iou: float = float(self.cfg["preprocessing"]["dedup_iou_threshold"])

        seg_cfg = self.cfg["segmentation"]
        self.seg_model = build_segmentation_model(
            architecture=seg_cfg["architecture"],
            encoder_name=seg_cfg["encoder_name"],
            encoder_weights=None,
            in_channels=int(seg_cfg["in_channels"]),
            classes=1,
        ).to(self.device)
        self.seg_weights_loaded = False
        if seg_checkpoint and Path(seg_checkpoint).exists():
            ckpt = torch.load(seg_checkpoint, map_location=self.device, weights_only=False)
            self.seg_model.load_state_dict(ckpt["model_state_dict"])
            self.seg_weights_loaded = True
        self.seg_model.eval()

        self.damage_model = SiameseDamageClassifier(
            num_classes=len(DAMAGE_CLASSES),
            pretrained=False,
        ).to(self.device)
        self.damage_weights_loaded = False
        if damage_checkpoint and Path(damage_checkpoint).exists():
            ckpt = torch.load(damage_checkpoint, map_location=self.device, weights_only=False)
            self.damage_model.load_state_dict(ckpt["model_state_dict"])
            self.damage_weights_loaded = True
        self.damage_model.eval()

    def segment_buildings(self, norm_pre_chw: np.ndarray) -> np.ndarray:
        """Run Stage 1 building footprint segmentation on a normalized pre-event CHW tile."""
        tensor = torch.from_numpy(norm_pre_chw[None, ...]).to(self.device)
        with torch.no_grad():
            logits = self.seg_model(tensor)
            probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
        return probs

    def classify_damage_batch(
        self,
        pre_patches_hwc: list[np.ndarray],
        post_patches_hwc: list[np.ndarray],
    ) -> list[dict[str, float]]:
        """Run Stage 2 Siamese damage classification on a batch of pre/post building crops."""
        if not pre_patches_hwc:
            return []
        pre_tensors = []
        post_tensors = []
        for pre_hwc, post_hwc in zip(pre_patches_hwc, post_patches_hwc):
            pre_norm, _ = normalize_tile(np.transpose(pre_hwc, (2, 0, 1)), self.means, self.stds)
            post_norm, _ = normalize_tile(np.transpose(post_hwc, (2, 0, 1)), self.means, self.stds)
            pre_tensors.append(torch.from_numpy(pre_norm))
            post_tensors.append(torch.from_numpy(post_norm))

        batch_pre = torch.stack(pre_tensors, dim=0).to(self.device)
        batch_post = torch.stack(post_tensors, dim=0).to(self.device)
        with torch.no_grad():
            logits = self.damage_model(batch_pre, batch_post)
            probs = torch.softmax(logits, dim=1).cpu().numpy()

        results = []
        for row in probs:
            results.append({cls: float(row[i]) for i, cls in enumerate(DAMAGE_CLASSES)})
        return results


def run_assessment_pipeline(
    pre_raster_path: str | Path,
    post_raster_path: str | Path,
    work_dir: str | Path,
    predictor: DamageAssessmentPredictor,
    pre_source_id: str = "pre",
    post_source_id: str = "post",
    progress_cb: Callable[[str, int, int, int], None] | None = None,
    save_crops: bool = True,
) -> dict[str, Any]:
    """Execute end-to-end geospatial + two-stage AI assessment pipeline.

    Returns dict with alignment report, tile metrics, predictions, quality warnings, and timings.
    """
    started = datetime.now(timezone.utc)
    work = Path(work_dir)
    aligned_dir = work / "aligned"
    crops_dir = work / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb("VALIDATING", 5, 0, 0)

    alignment = co_register(pre_raster_path, post_raster_path, aligned_dir)
    if progress_cb:
        progress_cb("PREPROCESSING", 15, 0, 0)

    tiles: list[TileSpec] = make_overlapping_tiles(
        alignment.aligned_pre_path,
        alignment.aligned_post_path,
        tile_size=predictor.tile_size,
        overlap=predictor.overlap,
        pre_source_id=pre_source_id,
        post_source_id=post_source_id,
    )
    tiles_total = len(tiles)
    raw_predictions: list[dict[str, Any]] = []
    failed_tiles: list[dict[str, str]] = []
    image_quality_ok = alignment.residual_error_px <= 5.0 and alignment.overlap_ratio >= 0.2

    for idx, tile in enumerate(tiles):
        try:
            pre_arr, _ = read_tile_pair(
                alignment.aligned_pre_path,
                alignment.aligned_post_path,
                tile,
                tile_size=predictor.tile_size,
            )
            norm_pre, valid_mask = normalize_tile(pre_arr, predictor.means, predictor.stds)
            prob_mask = predictor.segment_buildings(norm_pre)
            prob_mask[~valid_mask] = 0.0

            instances = polygonize_buildings(
                prob_mask=prob_mask,
                transform=tile.transform,
                crs=tile.crs,
                threshold=predictor.seg_threshold,
                min_area_sq_m=predictor.min_area_sq_m,
                simplify_tol_m=predictor.simplify_tol_m,
                valid_height=tile.height,
                valid_width=tile.width,
                tile_id=tile.tile_id,
            )

            if instances:
                pre_crops = [
                    crop_building_patch(
                        inst.geometry_4326,
                        alignment.aligned_pre_path,
                        patch_size=predictor.patch_size,
                        context_scale=predictor.context_scale,
                    )
                    for inst in instances
                ]
                post_crops = [
                    crop_building_patch(
                        inst.geometry_4326,
                        alignment.aligned_post_path,
                        patch_size=predictor.patch_size,
                        context_scale=predictor.context_scale,
                    )
                    for inst in instances
                ]
                probs_list = predictor.classify_damage_batch(pre_crops, post_crops)

                for b_i, (inst, probs, pre_c, post_c) in enumerate(
                    zip(instances, probs_list, pre_crops, post_crops)
                ):
                    label, conf, prob_map = decide_label(
                        probs,
                        review_threshold=predictor.review_threshold,
                        image_quality_ok=image_quality_ok,
                    )
                    crop_key_pre = None
                    crop_key_post = None
                    if save_crops:
                        stem = f"{tile.tile_id}_b{b_i:04d}"
                        p_pre = crops_dir / f"{stem}_pre.png"
                        p_post = crops_dir / f"{stem}_post.png"
                        Image.fromarray(pre_c).save(p_pre)
                        Image.fromarray(post_c).save(p_post)
                        crop_key_pre = str(p_pre)
                        crop_key_post = str(p_post)

                    raw_predictions.append(
                        {
                            "geometry": inst.geometry_4326,
                            "area_sq_m": inst.area_sq_m,
                            "mask_confidence": inst.mask_confidence,
                            "damage_class": label,
                            "confidence": conf,
                            "probabilities": prob_map,
                            "source_tile": tile.tile_id,
                            "pre_crop_path": crop_key_pre,
                            "post_crop_path": crop_key_post,
                            "inference_timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                    )
        except Exception as exc:
            logger.exception("Failed processing tile %s", tile.tile_id)
            failed_tiles.append({"tile_id": tile.tile_id, "error": str(exc)})

        if progress_cb:
            pct = 15 + int(70 * ((idx + 1) / max(1, tiles_total)))
            progress_cb("INFERENCE", pct, tiles_total, idx + 1)

    if failed_tiles:
        raise RuntimeError(
            f"Assessment halted: {len(failed_tiles)} tile(s) failed ({failed_tiles[0]['tile_id']}: {failed_tiles[0]['error']})."
        )

    if progress_cb:
        progress_cb("POSTPROCESSING", 90, tiles_total, tiles_total)

    merged, duplicates_removed = merge_overlapping_predictions(
        raw_predictions, iou_threshold=predictor.dedup_iou
    )
    geom_quality = validate_geometries(merged)
    duration_sec = round((datetime.now(timezone.utc) - started).total_seconds(), 2)

    return {
        "alignment": alignment,
        "predictions": merged,
        "tiles_total": tiles_total,
        "tiles_completed": tiles_total,
        "duplicates_removed": duplicates_removed,
        "geometry_quality": geom_quality,
        "duration_sec": duration_sec,
        "model_version": predictor.model_version,
        "warnings": alignment.warnings,
    }
