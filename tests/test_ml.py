"""ML dataset splitting, decision thresholding, metrics, and inference pipeline tests."""

from __future__ import annotations

from pathlib import Path

from backend.app.api.routes.demo import create_georeferenced_demo_pair
from ml.src.datasets import SampleRecord, split_by_disaster_event
from ml.src.evaluate import compute_classification_metrics, compute_segmentation_metrics
from ml.src.inference import DamageAssessmentPredictor, run_assessment_pipeline
from ml.src.models import REVIEW_CLASS, decide_label


def test_event_grouped_split_prevents_leakage():
    records = [
        SampleRecord(f"s_{e}_{c}", f"event_{e}", "earthquake", "r1", "a", "b", "c", "d")
        for e in range(5)
        for c in range(2)
    ]
    splits = split_by_disaster_event(records, val_ratio=0.2, test_ratio=0.2, seed=42)
    train_ev = {r.event_id for r in splits["train"]}
    val_ev = {r.event_id for r in splits["val"]}
    test_ev = {r.event_id for r in splits["test"]}
    assert train_ev.isdisjoint(val_ev)
    assert train_ev.isdisjoint(test_ev)
    assert val_ev.isdisjoint(test_ev)


def test_review_threshold_and_quality_routing():
    label, conf, _ = decide_label(
        {"no_damage": 0.45, "minor_damage": 0.35, "major_damage": 0.15, "destroyed": 0.05},
        review_threshold=0.55,
        image_quality_ok=True,
    )
    assert label == REVIEW_CLASS
    assert conf == 0.45

    label_bad_q, _, _ = decide_label(
        {"no_damage": 0.90, "minor_damage": 0.05, "major_damage": 0.03, "destroyed": 0.02},
        review_threshold=0.55,
        image_quality_ok=False,
    )
    assert label_bad_q == REVIEW_CLASS


def test_metrics_computation():
    import numpy as np

    preds = np.array([[[[0.9, 0.1], [0.8, 0.2]]]])
    targets = np.array([[[[1.0, 0.0], [1.0, 0.0]]]])
    seg = compute_segmentation_metrics(preds, targets)
    assert seg["iou"] == 1.0
    assert seg["dice_f1"] == 1.0

    cls = compute_classification_metrics([0, 1, 2, 3], [0, 1, 2, 2])
    assert "macro_f1" in cls
    assert "per_class" in cls
    assert len(cls["confusion_matrix"]) == 4


def test_end_to_end_predictor_on_demo_geotiff(tmp_path):
    pre_path, post_path, _ = create_georeferenced_demo_pair(tmp_path / "demo_imgs", size=512)
    predictor = DamageAssessmentPredictor(
        config_path="ml/configs/default.yaml",
        seg_checkpoint="ml/checkpoints/seg_baseline.pt",
        damage_checkpoint="ml/checkpoints/damage_baseline.pt",
    )
    assert predictor.seg_weights_loaded is True
    assert predictor.damage_weights_loaded is True

    out = run_assessment_pipeline(
        pre_raster_path=pre_path,
        post_raster_path=post_path,
        work_dir=tmp_path / "work",
        predictor=predictor,
        save_crops=True,
    )
    assert out["tiles_completed"] == out["tiles_total"]
    assert len(out["predictions"]) >= 5
    assert out["geometry_quality"]["validity_rate"] == 1.0
