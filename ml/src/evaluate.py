"""Evaluation metrics for segmentation, damage classification, and event-held-out reporting."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from ml.src.models import DAMAGE_CLASSES


def compute_segmentation_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute pixel-level IoU, Dice/F1, precision, and recall for building masks."""
    pred_bin = (preds >= threshold).astype(np.uint8).ravel()
    target_bin = (targets > 0.5).astype(np.uint8).ravel()

    tp = int(np.sum((pred_bin == 1) & (target_bin == 1)))
    fp = int(np.sum((pred_bin == 1) & (target_bin == 0)))
    fn = int(np.sum((pred_bin == 0) & (target_bin == 1)))

    eps = 1e-7
    iou = tp / (tp + fp + fn + eps)
    dice = (2 * tp) / (2 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)

    return {
        "iou": round(float(iou), 4),
        "dice_f1": round(float(dice), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
    }


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str] = DAMAGE_CLASSES,
) -> dict[str, Any]:
    """Compute per-class precision/recall/F1, macro-F1, and confusion matrix.

    Never returns overall accuracy alone, as imbalanced disaster datasets make accuracy misleading.
    """
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )

    per_class = {}
    for idx, cls_name in enumerate(class_names):
        per_class[cls_name] = {
            "precision": round(float(precision[idx]), 4),
            "recall": round(float(recall[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(support[idx]),
        }

    return {
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "class_names": list(class_names),
        "sklearn_report": report_dict,
        "note": "Per-class precision/recall/F1 and macro-F1 reported to avoid masking rare severe classes.",
    }
