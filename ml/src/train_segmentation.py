"""Train Stage 1 building segmentation model (U-Net / DeepLabV3+) with event-grouped splits."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from ml.src.datasets import (
    XBDSegmentationDataset,
    discover_xbd_records,
    generate_synthetic_xbd_dataset,
    split_by_disaster_event,
)
from ml.src.evaluate import compute_segmentation_metrics
from ml.src.models import build_segmentation_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def dice_bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2, 3))
    union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + 1e-6
    dice = 1.0 - (2.0 * inter / union).mean()
    return 0.5 * bce + 0.5 * dice


def train_segmentation(
    data_dir: str | Path,
    config_path: str | Path,
    checkpoint_out: str | Path,
    epochs: int | None = None,
    batch_size: int | None = None,
    generate_synthetic_if_empty: bool = True,
) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = int(cfg["training"]["seed"])
    set_seed(seed)

    records = discover_xbd_records(data_dir)
    if not records and generate_synthetic_if_empty:
        records = generate_synthetic_xbd_dataset(data_dir, seed=seed)
    if not records:
        raise RuntimeError(f"No xBD-format records found in {data_dir}.")

    splits = split_by_disaster_event(records, seed=seed)
    means = tuple(cfg["preprocessing"]["normalization_means"])
    stds = tuple(cfg["preprocessing"]["normalization_stds"])

    train_ds = XBDSegmentationDataset(splits["train"], means=means, stds=stds, augment=True)
    val_ds = XBDSegmentationDataset(splits["val"], means=means, stds=stds, augment=False)
    test_ds = XBDSegmentationDataset(splits["test"], means=means, stds=stds, augment=False)

    bs = batch_size or int(cfg["training"]["batch_size"])
    max_epochs = epochs or int(cfg["training"]["max_epochs"])
    lr = float(cfg["training"]["learning_rate"])
    wd = float(cfg["training"]["weight_decay"])
    patience = int(cfg["training"]["early_stopping_patience"])

    train_loader = DataLoader(train_ds, batch_size=min(bs, len(train_ds)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(bs, len(val_ds)), shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=min(bs, len(test_ds)), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seg_cfg = cfg["segmentation"]
    model = build_segmentation_model(
        architecture=seg_cfg["architecture"],
        encoder_name=seg_cfg["encoder_name"],
        encoder_weights=seg_cfg.get("encoder_weights"),
        in_channels=int(seg_cfg["in_channels"]),
        classes=1,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_iou = -1.0
    no_improve = 0
    ckpt_path = Path(checkpoint_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    def _eval_loader(loader: DataLoader) -> dict[str, float]:
        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device)
                logits = model(x)
                probs = torch.sigmoid(logits).cpu().numpy()
                all_preds.append(probs)
                all_targets.append(y.numpy())
        preds_np = np.concatenate(all_preds, axis=0)
        targets_np = np.concatenate(all_targets, axis=0)
        return compute_segmentation_metrics(preds_np, targets_np, threshold=float(seg_cfg["threshold"]))

    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = dice_bce_loss(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        val_metrics = _eval_loader(val_loader)
        scheduler.step(val_metrics["iou"])
        avg_loss = total_loss / max(1, len(train_loader))
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val": val_metrics})

        if val_metrics["iou"] >= best_iou:
            best_iou = val_metrics["iou"]
            no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture": seg_cfg["architecture"],
                    "encoder_name": seg_cfg["encoder_name"],
                    "model_version": cfg["project"]["model_version"],
                    "preprocessing": cfg["preprocessing"],
                    "val_metrics": val_metrics,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Load best checkpoint for held-out event test evaluation
    best_state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state_dict"])
    test_metrics = _eval_loader(test_loader)

    report = {
        "task": "building_segmentation",
        "model_version": cfg["project"]["model_version"],
        "checkpoint": str(ckpt_path),
        "split_events": {
            k: sorted({r.event_id for r in v}) for k, v in splits.items()
        },
        "best_val_iou": best_iou,
        "held_out_test_metrics": test_metrics,
        "history": history,
    }
    report_path = ckpt_path.with_suffix(".eval.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 building segmentation model.")
    parser.add_argument("--data-dir", default="ml/data/synthetic_xbd")
    parser.add_argument("--config", default="ml/configs/default.yaml")
    parser.add_argument("--checkpoint", default="ml/checkpoints/seg_baseline.pt")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    result = train_segmentation(
        data_dir=args.data_dir,
        config_path=args.config,
        checkpoint_out=args.checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print(json.dumps(result["held_out_test_metrics"], indent=2))


if __name__ == "__main__":
    main()
