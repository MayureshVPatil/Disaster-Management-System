"""Train Stage 2 Siamese damage classification model with class-imbalance weighting."""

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
    XBDDamageCropDataset,
    discover_xbd_records,
    generate_synthetic_xbd_dataset,
    split_by_disaster_event,
)
from ml.src.evaluate import compute_classification_metrics
from ml.src.models import DAMAGE_CLASSES, SiameseDamageClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_damage_classifier(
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
    patch_size = int(cfg["preprocessing"]["patch_size"])
    ctx_scale = float(cfg["preprocessing"]["patch_context_scale"])

    train_ds = XBDDamageCropDataset(
        splits["train"], patch_size=patch_size, context_scale=ctx_scale, means=means, stds=stds, augment=True
    )
    val_ds = XBDDamageCropDataset(
        splits["val"], patch_size=patch_size, context_scale=ctx_scale, means=means, stds=stds, augment=False
    )
    test_ds = XBDDamageCropDataset(
        splits["test"], patch_size=patch_size, context_scale=ctx_scale, means=means, stds=stds, augment=False
    )

    bs = batch_size or int(cfg["training"]["batch_size"])
    max_epochs = epochs or int(cfg["training"]["max_epochs"])
    lr = float(cfg["training"]["learning_rate"])
    wd = float(cfg["training"]["weight_decay"])
    patience = int(cfg["training"]["early_stopping_patience"])

    train_loader = DataLoader(train_ds, batch_size=min(bs, max(1, len(train_ds))), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(bs, max(1, len(val_ds))), shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=min(bs, max(1, len(test_ds))), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiameseDamageClassifier(
        num_classes=len(DAMAGE_CLASSES),
        pretrained=bool(cfg["damage_classifier"].get("pretrained_backbone", False)),
    ).to(device)

    # Inverse-frequency class weights to combat class imbalance
    counts = np.array(train_ds.class_counts(), dtype=np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (len(DAMAGE_CLASSES) * counts)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_macro_f1 = -1.0
    no_improve = 0
    ckpt_path = Path(checkpoint_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    def _eval_loader(loader: DataLoader) -> dict:
        model.eval()
        ys, preds = [], []
        with torch.no_grad():
            for pre_x, post_x, y in loader:
                logits = model(pre_x.to(device), post_x.to(device))
                pred = torch.argmax(logits, dim=1).cpu().tolist()
                preds.extend(pred)
                ys.extend(y.tolist())
        return compute_classification_metrics(ys, preds, DAMAGE_CLASSES)

    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for pre_x, post_x, y in train_loader:
            pre_x, post_x, y = pre_x.to(device), post_x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(pre_x, post_x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        val_metrics = _eval_loader(val_loader)
        scheduler.step(val_metrics["macro_f1"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total_loss / max(1, len(train_loader)), 4),
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )

        if val_metrics["macro_f1"] >= best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture": "siamese_resnet18",
                    "class_mapping": {i: c for i, c in enumerate(DAMAGE_CLASSES)},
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

    best_state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state_dict"])
    test_metrics = _eval_loader(test_loader)

    report = {
        "task": "damage_classification",
        "model_version": cfg["project"]["model_version"],
        "checkpoint": str(ckpt_path),
        "split_events": {
            k: sorted({r.event_id for r in v}) for k, v in splits.items()
        },
        "class_counts_train": dict(zip(DAMAGE_CLASSES, train_ds.class_counts())),
        "best_val_macro_f1": best_macro_f1,
        "held_out_test_metrics": test_metrics,
        "history": history,
    }
    report_path = ckpt_path.with_suffix(".eval.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 Siamese damage classifier.")
    parser.add_argument("--data-dir", default="ml/data/synthetic_xbd")
    parser.add_argument("--config", default="ml/configs/default.yaml")
    parser.add_argument("--checkpoint", default="ml/checkpoints/damage_baseline.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    result = train_damage_classifier(
        data_dir=args.data_dir,
        config_path=args.config,
        checkpoint_out=args.checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print(json.dumps(result["held_out_test_metrics"], indent=2))


if __name__ == "__main__":
    main()
