"""xBD-compatible dataset loaders, event-grouped splitting, paired augmentations, and synthetic demo data."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from shapely import wkt
from torch.utils.data import Dataset

from geospatial.preprocessing import normalize_tile
from ml.src.models import DAMAGE_CLASSES

XBD_SUBTYPE_MAP = {
    "no-damage": 0,
    "no_damage": 0,
    "minor-damage": 1,
    "minor_damage": 1,
    "major-damage": 2,
    "major_damage": 2,
    "destroyed": 3,
}


@dataclass
class SampleRecord:
    """Metadata record for a paired pre/post disaster image chip."""

    sample_id: str
    event_id: str
    hazard_type: str
    region: str
    pre_image_path: str
    post_image_path: str
    pre_label_path: str
    post_label_path: str


def split_by_disaster_event(
    records: list[SampleRecord],
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, list[SampleRecord]]:
    """Split records grouped strictly by disaster event to prevent spatial/event leakage."""
    events = sorted({r.event_id for r in records})
    rng = random.Random(seed)
    rng.shuffle(events)

    n_events = len(events)
    if n_events < 3:
        # With fewer than 3 events, ensure at least 1 event in train
        train_events = set(events[:1])
        val_events = set(events[1:2]) if n_events >= 2 else train_events
        test_events = set(events[2:]) if n_events >= 3 else val_events
    else:
        n_test = max(1, int(round(n_events * test_ratio)))
        n_val = max(1, int(round(n_events * val_ratio)))
        n_train = max(1, n_events - n_test - n_val)
        train_events = set(events[:n_train])
        val_events = set(events[n_train : n_train + n_val])
        test_events = set(events[n_train + n_val :])

    return {
        "train": [r for r in records if r.event_id in train_events],
        "val": [r for r in records if r.event_id in val_events],
        "test": [r for r in records if r.event_id in test_events],
    }


def _load_rgb(path: str | Path) -> np.ndarray:
    """Load an RGB image as HWC uint8 numpy array."""
    with Image.open(path) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8)


def _parse_xbd_polygons(label_json_path: str | Path) -> list[tuple[np.ndarray, int]]:
    """Parse xBD JSON `features.xy` WKT polygons and damage subtypes."""
    data = json.loads(Path(label_json_path).read_text(encoding="utf-8"))
    items: list[tuple[np.ndarray, int]] = []
    for feat in data.get("features", {}).get("xy", []):
        geom = wkt.loads(feat["wkt"])
        coords = np.round(np.array(geom.exterior.coords)).astype(np.int32)
        subtype = feat.get("properties", {}).get("subtype", "no-damage")
        if subtype == "un-classified":
            continue
        cls_idx = XBD_SUBTYPE_MAP.get(subtype, 0)
        items.append((coords, cls_idx))
    return items


def _apply_paired_augmentation(
    pre: np.ndarray,
    post: np.ndarray,
    mask: np.ndarray | None = None,
    rng: random.Random | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply identical geometric and modest colour augmentations to pre/post pairs."""
    r = rng or random
    if r.random() < 0.5:
        pre = np.fliplr(pre).copy()
        post = np.fliplr(post).copy()
        if mask is not None:
            mask = np.fliplr(mask).copy()
    if r.random() < 0.5:
        pre = np.flipud(pre).copy()
        post = np.flipud(post).copy()
        if mask is not None:
            mask = np.flipud(mask).copy()
    k = r.randint(0, 3)
    if k:
        pre = np.rot90(pre, k).copy()
        post = np.rot90(post, k).copy()
        if mask is not None:
            mask = np.rot90(mask, k).copy()

    # Modest shared brightness scaling (preserves relative pre/post radiometry)
    if r.random() < 0.4:
        factor = r.uniform(0.9, 1.1)
        pre = np.clip(pre.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        post = np.clip(post.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return pre, post, mask


def discover_xbd_records(data_root: str | Path) -> list[SampleRecord]:
    """Discover paired xBD-layout image/label records under `data_root`."""
    root = Path(data_root)
    images_dir = root / "images"
    labels_dir = root / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        return []

    records: list[SampleRecord] = []
    for pre_img in sorted(images_dir.glob("*_pre_disaster.*")):
        stem = pre_img.name.replace("_pre_disaster" + pre_img.suffix, "")
        post_img = images_dir / f"{stem}_post_disaster{pre_img.suffix}"
        pre_lbl = labels_dir / f"{stem}_pre_disaster.json"
        post_lbl = labels_dir / f"{stem}_post_disaster.json"
        if not (post_img.exists() and pre_lbl.exists() and post_lbl.exists()):
            continue
        meta = json.loads(post_lbl.read_text(encoding="utf-8")).get("metadata", {})
        event_id = meta.get("disaster", stem.split("_")[0])
        hazard = meta.get("disaster_type", "unknown")
        region = meta.get("region", "unknown")
        records.append(
            SampleRecord(
                sample_id=stem,
                event_id=event_id,
                hazard_type=hazard,
                region=region,
                pre_image_path=str(pre_img),
                post_image_path=str(post_img),
                pre_label_path=str(pre_lbl),
                post_label_path=str(post_lbl),
            )
        )
    return records


class XBDSegmentationDataset(Dataset):
    """Dataset yielding normalized pre-disaster RGB tiles and binary building masks."""

    def __init__(
        self,
        records: list[SampleRecord],
        means: tuple[float, float, float] = (0.485, 0.456, 0.406),
        stds: tuple[float, float, float] = (0.229, 0.224, 0.225),
        augment: bool = False,
        target_size: int = 256,
    ) -> None:
        self.records = records
        self.means = means
        self.stds = stds
        self.augment = augment
        self.target_size = target_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        pre_hwc = _load_rgb(rec.pre_image_path)
        post_hwc = _load_rgb(rec.post_image_path)
        h, w = pre_hwc.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        for coords, _ in _parse_xbd_polygons(rec.pre_label_path):
            cv2.fillPoly(mask, [coords], 1.0)

        if h != self.target_size or w != self.target_size:
            pre_hwc = cv2.resize(pre_hwc, (self.target_size, self.target_size))
            post_hwc = cv2.resize(post_hwc, (self.target_size, self.target_size))
            mask = cv2.resize(mask, (self.target_size, self.target_size), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            pre_hwc, _, mask = _apply_paired_augmentation(pre_hwc, post_hwc, mask)

        chw = np.transpose(pre_hwc, (2, 0, 1))
        norm_chw, _ = normalize_tile(chw, self.means, self.stds)
        return torch.from_numpy(norm_chw), torch.from_numpy(mask[None, ...].astype(np.float32))


class XBDDamageCropDataset(Dataset):
    """Dataset yielding paired pre/post building crop tensors and 4-class damage labels."""

    def __init__(
        self,
        records: list[SampleRecord],
        patch_size: int = 128,
        context_scale: float = 1.5,
        means: tuple[float, float, float] = (0.485, 0.456, 0.406),
        stds: tuple[float, float, float] = (0.229, 0.224, 0.225),
        augment: bool = False,
    ) -> None:
        self.patch_size = patch_size
        self.context_scale = context_scale
        self.means = means
        self.stds = stds
        self.augment = augment
        self.samples: list[tuple[str, str, tuple[int, int, int, int], int, str]] = []

        for rec in records:
            polys = _parse_xbd_polygons(rec.post_label_path)
            for coords, cls_idx in polys:
                x0, y0 = coords.min(axis=0)
                x1, y1 = coords.max(axis=0)
                if (x1 - x0) < 4 or (y1 - y0) < 4:
                    continue
                self.samples.append(
                    (
                        rec.pre_image_path,
                        rec.post_image_path,
                        (int(x0), int(y0), int(x1), int(y1)),
                        cls_idx,
                        rec.event_id,
                    )
                )

    def __len__(self) -> int:
        return len(self.samples)

    def class_counts(self) -> list[int]:
        counts = [0] * len(DAMAGE_CLASSES)
        for _, _, _, cls_idx, _ in self.samples:
            counts[cls_idx] += 1
        return counts

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pre_path, post_path, (x0, y0, x1, y1), cls_idx, _ = self.samples[idx]
        pre_img = _load_rgb(pre_path)
        post_img = _load_rgb(post_path)
        h, w = pre_img.shape[:2]

        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        half = max(x1 - x0, y1 - y0, 24) * self.context_scale / 2.0
        sx0 = max(0, int(cx - half))
        sy0 = max(0, int(cy - half))
        sx1 = min(w, int(cx + half))
        sy1 = min(h, int(cy + half))

        pre_crop = cv2.resize(pre_img[sy0:sy1, sx0:sx1], (self.patch_size, self.patch_size))
        post_crop = cv2.resize(post_img[sy0:sy1, sx0:sx1], (self.patch_size, self.patch_size))

        if self.augment:
            pre_crop, post_crop, _ = _apply_paired_augmentation(pre_crop, post_crop)

        pre_chw, _ = normalize_tile(np.transpose(pre_crop, (2, 0, 1)), self.means, self.stds)
        post_chw, _ = normalize_tile(np.transpose(post_crop, (2, 0, 1)), self.means, self.stds)
        return (
            torch.from_numpy(pre_chw),
            torch.from_numpy(post_chw),
            torch.tensor(cls_idx, dtype=torch.long),
        )


def generate_synthetic_xbd_dataset(
    output_dir: str | Path,
    num_events: int = 4,
    chips_per_event: int = 3,
    image_size: int = 256,
    seed: int = 42,
) -> list[SampleRecord]:
    """Generate a reproducible synthetic xBD-format dataset across multiple events for smoke tests."""
    rng = np.random.default_rng(seed)
    root = Path(output_dir)
    img_dir = root / "images"
    lbl_dir = root / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    hazards = ["earthquake", "flood", "earthquake", "wildfire"]
    damage_names = ["no-damage", "minor-damage", "major-damage", "destroyed"]

    for ev_idx in range(num_events):
        event_id = f"synthetic_event_{ev_idx:02d}"
        hazard = hazards[ev_idx % len(hazards)]
        for chip_idx in range(chips_per_event):
            stem = f"{event_id}_chip_{chip_idx:03d}"
            # Natural-looking ground background (muted greens/browns/roads)
            bg_pre = np.zeros((image_size, image_size, 3), dtype=np.uint8)
            bg_pre[:, :, 0] = rng.integers(55, 85, size=(image_size, image_size), dtype=np.uint8)
            bg_pre[:, :, 1] = rng.integers(75, 110, size=(image_size, image_size), dtype=np.uint8)
            bg_pre[:, :, 2] = rng.integers(50, 75, size=(image_size, image_size), dtype=np.uint8)
            # Add road grid
            bg_pre[image_size // 2 - 6 : image_size // 2 + 6, :] = [95, 95, 100]
            bg_pre[:, image_size // 2 - 6 : image_size // 2 + 6] = [95, 95, 100]
            bg_post = bg_pre.copy()

            features_pre = []
            features_post = []
            placed_boxes: list[tuple[int, int, int, int]] = []

            for b_idx in range(10):
                bw = int(rng.integers(20, 38))
                bh = int(rng.integers(20, 38))
                x0 = int(rng.integers(12, image_size - bw - 12))
                y0 = int(rng.integers(12, image_size - bh - 12))
                x1, y1 = x0 + bw, y0 + bh
                # Skip overlapping placements
                if any(
                    not (x1 + 4 < px0 or x0 - 4 > px1 or y1 + 4 < py0 or y0 - 4 > py1)
                    for px0, py0, px1, py1 in placed_boxes
                ):
                    continue
                placed_boxes.append((x0, y0, x1, y1))

                # Distinct roof color in pre-event image
                roof_color = tuple(int(c) for c in rng.integers(140, 225, size=3))
                cv2.rectangle(bg_pre, (x0, y0), (x1, y1), roof_color, -1)
                cv2.rectangle(bg_pre, (x0, y0), (x1, y1), (70, 70, 75), 1)

                dmg_idx = int(rng.choice([0, 0, 1, 2, 3]))
                if dmg_idx == 0:
                    # Intact roof
                    cv2.rectangle(bg_post, (x0, y0), (x1, y1), roof_color, -1)
                    cv2.rectangle(bg_post, (x0, y0), (x1, y1), (70, 70, 75), 1)
                elif dmg_idx == 1:
                    # Minor damage: partial corner patch / discoloration
                    cv2.rectangle(bg_post, (x0, y0), (x1, y1), roof_color, -1)
                    cv2.rectangle(
                        bg_post,
                        (x0 + 2, y0 + 2),
                        (x0 + bw // 2, y0 + bh // 2),
                        (120, 95, 70),
                        -1,
                    )
                elif dmg_idx == 2:
                    # Major damage: partial collapse & rubble texture
                    cv2.rectangle(bg_post, (x0, y0), (x1, y1), (110, 90, 75), -1)
                    noise = rng.integers(60, 175, size=(bh, bw, 3), dtype=np.uint8)
                    bg_post[y0:y1, x0:x1] = (0.5 * bg_post[y0:y1, x0:x1] + 0.5 * noise).astype(
                        np.uint8
                    )
                else:
                    # Destroyed: fragmented dark rubble/ash
                    noise = rng.integers(35, 130, size=(bh, bw, 3), dtype=np.uint8)
                    bg_post[y0:y1, x0:x1] = noise
                    cv2.line(bg_post, (x0, y0), (x1, y1), (45, 40, 38), 2)
                    cv2.line(bg_post, (x0, y1), (x1, y0), (45, 40, 38), 2)

                poly_wkt = (
                    f"POLYGON (({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))"
                )
                uid = f"{stem}_b{b_idx:02d}"
                features_pre.append(
                    {
                        "properties": {"feature_type": "building", "uid": uid},
                        "wkt": poly_wkt,
                    }
                )
                features_post.append(
                    {
                        "properties": {
                            "feature_type": "building",
                            "subtype": damage_names[dmg_idx],
                            "uid": uid,
                        },
                        "wkt": poly_wkt,
                    }
                )

            Image.fromarray(bg_pre).save(img_dir / f"{stem}_pre_disaster.png")
            Image.fromarray(bg_post).save(img_dir / f"{stem}_post_disaster.png")
            meta = {
                "disaster": event_id,
                "disaster_type": hazard,
                "region": f"region_{ev_idx % 2}",
                "width": image_size,
                "height": image_size,
            }
            (lbl_dir / f"{stem}_pre_disaster.json").write_text(
                json.dumps({"metadata": meta, "features": {"xy": features_pre}}, indent=2),
                encoding="utf-8",
            )
            (lbl_dir / f"{stem}_post_disaster.json").write_text(
                json.dumps({"metadata": meta, "features": {"xy": features_post}}, indent=2),
                encoding="utf-8",
            )

    return discover_xbd_records(root)
