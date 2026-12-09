"""Two-stage ML model architectures: U-Net segmentation and Siamese damage classifier."""

from __future__ import annotations

from typing import Sequence

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torchvision.models as tv_models

DAMAGE_CLASSES: list[str] = [
    "no_damage",
    "minor_damage",
    "major_damage",
    "destroyed",
]
REVIEW_CLASS = "unknown_review"


def build_segmentation_model(
    architecture: str = "unet",
    encoder_name: str = "resnet34",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
) -> nn.Module:
    """Create a Stage 1 building segmentation network with offline weight fallback."""
    weights = encoder_weights
    try:
        if architecture.lower() == "deeplabv3+":
            return smp.DeepLabV3Plus(
                encoder_name=encoder_name,
                encoder_weights=weights,
                in_channels=in_channels,
                classes=classes,
            )
        return smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=weights,
            in_channels=in_channels,
            classes=classes,
        )
    except Exception:
        # Fallback when pretrained encoder weights cannot be fetched offline
        if architecture.lower() == "deeplabv3+":
            return smp.DeepLabV3Plus(
                encoder_name=encoder_name,
                encoder_weights=None,
                in_channels=in_channels,
                classes=classes,
            )
        return smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=None,
            in_channels=in_channels,
            classes=classes,
        )


class SiameseDamageClassifier(nn.Module):
    """Stage 2 Siamese CNN comparing pre- and post-event building patches.

    Extracts shared embeddings f_pre and f_post, then classifies [f_pre, f_post, |f_post - f_pre|]
    into four damage severity classes.
    """

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = False,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        try:
            backbone = tv_models.resnet18(weights=weights)
        except Exception:
            backbone = tv_models.resnet18(weights=None)

        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.encoder = backbone
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, pre_patch: torch.Tensor, post_patch: torch.Tensor) -> torch.Tensor:
        f_pre = self.encoder(pre_patch)
        f_post = self.encoder(post_patch)
        f_diff = torch.abs(f_post - f_pre)
        combined = torch.cat([f_pre, f_post, f_diff], dim=1)
        return self.classifier(combined)


def decide_label(
    probabilities: Sequence[float] | dict[str, float],
    review_threshold: float = 0.55,
    image_quality_ok: bool = True,
    class_names: Sequence[str] = DAMAGE_CLASSES,
) -> tuple[str, float, dict[str, float]]:
    """Map class probabilities to final label, routing low-confidence/poor-quality to unknown_review."""
    if isinstance(probabilities, dict):
        prob_map = {cls: float(probabilities.get(cls, 0.0)) for cls in class_names}
    else:
        prob_map = {cls: float(probabilities[i]) for i, cls in enumerate(class_names)}

    best_class = max(prob_map, key=lambda c: prob_map[c])
    best_conf = float(prob_map[best_class])

    if not image_quality_ok or best_conf < review_threshold:
        return REVIEW_CLASS, round(best_conf, 4), {k: round(v, 4) for k, v in prob_map.items()}

    return best_class, round(best_conf, 4), {k: round(v, 4) for k, v in prob_map.items()}
