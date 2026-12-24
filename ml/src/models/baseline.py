from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


class FrameEfficientNetBaseline(nn.Module):
    """
    Frame-level EfficientNet-B0 baseline.
    Scores each frame independently and averages frame probabilities into a video score.
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, 1),
        )
        self.backbone = backbone

    def forward(self, appearance_video: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            appearance_video: [B, T, C, H, W]
        Returns:
            video_probs: [B] mean of per-frame probabilities in (0, 1)
            frame_logits: [B, T] raw logits per frame
        """
        b, t, c, h, w = appearance_video.shape
        frames = appearance_video.view(b * t, c, h, w)
        frame_logits = self.backbone(frames).view(b, t)
        frame_probs = torch.sigmoid(frame_logits)
        video_probs = frame_probs.mean(dim=1)
        return video_probs, frame_logits
