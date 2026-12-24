from __future__ import annotations

from typing import Tuple

import torch
from torch import nn

from ml.src.config import ModelConfig
from ml.src.models.fusion import AttentionFusion
from ml.src.models.streams import VideoStreamEncoder


def _make_head(embed_dim: int, dropout: float) -> nn.Module:
    return nn.Sequential(
        nn.LayerNorm(embed_dim),
        nn.Linear(embed_dim, max(embed_dim // 2, 16)),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(max(embed_dim // 2, 16), 1),
    )


class DualStreamVTT(nn.Module):
    """
    Dual-stream Vision-Temporal Transformer supporting:
      - appearance_only
      - motion_only
      - fused (learned attention fusion + auxiliary stream classification heads)

    Forward returns (logits, appearance_logits, motion_logits, fusion_weights)
    with fixed tensor arity for clean ONNX export.
    """

    def __init__(self, config: ModelConfig, image_size: int = 224, num_frames: int = 16) -> None:
        super().__init__()
        self.config = config
        self.mode = config.mode

        self.appearance_stream: VideoStreamEncoder | None = None
        self.aux_appearance_head: nn.Module | None = None
        if self.mode in {"appearance_only", "fused"}:
            self.appearance_stream = VideoStreamEncoder(
                num_frames=num_frames,
                image_size=image_size,
                patch_size=config.patch_size,
                embed_dim=config.embed_dim,
                spatial_depth=config.spatial_depth,
                temporal_depth=config.temporal_depth,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout,
                backbone=config.appearance_backbone,
                pretrained=config.pretrained_appearance,
            )
            self.aux_appearance_head = _make_head(config.embed_dim, config.dropout)

        self.motion_stream: VideoStreamEncoder | None = None
        self.aux_motion_head: nn.Module | None = None
        if self.mode in {"motion_only", "fused"}:
            self.motion_stream = VideoStreamEncoder(
                num_frames=num_frames,
                image_size=image_size,
                patch_size=config.patch_size,
                embed_dim=config.embed_dim,
                spatial_depth=config.spatial_depth,
                temporal_depth=config.temporal_depth,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout,
                backbone="patch_vit",
                pretrained=False,
            )
            self.aux_motion_head = _make_head(config.embed_dim, config.dropout)

        self.fusion: AttentionFusion | None = None
        self.classifier: nn.Module | None = None
        if self.mode == "fused":
            self.fusion = AttentionFusion(config.embed_dim)
            self.classifier = _make_head(config.embed_dim, config.dropout)

    def forward(
        self,
        appearance_video: torch.Tensor,
        residual_video: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = appearance_video.size(0)
        device = appearance_video.device

        if self.mode == "appearance_only":
            assert self.appearance_stream is not None and self.aux_appearance_head is not None
            app_emb = self.appearance_stream(appearance_video)
            app_logits = self.aux_appearance_head(app_emb).squeeze(-1)
            zeros = torch.zeros(batch_size, device=device, dtype=app_logits.dtype)
            weights = torch.stack([torch.ones(batch_size, device=device), zeros], dim=-1)
            return app_logits, app_logits, zeros, weights

        if self.mode == "motion_only":
            assert self.motion_stream is not None and self.aux_motion_head is not None
            mot_emb = self.motion_stream(residual_video)
            mot_logits = self.aux_motion_head(mot_emb).squeeze(-1)
            zeros = torch.zeros(batch_size, device=device, dtype=mot_logits.dtype)
            weights = torch.stack([zeros, torch.ones(batch_size, device=device)], dim=-1)
            return mot_logits, zeros, mot_logits, weights

        assert (
            self.appearance_stream is not None
            and self.motion_stream is not None
            and self.aux_appearance_head is not None
            and self.aux_motion_head is not None
            and self.fusion is not None
            and self.classifier is not None
        )
        app_emb = self.appearance_stream(appearance_video)
        mot_emb = self.motion_stream(residual_video)
        app_logits = self.aux_appearance_head(app_emb).squeeze(-1)
        mot_logits = self.aux_motion_head(mot_emb).squeeze(-1)
        fused_emb, weights = self.fusion(app_emb, mot_emb)
        logits = self.classifier(fused_emb).squeeze(-1)
        return logits, app_logits, mot_logits, weights
