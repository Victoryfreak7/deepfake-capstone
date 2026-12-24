from __future__ import annotations

from typing import Tuple

import torch
from torch import nn


class AttentionFusion(nn.Module):
    """Learned gated attention fusion between appearance and residual motion embeddings."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 2),
        )

    def forward(
        self,
        appearance_embedding: torch.Tensor,
        motion_embedding: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat([appearance_embedding, motion_embedding], dim=-1)
        weights = torch.softmax(self.gate(combined), dim=-1)
        fused = weights[:, 0:1] * appearance_embedding + weights[:, 1:2] * motion_embedding
        return fused, weights
