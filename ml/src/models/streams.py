from __future__ import annotations

import timm
import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, ViT_B_16_Weights, efficientnet_b0, vit_b_16

from ml.src.models.transformer_blocks import TransformerEncoderBlock


class PatchEmbedding(nn.Module):
    def __init__(self, image_size: int, patch_size: int, in_channels: int, embed_dim: int) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size ({image_size}) must be divisible by patch_size ({patch_size})")
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


class FrameViTEncoder(nn.Module):
    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 192,
        depth: int = 4,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(frames)
        batch = x.size(0)
        cls = self.cls_token.expand(batch, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_drop(x + self.pos_embed[:, : x.size(1)])
        for block in self.blocks:
            x, _ = block(x, return_attention=False)
        return self.norm(x)[:, 0]


class PretrainedViTB16FrameEncoder(nn.Module):
    """Optional torchvision ViT-B/16 frame encoder projected to embed_dim."""

    def __init__(self, embed_dim: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = ViT_B_16_Weights.DEFAULT if pretrained else None
        vit = vit_b_16(weights=weights)
        hidden = vit.hidden_dim
        vit.heads = nn.Identity()
        self.vit = vit
        self.proj = nn.Linear(hidden, embed_dim) if hidden != embed_dim else nn.Identity()

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        feats = self.vit(frames)
        return self.proj(feats)


class TimmViTFrameEncoder(nn.Module):
    """Compact timm ViT frame encoder (e.g. vit_tiny_patch16_224) projected only when needed."""

    def __init__(
        self,
        model_name: str = "vit_tiny_patch16_224",
        embed_dim: int = 192,
        pretrained: bool = True,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            img_size=image_size,
        )
        backbone_dim = int(self.backbone.num_features)
        self.proj = nn.Linear(backbone_dim, embed_dim) if backbone_dim != embed_dim else nn.Identity()

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(frames)
        return self.proj(feats)


class EfficientNetB0FrameEncoder(nn.Module):
    """Pretrained torchvision EfficientNet-B0 frame encoder projected to embed_dim for temporal attention."""

    def __init__(self, embed_dim: int = 192, pretrained: bool = True) -> None:
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        in_features = int(backbone.classifier[1].in_features)
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        self.proj = nn.Linear(in_features, embed_dim) if in_features != embed_dim else nn.Identity()

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(frames)
        return self.proj(feats)


class TemporalTransformer(nn.Module):
    def __init__(
        self,
        num_frames: int = 16,
        embed_dim: int = 192,
        depth: int = 2,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_frames + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, frame_embeddings: torch.Tensor) -> torch.Tensor:
        batch = frame_embeddings.size(0)
        cls = self.cls_token.expand(batch, -1, -1)
        x = torch.cat([cls, frame_embeddings], dim=1)
        x = self.pos_drop(x + self.pos_embed[:, : x.size(1)])
        for block in self.blocks:
            x, _ = block(x, return_attention=False)
        return self.norm(x)[:, 0]


class VideoStreamEncoder(nn.Module):
    """Encodes a [B, T, C, H, W] stream using spatial ViT + temporal attention."""

    def __init__(
        self,
        num_frames: int = 16,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 192,
        spatial_depth: int = 4,
        temporal_depth: int = 2,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        backbone: str = "patch_vit",
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        if backbone == "vit_b_16":
            self.frame_encoder: nn.Module = PretrainedViTB16FrameEncoder(
                embed_dim=embed_dim,
                pretrained=pretrained,
            )
        elif backbone in {"vit_tiny_patch16_224", "vit_small_patch16_224"}:
            self.frame_encoder = TimmViTFrameEncoder(
                model_name=backbone,
                embed_dim=embed_dim,
                pretrained=pretrained,
                image_size=image_size,
            )
        elif backbone == "efficientnet_b0":
            self.frame_encoder = EfficientNetB0FrameEncoder(
                embed_dim=embed_dim,
                pretrained=pretrained,
            )
        elif backbone == "patch_vit":
            self.frame_encoder = FrameViTEncoder(
                image_size=image_size,
                patch_size=patch_size,
                in_channels=3,
                embed_dim=embed_dim,
                depth=spatial_depth,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unsupported stream backbone '{backbone}'")

        self.temporal_encoder = TemporalTransformer(
            num_frames=num_frames,
            embed_dim=embed_dim,
            depth=temporal_depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )

    def forward(self, video_tensor: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = video_tensor.shape
        x = video_tensor.view(b * t, c, h, w)
        frame_embs = self.frame_encoder(x).view(b, t, -1)
        return self.temporal_encoder(frame_embs)
