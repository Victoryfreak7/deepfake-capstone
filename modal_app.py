"""Serverless Modal CPU inference endpoint for the DINOv2-L + OpenCLIP-L ensemble.

Holds both frozen ViT-L backbones (~2.4 GB FP32 RAM total) plus the 19 KB linear probe heads
trained in ml/src/training/distill_image_ensemble.py (`teacher_ensemble_heads.pt`).
Runs on CPU by default so it deploys without a GPU payment method (switch `gpu=None` to
`gpu="T4"` or `gpu="L4"` for faster inference once a payment method is attached).
Scores still images directly (YuNet face crop not required for non-face GenImage scenes) and
returns the ensemble probability alongside per-backbone scores for transparency.

Deploy:
  1. modal setup
  2. modal volume create veritasscan-weights
  3. modal volume put veritasscan-weights ml/results_images_v2/checkpoints/teacher_ensemble_heads.pt /teacher_ensemble_heads.pt
  4. modal secret create veritasscan-modal-auth MODAL_API_KEY=<strong-random-token>
  5. modal deploy modal_app.py
"""
from __future__ import annotations

import hmac
import io
import os
from pathlib import Path
from typing import Any

import modal

try:
    from fastapi import Request
except ImportError:  # Local env without fastapi installed
    Request = Any  # type: ignore[misc,assignment]

APP_NAME = "veritasscan-ensemble-gpu"
WEIGHTS_VOLUME_NAME = "veritasscan-weights"
HEADS_PATH = Path("/weights/teacher_ensemble_heads.pt")
DEFAULT_THRESHOLD = 0.43
DEFAULT_UNCERTAIN_LOW = 0.35
DEFAULT_UNCERTAIN_HIGH = 0.65

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "timm>=1.0.15",
        "pillow>=11.0.0",
        "numpy>=2.0.0",
        "fastapi[standard]>=0.115.0",
    )
)

app = modal.App(APP_NAME)
weights_vol = modal.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)


def _classify_verdict(prob: float, threshold: float = DEFAULT_THRESHOLD) -> str:
    if DEFAULT_UNCERTAIN_LOW <= prob <= DEFAULT_UNCERTAIN_HIGH:
        return "uncertain"
    return "likely_manipulated" if prob >= threshold else "likely_authentic"


@app.cls(
    gpu=None,
    cpu=4.0,
    memory=8192,
    image=image,
    volumes={"/weights": weights_vol},
    secrets=[modal.Secret.from_name("veritasscan-modal-auth")],
    scaledown_window=60,
    timeout=180,
)
class EnsembleScorer:
    @modal.enter()
    def load_models(self) -> None:
        import timm
        import torch
        import torch.nn as nn
        from torchvision import transforms

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.torch = torch
        self.specs = [
            ("dinov2_l", "vit_large_patch14_dinov2.lvd142m", 224),
            ("clip_l", "vit_large_patch14_clip_224.laion2b", 224),
        ]
        self.backbones: dict[str, Any] = {}
        self.transforms: dict[str, Any] = {}
        for name, timm_id, img_size in self.specs:
            try:
                model = timm.create_model(timm_id, pretrained=True, num_classes=0, img_size=img_size)
            except TypeError:
                model = timm.create_model(timm_id, pretrained=True, num_classes=0)
            model = model.to(self.device).eval()
            cfg = timm.data.resolve_model_data_config(model)
            self.backbones[name] = model
            self.transforms[name] = transforms.Compose(
                [
                    transforms.Resize((img_size, img_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=cfg["mean"], std=cfg["std"]),
                ]
            )

        if not HEADS_PATH.is_file():
            raise FileNotFoundError(
                f"Missing {HEADS_PATH}. Upload with: modal volume put {WEIGHTS_VOLUME_NAME} "
                "ml/results_images_v2/checkpoints/teacher_ensemble_heads.pt /teacher_ensemble_heads.pt"
            )
        raw_heads = torch.load(HEADS_PATH, map_location="cpu", weights_only=True)

        def _build_head(state: dict[str, torch.Tensor]) -> nn.Module:
            in_dim = int(state["fc.weight"].shape[1])
            head = nn.Linear(in_dim, 1)
            head.load_state_dict({"weight": state["fc.weight"], "bias": state["fc.bias"]})
            return head.to(self.device).eval()

        self.heads = {
            name: _build_head(raw_heads[name])
            for name in ("dinov2_l", "clip_l", "teacher_ensemble")
            if name in raw_heads
        }

    def _score_pil(self, rgb_bytes: bytes) -> dict[str, Any]:
        import math

        import torch.nn.functional as F
        from PIL import Image

        with Image.open(io.BytesIO(rgb_bytes)) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size

        feats = []
        per_model_probs: dict[str, float] = {}
        with self.torch.no_grad():
            for name, _timm_id, _img_size in self.specs:
                x = self.transforms[name](rgb).unsqueeze(0).to(self.device)
                with self.torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                    f = self.backbones[name](x)
                f = F.normalize(f.float(), dim=-1)
                feats.append(f)
                if name in self.heads:
                    logit = float(self.heads[name](f).squeeze().item())
                    per_model_probs[name] = round(1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit)))), 4)

            ens_feat = self.torch.cat(feats, dim=-1)
            ens_logit = float(self.heads["teacher_ensemble"](ens_feat).squeeze().item())
            ens_prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, ens_logit))))

        return {
            "model_version": "image-v2-dinov2l-clipl-ensemble",
            "status": "ok",
            "verdict": _classify_verdict(ens_prob),
            "probability": round(ens_prob, 4),
            "stream_scores": {
                "appearance": round(ens_prob, 4),
                "motion": None,
            },
            "segments": [],
            "metadata": {
                "media_type": "image",
                "crop_mode": "full_image",
                "face_detected": False,
                "width": int(width),
                "height": int(height),
                "threshold": DEFAULT_THRESHOLD,
                "schema": "foundation_ensemble_v2",
                "backbone_scores": per_model_probs,
            },
        }

    @modal.fastapi_endpoint(method="POST")
    async def infer(self, request: Request) -> dict[str, Any]:
        from fastapi import HTTPException

        expected = os.environ.get("MODAL_API_KEY", "").strip()
        auth = request.headers.get("authorization", "")
        if not expected or not hmac.compare_digest(auth, f"Bearer {expected}"):
            raise HTTPException(status_code=401, detail="Unauthorized.")
        body = await request.body()
        if not body:
            raise HTTPException(status_code=400, detail="Empty image payload.")
        return self._score_pil(body)
