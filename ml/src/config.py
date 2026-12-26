from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class PathsConfig:
    dfdc_root: Optional[str] = None
    dfdc_roots: Optional[List[str]] = None
    dfdc_metadata: Optional[str] = None
    dfdc_identity_csv: Optional[str] = None
    ffpp_root: Optional[str] = None
    ffpp_splits_dir: Optional[str] = None
    celebdf_root: Optional[str] = None
    celebdf_test_list: Optional[str] = None
    manifest_path: str = "ml/data/manifest.csv"
    results_dir: str = "ml/results"
    checkpoints_dir: str = "ml/results/checkpoints"


@dataclass
class SplitConfig:
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42


@dataclass
class PreprocessingConfig:
    num_frames: int = 16
    clip_stride: int = 8
    image_size: int = 224
    face_margin: float = 0.15
    min_face_size: int = 40
    min_detected_frames: int = 1
    face_detector: str = "haar"
    yunet_model_path: Optional[str] = None
    face_score_threshold: float = 0.6
    cache_dir: Optional[str] = None
    strong_webcam_aug: bool = False

    def __post_init__(self) -> None:
        if self.face_detector not in {"haar", "yunet"}:
            raise ValueError(f"Unsupported face_detector '{self.face_detector}'. Supported: ['haar', 'yunet'].")
        if not (0.0 < self.face_score_threshold <= 1.0):
            raise ValueError("face_score_threshold must be in (0.0, 1.0].")


@dataclass
class ModelConfig:
    mode: str = "fused"
    appearance_backbone: str = "patch_vit"
    pretrained_appearance: bool = False
    embed_dim: int = 192
    patch_size: int = 16
    spatial_depth: int = 4
    temporal_depth: int = 2
    num_heads: int = 3
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    aux_loss_weight: float = 0.3
    baseline_backbone: str = "efficientnet_b0"
    baseline_pretrained: bool = True

    def __post_init__(self) -> None:
        valid_modes = {"appearance_only", "motion_only", "fused"}
        if self.mode not in valid_modes:
            raise ValueError(f"Unsupported model mode '{self.mode}'. Expected one of {sorted(valid_modes)}.")


@dataclass
class TrainConfig:
    seed: int = 42
    ablation_seeds: List[int] = field(default_factory=lambda: [42, 123, 999])
    epochs: int = 20
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    early_stopping_patience: int = 5
    use_class_weights: bool = True
    balance_train_sampler: bool = False
    num_workers: int = 2
    amp: bool = True
    mps_autocast_dtype: Optional[str] = None
    log_every_steps: int = 0
    label_smoothing: float = 0.0
    deterministic: bool = False

    def __post_init__(self) -> None:
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1.")
        if self.log_every_steps < 0:
            raise ValueError("log_every_steps must be >= 0.")
        if not (0.0 <= self.label_smoothing < 0.5):
            raise ValueError("label_smoothing must be in [0.0, 0.5).")
        valid_mps_dtypes = {None, "bfloat16", "float16"}
        if self.mps_autocast_dtype not in valid_mps_dtypes:
            raise ValueError(
                f"Unsupported mps_autocast_dtype '{self.mps_autocast_dtype}'. Expected one of ['bfloat16', 'float16', null]."
            )


@dataclass
class InferenceConfig:
    clip_aggregation: str = "top_k_mean"
    top_k_fraction: float = 0.25
    default_threshold: float = 0.5
    uncertain_low: float = 0.35
    uncertain_high: float = 0.65
    onnx_parity_atol: float = 1e-4
    onnx_opset: int = 17


@dataclass
class RobustnessConfig:
    crf_levels: List[int] = field(default_factory=lambda: [23, 32, 40])
    heights: List[int] = field(default_factory=lambda: [720, 480, 240])
    noise_sigma: float = 10.0
    crop_fraction: float = 0.08
    rotation_degrees: float = 5.0
    frame_drop_rate: float = 0.25


@dataclass
class AppMLConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    splits: SplitConfig = field(default_factory=SplitConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    robustness: RobustnessConfig = field(default_factory=RobustnessConfig)


def _merge_dataclass(cls: type, data: Optional[Dict[str, Any]]) -> Any:
    if not data:
        return cls()
    valid = {f for f in cls.__dataclass_fields__}
    filtered = {k: v for k, v in data.items() if k in valid}
    return cls(**filtered)


def load_config(config_path: str | Path = "configs/default.yaml") -> AppMLConfig:
    """Load YAML configuration into typed dataclasses."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fp:
        raw = yaml.safe_load(fp) or {}

    return AppMLConfig(
        paths=_merge_dataclass(PathsConfig, raw.get("paths")),
        splits=_merge_dataclass(SplitConfig, raw.get("splits")),
        preprocessing=_merge_dataclass(PreprocessingConfig, raw.get("preprocessing")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        training=_merge_dataclass(TrainConfig, raw.get("training")),
        inference=_merge_dataclass(InferenceConfig, raw.get("inference")),
        robustness=_merge_dataclass(RobustnessConfig, raw.get("robustness")),
    )
