from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest
import torch

from ml.src.config import AppMLConfig, ModelConfig, PreprocessingConfig, TrainConfig
from ml.src.data.make_splits import ManifestRow
from ml.src.models.baseline import FrameEfficientNetBaseline
from ml.src.models.vtt_detector import DualStreamVTT
from ml.src.training.run_ablations import summarize_ablation_runs
from ml.src.training.train_baseline import _cuda_amp_enabled as _baseline_amp_enabled
from ml.src.training.train_baseline import run_baseline_training
from ml.src.training.train_vtt import _build_vtt_optimizer, run_vtt_training
from ml.src.training.train_vtt import _cuda_amp_enabled as _vtt_amp_enabled


def _write_synthetic_face_video(path: Path, is_fake: bool, num_frames: int = 16) -> None:
    # Draw an explicit high-contrast face-like oval? We mock HaarFaceDetector in training test if needed,
    # or test direct model + training loop via monkeypatched extract_synchronized_clip.
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    for i in range(num_frames):
        val = 180 if (is_fake and i % 2 == 0) else 60
        frame = np.full((64, 64, 3), val, dtype=np.uint8)
        writer.write(frame)
    writer.release()


@pytest.mark.parametrize("mode", ["appearance_only", "motion_only", "fused"])
def test_vtt_modes_forward_shapes(mode: str) -> None:
    cfg = ModelConfig(
        mode=mode,
        appearance_backbone="patch_vit",
        pretrained_appearance=False,
        embed_dim=48,
        patch_size=16,
        spatial_depth=1,
        temporal_depth=1,
        num_heads=3,
    )
    model = DualStreamVTT(cfg, image_size=64, num_frames=16)
    app = torch.randn(2, 16, 3, 64, 64)
    res = torch.randn(2, 16, 3, 64, 64)
    logits, app_logits, mot_logits, weights = model(app, res)

    assert logits.shape == (2,)
    assert app_logits.shape == (2,)
    assert mot_logits.shape == (2,)
    assert weights.shape == (2, 2)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2), atol=1e-5)

    if mode == "fused":
        loss = logits.sum() + app_logits.sum() + mot_logits.sum()
        loss.backward()
        assert model.aux_appearance_head[1].weight.grad is not None
        assert model.aux_motion_head[1].weight.grad is not None


def test_efficientnet_baseline_forward_shape() -> None:
    model = FrameEfficientNetBaseline(pretrained=False)
    x = torch.randn(2, 4, 3, 64, 64)
    probs, frame_logits = model(x)
    assert probs.shape == (2,)
    assert frame_logits.shape == (2, 4)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))


def test_training_smoke_baseline_and_vtt(tmp_path: Path, monkeypatch) -> None:
    from ml.src.data import dataset as ds_mod
    from ml.src.data.preprocessing import ClipExtractionResult

    rows: List[ManifestRow] = []
    for split, start_idx in [("train", 0), ("val", 4), ("test", 8)]:
        for offset in range(4):
            idx = start_idx + offset
            label = offset % 2
            vp = tmp_path / f"vid_{idx}.mp4"
            _write_synthetic_face_video(vp, is_fake=bool(label))
            rows.append(ManifestRow(str(vp), "dfdc", label, f"src_{idx}", split))

    def fake_extract(video_path, num_frames=16, image_size=64, **_kwargs):
        is_fake = any(r.video_path == str(video_path) and r.label == 1 for r in rows)
        base = np.full((num_frames, image_size, image_size, 3), 0.7 if is_fake else 0.2, dtype=np.float32)
        res = np.zeros_like(base)
        if is_fake:
            res[1::2] = 0.3
        return ClipExtractionResult(base, res, True, num_frames, num_frames, 0.0, 1.6)

    monkeypatch.setattr(ds_mod, "extract_synchronized_clip", fake_extract)

    cfg = AppMLConfig(
        preprocessing=PreprocessingConfig(num_frames=16, image_size=64),
        model=ModelConfig(
            mode="fused",
            appearance_backbone="patch_vit",
            pretrained_appearance=False,
            embed_dim=48,
            patch_size=16,
            spatial_depth=1,
            temporal_depth=1,
            num_heads=3,
            baseline_pretrained=False,
        ),
        training=TrainConfig(epochs=1, batch_size=2, num_workers=0, ablation_seeds=[42, 43]),
    )

    base_json = tmp_path / "baseline.json"
    base_ckpt = tmp_path / "baseline.pt"
    base_res = run_baseline_training(cfg, rows=rows, output_json=base_json, checkpoint_path=base_ckpt, seed=42)
    assert base_json.exists()
    assert base_res["threshold_selected_on"] == "validation"
    assert "confusion_matrix" in base_res["test_metrics"]

    vtt_json = tmp_path / "vtt_fused.json"
    vtt_ckpt = tmp_path / "vtt_fused.pt"
    vtt_res = run_vtt_training(
        replace(cfg), rows=rows, output_json=vtt_json, checkpoint_path=vtt_ckpt, mode="fused", seed=42
    )
    assert vtt_json.exists()
    assert len(vtt_res["test_outputs"]["appearance_probs"]) == 4
    assert len(vtt_res["test_outputs"]["motion_probs"]) == 4


def test_ablation_markdown_reports_plainly_when_fusion_does_not_beat_appearance() -> None:
    def _run(auc: float, seed: int):
        return {
            "seed": seed,
            "test_metrics": {
                "accuracy": auc,
                "roc_auc": auc,
                "precision": auc,
                "recall": auc,
                "specificity": auc,
                "f1": auc,
                "ece": 0.05,
            },
        }

    runs = {
        "appearance_only": [_run(0.82, 1), _run(0.84, 2), _run(0.83, 3)],
        "motion_only": [_run(0.65, 1), _run(0.66, 2), _run(0.64, 3)],
        "fused": [_run(0.80, 1), _run(0.81, 2), _run(0.80, 3)],
    }
    payload, md = summarize_ablation_runs(runs)
    assert payload["fusion_beats_appearance_only"] is False
    assert "did **not** beat `appearance_only`" in md
    assert json.dumps(payload)  # serializable


def test_cuda_amp_wiring_and_cpu_safety(tmp_path: Path, monkeypatch) -> None:
    from ml.src.data import dataset as ds_mod
    from ml.src.data.preprocessing import ClipExtractionResult

    cfg_amp_on = AppMLConfig(
        preprocessing=PreprocessingConfig(num_frames=16, image_size=64),
        model=ModelConfig(
            mode="fused",
            appearance_backbone="patch_vit",
            pretrained_appearance=False,
            embed_dim=32,
            patch_size=16,
            spatial_depth=1,
            temporal_depth=1,
            num_heads=2,
            baseline_pretrained=False,
        ),
        training=TrainConfig(epochs=1, batch_size=2, num_workers=0, amp=True),
    )
    cfg_amp_off = replace(cfg_amp_on, training=replace(cfg_amp_on.training, amp=False))

    for helper in (_baseline_amp_enabled, _vtt_amp_enabled):
        assert helper(cfg_amp_on, torch.device("cuda")) is True
        assert helper(cfg_amp_off, torch.device("cuda")) is False
        assert helper(cfg_amp_on, torch.device("cpu")) is False
        assert helper(cfg_amp_on, torch.device("mps")) is False

    rows: List[ManifestRow] = []
    for split, start_idx in [("train", 0), ("val", 2), ("test", 4)]:
        for offset in range(2):
            idx = start_idx + offset
            vp = tmp_path / f"amp_vid_{idx}.mp4"
            _write_synthetic_face_video(vp, is_fake=bool(offset % 2))
            rows.append(ManifestRow(str(vp), "dfdc", offset % 2, f"amp_src_{idx}", split))

    def fake_extract(video_path, num_frames=16, image_size=64, **_kwargs):
        base = np.full((num_frames, image_size, image_size, 3), 0.5, dtype=np.float32)
        res = np.zeros_like(base)
        return ClipExtractionResult(base, res, True, num_frames, num_frames, 0.0, 1.6)

    monkeypatch.setattr(ds_mod, "extract_synchronized_clip", fake_extract)

    autocast_calls: List[tuple[str, bool]] = []
    scaler_calls: List[tuple[str, bool]] = []
    orig_autocast = torch.amp.autocast
    orig_scaler = torch.amp.GradScaler

    def spy_autocast(device_type: str, *args, enabled: bool = True, **kwargs):
        autocast_calls.append((device_type, enabled))
        return orig_autocast(device_type, *args, enabled=enabled, **kwargs)

    def spy_scaler(device: str = "cuda", *args, enabled: bool = True, **kwargs):
        scaler_calls.append((device, enabled))
        return orig_scaler(device, *args, enabled=enabled, **kwargs)

    monkeypatch.setattr(torch.amp, "autocast", spy_autocast)
    monkeypatch.setattr(torch.amp, "GradScaler", spy_scaler)

    base_res = run_baseline_training(
        cfg_amp_on,
        rows=rows,
        output_json=tmp_path / "base_amp.json",
        checkpoint_path=tmp_path / "base_amp.pt",
        seed=42,
    )
    vtt_res = run_vtt_training(
        cfg_amp_on,
        rows=rows,
        output_json=tmp_path / "vtt_amp.json",
        checkpoint_path=tmp_path / "vtt_amp.pt",
        mode="fused",
        seed=42,
    )
    assert base_res["amp"] is False
    assert vtt_res["amp"] is False
    assert len(scaler_calls) == 2
    assert all(dev == "cuda" and enabled is False for dev, enabled in scaler_calls)
    assert len(autocast_calls) > 0
    assert all(dev == "cuda" and enabled is False for dev, enabled in autocast_calls)


def test_timm_vit_tiny_and_small_forward_backward() -> None:
    cfg_tiny = ModelConfig(
        mode="fused",
        appearance_backbone="vit_tiny_patch16_224",
        pretrained_appearance=False,
        embed_dim=192,
        patch_size=16,
        spatial_depth=1,
        temporal_depth=1,
        num_heads=3,
    )
    model_tiny = DualStreamVTT(cfg_tiny, image_size=64, num_frames=4)
    assert model_tiny.appearance_stream is not None
    assert isinstance(model_tiny.appearance_stream.frame_encoder.proj, torch.nn.Identity)

    app = torch.randn(2, 4, 3, 64, 64)
    res = torch.randn(2, 4, 3, 64, 64)
    logits, app_logits, mot_logits, weights = model_tiny(app, res)
    assert logits.shape == (2,)
    assert app_logits.shape == (2,)
    assert mot_logits.shape == (2,)
    assert weights.shape == (2, 2)

    loss = logits.sum() + app_logits.sum() + mot_logits.sum()
    loss.backward()
    first_backbone_param = next(model_tiny.appearance_stream.frame_encoder.parameters())
    assert first_backbone_param.grad is not None

    cfg_small = replace(cfg_tiny, appearance_backbone="vit_small_patch16_224", embed_dim=192)
    model_small = DualStreamVTT(cfg_small, image_size=64, num_frames=4)
    assert model_small.appearance_stream is not None
    assert isinstance(model_small.appearance_stream.frame_encoder.proj, torch.nn.Linear)
    s_logits, _, _, _ = model_small(app, res)
    assert s_logits.shape == (2,)


def test_vtt_differential_optimizer_lr_and_grad_clipping(tmp_path: Path, monkeypatch) -> None:
    from ml.src.data import dataset as ds_mod
    from ml.src.data.preprocessing import ClipExtractionResult

    mcfg = ModelConfig(
        mode="fused",
        appearance_backbone="vit_tiny_patch16_224",
        pretrained_appearance=False,
        embed_dim=192,
        patch_size=16,
        spatial_depth=1,
        temporal_depth=1,
        num_heads=3,
    )
    model = DualStreamVTT(mcfg, image_size=64, num_frames=4)
    assert model.appearance_stream is not None

    # Pretrained=True splits frame_encoder (0.1 * lr) vs remaining modules (1.0 * lr)
    opt_pre = _build_vtt_optimizer(
        model,
        replace(mcfg, pretrained_appearance=True),
        lr=2e-4,
        weight_decay=1e-4,
    )
    assert len(opt_pre.param_groups) == 2
    assert opt_pre.param_groups[0]["lr"] == pytest.approx(2e-5)
    assert opt_pre.param_groups[1]["lr"] == pytest.approx(2e-4)

    expected_backbone = {id(p) for p in model.appearance_stream.frame_encoder.parameters() if p.requires_grad}
    group0_ids = {id(p) for p in opt_pre.param_groups[0]["params"]}
    group1_ids = {id(p) for p in opt_pre.param_groups[1]["params"]}
    all_trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert group0_ids == expected_backbone
    assert group0_ids.isdisjoint(group1_ids)
    assert (group0_ids | group1_ids) == all_trainable

    # Pretrained=False keeps a single LR group
    opt_scratch = _build_vtt_optimizer(model, mcfg, lr=2e-4, weight_decay=1e-4)
    assert len(opt_scratch.param_groups) == 1
    assert opt_scratch.param_groups[0]["lr"] == pytest.approx(2e-4)

    # motion_only with pretrained_appearance=True handles appearance_stream=None cleanly
    motion_model = DualStreamVTT(replace(mcfg, mode="motion_only", pretrained_appearance=True), image_size=64, num_frames=4)
    opt_motion = _build_vtt_optimizer(motion_model, motion_model.config, lr=2e-4, weight_decay=1e-4)
    assert len(opt_motion.param_groups) == 1

    # Verify gradient norm clipping (max_norm=1.0) executes during training loop
    clip_norms: List[float] = []
    orig_clip = torch.nn.utils.clip_grad_norm_

    def spy_clip(parameters, max_norm: float, *args, **kwargs):
        clip_norms.append(float(max_norm))
        return orig_clip(parameters, max_norm, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy_clip)
    rows: List[ManifestRow] = []
    for split, start_idx in [("train", 0), ("val", 2), ("test", 4)]:
        for offset in range(2):
            idx = start_idx + offset
            vp = tmp_path / f"clip_{idx}.mp4"
            _write_synthetic_face_video(vp, is_fake=bool(offset % 2), num_frames=4)
            rows.append(ManifestRow(str(vp), "dfdc", offset % 2, f"clip_src_{idx}", split))

    def fake_extract(video_path, num_frames=4, image_size=64, **_kwargs):
        base = np.full((num_frames, image_size, image_size, 3), 0.4, dtype=np.float32)
        return ClipExtractionResult(base, np.zeros_like(base), True, num_frames, num_frames, 0.0, 0.4)

    monkeypatch.setattr(ds_mod, "extract_synchronized_clip", fake_extract)
    cfg = AppMLConfig(
        preprocessing=PreprocessingConfig(num_frames=4, image_size=64),
        model=ModelConfig(
            mode="fused",
            appearance_backbone="patch_vit",
            pretrained_appearance=True,
            embed_dim=32,
            patch_size=16,
            spatial_depth=1,
            temporal_depth=1,
            num_heads=2,
        ),
        training=TrainConfig(epochs=1, batch_size=2, num_workers=0),
    )
    run_vtt_training(
        cfg,
        rows=rows,
        output_json=tmp_path / "clip_vtt.json",
        checkpoint_path=tmp_path / "clip_vtt.pt",
        mode="fused",
        seed=42,
    )
    assert clip_norms == [1.0]


def test_label_smoothing_and_baseline_onnx_export(tmp_path: Path, monkeypatch) -> None:
    from ml.src.data import dataset as ds_mod
    from ml.src.data.preprocessing import ClipExtractionResult
    from scripts.export_baseline_onnx import export_baseline_to_onnx

    rows: List[ManifestRow] = []
    for split, start_idx in [("train", 0), ("val", 2), ("test", 4)]:
        for offset in range(2):
            idx = start_idx + offset
            vp = tmp_path / f"ls_{idx}.mp4"
            _write_synthetic_face_video(vp, is_fake=bool(offset % 2), num_frames=4)
            rows.append(ManifestRow(str(vp), "dfdc", offset % 2, f"ls_src_{idx}", split))

    def fake_extract(video_path, num_frames=4, image_size=64, **_kwargs):
        base = np.full((num_frames, image_size, image_size, 3), 0.35, dtype=np.float32)
        return ClipExtractionResult(base, np.zeros_like(base), True, num_frames, num_frames, 0.0, 0.4)

    monkeypatch.setattr(ds_mod, "extract_synchronized_clip", fake_extract)

    cfg_ls = AppMLConfig(
        preprocessing=PreprocessingConfig(num_frames=4, image_size=64),
        model=ModelConfig(
            mode="fused",
            appearance_backbone="patch_vit",
            pretrained_appearance=False,
            embed_dim=32,
            patch_size=16,
            spatial_depth=1,
            temporal_depth=1,
            num_heads=2,
            baseline_pretrained=False,
        ),
        training=TrainConfig(epochs=1, batch_size=2, num_workers=0, label_smoothing=0.05),
    )

    base_res = run_baseline_training(
        cfg_ls,
        rows=rows,
        output_json=tmp_path / "base_ls.json",
        checkpoint_path=tmp_path / "base_ls.pt",
        seed=42,
    )
    vtt_res = run_vtt_training(
        cfg_ls,
        rows=rows,
        output_json=tmp_path / "vtt_ls.json",
        checkpoint_path=tmp_path / "vtt_ls.pt",
        mode="fused",
        seed=42,
    )
    assert base_res["label_smoothing"] == 0.05
    assert vtt_res["label_smoothing"] == 0.05

    model = FrameEfficientNetBaseline(pretrained=False)
    onnx_out = tmp_path / "baseline_test.onnx"
    info = export_baseline_to_onnx(model, onnx_out, num_frames=4, image_size=64, opset=17, atol=1e-4)
    assert info["parity_passed"] is True
    assert onnx_out.exists()


def test_gradient_accumulation_and_mps_amp_helpers(tmp_path: Path, monkeypatch, capsys) -> None:
    from ml.src.data import dataset as ds_mod
    from ml.src.data.preprocessing import ClipExtractionResult
    from ml.src.training.train_baseline import _resolve_amp as _baseline_resolve_amp
    from ml.src.training.train_vtt import _resolve_amp as _vtt_resolve_amp

    cfg_mps = AppMLConfig(training=TrainConfig(amp=True, mps_autocast_dtype="bfloat16"))
    assert _baseline_resolve_amp(cfg_mps, torch.device("mps")) == (False, "mps", torch.bfloat16, True)
    assert _vtt_resolve_amp(cfg_mps, torch.device("mps")) == (False, "mps", torch.bfloat16, True)
    assert _vtt_resolve_amp(cfg_mps, torch.device("cuda")) == (True, "cuda", torch.float16, True)
    assert _vtt_resolve_amp(cfg_mps, torch.device("cpu")) == (False, "cuda", torch.float32, False)

    rows: List[ManifestRow] = []
    for split, start_idx, count in [("train", 0, 3), ("val", 3, 2), ("test", 5, 2)]:
        for offset in range(count):
            idx = start_idx + offset
            vp = tmp_path / f"ga_{idx}.mp4"
            _write_synthetic_face_video(vp, is_fake=bool(offset % 2), num_frames=4)
            rows.append(ManifestRow(str(vp), "dfdc", offset % 2, f"ga_src_{idx}", split))

    def fake_extract(video_path, num_frames=4, image_size=64, **_kwargs):
        base = np.full((num_frames, image_size, image_size, 3), 0.5, dtype=np.float32)
        return ClipExtractionResult(base, np.zeros_like(base), True, num_frames, num_frames, 0.0, 0.4)

    monkeypatch.setattr(ds_mod, "extract_synchronized_clip", fake_extract)
    monkeypatch.setattr("ml.src.training.train_baseline._resolve_device", lambda: torch.device("cpu"))
    monkeypatch.setattr("ml.src.training.train_vtt._resolve_device", lambda: torch.device("cpu"))

    cfg = AppMLConfig(
        preprocessing=PreprocessingConfig(num_frames=4, image_size=64),
        model=ModelConfig(
            mode="fused",
            appearance_backbone="patch_vit",
            pretrained_appearance=False,
            embed_dim=32,
            patch_size=16,
            spatial_depth=1,
            temporal_depth=1,
            num_heads=2,
            baseline_pretrained=False,
        ),
        training=TrainConfig(epochs=1, batch_size=1, gradient_accumulation_steps=2, log_every_steps=2, num_workers=0),
    )

    clip_norms: List[float] = []
    orig_clip = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(
        torch.nn.utils,
        "clip_grad_norm_",
        lambda p, max_norm, *a, **k: (clip_norms.append(float(max_norm)), orig_clip(p, max_norm, *a, **k))[1],
    )

    base_out = run_baseline_training(cfg, rows=rows, output_json=tmp_path / "b.json", checkpoint_path=tmp_path / "b.pt", seed=42)
    vtt_out = run_vtt_training(cfg, rows=rows, output_json=tmp_path / "v.json", checkpoint_path=tmp_path / "v.pt", mode="fused", seed=42)
    out_text = capsys.readouterr().out

    assert base_out["batch_size"] == 1
    assert base_out["gradient_accumulation_steps"] == 2
    assert vtt_out["batch_size"] == 1
    assert vtt_out["gradient_accumulation_steps"] == 2
    assert clip_norms == [1.0, 1.0]
    assert "step 2/3" in out_text


def test_efficientnet_b0_temporal_vtt_forward_backward() -> None:
    cfg = ModelConfig(
        mode="fused",
        appearance_backbone="efficientnet_b0",
        pretrained_appearance=False,
        embed_dim=48,
        patch_size=16,
        spatial_depth=1,
        temporal_depth=1,
        num_heads=3,
    )
    model = DualStreamVTT(cfg, image_size=64, num_frames=4)
    app = torch.randn(2, 4, 3, 64, 64)
    res = torch.randn(2, 4, 3, 64, 64)
    logits, app_logits, mot_logits, weights = model(app, res)
    assert logits.shape == (2,)
    assert app_logits.shape == (2,)
    assert mot_logits.shape == (2,)
    assert weights.shape == (2, 2)
    (logits.sum() + app_logits.sum() + mot_logits.sum()).backward()
    assert model.appearance_stream.frame_encoder.proj.weight.grad is not None
