from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.src.data.make_splits import (
    ManifestRow,
    build_celebdf_test_rows,
    build_dfdc_rows,
    build_ffpp_rows,
    detect_celebdf_label_convention,
    measure_random_split_leakage,
    validate_manifest_no_leakage,
    write_manifest,
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def test_dfdc_grouping_prevents_source_leakage(tmp_path: Path) -> None:
    meta = {}
    for i in range(6):
        orig = f"orig_{i}.mp4"
        _touch(tmp_path / orig)
        meta[orig] = {"label": "REAL", "split": "train"}
        for j in range(3):
            fake = f"fake_{i}_{j}.mp4"
            _touch(tmp_path / fake)
            meta[fake] = {"label": "FAKE", "original": orig, "split": "train"}

    (tmp_path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    rows = build_dfdc_rows(tmp_path, seed=42)
    assert len(rows) == 24
    validate_manifest_no_leakage(rows)

    splits_present = {r.split for r in rows}
    assert splits_present == {"train", "val", "test"}

    sim = measure_random_split_leakage(rows, seed=42)
    assert sim["leaked_source_groups"] > 0
    assert sim["leaked_videos"] > 0

    out_csv = tmp_path / "manifest.csv"
    write_manifest(rows, out_csv)
    assert out_csv.exists()


def test_leakage_validator_fails_when_source_crosses_splits() -> None:
    bad_rows = [
        ManifestRow("a.mp4", "dfdc", 0, "dfdc:orig_0", "train", "dfdc:orig_0"),
        ManifestRow("b.mp4", "dfdc", 1, "dfdc:orig_0", "test", "dfdc:orig_0"),
    ]
    with pytest.raises(AssertionError, match="Source leakage detected"):
        validate_manifest_no_leakage(bad_rows)


def test_ffpp_official_splits_stay_aligned(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    (splits_dir / "train.json").write_text(json.dumps([["000", "001"], ["002", "003"]]), encoding="utf-8")
    (splits_dir / "val.json").write_text(json.dumps([["004", "005"]]), encoding="utf-8")
    (splits_dir / "test.json").write_text(json.dumps([["006", "007"]]), encoding="utf-8")

    for vid in ["000", "001", "002", "003", "004", "005", "006", "007"]:
        _touch(tmp_path / "original_sequences" / "youtube" / "c23" / "videos" / f"{vid}.mp4")

    for a, b in [("000", "001"), ("002", "003"), ("004", "005"), ("006", "007")]:
        _touch(tmp_path / "manipulated_sequences" / "Deepfakes" / "c23" / "videos" / f"{a}_{b}.mp4")
        _touch(tmp_path / "manipulated_sequences" / "Deepfakes" / "c23" / "videos" / f"{b}_{a}.mp4")

    rows = build_ffpp_rows(tmp_path, splits_dir=splits_dir)
    assert len(rows) == 16
    validate_manifest_no_leakage(rows)

    by_orig = {Path(r.video_path).stem: r.split for r in rows}
    assert by_orig["000"] == "train"
    assert by_orig["000_001"] == "train"
    assert by_orig["004_005"] == "val"
    assert by_orig["006_007"] == "test"


def test_celebdf_label_convention_verification(tmp_path: Path) -> None:
    _touch(tmp_path / "Celeb-real" / "id1_0000.mp4")
    _touch(tmp_path / "YouTube-real" / "00010.mp4")
    _touch(tmp_path / "Celeb-synthesis" / "id1_id0_0000.mp4")

    list_file = tmp_path / "List_of_testing_videos.txt"
    list_file.write_text(
        "1 Celeb-real/id1_0000.mp4\n"
        "1 YouTube-real/00010.mp4\n"
        "0 Celeb-synthesis/id1_id0_0000.mp4\n",
        encoding="utf-8",
    )

    rows, convention = build_celebdf_test_rows(tmp_path, test_list_path=list_file)
    assert convention == {"1": 0, "0": 1}
    assert len(rows) == 3
    labels_by_name = {Path(r.video_path).name: r.label for r in rows}
    assert labels_by_name["id1_0000.mp4"] == 0
    assert labels_by_name["00010.mp4"] == 0
    assert labels_by_name["id1_id0_0000.mp4"] == 1

    with pytest.raises(ValueError):
        detect_celebdf_label_convention(
            ["1 Celeb-real/id1_0000.mp4", "1 Celeb-synthesis/id1_id0_0000.mp4"]
        )


def test_dfdc_multi_part_grouping_and_kaggle_autodiscovery(tmp_path: Path) -> None:
    from ml.src.data.make_splits import build_dfdc_multi_rows
    from scripts.run_scaleup_kaggle import build_scaleup_config, discover_kaggle_datasets

    part0 = tmp_path / "dfdc_train_part_0"
    part1 = tmp_path / "dfdc_train_part_1"
    part0.mkdir()
    part1.mkdir()

    # Shared original "orig_a.mp4" spans across part0 and part1 -> must stay in the same split
    for p, fname in [(part0, "orig_a.mp4"), (part0, "fake_a1.mp4"), (part1, "fake_a2.mp4"), (part1, "orig_b.mp4"), (part0, "orig_c.mp4"), (part1, "orig_d.mp4")]:
        _touch(p / fname)

    (part0 / "metadata.json").write_text(
        json.dumps(
            {
                "orig_a.mp4": {"label": "REAL", "original": None},
                "fake_a1.mp4": {"label": "FAKE", "original": "orig_a.mp4"},
                "orig_c.mp4": {"label": "REAL", "original": None},
            }
        ),
        encoding="utf-8",
    )
    (part1 / "metadata.json").write_text(
        json.dumps(
            {
                "fake_a2.mp4": {"label": "FAKE", "original": "orig_a.mp4"},
                "orig_b.mp4": {"label": "REAL", "original": None},
                "orig_d.mp4": {"label": "REAL", "original": None},
            }
        ),
        encoding="utf-8",
    )

    rows = build_dfdc_multi_rows([part0, part1], seed=42)
    assert len(rows) == 6
    validate_manifest_no_leakage(rows)
    by_name = {Path(r.video_path).name: r.split for r in rows}
    assert by_name["orig_a.mp4"] == by_name["fake_a1.mp4"] == by_name["fake_a2.mp4"]

    # Verify FF++ + Celeb-DF v2 + multi-part DFDC auto-discovery
    ffpp_splits = tmp_path / "ffpp" / "splits"
    ffpp_splits.mkdir(parents=True)
    for sf in ("train.json", "val.json", "test.json"):
        (ffpp_splits / sf).write_text("[]", encoding="utf-8")
    celeb_dir = tmp_path / "celebdf"
    celeb_dir.mkdir()
    (celeb_dir / "List_of_testing_videos.txt").write_text("", encoding="utf-8")

    discovered = discover_kaggle_datasets(tmp_path)
    assert len(discovered["dfdc_roots"]) == 2
    assert discovered["ffpp_splits_dir"] == str(ffpp_splits)
    assert discovered["celebdf_root"] == str(celeb_dir)

    cfg = build_scaleup_config(discovered)
    assert cfg["paths"]["dfdc_root"] is None
    assert len(cfg["paths"]["dfdc_roots"]) == 2
    assert cfg["preprocessing"]["face_detector"] == "yunet"
    assert cfg["preprocessing"]["strong_webcam_aug"] is True
    assert cfg["training"]["label_smoothing"] == 0.05
    assert cfg["training"]["balance_train_sampler"] is True
