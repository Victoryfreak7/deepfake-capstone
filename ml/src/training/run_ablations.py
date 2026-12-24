from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ml.src.config import AppMLConfig, load_config
from ml.src.data.make_splits import ManifestRow, load_manifest
from ml.src.training.train_vtt import run_vtt_training

METRIC_KEYS = ("accuracy", "roc_auc", "precision", "recall", "specificity", "f1", "ece")


def summarize_ablation_runs(
    runs_by_mode: Dict[str, List[Dict[str, object]]],
    baseline_report: Optional[Dict[str, object]] = None,
) -> Tuple[Dict[str, object], str]:
    """Compute mean +/- std across seeds for each mode and format ml/results/ablation.md."""
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for mode, runs in runs_by_mode.items():
        mode_stats: Dict[str, Dict[str, float]] = {}
        for metric in METRIC_KEYS:
            vals = [float(r["test_metrics"][metric]) for r in runs]
            mode_stats[metric] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "n": len(vals),
            }
        summary[mode] = mode_stats

    fusion_beats_app: Optional[bool] = None
    delta_auc: Optional[float] = None
    if "fused" in summary and "appearance_only" in summary:
        fused_auc = summary["fused"]["roc_auc"]["mean"]
        app_auc = summary["appearance_only"]["roc_auc"]["mean"]
        delta_auc = fused_auc - app_auc
        fusion_beats_app = fused_auc > app_auc

    lines = [
        "# Dual-Stream VTT Ablation Results",
        "",
        "All modes share the same leakage-free manifest splits, 16-frame preprocessing, and training budget.",
        "",
        "| Model / Mode | Seeds | Accuracy | ROC-AUC | Precision | Recall | Specificity | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    if baseline_report and "test_metrics" in baseline_report:
        bm = baseline_report["test_metrics"]
        lines.append(
            f"| EfficientNet-B0 Baseline | 1 ({baseline_report.get('seed', '?')}) | "
            f"{bm['accuracy']:.4f} | {bm['roc_auc']:.4f} | {bm['precision']:.4f} | "
            f"{bm['recall']:.4f} | {bm['specificity']:.4f} | {bm['f1']:.4f} |"
        )

    for mode in ("appearance_only", "motion_only", "fused"):
        if mode not in summary:
            continue
        s = summary[mode]
        n = s["roc_auc"]["n"]
        lines.append(
            f"| VTT (`{mode}`) | {n} | "
            f"{s['accuracy']['mean']:.4f} ± {s['accuracy']['std']:.4f} | "
            f"{s['roc_auc']['mean']:.4f} ± {s['roc_auc']['std']:.4f} | "
            f"{s['precision']['mean']:.4f} ± {s['precision']['std']:.4f} | "
            f"{s['recall']['mean']:.4f} ± {s['recall']['std']:.4f} | "
            f"{s['specificity']['mean']:.4f} ± {s['specificity']['std']:.4f} | "
            f"{s['f1']['mean']:.4f} ± {s['f1']['std']:.4f} |"
        )

    lines.append("")
    if fusion_beats_app is True and delta_auc is not None:
        lines.append(
            f"**Finding:** `fused` beat `appearance_only` on mean test ROC-AUC by **+{delta_auc:.4f}**."
        )
    elif fusion_beats_app is False and delta_auc is not None:
        lines.append(
            f"**Finding:** `fused` did **not** beat `appearance_only` on mean test ROC-AUC (delta = {delta_auc:+.4f})."
        )

    payload = {
        "summary": summary,
        "fusion_beats_appearance_only": fusion_beats_app,
        "delta_roc_auc_fused_vs_appearance": delta_auc,
        "baseline": baseline_report,
    }
    return payload, "\n".join(lines) + "\n"


def run_ablations(
    cfg: AppMLConfig,
    rows: List[ManifestRow],
    results_dir: Path,
    checkpoints_dir: Path,
    baseline_json: Optional[Path] = None,
) -> Dict[str, object]:
    modes = ("appearance_only", "motion_only", "fused")
    seeds = list(cfg.training.ablation_seeds)
    total_runs = len(modes) * len(seeds)
    print(f"[ablations] Starting {total_runs} runs across modes={list(modes)}, seeds={seeds}", flush=True)
    runs_by_mode: Dict[str, List[Dict[str, object]]] = {}
    run_idx = 0
    for mode in modes:
        runs_by_mode[mode] = []
        for seed in seeds:
            run_idx += 1
            t_run = time.perf_counter()
            print(f"[ablations] ({run_idx}/{total_runs}) Running mode={mode}, seed={seed}...", flush=True)
            out_json = results_dir / f"vtt_{mode}_seed{seed}.json"
            ckpt_path = checkpoints_dir / f"vtt_{mode}_seed{seed}.pt"
            run_report = run_vtt_training(
                cfg=cfg,
                rows=rows,
                output_json=out_json,
                checkpoint_path=ckpt_path,
                mode=mode,
                seed=seed,
            )
            runs_by_mode[mode].append(run_report)
            tm = run_report["test_metrics"]
            print(
                f"[ablations] ({run_idx}/{total_runs}) Finished mode={mode}, seed={seed} | "
                f"test_auc={tm['roc_auc']:.4f} | test_f1={tm['f1']:.4f} | {time.perf_counter() - t_run:.1f}s",
                flush=True,
            )

    baseline_report = None
    if baseline_json and baseline_json.exists():
        baseline_report = json.loads(baseline_json.read_text(encoding="utf-8"))

    payload, markdown = summarize_ablation_runs(runs_by_mode, baseline_report=baseline_report)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "ablation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (results_dir / "ablation.md").write_text(markdown, encoding="utf-8")
    print(f"[ablations] Saved {results_dir / 'ablation.json'} and {results_dir / 'ablation.md'}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-seed ablations across appearance_only, motion_only, fused")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--manifest", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    rows = load_manifest(Path(args.manifest or cfg.paths.manifest_path))
    results_dir = Path(cfg.paths.results_dir)
    checkpoints_dir = Path(cfg.paths.checkpoints_dir)
    payload = run_ablations(
        cfg=cfg,
        rows=rows,
        results_dir=results_dir,
        checkpoints_dir=checkpoints_dir,
        baseline_json=results_dir / "baseline.json",
    )
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
