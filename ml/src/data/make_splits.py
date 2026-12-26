from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ml.src.config import load_config

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@dataclass(frozen=True)
class ManifestRow:
    video_path: str
    dataset: str
    label: int
    source_id: str
    split: str
    original_id: str = ""


class _UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _load_identity_map(identity_csv: Optional[Path]) -> Dict[str, str]:
    if identity_csv is None or not identity_csv.exists():
        return {}
    mapping: Dict[str, str] = {}
    with identity_csv.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            key = (row.get("filename") or row.get("video") or row.get("original") or "").strip()
            ident = (row.get("identity_id") or row.get("actor_id") or row.get("subject_id") or "").strip()
            if key and ident:
                mapping[Path(key).stem] = ident
    return mapping


def _assign_group_splits(
    group_labels: Dict[str, List[int]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, str]:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    rng = np.random.default_rng(seed)
    # Stratify groups by whether the group contains any fake videos so split ratios stay balanced
    # without ever splitting a source_id group across splits.
    pure_real_groups: List[str] = []
    mixed_or_fake_groups: List[str] = []
    for gid in sorted(group_labels.keys()):
        labels = group_labels[gid]
        if any(lbl == 1 for lbl in labels):
            mixed_or_fake_groups.append(gid)
        else:
            pure_real_groups.append(gid)

    group_to_split: Dict[str, str] = {}
    for bucket in (pure_real_groups, mixed_or_fake_groups):
        arr = list(bucket)
        rng.shuffle(arr)
        n = len(arr)
        if n == 0:
            continue
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            n_val = max(1, min(n - n_train - 1, n_val))
        for gid in arr[:n_train]:
            group_to_split[gid] = "train"
        for gid in arr[n_train : n_train + n_val]:
            group_to_split[gid] = "val"
        for gid in arr[n_train + n_val :]:
            group_to_split[gid] = "test"
    return group_to_split


def build_dfdc_multi_rows(
    dfdc_roots: Sequence[Path],
    identity_csv: Optional[Path] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> List[ManifestRow]:
    """
    Merge multiple DFDC train_part directories (each containing metadata.json)
    into one shared Union-Find source/identity graph so no original video crosses splits.
    """
    if not dfdc_roots:
        return []
    identity_map = _load_identity_map(identity_csv)
    uf = _UnionFind()
    records: List[Tuple[str, int, str, str]] = []
    seen_paths: set[str] = set()

    for root in dfdc_roots:
        meta_file = root / "metadata.json"
        if not meta_file.exists():
            raise FileNotFoundError(f"DFDC metadata.json not found at: {meta_file}")
        with meta_file.open("r", encoding="utf-8") as fp:
            metadata: Dict[str, dict] = json.load(fp)
        for filename, info in sorted(metadata.items()):
            video_file = root / filename
            if not video_file.exists():
                continue
            video_str = str(video_file)
            if video_str in seen_paths:
                continue
            seen_paths.add(video_str)
            label_str = str(info.get("label", "")).strip().upper()
            if label_str == "REAL":
                label = 0
            elif label_str == "FAKE":
                label = 1
            else:
                continue

            stem = Path(filename).stem
            original_name = str(info.get("original") or "").strip()
            original_stem = Path(original_name).stem if original_name else ""

            node = f"dfdc:{stem}"
            uf.find(node)
            if original_stem:
                uf.union(node, f"dfdc:{original_stem}")
            if stem in identity_map:
                uf.union(node, f"ident:{identity_map[stem]}")
            if original_stem and original_stem in identity_map:
                uf.union(node, f"ident:{identity_map[original_stem]}")

            records.append((video_str, label, node, original_stem or stem))

    group_labels: Dict[str, List[int]] = defaultdict(list)
    for _path, label, node, _orig in records:
        group_labels[uf.find(node)].append(label)

    group_to_split = _assign_group_splits(
        group_labels=group_labels,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    rows: List[ManifestRow] = []
    for path, label, node, orig in records:
        sid = uf.find(node)
        rows.append(
            ManifestRow(
                video_path=path,
                dataset="dfdc",
                label=label,
                source_id=sid,
                split=group_to_split[sid],
                original_id=f"dfdc:{orig}",
            )
        )
    return rows


def build_dfdc_rows(
    dfdc_root: Path,
    metadata_path: Optional[Path] = None,
    identity_csv: Optional[Path] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> List[ManifestRow]:
    meta_file = metadata_path or (dfdc_root / "metadata.json")
    if not meta_file.exists():
        raise FileNotFoundError(f"DFDC metadata.json not found at: {meta_file}")

    with meta_file.open("r", encoding="utf-8") as fp:
        metadata: Dict[str, dict] = json.load(fp)

    identity_map = _load_identity_map(identity_csv)
    uf = _UnionFind()
    records: List[Tuple[str, int, str, str]] = []

    for filename, info in sorted(metadata.items()):
        video_file = dfdc_root / filename
        if not video_file.exists():
            continue
        label_str = str(info.get("label", "")).strip().upper()
        if label_str == "REAL":
            label = 0
        elif label_str == "FAKE":
            label = 1
        else:
            continue

        stem = Path(filename).stem
        original_name = str(info.get("original") or "").strip()
        original_stem = Path(original_name).stem if original_name else ""

        node = f"dfdc:{stem}"
        uf.find(node)
        if original_stem:
            orig_node = f"dfdc:{original_stem}"
            uf.union(node, orig_node)
        if stem in identity_map:
            uf.union(node, f"ident:{identity_map[stem]}")
        if original_stem and original_stem in identity_map:
            uf.union(node, f"ident:{identity_map[original_stem]}")

        records.append((str(video_file), label, node, original_stem or stem))

    group_labels: Dict[str, List[int]] = defaultdict(list)
    for _path, label, node, _orig in records:
        group_labels[uf.find(node)].append(label)

    group_to_split = _assign_group_splits(
        group_labels=group_labels,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    rows: List[ManifestRow] = []
    for path, label, node, orig in records:
        sid = uf.find(node)
        rows.append(
            ManifestRow(
                video_path=path,
                dataset="dfdc",
                label=label,
                source_id=sid,
                split=group_to_split[sid],
                original_id=f"dfdc:{orig}",
            )
        )
    return rows


def build_ffpp_rows(
    ffpp_root: Path,
    splits_dir: Optional[Path] = None,
) -> List[ManifestRow]:
    """
    Build FaceForensics++ rows using official train.json, val.json, and test.json split files.
    Every fake pair <id1>_<id2> and both original videos <id1>, <id2> stay in the same source group and split.
    """
    resolved_splits = splits_dir or (ffpp_root / "splits")
    split_files = {
        "train": resolved_splits / "train.json",
        "val": resolved_splits / "val.json",
        "test": resolved_splits / "test.json",
    }
    missing = [str(p) for p in split_files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Official FaceForensics++ split files missing: " + ", ".join(missing)
        )

    id_to_split: Dict[str, str] = {}
    uf = _UnionFind()

    for split_name, path in split_files.items():
        with path.open("r", encoding="utf-8") as fp:
            pairs = json.load(fp)
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                continue
            a, b = str(pair[0]).strip(), str(pair[1]).strip()
            for vid_id in (a, b):
                prev = id_to_split.get(vid_id)
                if prev is not None and prev != split_name:
                    raise ValueError(
                        f"FF++ official split conflict for video ID '{vid_id}': {prev} vs {split_name}"
                    )
                id_to_split[vid_id] = split_name
            uf.union(f"ffpp:{a}", f"ffpp:{b}")

    rows: List[ManifestRow] = []
    for video_path in sorted(ffpp_root.rglob("*")):
        if not video_path.is_file() or video_path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        stem = video_path.stem
        parts = [p.lower() for p in video_path.parts]
        is_orig = any("original" in p for p in parts)
        is_manip = any("manipulated" in p or "deepfakes" in p or "face2face" in p or "faceswap" in p or "neuraltextures" in p or "faceshifter" in p for p in parts)

        if is_orig and not is_manip:
            if stem not in id_to_split:
                continue
            sid = uf.find(f"ffpp:{stem}")
            rows.append(
                ManifestRow(
                    video_path=str(video_path),
                    dataset="faceforensics",
                    label=0,
                    source_id=sid,
                    split=id_to_split[stem],
                    original_id=stem,
                )
            )
        elif is_manip:
            tokens = stem.split("_")
            if len(tokens) < 2:
                continue
            id1, id2 = tokens[0], tokens[1]
            s1, s2 = id_to_split.get(id1), id_to_split.get(id2)
            if s1 is None or s2 is None:
                continue
            if s1 != s2:
                raise ValueError(
                    f"FF++ manipulated video '{video_path}' mixes splits ({id1}:{s1}, {id2}:{s2})."
                )
            sid = uf.find(f"ffpp:{id1}")
            rows.append(
                ManifestRow(
                    video_path=str(video_path),
                    dataset="faceforensics",
                    label=1,
                    source_id=sid,
                    split=s1,
                    original_id=f"{id1}_{id2}",
                )
            )
    return rows


def detect_celebdf_label_convention(lines: Sequence[str]) -> Dict[str, int]:
    """
    Verify Celeb-DF v2 label convention directly from the test list entries.
    Official Celeb-DF v2 lists `1 <real_path>` and `0 <synthesis_path>`, which is
    the inverse of canonical (0=real, 1=fake). Raises if ambiguous or contradictory.
    """
    real_raw_values = set()
    fake_raw_values = set()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(maxsplit=1)
        if len(parts) != 2 or parts[0] not in {"0", "1"}:
            raise ValueError(f"Invalid Celeb-DF test list line: '{stripped}'")
        raw_val, rel_path = parts[0], parts[1].lower()
        if "celeb-real" in rel_path or "youtube-real" in rel_path:
            real_raw_values.add(raw_val)
        elif "celeb-synthesis" in rel_path:
            fake_raw_values.add(raw_val)

    if len(real_raw_values) != 1 or len(fake_raw_values) != 1:
        raise ValueError(
            f"Unable to unambiguously verify Celeb-DF label convention: "
            f"real_raw={real_raw_values}, fake_raw={fake_raw_values}"
        )
    real_raw = next(iter(real_raw_values))
    fake_raw = next(iter(fake_raw_values))
    if real_raw == fake_raw:
        raise ValueError("Celeb-DF real and synthesis paths share the same raw label.")
    return {real_raw: 0, fake_raw: 1}


def build_celebdf_test_rows(
    celebdf_root: Path,
    test_list_path: Optional[Path] = None,
) -> Tuple[List[ManifestRow], Dict[str, int]]:
    list_file = test_list_path or (celebdf_root / "List_of_testing_videos.txt")
    if not list_file.exists():
        raise FileNotFoundError(f"Celeb-DF test list not found at: {list_file}")

    lines = [ln.strip() for ln in list_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    convention = detect_celebdf_label_convention(lines)

    rows: List[ManifestRow] = []
    for line in lines:
        raw_val, rel_path = line.split(maxsplit=1)
        video_file = celebdf_root / rel_path
        if not video_file.exists():
            continue
        stem = Path(rel_path).stem
        parts = stem.split("_")
        # id1_0000 -> celebdf:id1; id1_id0_0000 -> celebdf:id1 (target identity)
        source_token = parts[0] if parts else stem
        rows.append(
            ManifestRow(
                video_path=str(video_file),
                dataset="celebdf",
                label=convention[raw_val],
                source_id=f"celebdf:{source_token}",
                split="test",
                original_id=source_token,
            )
        )
    return rows, convention


def validate_manifest_no_leakage(rows: Sequence[ManifestRow]) -> None:
    """Raise AssertionError if any source_id or original_id appears in more than one split."""
    source_splits: Dict[str, set[str]] = defaultdict(set)
    orig_splits: Dict[str, set[str]] = defaultdict(set)
    for row in rows:
        source_splits[row.source_id].add(row.split)
        if row.original_id:
            orig_splits[f"{row.dataset}:{row.original_id}"].add(row.split)

    leaked_sources = {sid: sorted(splits) for sid, splits in source_splits.items() if len(splits) > 1}
    if leaked_sources:
        raise AssertionError(f"Source leakage detected across splits: {leaked_sources}")

    leaked_originals = {oid: sorted(splits) for oid, splits in orig_splits.items() if len(splits) > 1}
    if leaked_originals:
        raise AssertionError(f"Original-video leakage detected across splits: {leaked_originals}")


def measure_random_split_leakage(
    rows: Sequence[ManifestRow],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, int]:
    """Simulate a naive per-video stratified split on rows and count leaked source_ids & videos."""
    rng = np.random.default_rng(seed)
    by_label: Dict[int, List[ManifestRow]] = {0: [], 1: []}
    for row in rows:
        by_label[row.label].append(row)

    assigned: List[Tuple[ManifestRow, str]] = []
    for bucket in by_label.values():
        items = list(bucket)
        rng.shuffle(items)
        n = len(items)
        t_end = int(n * train_ratio)
        v_end = int(n * (train_ratio + val_ratio))
        for item in items[:t_end]:
            assigned.append((item, "train"))
        for item in items[t_end:v_end]:
            assigned.append((item, "val"))
        for item in items[v_end:]:
            assigned.append((item, "test"))

    source_splits: Dict[str, set[str]] = defaultdict(set)
    for row, split_name in assigned:
        source_splits[row.source_id].add(split_name)

    leaked_sources = {sid for sid, splits in source_splits.items() if len(splits) > 1}
    leaked_videos = sum(1 for row, _s in assigned if row.source_id in leaked_sources)
    return {
        "total_videos": len(assigned),
        "leaked_source_groups": len(leaked_sources),
        "leaked_videos": leaked_videos,
    }


def summarize_manifest(rows: Sequence[ManifestRow]) -> Dict[str, Dict[str, int]]:
    summary: Dict[str, Dict[str, int]] = defaultdict(lambda: {"real": 0, "fake": 0, "total": 0})
    for row in rows:
        key = f"{row.dataset}:{row.split}"
        summary[key]["total"] += 1
        if row.label == 0:
            summary[key]["real"] += 1
        else:
            summary[key]["fake"] += 1
    return dict(summary)


def write_manifest(rows: Iterable[ManifestRow], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=["video_path", "dataset", "label", "source_id", "split"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "video_path": row.video_path,
                    "dataset": row.dataset,
                    "label": row.label,
                    "source_id": row.source_id,
                    "split": row.split,
                }
            )


def load_manifest(manifest_csv: Path) -> List[ManifestRow]:
    rows: List[ManifestRow] = []
    with manifest_csv.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            rows.append(
                ManifestRow(
                    video_path=row["video_path"],
                    dataset=row["dataset"],
                    label=int(row["label"]),
                    source_id=row["source_id"],
                    split=row["split"],
                )
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-free dataset split manifest CSV")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    all_rows: List[ManifestRow] = []

    dfdc_multi = [Path(p) for p in (cfg.paths.dfdc_roots or []) if p]
    if dfdc_multi:
        all_rows.extend(
            build_dfdc_multi_rows(
                dfdc_roots=dfdc_multi,
                identity_csv=Path(cfg.paths.dfdc_identity_csv) if cfg.paths.dfdc_identity_csv else None,
                train_ratio=cfg.splits.train_ratio,
                val_ratio=cfg.splits.val_ratio,
                test_ratio=cfg.splits.test_ratio,
                seed=cfg.splits.seed,
            )
        )
    elif cfg.paths.dfdc_root:
        dfdc_rows = build_dfdc_rows(
            dfdc_root=Path(cfg.paths.dfdc_root),
            metadata_path=Path(cfg.paths.dfdc_metadata) if cfg.paths.dfdc_metadata else None,
            identity_csv=Path(cfg.paths.dfdc_identity_csv) if cfg.paths.dfdc_identity_csv else None,
            train_ratio=cfg.splits.train_ratio,
            val_ratio=cfg.splits.val_ratio,
            test_ratio=cfg.splits.test_ratio,
            seed=cfg.splits.seed,
        )
        all_rows.extend(dfdc_rows)

    if cfg.paths.ffpp_root:
        ffpp_rows = build_ffpp_rows(
            ffpp_root=Path(cfg.paths.ffpp_root),
            splits_dir=Path(cfg.paths.ffpp_splits_dir) if cfg.paths.ffpp_splits_dir else None,
        )
        all_rows.extend(ffpp_rows)

    if cfg.paths.celebdf_root:
        celeb_rows, convention = build_celebdf_test_rows(
            celebdf_root=Path(cfg.paths.celebdf_root),
            test_list_path=Path(cfg.paths.celebdf_test_list) if cfg.paths.celebdf_test_list else None,
        )
        print(f"Verified Celeb-DF raw->canonical label mapping: {convention}")
        all_rows.extend(celeb_rows)

    if not all_rows:
        raise ValueError(
            "No dataset paths configured or found. Set paths.dfdc_root, paths.ffpp_root, "
            "or paths.celebdf_root in YAML config before running make_splits."
        )

    validate_manifest_no_leakage(all_rows)
    out_path = Path(args.output or cfg.paths.manifest_path)
    write_manifest(all_rows, out_path)

    print(f"Wrote {len(all_rows)} rows to {out_path}")
    print("Split summary:", json.dumps(summarize_manifest(all_rows), indent=2))
    leak_sim = measure_random_split_leakage(
        all_rows,
        train_ratio=cfg.splits.train_ratio,
        val_ratio=cfg.splits.val_ratio,
        seed=cfg.splits.seed,
    )
    print("Simulated naive random-split leakage:", json.dumps(leak_sim, indent=2))


if __name__ == "__main__":
    main()
