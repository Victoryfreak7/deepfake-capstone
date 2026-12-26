from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

C2PA_NOTE = (
    "Content Credentials (C2PA) metadata supplements statistical scoring and alone is not proof "
    "of authenticity or manipulation."
)


def _extract_assertion_labels(manifest: Dict[str, Any]) -> List[str]:
    labels: List[str] = []
    for item in manifest.get("assertions") or []:
        if isinstance(item, dict) and item.get("label"):
            labels.append(str(item["label"]))
    return labels


def _extract_issuer(manifest: Dict[str, Any]) -> Optional[str]:
    sig = manifest.get("signature_info")
    if isinstance(sig, dict):
        issuer = sig.get("issuer") or sig.get("common_name")
        if issuer:
            return str(issuer)
    return None


def _extract_validation_codes(store: Dict[str, Any]) -> List[str]:
    codes: List[str] = []
    results = store.get("validation_results")
    if isinstance(results, dict):
        active = results.get("activeManifest") or {}
        if isinstance(active, dict):
            for bucket in ("failure", "informational", "success"):
                for entry in active.get(bucket) or []:
                    if isinstance(entry, dict) and entry.get("code"):
                        codes.append(str(entry["code"]))
    elif isinstance(store.get("validation_status"), list):
        for entry in store["validation_status"]:
            if isinstance(entry, dict) and entry.get("code"):
                codes.append(str(entry["code"]))
    # Deduplicate while preserving order and cap length
    deduped = list(dict.fromkeys(codes))
    return deduped[:20]


def inspect_c2pa_metadata(video_path: str | Path) -> Dict[str, Any]:
    """
    Read embedded Content Credentials (C2PA) manifest metadata if present in the uploaded media file.
    Always fails soft so missing, unsupported (e.g., WebM), or corrupt manifests never crash inference.
    """
    path = Path(video_path)
    try:
        from c2pa import Reader  # type: ignore[import-not-found]
    except ImportError:
        return {
            "available": False,
            "status": "unavailable",
            "active_manifest": None,
            "claim_generator": None,
            "title": None,
            "issuer": None,
            "validation_state": None,
            "validation_codes": [],
            "assertions": [],
            "note": C2PA_NOTE,
        }

    try:
        reader = Reader.try_create(str(path))
        if reader is None:
            return {
                "available": True,
                "status": "absent",
                "active_manifest": None,
                "claim_generator": None,
                "title": None,
                "issuer": None,
                "validation_state": None,
                "validation_codes": [],
                "assertions": [],
                "note": C2PA_NOTE,
            }

        try:
            raw_json = reader.json()
            store = json.loads(raw_json) if isinstance(raw_json, str) else {}
            validation_state = None
            if hasattr(reader, "get_validation_state"):
                vs = reader.get_validation_state()
                validation_state = str(vs) if vs is not None else None
        finally:
            if hasattr(reader, "close"):
                reader.close()

        active_id = store.get("active_manifest")
        manifests = store.get("manifests") or {}
        active = manifests.get(active_id) if isinstance(manifests, dict) and active_id else {}
        if not isinstance(active, dict):
            active = {}

        if validation_state is None and store.get("validation_state"):
            validation_state = str(store["validation_state"])

        claim_gen = active.get("claim_generator") or active.get("claim_generator_info")
        if isinstance(claim_gen, list) and claim_gen and isinstance(claim_gen[0], dict):
            claim_gen = claim_gen[0].get("name")
        elif isinstance(claim_gen, dict):
            claim_gen = claim_gen.get("name")

        return {
            "available": True,
            "status": "present",
            "active_manifest": str(active_id) if active_id else None,
            "claim_generator": str(claim_gen) if claim_gen else None,
            "title": str(active["title"]) if active.get("title") else None,
            "issuer": _extract_issuer(active),
            "validation_state": validation_state,
            "validation_codes": _extract_validation_codes(store),
            "assertions": _extract_assertion_labels(active),
            "note": C2PA_NOTE,
        }
    except Exception as exc:
        logger.info("C2PA inspection skipped for %s: %s", path.name, exc)
        return {
            "available": True,
            "status": "error",
            "active_manifest": None,
            "claim_generator": None,
            "title": None,
            "issuer": None,
            "validation_state": None,
            "validation_codes": [],
            "assertions": [],
            "note": C2PA_NOTE,
        }
