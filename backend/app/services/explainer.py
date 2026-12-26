from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
from pydantic import ValidationError

from backend.app.core.config import Settings
from backend.app.schemas.explanation import CitedSegment, ExplanationOutput

logger = logging.getLogger(__name__)

# Visual details the dual-stream classifier does NOT explicitly localize or report.
FORBIDDEN_VISUAL_HALLUCINATIONS = (
    "blinking",
    "blink rate",
    "lip sync",
    "lip-sync",
    "jawline",
    "earring",
    "glasses",
    "skin pores",
    "teeth",
    "hairline",
    "eye reflection",
    "pupil",
    "background blur",
    "lighting mismatch",
    "color grading",
    "proven fake",
    "100% fake",
    "definitely fake",
)


def _extract_input_numbers(result_json: Dict[str, Any]) -> List[float]:
    nums: List[float] = []
    prob = result_json.get("probability")
    if isinstance(prob, (int, float)):
        nums.extend([float(prob), float(prob) * 100.0])
    streams = result_json.get("stream_scores") or {}
    for val in streams.values():
        if isinstance(val, (int, float)):
            nums.extend([float(val), float(val) * 100.0])
    for seg in result_json.get("segments") or []:
        for key in ("start_sec", "end_sec", "score", "appearance_score", "motion_score"):
            val = seg.get(key)
            if isinstance(val, (int, float)):
                nums.append(float(val))
                if "score" in key:
                    nums.append(float(val) * 100.0)
    return nums


def _matches_any_segment(start_sec: float, end_sec: float, segments: List[dict], tol: float = 0.05) -> bool:
    for seg in segments:
        s0 = float(seg.get("start_sec", -1))
        s1 = float(seg.get("end_sec", -1))
        if abs(start_sec - s0) <= tol and abs(end_sec - s1) <= tol:
            return True
    return False


def validate_explanation_against_result(
    candidate: Dict[str, Any],
    result_json: Dict[str, Any],
) -> Tuple[bool, Optional[str], Optional[ExplanationOutput]]:
    """
    Strictly validate structured explanation output against model result JSON.
    Rejects fabricated timestamps, unsupported numbers, missing disclaimer, or hallucinated visual details.
    """
    try:
        parsed = ExplanationOutput(**candidate)
    except ValidationError as exc:
        return False, f"Schema validation failed: {exc}", None

    combined_text = f"{parsed.summary} {parsed.confidence_note} {parsed.disclaimer}".lower()
    if "statistical" not in combined_text or "not proof" not in combined_text:
        return False, "Disclaimer must state that output is statistical evidence, not proof.", None

    for term in FORBIDDEN_VISUAL_HALLUCINATIONS:
        if term in combined_text:
            return False, f"Unsupported visual or overconfident claim '{term}' found.", None

    segments = list(result_json.get("segments") or [])
    for seg in parsed.cited_segments:
        if not _matches_any_segment(seg.start_sec, seg.end_sec, segments):
            return (
                False,
                f"Cited segment [{seg.start_sec}s, {seg.end_sec}s] was not returned in model segments.",
                None,
            )

    # Check explicit timestamp ranges in summary like "1.2s-3.4s" or "1.20 to 3.40"
    range_matches = re.findall(r"(\d+(?:\.\d+)?)\s*s?\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*s?", parsed.summary.lower())
    for a_str, b_str in range_matches:
        a_val, b_val = float(a_str), float(b_str)
        if not _matches_any_segment(a_val, b_val, segments):
            return False, f"Summary cited unverified timestamp range {a_val}-{b_val}s.", None

    # Verify percentages/probabilities mentioned in summary appear in the input result JSON
    allowed_nums = _extract_input_numbers(result_json)
    num_tokens = re.findall(r"(\d+(?:\.\d+)?)\s*%", parsed.summary)
    for tok in num_tokens:
        val = float(tok)
        if not any(abs(val - ref) <= 0.6 for ref in allowed_nums):
            return False, f"Summary cited unverified percentage {val}%.", None

    return True, None, parsed


def build_template_explanation(
    result_json: Dict[str, Any],
    fallback_reason: Optional[str] = None,
    latency_ms: float = 0.0,
) -> ExplanationOutput:
    status = str(result_json.get("status", "ok"))
    verdict = str(result_json.get("verdict", "uncertain"))
    disclaimer = "This result reflects statistical evidence from automated video scoring and is not proof of authenticity or manipulation."

    if status == "no_face" or verdict == "no_face":
        return ExplanationOutput(
            summary="No analyzable face sequence was detected in the uploaded video, so no manipulation probability was computed.",
            confidence_note="Face detection returned zero valid clips.",
            cited_segments=[],
            disclaimer=disclaimer,
            mode="template",
            validation_passed=True,
            fallback_reason=fallback_reason,
            latency_ms=round(latency_ms, 2),
            estimated_cost_usd=0.0,
        )

    prob = float(result_json.get("probability") or 0.0)
    streams = result_json.get("stream_scores") or {}
    app_s = streams.get("appearance")
    mot_s = streams.get("motion")
    segments = list(result_json.get("segments") or [])

    sorted_segs = sorted(segments, key=lambda s: float(s.get("score", 0.0)), reverse=True)
    top_segs = sorted_segs[:3]
    cited = [
        CitedSegment(
            start_sec=float(s["start_sec"]),
            end_sec=float(s["end_sec"]),
            score=float(s["score"]),
            note=f"Clip score {float(s['score']) * 100:.1f}%",
        )
        for s in top_segs
    ]

    verdict_phrase = {
        "likely_manipulated": "likely manipulated",
        "uncertain": "uncertain (borderline confidence)",
        "likely_authentic": "likely authentic",
    }.get(verdict, verdict)

    stream_parts = []
    if isinstance(app_s, (int, float)):
        stream_parts.append(f"appearance stream {app_s * 100:.1f}%")
    if isinstance(mot_s, (int, float)):
        stream_parts.append(f"residual-motion stream {mot_s * 100:.1f}%")
    stream_text = ", ".join(stream_parts) if stream_parts else "dual-stream scoring"

    if top_segs:
        seg_text = ", ".join(f"{s['start_sec']:.2f}s-{s['end_sec']:.2f}s ({float(s['score']) * 100:.1f}%)" for s in top_segs)
        summary = (
            f"Overall model score is {prob * 100:.1f}% ({verdict_phrase}), combining {stream_text}. "
            f"Highest-scoring time ranges: {seg_text}."
        )
    else:
        summary = f"Overall model score is {prob * 100:.1f}% ({verdict_phrase}), combining {stream_text}."

    return ExplanationOutput(
        summary=summary,
        confidence_note=f"Model version {result_json.get('model_version', 'unknown')} scored {len(segments)} clip(s).",
        cited_segments=cited,
        disclaimer=disclaimer,
        mode="template",
        validation_passed=True,
        fallback_reason=fallback_reason,
        latency_ms=round(latency_ms, 2),
        estimated_cost_usd=0.0,
    )


def generate_grounded_explanation(
    result_json: Dict[str, Any],
    settings: Settings,
    llm_override: Optional[Dict[str, Any]] = None,
) -> ExplanationOutput:
    """
    Send ONLY structured result_json to an LLM when configured, validate output in code,
    log latency and estimated cost, and fall back deterministically on any violation or missing key.
    """
    t0 = time.perf_counter()

    if llm_override is None and not settings.explainer_api_key:
        out = build_template_explanation(result_json, fallback_reason=None, latency_ms=(time.perf_counter() - t0) * 1000.0)
        logger.info("Explainer template used (no API key): latency_ms=%.2f cost_usd=0.0", out.latency_ms)
        return out

    candidate: Optional[Dict[str, Any]] = llm_override
    est_cost = 0.0
    if candidate is None:
        safe_evidence = {
            "model_version": result_json.get("model_version"),
            "status": result_json.get("status"),
            "verdict": result_json.get("verdict"),
            "probability": result_json.get("probability"),
            "stream_scores": result_json.get("stream_scores") or {},
            "segments": result_json.get("segments") or [],
        }
        prompt = (
            "Summarize ONLY the provided JSON model result in plain language. "
            "Do NOT claim visual details not in the JSON. Every suspicious claim must cite an exact start_sec/end_sec "
            "from segments. Always state this is statistical evidence, not proof. Respond as strict JSON matching "
            "{summary, confidence_note, cited_segments: [{start_sec, end_sec, score, note}], disclaimer}."
        )
        try:
            resp = httpx.post(
                f"{settings.explainer_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.explainer_api_key}"},
                json={
                    "model": settings.explainer_model,
                    "response_format": {"type": "json_object"},
                    "temperature": 0.0,
                    "messages": [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": json.dumps(safe_evidence)},
                    ],
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens", 0))
            out_tok = int(usage.get("completion_tokens", 0))
            est_cost = (in_tok * 0.00015 + out_tok * 0.0006) / 1000.0
            content = data["choices"][0]["message"]["content"]
            candidate = json.loads(content)
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("Explainer LLM call failed (%s); falling back to template.", exc)
            return build_template_explanation(result_json, fallback_reason=f"LLM error: {exc}", latency_ms=latency_ms)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    assert candidate is not None
    candidate_payload = {
        **candidate,
        "mode": "llm",
        "validation_passed": True,
        "latency_ms": round(latency_ms, 2),
        "estimated_cost_usd": round(est_cost, 6),
    }
    ok, reason, validated = validate_explanation_against_result(candidate_payload, result_json)
    if ok and validated is not None:
        logger.info("Explainer LLM validated: latency_ms=%.2f cost_usd=%.6f", latency_ms, est_cost)
        return validated

    logger.warning("Explainer output rejected (%s); falling back to template.", reason)
    return build_template_explanation(result_json, fallback_reason=reason, latency_ms=latency_ms)
