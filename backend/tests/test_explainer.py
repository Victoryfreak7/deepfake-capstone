from __future__ import annotations

from backend.app.core.config import Settings
from backend.app.services.explainer import generate_grounded_explanation


def _sample_result(prob: float = 0.84, verdict: str = "likely_manipulated"):
    return {
        "model_version": "vtt-v1",
        "status": "ok",
        "verdict": verdict,
        "probability": prob,
        "stream_scores": {"appearance": 0.78, "motion": 0.86},
        "segments": [
            {"start_sec": 0.0, "end_sec": 1.6, "score": 0.84, "appearance_score": 0.78, "motion_score": 0.86},
            {"start_sec": 1.2, "end_sec": 2.8, "score": 0.42, "appearance_score": 0.40, "motion_score": 0.44},
        ],
    }


def test_explainer_catches_invented_timestamp_and_falls_back() -> None:
    settings = Settings(environment="test")
    res = _sample_result()
    bad_llm = {
        "summary": "Suspicious manipulation detected at 9.5s-11.2s with 84.0% probability.",
        "confidence_note": "High stream agreement.",
        "cited_segments": [{"start_sec": 9.5, "end_sec": 11.2, "score": 0.84, "note": "invented"}],
        "disclaimer": "This is statistical evidence, not proof.",
    }
    out = generate_grounded_explanation(res, settings, llm_override=bad_llm)
    assert out.mode == "template"
    assert "not proof" in out.disclaimer.lower()
    assert out.cited_segments[0].start_sec == 0.0


def test_explainer_catches_invented_number_and_visual_hallucination() -> None:
    settings = Settings(environment="test")
    res = _sample_result()

    bad_num = {
        "summary": "Score is 99.5% during 0.0s-1.6s.",
        "confidence_note": "Note",
        "cited_segments": [{"start_sec": 0.0, "end_sec": 1.6, "score": 0.84, "note": "ok"}],
        "disclaimer": "Statistical evidence, not proof.",
    }
    out1 = generate_grounded_explanation(res, settings, llm_override=bad_num)
    assert out1.mode == "template"

    bad_visual = {
        "summary": "Unnatural blinking rate observed during 0.0s-1.6s at 84.0%.",
        "confidence_note": "Note",
        "cited_segments": [{"start_sec": 0.0, "end_sec": 1.6, "score": 0.84, "note": "ok"}],
        "disclaimer": "Statistical evidence, not proof.",
    }
    out2 = generate_grounded_explanation(res, settings, llm_override=bad_visual)
    assert out2.mode == "template"


def test_explainer_five_fixed_cases_including_uncertain_and_clear_real() -> None:
    settings = Settings(environment="test")
    cases = [
        _sample_result(prob=0.88, verdict="likely_manipulated"),
        _sample_result(prob=0.51, verdict="uncertain"),
        _sample_result(prob=0.08, verdict="likely_authentic"),
        {"model_version": "vtt-v1", "status": "no_face", "verdict": "no_face", "probability": None, "stream_scores": {}, "segments": []},
        {
            "model_version": "vtt-v1",
            "status": "ok",
            "verdict": "likely_manipulated",
            "probability": 0.84,
            "stream_scores": {"appearance": 0.78, "motion": 0.86},
            "segments": [{"start_sec": 0.0, "end_sec": 1.6, "score": 0.84}],
        },
    ]

    valid_llm = {
        "summary": "The model returned an 84.0% score during 0.0s-1.6s across streams.",
        "confidence_note": "Moderate score.",
        "cited_segments": [{"start_sec": 0.0, "end_sec": 1.6, "score": 0.84, "note": "clip 1"}],
        "disclaimer": "This automated score provides statistical evidence, not proof.",
    }

    for i, case in enumerate(cases):
        out = generate_grounded_explanation(case, settings, llm_override=valid_llm if i == 4 else None)
        assert "statistical" in out.disclaimer.lower()
        assert "not proof" in out.disclaimer.lower()
        if i == 4:
            assert out.mode == "llm"
            assert out.validation_passed is True
        else:
            assert out.mode == "template"
