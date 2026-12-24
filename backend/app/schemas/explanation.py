from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class CitedSegment(BaseModel):
    start_sec: float
    end_sec: float
    score: float
    note: str


class ExplanationOutput(BaseModel):
    summary: str = Field(..., min_length=10)
    confidence_note: str
    cited_segments: List[CitedSegment] = Field(default_factory=list)
    disclaimer: str
    mode: str  # "llm" | "template"
    validation_passed: bool
    fallback_reason: Optional[str] = None
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
