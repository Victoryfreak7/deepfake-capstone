import { KeyboardEvent, useMemo, useRef, useState } from "react";
import type { SegmentScore } from "../types";

interface SegmentTimelineProps {
  segments: SegmentScore[];
  currentTime: number;
  hasVideoPosition: boolean;
  videoDuration: number;
  canSeek: boolean;
  onSeek: (segment: SegmentScore) => void;
}

interface PositionedSegment {
  seg: SegmentScore;
  orderIndex: number;
  lane: number;
  leftPct: number;
  widthPct: number;
}

interface RiskMeta {
  label: string;
  barClass: string;
  activeBarClass: string;
  pillClass: string;
}

function getRiskMeta(score: number): RiskMeta {
  if (score >= 0.65) {
    return {
      label: "Elevated risk",
      barClass: "border-rose-400/70 bg-rose-500/75 hover:bg-rose-400/90",
      activeBarClass:
        "border-white bg-rose-400 ring-2 ring-sky-300 shadow-[0_0_12px_rgba(56,189,248,0.65)]",
      pillClass: "border border-rose-400/30 bg-rose-500/20 text-rose-200",
    };
  }
  if (score >= 0.35) {
    return {
      label: "Borderline risk",
      barClass: "border-amber-400/70 bg-amber-500/75 hover:bg-amber-400/90",
      activeBarClass:
        "border-white bg-amber-400 ring-2 ring-sky-300 shadow-[0_0_12px_rgba(56,189,248,0.65)]",
      pillClass: "border border-amber-400/30 bg-amber-500/20 text-amber-200",
    };
  }
  return {
    label: "Low risk",
    barClass: "border-emerald-400/60 bg-emerald-500/70 hover:bg-emerald-400/85",
    activeBarClass:
      "border-white bg-emerald-400 ring-2 ring-sky-300 shadow-[0_0_12px_rgba(56,189,248,0.65)]",
    pillClass: "border border-emerald-400/30 bg-emerald-500/20 text-emerald-200",
  };
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function isSegmentPlaying(
  seg: SegmentScore,
  index: number,
  totalCount: number,
  currentTime: number,
  hasVideoPosition: boolean,
): boolean {
  if (!hasVideoPosition) return false;
  if (Math.abs(currentTime - seg.start_sec) <= 0.01) return true;
  if (currentTime < seg.start_sec) return false;
  const isLast = index === totalCount - 1;
  return isLast ? currentTime <= seg.end_sec + 0.05 : currentTime < seg.end_sec;
}

function formatScorePct(value: number | undefined): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "N/A";
  return `${(value * 100).toFixed(1)}%`;
}

export default function SegmentTimeline({
  segments,
  currentTime,
  hasVideoPosition,
  videoDuration,
  canSeek,
  onSeek,
}: SegmentTimelineProps) {
  const [inspectedIndex, setInspectedIndex] = useState<number | null>(null);
  const trackButtonRefs = useRef<(HTMLButtonElement | null)[]>([]);

  const { positioned, laneCount, totalDuration } = useMemo(() => {
    const sorted = [...segments].sort((a, b) =>
      a.start_sec !== b.start_sec ? a.start_sec - b.start_sec : a.end_sec - b.end_sec,
    );
    const maxSegEnd = sorted.reduce((acc, seg) => Math.max(acc, seg.end_sec), 0);
    const duration = Math.max(videoDuration > 0 ? videoDuration : 0, maxSegEnd, 0.1);

    const laneEnds: number[] = [];
    const items: PositionedSegment[] = sorted.map((seg, orderIndex) => {
      let lane = laneEnds.findIndex((end) => end <= seg.start_sec + 0.005);
      if (lane === -1) {
        lane = laneEnds.length;
        laneEnds.push(seg.end_sec);
      } else {
        laneEnds[lane] = Math.max(laneEnds[lane], seg.end_sec);
      }

      const leftPct = clamp((seg.start_sec / duration) * 100, 0, 98.5);
      const spanSec = Math.max(seg.end_sec - seg.start_sec, 0.05);
      const rawWidthPct = (spanSec / duration) * 100;
      const widthPct = Math.min(100 - leftPct, Math.max(rawWidthPct, 1.8));

      return { seg, orderIndex, lane, leftPct, widthPct };
    });

    return {
      positioned: items,
      laneCount: Math.max(1, laneEnds.length),
      totalDuration: duration,
    };
  }, [segments, videoDuration]);

  const activeIndices = useMemo(() => {
    const active = new Set<number>();
    positioned.forEach(({ seg, orderIndex }) => {
      if (isSegmentPlaying(seg, orderIndex, positioned.length, currentTime, hasVideoPosition)) {
        active.add(orderIndex);
      }
    });
    return active;
  }, [positioned, currentTime, hasVideoPosition]);

  const playheadPct = clamp((currentTime / totalDuration) * 100, 0, 100);

  const inspectedSegment = useMemo(() => {
    if (inspectedIndex !== null && positioned[inspectedIndex]) {
      return positioned[inspectedIndex].seg;
    }
    const firstActive = positioned.find((item) => activeIndices.has(item.orderIndex));
    return firstActive ? firstActive.seg : null;
  }, [inspectedIndex, positioned, activeIndices]);

  function handleTrackKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const count = positioned.length;
    if (count === 0) return;

    let nextIndex: number | null = null;
    if (event.key === "ArrowRight") {
      nextIndex = (index + 1) % count;
    } else if (event.key === "ArrowLeft") {
      nextIndex = (index - 1 + count) % count;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = count - 1;
    }

    if (nextIndex !== null) {
      event.preventDefault();
      trackButtonRefs.current[nextIndex]?.focus();
    }
  }

  const laneRowHeightPx = 22;
  const laneGapPx = 6;
  const trackHeightPx = laneCount * laneRowHeightPx + Math.max(0, laneCount - 1) * laneGapPx;

  return (
    <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/60 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-medium text-slate-200">
            Suspicious Segment Timeline
          </h3>
          <p className="text-xs text-slate-400">
            {canSeek
              ? "Click a segment bar or card to seek playback. Overlapping face clips are staggered across lanes."
              : "Timeline shows scored face-tracked clips; playback seeking is unavailable for this video."}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          {hasVideoPosition && (
            <span className="rounded-md border border-sky-400/40 bg-sky-500/10 px-2 py-0.5 font-mono text-sky-200">
              Playhead {currentTime.toFixed(2)}s / {totalDuration.toFixed(2)}s
            </span>
          )}
          <span className="inline-flex items-center gap-1.5">
            <span aria-hidden="true" className="h-2.5 w-2.5 rounded-sm bg-emerald-500/80" />
            <span>&lt;35%</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span aria-hidden="true" className="h-2.5 w-2.5 rounded-sm bg-amber-500/85" />
            <span>35–65%</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span aria-hidden="true" className="h-2.5 w-2.5 rounded-sm bg-rose-500/85" />
            <span>&ge;65%</span>
          </span>
        </div>
      </div>

      {/* Visual interactive horizontal risk timeline bar */}
      <div
        role="group"
        aria-label="Interactive horizontal segment risk timeline"
        className="overflow-x-hidden rounded-lg border border-slate-800 bg-slate-900/90 p-3"
      >
        <div
          className="relative w-full select-none"
          style={{ height: `${trackHeightPx}px` }}
        >
          {/* Subtle grid baseline */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 rounded border border-slate-800/80 bg-slate-950/70"
          />

          {positioned.map(({ seg, orderIndex, lane, leftPct, widthPct }) => {
            const risk = getRiskMeta(seg.score);
            const active = activeIndices.has(orderIndex);
            const topPx = lane * (laneRowHeightPx + laneGapPx);

            return (
              <button
                key={`bar-${seg.start_sec}-${seg.end_sec}-${orderIndex}`}
                ref={(el) => {
                  trackButtonRefs.current[orderIndex] = el;
                }}
                type="button"
                aria-pressed={active}
                aria-label={`Segment ${orderIndex + 1}: ${seg.start_sec.toFixed(2)} to ${seg.end_sec.toFixed(2)} seconds, ${formatScorePct(seg.score)} (${risk.label})${active ? ", currently playing" : ""}${canSeek ? ". Activate to seek" : ""}`}
                onClick={() => onSeek(seg)}
                onMouseEnter={() => setInspectedIndex(orderIndex)}
                onMouseLeave={() => setInspectedIndex(null)}
                onFocus={() => setInspectedIndex(orderIndex)}
                onBlur={() => setInspectedIndex(null)}
                onKeyDown={(e) => handleTrackKeyDown(e, orderIndex)}
                style={{
                  left: `${leftPct}%`,
                  width: `${widthPct}%`,
                  top: `${topPx}px`,
                  height: `${laneRowHeightPx}px`,
                }}
                className={`absolute flex items-center justify-center rounded border transition-all ${
                  active ? `z-20 ${risk.activeBarClass}` : `z-10 ${risk.barClass}`
                }`}
              >
                <span className="sr-only">
                  {seg.start_sec.toFixed(2)}s–{seg.end_sec.toFixed(2)}s ({formatScorePct(seg.score)})
                </span>
              </button>
            );
          })}

          {hasVideoPosition && (
            <div
              aria-hidden="true"
              style={{ left: `${playheadPct}%` }}
              className="pointer-events-none absolute -top-1 -bottom-1 z-30 w-0.5 -translate-x-1/2 bg-sky-300 shadow-[0_0_8px_rgba(56,189,248,0.9)]"
            >
              <span className="absolute -top-1 left-1/2 h-2 w-2 -translate-x-1/2 rotate-45 bg-sky-300" />
            </div>
          )}
        </div>

        <div className="mt-2 flex items-center justify-between font-mono text-[11px] text-slate-400">
          <span>0.00s</span>
          <span>{(totalDuration / 2).toFixed(2)}s</span>
          <span>{totalDuration.toFixed(2)}s</span>
        </div>

        <div className="mt-2 min-h-5 border-t border-slate-800/80 pt-2 text-xs text-slate-300">
          {inspectedSegment ? (
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono text-slate-200">
                {inspectedSegment.start_sec.toFixed(2)}s – {inspectedSegment.end_sec.toFixed(2)}s
              </span>
              <span className="text-slate-300">
                Score{" "}
                <strong className="font-mono text-white">
                  {formatScorePct(inspectedSegment.score)}
                </strong>
                {typeof inspectedSegment.appearance_score === "number" && (
                  <> · Appearance {formatScorePct(inspectedSegment.appearance_score)}</>
                )}
                {typeof inspectedSegment.motion_score === "number" && (
                  <> · Motion {formatScorePct(inspectedSegment.motion_score)}</>
                )}
              </span>
            </div>
          ) : (
            <span className="text-slate-400">
              Hover or focus a timeline bar to inspect clip score breakdown, or use Left/Right arrows.
            </span>
          )}
        </div>
      </div>

      {/* Clickable segment list synchronized with playback */}
      <div className="grid gap-2 sm:grid-cols-2" role="list" aria-label="Scored video segments">
        {positioned.map(({ seg, orderIndex }) => {
          const risk = getRiskMeta(seg.score);
          const active = activeIndices.has(orderIndex);

          return (
            <div key={`list-${seg.start_sec}-${seg.end_sec}-${orderIndex}`} role="listitem">
              <button
                type="button"
                aria-pressed={active}
                aria-label={`Segment ${orderIndex + 1}, ${seg.start_sec.toFixed(2)} to ${seg.end_sec.toFixed(2)} seconds, score ${formatScorePct(seg.score)}, ${risk.label}${active ? ", currently playing" : ""}`}
                onClick={() => onSeek(seg)}
                className={`flex min-h-11 w-full items-center justify-between gap-2 rounded-lg border px-3 py-2 text-left text-xs transition-colors ${
                  active
                    ? "border-sky-400 bg-sky-500/15 text-white ring-1 ring-sky-400/60"
                    : "border-slate-800 bg-slate-950/80 text-slate-200 hover:border-sky-400/60 hover:bg-slate-900"
                }`}
              >
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-mono text-slate-100">
                      {seg.start_sec.toFixed(2)}s – {seg.end_sec.toFixed(2)}s
                    </span>
                    {active && (
                      <span className="rounded bg-sky-400/20 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-sky-200">
                        Playing
                      </span>
                    )}
                  </div>
                  {(typeof seg.appearance_score === "number" ||
                    typeof seg.motion_score === "number") && (
                    <p className="mt-0.5 truncate text-[11px] text-slate-400">
                      ViT {formatScorePct(seg.appearance_score)} · Motion{" "}
                      {formatScorePct(seg.motion_score)}
                    </p>
                  )}
                </div>
                <span className={`shrink-0 rounded px-2 py-0.5 font-mono font-semibold ${risk.pillClass}`}>
                  {formatScorePct(seg.score)}
                </span>
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
}
