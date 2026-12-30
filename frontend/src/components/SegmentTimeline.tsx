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
  barStyle: string;
  activeClass: string;
  pillClass: string;
}

function getRiskMeta(score: number): RiskMeta {
  if (score >= 0.65) {
    return {
      label: "Elevated risk",
      barStyle: "var(--err)",
      activeClass: "ring-2 ring-[var(--acc)]",
      pillClass: "badge-err",
    };
  }
  if (score >= 0.35) {
    return {
      label: "Uncertain band",
      barStyle: "var(--warn)",
      activeClass: "ring-2 ring-[var(--acc)]",
      pillClass: "badge-warn",
    };
  }
  return {
    label: "Low risk",
    barStyle: "var(--ok)",
    activeClass: "ring-2 ring-[var(--acc)]",
    pillClass: "badge-ok",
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
    if (event.key === "ArrowRight") nextIndex = (index + 1) % count;
    else if (event.key === "ArrowLeft") nextIndex = (index - 1 + count) % count;
    else if (event.key === "Home") nextIndex = 0;
    else if (event.key === "End") nextIndex = count - 1;

    if (nextIndex !== null) {
      event.preventDefault();
      trackButtonRefs.current[nextIndex]?.focus();
    }
  }

  const laneRowHeightPx = 20;
  const laneGapPx = 6;
  const trackHeightPx = laneCount * laneRowHeightPx + Math.max(0, laneCount - 1) * laneGapPx;

  return (
    <div className="cz-inset space-y-3 rounded-xl p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <p className="font-mono text-[10px] font-semibold tracking-[0.16em] text-[var(--acc)] uppercase">
            Segment Timeline
          </p>
          <p className="mt-0.5 text-xs text-[var(--dim)]">
            {canSeek
              ? "Click a segment bar or card to seek playback. Overlapping clips stagger across lanes."
              : "Scored face-tracked clips shown below; video stream is unavailable for seeking."}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums text-[var(--dim)]">
          {hasVideoPosition && (
            <span className="badge-acc rounded-md px-2 py-0.5">
              {currentTime.toFixed(2)}s / {totalDuration.toFixed(2)}s
            </span>
          )}
          <span className="inline-flex items-center gap-1.5">
            <span aria-hidden="true" className="h-2 w-2 rounded-xs bg-[var(--ok)]" />
            <span>&lt;35%</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span aria-hidden="true" className="h-2 w-2 rounded-xs bg-[var(--warn)]" />
            <span>35–65%</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span aria-hidden="true" className="h-2 w-2 rounded-xs bg-[var(--err)]" />
            <span>&ge;65%</span>
          </span>
        </div>
      </div>

      <div className="vs-focus-frame">
        <div
          role="region"
          tabIndex={0}
          aria-label="Interactive horizontal segment risk timeline"
          className="vs-table-scroll p-3"
        >
          <div
            className="relative select-none"
            style={{
              height: `${trackHeightPx}px`,
              minWidth: positioned.length > 18 ? `${positioned.length * 28}px` : "100%",
            }}
          >
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 rounded border border-[var(--bd-subtle)] bg-[var(--bg)]"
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
                    backgroundColor: active
                      ? risk.barStyle
                      : `color-mix(in srgb, ${risk.barStyle} 72%, transparent)`,
                    borderColor: active ? "var(--fg)" : risk.barStyle,
                  }}
                  className={`absolute flex items-center justify-center rounded border transition-all ${
                    active ? `z-20 ${risk.activeClass}` : "z-10 hover:brightness-110"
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
                className="pointer-events-none absolute -top-1 -bottom-1 z-30 w-0.5 -translate-x-1/2 bg-[var(--acc)]"
              >
                <span className="absolute -top-1 left-1/2 h-2 w-2 -translate-x-1/2 rotate-45 bg-[var(--acc)]" />
              </div>
            )}
          </div>

          <div
            className="mt-2 flex items-center justify-between font-mono text-[11px] tabular-nums text-[var(--dim)]"
            style={{
              minWidth: positioned.length > 18 ? `${positioned.length * 28}px` : "100%",
            }}
          >
            <span>0.00s</span>
            <span>{(totalDuration / 2).toFixed(2)}s</span>
            <span>{totalDuration.toFixed(2)}s</span>
          </div>

          <div className="mt-2 min-h-5 border-t border-[var(--bd-subtle)] pt-2 text-xs text-[var(--fg-soft)]">
            {inspectedSegment ? (
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono tabular-nums text-[var(--fg)]">
                  {inspectedSegment.start_sec.toFixed(2)}s – {inspectedSegment.end_sec.toFixed(2)}s
                </span>
                <span className="font-mono text-[11px] tabular-nums text-[var(--dim)]">
                  Score{" "}
                  <strong className="text-[var(--fg)]">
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
              <span className="text-[var(--dim)]">
                Hover or focus a timeline bar to inspect clip score breakdown, or use Left/Right arrows.
              </span>
            )}
          </div>
        </div>
      </div>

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
                    ? "border-[var(--acc)] bg-[color-mix(in_srgb,var(--acc)_12%,transparent)] text-[var(--fg)]"
                    : "border-[var(--bd-subtle)] bg-[var(--card)] text-[var(--fg-soft)] hover:border-[var(--bd-strong)]"
                }`}
              >
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-mono tabular-nums text-[var(--fg)]">
                      {seg.start_sec.toFixed(2)}s – {seg.end_sec.toFixed(2)}s
                    </span>
                    {active && (
                      <span className="badge-acc rounded px-1.5 py-0.5 font-mono text-[10px] tracking-wider uppercase">
                        Playing
                      </span>
                    )}
                  </div>
                  {(typeof seg.appearance_score === "number" ||
                    typeof seg.motion_score === "number") && (
                    <p className="mt-0.5 truncate font-mono text-[11px] tabular-nums text-[var(--dim)]">
                      App {formatScorePct(seg.appearance_score)} · Mot{" "}
                      {formatScorePct(seg.motion_score)}
                    </p>
                  )}
                </div>
                <span
                  className={`shrink-0 rounded px-2 py-0.5 font-mono font-semibold tabular-nums ${risk.pillClass}`}
                >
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
