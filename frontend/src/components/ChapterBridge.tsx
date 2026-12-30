import { useEffect, useRef } from "react";

interface ChapterBridgeProps {
  currentEyebrow: string;
  currentTitle: string;
  currentTagline: string;
  nextEyebrow: string;
  nextTitle: string;
  nextDescription: string;
  nextStatValue: string;
  nextStatLabel: string;
  nextTargetId: string;
  previewChips: string[];
  onJump: (targetId: string) => void;
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

export default function ChapterBridge({
  currentEyebrow,
  currentTitle,
  currentTagline,
  nextEyebrow,
  nextTitle,
  nextDescription,
  nextStatValue,
  nextStatLabel,
  nextTargetId,
  previewChips,
  onJump,
}: ChapterBridgeProps) {
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const outPanelRef = useRef<HTMLDivElement | null>(null);
  const inPanelRef = useRef<HTMLDivElement | null>(null);
  const progressRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) return;

    let rafId = 0;

    const update = () => {
      rafId = 0;
      const wrapper = wrapperRef.current;
      const track = trackRef.current;
      if (!wrapper || !track) return;

      const rect = wrapper.getBoundingClientRect();
      const totalScroll = Math.max(1, wrapper.offsetHeight - window.innerHeight);
      const raw = clamp(-rect.top / totalScroll, 0, 1);
      const eased = raw < 0.5 ? 4 * raw * raw * raw : 1 - Math.pow(-2 * raw + 2, 3) / 2;

      track.style.transform = `translate3d(${(-eased * 100).toFixed(3)}%, 0, 0)`;

      if (outPanelRef.current) {
        outPanelRef.current.style.opacity = (1 - eased * 0.72).toFixed(3);
        outPanelRef.current.style.transform = `scale(${(1 - eased * 0.04).toFixed(4)})`;
      }
      if (inPanelRef.current) {
        inPanelRef.current.style.opacity = (0.28 + eased * 0.72).toFixed(3);
        inPanelRef.current.style.transform = `scale(${(0.96 + eased * 0.04).toFixed(4)})`;
      }
      if (progressRef.current) {
        progressRef.current.style.transform = `scaleX(${raw.toFixed(4)})`;
      }
    };

    const schedule = () => {
      if (!rafId) rafId = window.requestAnimationFrame(update);
    };

    update();
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule, { passive: true });
    return () => {
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, []);

  return (
    <div
      ref={wrapperRef}
      className="vs-runway relative my-6"
      role="region"
      aria-label={`Horizontal scroll transition from ${currentTitle} to ${nextTitle}`}
    >
      <div className="vs-runway-sticky">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "radial-gradient(48rem 26rem at 50% 50%, color-mix(in srgb, var(--acc) 10%, transparent), transparent 68%)",
          }}
        />

        <div className="vs-runway-viewport relative w-full overflow-hidden">
          <div ref={trackRef} className="vs-runway-track">
            <div className="flex w-full shrink-0 items-center justify-center px-6 sm:px-10">
              <div
                ref={outPanelRef}
                className="mx-auto flex w-full max-w-4xl flex-col items-center text-center will-change-transform"
              >
                <p className="font-mono text-[10px] font-semibold tracking-[0.24em] text-[var(--dim)] uppercase">
                  Chapter {currentEyebrow} Complete
                </p>
                <h2 className="font-display mt-3 text-[clamp(1.55rem,7.2vw,5.6rem)] tracking-tight text-[var(--fg)] uppercase">
                  {currentTitle}
                </h2>
                <p className="mt-4 max-w-xl text-sm leading-relaxed text-[var(--dim)] sm:text-base">
                  {currentTagline}
                </p>
                <div className="mt-8 flex items-center gap-3 font-mono text-[10px] font-semibold tracking-[0.18em] text-[var(--acc)] uppercase">
                  <span>Keep scrolling</span>
                  <span aria-hidden="true" className="text-sm leading-none">
                    &rarr;
                  </span>
                  <span>{nextTitle}</span>
                </div>
              </div>
            </div>

            <div className="flex w-full shrink-0 items-center justify-center px-6 sm:px-10">
              <div
                ref={inPanelRef}
                className="mx-auto flex w-full max-w-4xl flex-col items-center text-center will-change-transform"
              >
                <p className="font-mono text-[10px] font-semibold tracking-[0.24em] text-[var(--acc)] uppercase">
                  Chapter {nextEyebrow}
                </p>
                <h2 className="font-display mt-3 text-[clamp(1.55rem,7.2vw,5.6rem)] tracking-tight text-[var(--fg)] uppercase">
                  {nextTitle}
                </h2>
                <p className="mt-4 max-w-xl text-sm leading-relaxed text-[var(--fg-soft)] sm:text-base">
                  {nextDescription}
                </p>

                <div className="cz-card mt-7 rounded-2xl px-6 py-4">
                  <p className="font-mono text-3xl font-semibold tabular-nums tracking-tight text-[var(--fg)] sm:text-4xl">
                    {nextStatValue}
                  </p>
                  <p className="mt-1 font-mono text-[10px] tracking-[0.16em] text-[var(--dim)] uppercase">
                    {nextStatLabel}
                  </p>
                </div>

                <div className="mt-5 flex flex-wrap justify-center gap-2">
                  {previewChips.map((chip) => (
                    <span
                      key={chip}
                      className="cz-pill px-3.5 py-1 font-mono text-[10px] font-semibold tracking-[0.06em] text-[var(--fg-soft)]"
                    >
                      {chip}
                    </span>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={() => onJump(nextTargetId)}
                  className="cz-cta mt-8 inline-flex min-h-11 items-center gap-2 px-7 text-[11px]"
                >
                  <span>Enter {nextTitle}</span>
                  <span aria-hidden="true">&darr;</span>
                </button>
              </div>
            </div>
          </div>
        </div>

        <div className="pointer-events-none absolute right-6 bottom-8 left-6 mx-auto flex max-w-md items-center gap-3">
          <span className="font-mono text-[10px] tabular-nums text-[var(--dim)]">
            {currentEyebrow}
          </span>
          <div className="h-[2px] flex-1 overflow-hidden rounded-full bg-[var(--bd)]">
            <div
              ref={progressRef}
              className="h-full w-full origin-left bg-[var(--acc)] will-change-transform"
              style={{ transform: "scaleX(0)" }}
            />
          </div>
          <span className="font-mono text-[10px] tabular-nums text-[var(--fg)]">
            {nextEyebrow}
          </span>
        </div>
      </div>
    </div>
  );
}
