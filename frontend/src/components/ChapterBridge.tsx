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
      // Map vertical scroll through the runway to [0, 1] with smooth easeInOutCubic feel.
      const raw = clamp(-rect.top / totalScroll, 0, 1);
      const eased = raw < 0.5 ? 4 * raw * raw * raw : 1 - Math.pow(-2 * raw + 2, 3) / 2;

      track.style.transform = `translate3d(${(-eased * 100).toFixed(3)}%, 0, 0)`;

      if (outPanelRef.current) {
        const outOpacity = 1 - eased * 0.72;
        const outScale = 1 - eased * 0.04;
        outPanelRef.current.style.opacity = outOpacity.toFixed(3);
        outPanelRef.current.style.transform = `scale(${outScale.toFixed(4)})`;
      }
      if (inPanelRef.current) {
        const inOpacity = 0.28 + eased * 0.72;
        const inScale = 0.96 + eased * 0.04;
        inPanelRef.current.style.opacity = inOpacity.toFixed(3);
        inPanelRef.current.style.transform = `scale(${inScale.toFixed(4)})`;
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
      className="vs-runway relative my-10"
      role="region"
      aria-label={`Horizontal scroll transition from ${currentTitle} to ${nextTitle}`}
    >
      <div className="vs-runway-sticky">
        {/* Ambient spotlight behind the gliding transition */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 bg-[radial-gradient(50rem_28rem_at_50%_50%,rgba(167,139,250,0.12),transparent_68%)]"
        />

        <div className="vs-runway-viewport relative w-full overflow-hidden">
          <div ref={trackRef} className="vs-runway-track">
            {/* Panel 1: Exiting chapter */}
            <div className="flex w-full shrink-0 items-center justify-center px-6 sm:px-10">
              <div
                ref={outPanelRef}
                className="mx-auto flex w-full max-w-4xl flex-col items-center text-center will-change-transform"
              >
                <p className="font-mono text-[11px] tracking-[0.24em] text-zinc-500 uppercase">
                  Chapter {currentEyebrow} Complete
                </p>
                <h2 className="font-display mt-3 text-5xl tracking-tight text-zinc-100 sm:text-7xl md:text-8xl">
                  {currentTitle}
                </h2>
                <p className="mt-4 max-w-xl text-sm leading-relaxed text-zinc-400 sm:text-base">
                  {currentTagline}
                </p>
                <div className="mt-8 flex items-center gap-3 font-mono text-[11px] tracking-[0.18em] text-[#b8a9f5] uppercase">
                  <span>Keep scrolling</span>
                  <span aria-hidden="true" className="text-base leading-none">
                    &rarr;
                  </span>
                  <span>{nextTitle}</span>
                </div>
              </div>
            </div>

            {/* Panel 2: Incoming chapter */}
            <div className="flex w-full shrink-0 items-center justify-center px-6 sm:px-10">
              <div
                ref={inPanelRef}
                className="mx-auto flex w-full max-w-4xl flex-col items-center text-center will-change-transform"
              >
                <p className="font-mono text-[11px] tracking-[0.24em] text-[#b8a9f5] uppercase">
                  Chapter {nextEyebrow}
                </p>
                <h2 className="font-display mt-3 bg-gradient-to-b from-white via-zinc-100 to-zinc-400 bg-clip-text text-5xl tracking-tight text-transparent sm:text-7xl md:text-8xl">
                  {nextTitle}
                </h2>
                <p className="mt-4 max-w-xl text-sm leading-relaxed text-zinc-300 sm:text-base">
                  {nextDescription}
                </p>

                <div className="mt-7 rounded-2xl border border-white/[0.08] bg-white/[0.03] px-6 py-4 backdrop-blur-sm">
                  <p className="font-mono text-3xl font-semibold tabular-nums tracking-tight text-white sm:text-4xl">
                    {nextStatValue}
                  </p>
                  <p className="mt-1 font-mono text-[10px] tracking-[0.16em] text-zinc-400 uppercase">
                    {nextStatLabel}
                  </p>
                </div>

                <div className="mt-5 flex flex-wrap justify-center gap-2">
                  {previewChips.map((chip) => (
                    <span
                      key={chip}
                      className="rounded-full border border-white/[0.09] bg-[#141418]/80 px-3 py-1 font-mono text-[10px] text-zinc-300"
                    >
                      {chip}
                    </span>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={() => onJump(nextTargetId)}
                  className="mt-7 inline-flex min-h-11 items-center gap-2 rounded-full bg-white px-6 text-xs font-semibold text-[#111114] transition-transform hover:scale-[1.02] hover:bg-zinc-200"
                >
                  <span>Enter {nextTitle}</span>
                  <span aria-hidden="true">&darr;</span>
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* Hairline scroll-scrubbed progress bar */}
        <div className="pointer-events-none absolute right-6 bottom-8 left-6 mx-auto flex max-w-md items-center gap-3">
          <span className="font-mono text-[10px] text-zinc-500">{currentEyebrow}</span>
          <div className="h-[2px] flex-1 overflow-hidden rounded-full bg-white/[0.12]">
            <div
              ref={progressRef}
              className="h-full w-full origin-left bg-gradient-to-r from-[#b8a9f5] to-white will-change-transform"
              style={{ transform: "scaleX(0)" }}
            />
          </div>
          <span className="font-mono text-[10px] text-zinc-200">{nextEyebrow}</span>
        </div>
      </div>
    </div>
  );
}
