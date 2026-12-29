import { useCallback, useEffect, useRef } from "react";

interface ChapterBridgeProps {
  currentEyebrow: string;
  currentTitle: string;
  nextEyebrow: string;
  nextTitle: string;
  nextDescription: string;
  nextTargetId: string;
  previewChips: string[];
  onJump: (targetId: string) => void;
}

export default function ChapterBridge({
  currentEyebrow,
  currentTitle,
  nextEyebrow,
  nextTitle,
  nextDescription,
  nextTargetId,
  previewChips,
  onJump,
}: ChapterBridgeProps) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const nextSlideRef = useRef<HTMLDivElement | null>(null);
  const jumpedRef = useRef(false);

  const jumpToNext = useCallback(() => {
    onJump(nextTargetId);
    // Reset track back to slide 1 quietly after moving vertically so re-scrolling feels fresh.
    window.setTimeout(() => {
      trackRef.current?.scrollTo({ left: 0, behavior: "auto" });
      jumpedRef.current = false;
    }, 650);
  }, [nextTargetId, onJump]);

  useEffect(() => {
    const track = trackRef.current;
    const nextSlide = nextSlideRef.current;
    if (!track || !nextSlide) return;

    // Auto-advance vertically once the user intentionally scrolls almost all the way across to the next tab slide.
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.intersectionRatio >= 0.85 && !jumpedRef.current) {
            jumpedRef.current = true;
            jumpToNext();
          } else if (entry.intersectionRatio < 0.25) {
            jumpedRef.current = false;
          }
        }
      },
      { root: track, threshold: [0.25, 0.85] },
    );
    observer.observe(nextSlide);
    return () => observer.disconnect();
  }, [jumpToNext]);

  const handleSlideNext = () => {
    const track = trackRef.current;
    const nextSlide = nextSlideRef.current;
    if (track && nextSlide) {
      track.scrollTo({ left: nextSlide.offsetLeft, behavior: "smooth" });
    } else {
      jumpToNext();
    }
  };

  return (
    <div
      className="my-12 border-y border-white/[0.08] py-5 sm:my-14 sm:py-6"
      role="region"
      aria-label={`Horizontal transition from ${currentTitle} to ${nextTitle}`}
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <span className="font-mono tracking-[0.16em] text-zinc-500 uppercase">
          {currentEyebrow} {currentTitle} complete &middot; Scroll sideways for next chapter
        </span>
        <span className="font-mono text-[#b8a9f5]">
          {nextEyebrow} {nextTitle} &rarr;
        </span>
      </div>

      <div
        ref={trackRef}
        tabIndex={0}
        aria-label={`Swipe or scroll horizontally to enter ${nextTitle}`}
        className="vs-chapter-track"
      >
        {/* Slide 1: End of current section + horizontal cue */}
        <div className="vs-chapter-slide vs-card flex min-h-[124px] flex-col justify-between gap-4 rounded-2xl p-5 sm:flex-row sm:items-center sm:p-6">
          <div className="min-w-0 space-y-2">
            <p className="font-mono text-[10px] tracking-[0.18em] text-[#b8a9f5] uppercase">
              Up Next &middot; {nextEyebrow}
            </p>
            <h3 className="font-display text-2xl text-zinc-100 sm:text-3xl">{nextTitle}</h3>
            <div className="flex flex-wrap gap-1.5">
              {previewChips.map((chip) => (
                <span
                  key={chip}
                  className="rounded-full border border-white/[0.09] bg-[#141418]/80 px-2.5 py-0.5 font-mono text-[10px] text-zinc-300"
                >
                  {chip}
                </span>
              ))}
            </div>
          </div>

          <button
            type="button"
            onClick={handleSlideNext}
            className="inline-flex min-h-11 shrink-0 items-center justify-center gap-2 rounded-xl border border-[#b8a9f5]/40 bg-[#a78bfa]/16 px-4 text-xs font-semibold text-[#ede8ff] transition-all hover:border-[#b8a9f5]/70 hover:bg-[#a78bfa]/24"
          >
            <span>Next: {nextTitle}</span>
            <span aria-hidden="true" className="text-sm leading-none">
              &rarr;
            </span>
          </button>
        </div>

        {/* Slide 2: Next chapter landing card (snapping here auto-scrolls vertically into it) */}
        <div
          ref={nextSlideRef}
          className="vs-chapter-slide vs-card-featured flex min-h-[124px] flex-col justify-between gap-4 rounded-2xl p-5 sm:flex-row sm:items-center sm:p-6"
        >
          <div className="min-w-0 space-y-1.5">
            <p className="font-mono text-[10px] tracking-[0.18em] text-emerald-300 uppercase">
              Entering {nextEyebrow}
            </p>
            <h3 className="font-display text-2xl text-zinc-50 sm:text-3xl">{nextTitle}</h3>
            <p className="max-w-xl text-xs leading-relaxed text-zinc-300">{nextDescription}</p>
          </div>

          <button
            type="button"
            onClick={jumpToNext}
            className="inline-flex min-h-11 shrink-0 items-center justify-center gap-2 rounded-xl bg-[#b8a9f5] px-4 text-xs font-semibold text-[#141416] transition-colors hover:bg-[#cbbfff]"
          >
            <span>Continue down</span>
            <span aria-hidden="true" className="text-sm leading-none">
              &darr;
            </span>
          </button>
        </div>
      </div>
    </div>
  );
}
