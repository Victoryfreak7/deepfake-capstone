export function WaveDivider({ className = "" }: { className?: string }) {
  return (
    <div aria-hidden="true" className={`w-full overflow-hidden py-2 ${className}`}>
      <svg
        viewBox="0 0 1200 20"
        preserveAspectRatio="none"
        className="h-4 w-full text-[var(--bd)]"
        fill="none"
      >
        <path
          d="M0 10 Q 30 2, 60 10 T 120 10 T 180 10 T 240 10 T 300 10 T 360 10 T 420 10 T 480 10 T 540 10 T 600 10 T 660 10 T 720 10 T 780 10 T 840 10 T 900 10 T 960 10 T 1020 10 T 1080 10 T 1140 10 T 1200 10"
          stroke="currentColor"
          strokeWidth="1"
        />
      </svg>
    </div>
  );
}

export function ScrollWaveProgress({ progress }: { progress: number }) {
  const clamped = Math.max(0, Math.min(1, progress));
  return (
    <div aria-hidden="true" className="pointer-events-none relative h-[7px] w-full overflow-hidden">
      <svg
        viewBox="0 0 1200 10"
        preserveAspectRatio="none"
        className="absolute inset-0 h-full w-full opacity-20"
        fill="none"
      >
        <path
          d="M0 5 Q 15 1, 30 5 T 60 5 T 90 5 T 120 5 T 150 5 T 180 5 T 210 5 T 240 5 T 270 5 T 300 5 T 330 5 T 360 5 T 390 5 T 420 5 T 450 5 T 480 5 T 510 5 T 540 5 T 570 5 T 600 5 T 630 5 T 660 5 T 690 5 T 720 5 T 750 5 T 780 5 T 810 5 T 840 5 T 870 5 T 900 5 T 930 5 T 960 5 T 990 5 T 1020 5 T 1050 5 T 1080 5 T 1110 5 T 1140 5 T 1170 5 T 1200 5"
          stroke="var(--acc)"
          strokeWidth="1.25"
        />
      </svg>
      <div
        className="absolute inset-0 overflow-hidden will-change-transform"
        style={{ clipPath: `inset(0 ${((1 - clamped) * 100).toFixed(2)}% 0 0)` }}
      >
        <svg
          viewBox="0 0 1200 10"
          preserveAspectRatio="none"
          className="h-full w-full"
          fill="none"
        >
          <path
            d="M0 5 Q 15 1, 30 5 T 60 5 T 90 5 T 120 5 T 150 5 T 180 5 T 210 5 T 240 5 T 270 5 T 300 5 T 330 5 T 360 5 T 390 5 T 420 5 T 450 5 T 480 5 T 510 5 T 540 5 T 570 5 T 600 5 T 630 5 T 660 5 T 690 5 T 720 5 T 750 5 T 780 5 T 810 5 T 840 5 T 870 5 T 900 5 T 930 5 T 960 5 T 990 5 T 1020 5 T 1050 5 T 1080 5 T 1110 5 T 1140 5 T 1170 5 T 1200 5"
            stroke="var(--acc)"
            strokeWidth="1.6"
          />
        </svg>
      </div>
    </div>
  );
}
