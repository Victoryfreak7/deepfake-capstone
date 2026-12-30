import { useState } from "react";

const PIPELINE_LAYERS = [
  {
    depth: "0.00 → 0.35",
    code: "01",
    name: "Ingest & C2PA",
    detail: "Private Vercel Blob PUT · magic-byte check · Content Credentials inspect · 24h TTL",
    metric: "100 MB MAX",
    tone: "var(--acc)",
  },
  {
    depth: "0.35 → 0.70",
    code: "02",
    name: "Face Detect & Route",
    detail: "YuNet face tracking for video clips · YuNet crop with full-image fallback for GenImage stills",
    metric: "2 MODELS",
    tone: "var(--ok)",
  },
  {
    depth: "0.70 → 1.00",
    code: "03",
    name: "Locked FP32 Score",
    detail: "SHA-256 verified ONNX Runtime · frozen validation thresholds (0.64 video · 0.52 image)",
    metric: "NEVER PROOF",
    tone: "var(--err)",
  },
];

const TICKER_ITEMS = [
  { meta: "VIDEO · FF++ → CELEB-DF V2", stat: "0.9896 → 0.7539" },
  { meta: "STILL IMAGE · VQDM + WUKONG", stat: "0.9975 → 0.8269" },
  { meta: "REAL CELEB-DF FPR @ 0.64", stat: "44.9% FPR" },
  { meta: "UNSEEN GENIMAGE RECALL", stat: "49.1% REC" },
  { meta: "LOW-LIGHT WEBCAM CLIP", stat: "0.968 FP" },
  { meta: "SINGLE-STREAM VS DUAL VTT", stat: "0.98 vs 0.93" },
];

export default function StrataSection() {
  const [paused, setPaused] = useState(false);

  return (
    <section aria-label="Screening pipeline strata and key failure figures" className="relative">
      <div className="mx-auto max-w-6xl px-4 py-16 sm:px-8 sm:py-24">
        <div className="grid items-center gap-10 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)_68px]">
          {/* Editorial alternating Syne + Instrument Serif headline */}
          <div className="cz-scroll-reveal select-none">
            <p className="font-mono text-[10px] font-semibold tracking-[0.22em] text-[var(--acc)] uppercase">
              Anatomy of a Screening
            </p>
            <h2 className="mt-4 leading-[0.94] tracking-tight text-[var(--fg)]">
              <span className="font-display block text-[clamp(1.85rem,6vw,4.9rem)] uppercase">
                LAYERS
              </span>
              <span className="font-serif-editorial italic block text-[clamp(2.1rem,6.4vw,5.2rem)] text-[var(--fg-soft)]">
                of a detector,
              </span>
              <span className="font-display block text-[clamp(1.85rem,6vw,4.9rem)] uppercase">
                READ FROM
              </span>
              <span className="font-serif-editorial italic block text-[clamp(2.1rem,6.4vw,5.2rem)] text-[var(--acc)]">
                the surface
              </span>
              <span className="font-display block text-[clamp(1.85rem,6vw,4.9rem)] uppercase">
                DOWN.
              </span>
            </h2>
          </div>

          {/* 3-stage sediment schematic */}
          <div className="space-y-4">
            <div className="space-y-1">
              <p className="font-mono text-[10px] font-semibold tracking-[0.18em] text-[var(--dim)] uppercase">
                Video + Still Image · Dual Pipeline
              </p>
              <p className="font-serif-editorial italic text-2xl text-[var(--fg)] sm:text-3xl">
                Then the score is audited against unseen data.
              </p>
              <p className="text-sm leading-relaxed text-[var(--dim)]">
                Both modalities share one lesson: in-domain ROC-AUC near 0.99 masks sharp drops
                under unseen generators and real-world lighting.
              </p>
            </div>

            <ol className="space-y-2.5 pt-2" aria-label="Three-layer screening pipeline">
              {PIPELINE_LAYERS.map((layer) => (
                <li
                  key={layer.code}
                  className="cz-card rounded-xl px-4 py-3.5"
                  style={{
                    borderColor: `color-mix(in srgb, ${layer.tone} 32%, var(--bd))`,
                  }}
                >
                  <div className="flex items-baseline justify-between gap-3">
                    <div className="flex items-baseline gap-2.5">
                      <span
                        className="font-mono text-[10px] font-semibold tracking-[0.14em]"
                        style={{ color: layer.tone }}
                      >
                        {layer.code}
                      </span>
                      <span className="font-mono text-xs font-semibold tracking-[0.06em] text-[var(--fg)] uppercase">
                        {layer.name}
                      </span>
                    </div>
                    <span className="font-mono text-[10px] tabular-nums text-[var(--dim)]">
                      {layer.metric}
                    </span>
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-[var(--dim)]">{layer.detail}</p>
                </li>
              ))}
            </ol>
          </div>

          {/* Vertical depth gauge (desktop) */}
          <div
            aria-hidden="true"
            className="hidden h-72 flex-col items-end justify-between border-r border-[var(--bd)] pr-3 font-mono text-[10px] tabular-nums text-[var(--dim)] lg:flex"
          >
            <div className="relative flex items-center gap-2">
              <span className="text-[var(--ok)]">0.99</span>
              <span className="h-2 w-2 rounded-full bg-[var(--ok)]" />
            </div>
            <div className="relative flex items-center gap-2">
              <span className="text-[var(--warn)]">0.75</span>
              <span className="h-2 w-2 rounded-full bg-[var(--warn)]" />
            </div>
            <div className="relative flex items-center gap-2">
              <span className="text-[var(--err)]">0.49</span>
              <span className="h-2 w-2 rounded-full bg-[var(--err)]" />
            </div>
          </div>
        </div>
      </div>

      {/* Marquee Ticker Band with accessible Pause / Play button (WCAG 2.2.2) */}
      <div className="relative">
        <div className="cz-marquee-viewport" aria-label="Key measured failure figures ticker">
          <div className={`cz-marquee-track ${paused ? "is-paused" : ""}`}>
            {[...TICKER_ITEMS, ...TICKER_ITEMS].map((item, idx) => (
              <div
                key={`${item.meta}-${idx}`}
                aria-hidden={idx >= TICKER_ITEMS.length ? true : undefined}
                className="flex shrink-0 items-baseline gap-4 pr-8"
              >
                <span className="font-mono text-[10px] font-semibold tracking-[0.14em] text-[var(--dim)] uppercase">
                  {item.meta}
                </span>
                <span className="font-serif-editorial italic text-[clamp(2.2rem,5vw,4.25rem)] leading-none text-[var(--acc)]">
                  {item.stat}
                </span>
                <span aria-hidden="true" className="pl-2 font-mono text-xs text-[var(--bd-strong)]">
                  /
                </span>
              </div>
            ))}
          </div>
        </div>
        <button
          type="button"
          onClick={() => setPaused((p) => !p)}
          className="cz-pill absolute right-4 bottom-2 z-10 inline-flex h-7 items-center px-3 font-mono text-[10px] font-semibold tracking-[0.1em] text-[var(--fg-soft)] uppercase"
        >
          {paused ? "Play ticker" : "Pause ticker"}
        </button>
      </div>
    </section>
  );
}
