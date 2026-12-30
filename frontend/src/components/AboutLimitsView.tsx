import { WaveDivider } from "./WaveDivider";

const SPEC_ROWS = [
  { label: "MODALITIES", value: "VIDEO (.MP4/.MOV/.WEBM) + STILL IMAGE (.JPG/.PNG/.WEBP)" },
  { label: "VIDEO RELEASE", value: "baseline-v3-ffpp-celebdf · 0.64 THR (VAL-F1)" },
  { label: "VIDEO ARTIFACT", value: "baseline_v3_ffpp.onnx · 15.29 MB FP32" },
  { label: "IMAGE RELEASE", value: "image-v1-140k-genimage-b0 · 0.52 THR (VAL-F1)" },
  { label: "IMAGE ARTIFACT", value: "image_baseline_v1.onnx · 15.27 MB FP32" },
  { label: "FACE DETECTOR", value: "YuNet 2023mar · FULL-IMAGE FALLBACK (STILLS)" },
  { label: "CELEB-DF V2 (SEALED)", value: "0.7539 AUC · 44.9% FPR (80/178 REAL)" },
  { label: "GENIMAGE UNSEEN", value: "0.8269 AUC · 49.1% REC (VQDM + WUKONG)" },
  { label: "LOW-LIGHT WEBCAM", value: "0.968 FP (SINGLE REAL CLIP, NOT A RATE)" },
  { label: "RETENTION", value: "24H AUTO-EXPIRE · INSTANT USER DELETE" },
  { label: "LICENSES", value: "FF++ / CELEB-DF: NON-COMMERCIAL RESEARCH ONLY" },
  { label: "TYPOGRAPHY", value: "SYNE · INSTRUMENT SERIF · SCHIBSTED GROTESK · JETBRAINS MONO" },
];

export default function AboutLimitsView() {
  return (
    <div className="space-y-10">
      <header className="space-y-3">
        <p className="font-mono text-[10px] font-semibold tracking-[0.22em] text-[var(--acc)] uppercase">
          Chapter 03 · Methodology, Guardrails &amp; Colophon
        </p>
        <h2 className="leading-[0.95] text-[var(--fg)]">
          <span className="font-display text-[clamp(1.85rem,6vw,4.8rem)] uppercase">LIMITS</span>{" "}
          <span className="font-serif-editorial italic text-[clamp(2.1rem,6.4vw,5.2rem)] text-[var(--acc)]">
            &amp; colophon.
          </span>
        </h2>
        <p className="max-w-2xl text-sm leading-relaxed text-[var(--dim)] sm:text-base">
          VeritasScan is a reproducible screening lab built to expose model failure under dataset
          shift. Every score is a statistical risk signal—never forensic certainty or legal proof.
        </p>
      </header>

      <section
        aria-label="Statistical evidence disclaimer"
        className="cz-card rounded-2xl p-5 sm:p-6"
        style={{
          borderColor: "var(--warn-bd)",
          background: "color-mix(in srgb, var(--warn) 6%, var(--card))",
        }}
      >
        <p className="font-mono text-[10px] font-semibold tracking-[0.18em] text-[var(--warn)] uppercase">
          Non-Proof Statement
        </p>
        <p className="mt-2 text-sm leading-relaxed text-[var(--fg-soft)]">
          Every probability, verdict badge (<em>Likely Manipulated</em>, <em>Uncertain</em>,{" "}
          <em>Likely Authentic</em>, <em>No Face Detected</em>), and timeline score reflects
          statistical patterns from finite research datasets—never proof of authenticity or
          manipulation. Never rely on automated scores alone for legal, journalistic, employment,
          or disciplinary decisions.
        </p>
      </section>

      <div className="grid gap-5 md:grid-cols-2">
        <article className="cz-card rounded-2xl p-6">
          <p className="font-mono text-[10px] font-semibold tracking-[0.18em] text-[var(--acc)] uppercase">
            Video Runtime · baseline-v3-ffpp-celebdf
          </p>
          <h3 className="font-serif-editorial italic mt-1 text-3xl text-[var(--fg)]">
            FF++ c23 &rarr; Sealed Celeb-DF v2
          </h3>
          <ul className="mt-4 space-y-2.5 text-xs leading-relaxed text-[var(--fg-soft)]">
            <li>
              <span className="font-mono text-[var(--dim)]">01 · Clips:</span> Overlapping 16-frame
              sequences (<span className="font-mono">224×224</span>) with YuNet face tracking;
              returns <span className="font-mono">no_face</span> explicitly when no analyzable face
              is found.
            </li>
            <li>
              <span className="font-mono text-[var(--dim)]">02 · Model:</span>{" "}
              <strong>YuNet + EfficientNet-B0</strong> frame-average FP32 ONNX (threshold{" "}
              <span className="font-mono tabular-nums">0.64</span>, SHA-256 verified at{" "}
              <span className="font-mono">/v1/model-release</span>). Outperformed dual-stream VTT
              (<span className="font-mono tabular-nums">0.9844</span> vs{" "}
              <span className="font-mono tabular-nums">0.9332</span> test AUC).
            </li>
            <li>
              <span className="font-mono text-[var(--dim)]">03 · Drop:</span> FF++ val{" "}
              <strong className="text-[var(--ok)]">0.9896</strong> &rarr; untouched Celeb-DF v2{" "}
              <strong className="text-[var(--warn)]">0.7539</strong> (&minus;0.2357). At{" "}
              <span className="font-mono">0.64</span>, <strong>80/178 real videos (44.9%)</strong>{" "}
              were flagged; one real low-light webcam clip scored{" "}
              <strong className="text-[var(--err)]">0.968</strong>.
            </li>
          </ul>
        </article>

        <article className="cz-card rounded-2xl p-6">
          <p className="font-mono text-[10px] font-semibold tracking-[0.18em] text-[var(--acc)] uppercase">
            Still-Image Runtime · image-v1-140k-genimage-b0
          </p>
          <h3 className="font-serif-editorial italic mt-1 text-3xl text-[var(--fg)]">
            140k + GenImage &rarr; VQDM &amp; Wukong
          </h3>
          <ul className="mt-4 space-y-2.5 text-xs leading-relaxed text-[var(--fg-soft)]">
            <li>
              <span className="font-mono text-[var(--dim)]">01 · Routing:</span> Still uploads (
              <span className="font-mono">.jpg/.jpeg/.png/.webp</span>) bypass the video model and
              load the dedicated single-frame ONNX graph.
            </li>
            <li>
              <span className="font-mono text-[var(--dim)]">02 · Crop Mode:</span> YuNet crops
              around faces when detected; non-face scenes fall back cleanly to{" "}
              <span className="font-mono">full_image</span> resize (<span className="font-mono">224×224</span>).
            </li>
            <li>
              <span className="font-mono text-[var(--dim)]">03 · Drop:</span> In-domain test{" "}
              <strong className="text-[var(--ok)]">0.9975</strong> (recall{" "}
              <span className="font-mono tabular-nums">97.4%</span>) &rarr; unseen{" "}
              <span className="font-mono">VQDM + Wukong</span>{" "}
              <strong className="text-[var(--warn)]">0.8269</strong> (&minus;0.1706, recall{" "}
              <strong className="text-[var(--err)]">49.1%</strong>, 509/1000 missed fakes).
            </li>
          </ul>
        </article>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {[
          {
            title: "Visual Only",
            body: "No audio track or voice-cloning inspection is performed.",
          },
          {
            title: "Compression Shift",
            body: "Heavy re-encoding (CRF 40) and low-resolution scaling erase artifact cues.",
          },
          {
            title: "Sealed Benchmarks",
            body: "Celeb-DF v2 stays sealed; tuning against it would contaminate the drop.",
          },
          {
            title: "Data Hygiene",
            body: "Explicit consent required; uploads expire within 24h or on instant delete.",
          },
        ].map((item) => (
          <div key={item.title} className="cz-inset rounded-xl p-4">
            <p className="font-mono text-[10px] font-semibold tracking-[0.14em] text-[var(--fg)] uppercase">
              {item.title}
            </p>
            <p className="mt-1.5 text-xs leading-relaxed text-[var(--dim)]">{item.body}</p>
          </div>
        ))}
      </div>

      <WaveDivider />

      {/* Colophon specification block matching reference */}
      <section aria-label="Technical colophon specifications" className="pt-2">
        <p className="font-display text-[clamp(2.8rem,9vw,6.8rem)] leading-[0.88] text-[var(--fg)] uppercase">
          2 <span className="font-serif-editorial italic font-normal text-[var(--acc)]">models</span>
        </p>
        <p className="mt-3 max-w-xl text-sm leading-relaxed text-[var(--dim)]">
          Everything deployed is open-source, SHA-256 locked, and traceable to saved JSON artifacts.
        </p>

        <dl className="mt-8 max-w-3xl border-t border-[var(--bd)] font-mono text-[11px] tabular-nums">
          {SPEC_ROWS.map((row) => (
            <div key={row.label} className="cz-spec-row">
              <dt className="tracking-[0.14em] text-[var(--dim)] uppercase">{row.label}</dt>
              <dd className="font-semibold text-[var(--fg)] sm:text-right">{row.value}</dd>
            </div>
          ))}
        </dl>
      </section>
    </div>
  );
}
