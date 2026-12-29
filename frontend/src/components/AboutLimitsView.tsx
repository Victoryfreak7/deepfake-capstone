export default function AboutLimitsView() {
  return (
    <div className="space-y-6">
      <header className="space-y-1.5">
        <p className="font-mono text-[10px] tracking-[0.18em] text-[#b8a9f5] uppercase">
          Methodology &amp; Guardrails
        </p>
        <h2 className="font-display text-3xl text-zinc-100">About &amp; Screening Limits</h2>
        <p className="max-w-2xl text-sm leading-relaxed text-zinc-400">
          VeritasScan is a reproducible research screening workstation designed to evaluate and
          expose model failure under dataset shift. Its outputs provide statistical risk
          indicators—never forensic certainty or legal proof.
        </p>
      </header>

      <section
        aria-label="Statistical evidence disclaimer"
        className="rounded-xl border border-amber-400/25 bg-amber-400/[0.06] p-5"
      >
        <p className="font-mono text-[10px] tracking-[0.16em] text-amber-300 uppercase">
          Non-Proof Statement
        </p>
        <p className="mt-1.5 text-sm leading-relaxed text-zinc-200">
          Every probability, verdict badge (<em>Likely Manipulated</em>, <em>Uncertain</em>,{" "}
          <em>Likely Authentic</em>, <em>No Face Detected</em>), and timeline score represents
          statistical evidence from a trained neural classifier on finite datasets—not proof of
          authenticity or manipulation. Never rely on automated scores alone for legal, journalistic,
          employment, or disciplinary decisions.
        </p>
      </section>

      <div className="grid gap-4 md:grid-cols-2">
        <article className="rounded-xl border border-white/[0.08] bg-[#18181b] p-5">
          <p className="font-mono text-[10px] tracking-[0.16em] text-[#b8a9f5] uppercase">
            Current Runtime
          </p>
          <h3 className="font-display mt-1 text-xl text-zinc-100">
            Evidence-Driven Video Screening
          </h3>
          <ul className="mt-3 space-y-2 text-xs leading-relaxed text-zinc-300">
            <li>
              <span className="font-mono text-zinc-400">01 · Face Tracking:</span> Extracts
              overlapping 16-frame clips (<span className="font-mono">224×224</span>) with
              stabilized face crops; returns <span className="font-mono">no_face</span> explicitly
              when no analyzable face is detected.
            </li>
            <li>
              <span className="font-mono text-zinc-400">02 · Model Release:</span> The promoted{" "}
              <span className="font-mono">baseline-v3-ffpp-celebdf</span> release runs{" "}
              <strong>YuNet + EfficientNet-B0</strong> (frame-average FP32 ONNX) via CPU workers.
              Its SHA-256 hash, detector, threshold (<span className="font-mono">0.64</span>), and
              aggregation policy are published at{" "}
              <span className="font-mono">/v1/model-release</span>.
            </li>
            <li>
              <span className="font-mono text-zinc-400">03 · Grounded Explainer:</span> Summarizes
              only verified JSON clip timestamps and scores, falling back deterministically if any
              unverified claim or timestamp is detected.
            </li>
            <li>
              <span className="font-mono text-zinc-400">Research Finding:</span> The simpler
              EfficientNet-B0 baseline outperformed the dual-stream VTT in the reported ablations;
              the VTT is retained as an evaluated research direction, not presented as a superior
              architecture.
            </li>
          </ul>
        </article>

        <article className="rounded-xl border border-white/[0.08] bg-[#18181b] p-5">
          <p className="font-mono text-[10px] tracking-[0.16em] text-amber-300 uppercase">
            Training Data Caveat
          </p>
          <h3 className="font-display mt-1 text-xl text-zinc-100">
            Cross-Dataset &amp; Research License Limits
          </h3>
          <p className="mt-3 text-xs leading-relaxed text-zinc-300">
            The promoted model trained strictly on FaceForensics++ (<span className="font-mono">c23</span>,{" "}
            <span className="font-mono tabular-nums">720</span> real /{" "}
            <span className="font-mono tabular-nums">2,880</span> fake train videos). While FF++
            validation reached <strong className="text-zinc-100">0.9896 ROC-AUC</strong>, single-shot
            transfer to untouched Celeb-DF v2 dropped to{" "}
            <strong className="text-amber-200">0.7539 ROC-AUC</strong> (−0.2357): at the shipped{" "}
            <span className="font-mono">0.64</span> threshold, <strong>80 of 178 real videos (44.9%)</strong>{" "}
            were flagged as manipulated (26.40% even at the stricter <span className="font-mono">0.83</span>{" "}
            threshold). One self-recorded real night-time webcam clip also scored{" "}
            <span className="font-mono text-rose-200">0.968</span> (single example, not a rate).
          </p>
          <p className="mt-2.5 text-xs leading-relaxed text-zinc-400">
            FaceForensics++ and Celeb-DF v2 weights are for{" "}
            <strong className="text-zinc-200">non-commercial academic research only</strong>; commercial
            deployment requires replacing the weights with commercially licensed or consented data.
          </p>
        </article>
      </div>

      <section className="rounded-xl border border-white/[0.08] bg-[#18181b] p-5">
        <p className="font-mono text-[10px] tracking-[0.16em] text-zinc-400 uppercase">
          Operational Constraints &amp; Privacy
        </p>
        <div className="mt-3 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg border border-white/[0.06] bg-[#141416] p-3.5">
            <p className="font-mono text-[10px] tracking-wider text-zinc-400 uppercase">
              Visual Only
            </p>
            <p className="mt-1 text-xs leading-relaxed text-zinc-300">
              No audio track or voice-cloning inspection is performed.
            </p>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-[#141416] p-3.5">
            <p className="font-mono text-[10px] tracking-wider text-zinc-400 uppercase">
              Compression Shift
            </p>
            <p className="mt-1 text-xs leading-relaxed text-zinc-300">
              Heavy re-encoding (e.g., CRF 40) and low-resolution scaling degrade artifact cues and
              face detection.
            </p>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-[#141416] p-3.5">
            <p className="font-mono text-[10px] tracking-wider text-zinc-400 uppercase">
              Cross-Dataset
            </p>
            <p className="mt-1 text-xs leading-relaxed text-zinc-300">
              FF++ val 0.9896 &rarr; untouched Celeb-DF v2 0.7539 ROC-AUC (&minus;0.2357).
            </p>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-[#141416] p-3.5">
            <p className="font-mono text-[10px] tracking-wider text-zinc-400 uppercase">
              Data Hygiene
            </p>
            <p className="mt-1 text-xs leading-relaxed text-zinc-300">
              Explicit consent required; raw uploads expire automatically within 24h or on instant
              user deletion.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
