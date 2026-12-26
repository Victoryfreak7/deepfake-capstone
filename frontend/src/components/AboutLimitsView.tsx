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
              <span className="font-mono text-zinc-400">02 · Model Release:</span> The current
              deployed release scores frame appearance and temporal residual motion (
              <span className="font-mono">|F_t − F_(t−1)|</span>) via ONNX Runtime CPU workers.
              Its model hash, preprocessing, threshold, and aggregation policy are published for
              reproducibility.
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
            48-Real-Video Domain Shift Limit
          </h3>
          <p className="mt-3 text-xs leading-relaxed text-zinc-300">
            Current published benchmarks were trained on the 400-video DFDC sample split with strict
            identity/source-video isolation (<span className="font-mono tabular-nums">281</span>{" "}
            train / <span className="font-mono tabular-nums">59</span> val /{" "}
            <span className="font-mono tabular-nums">60</span> test). Because only{" "}
            <strong className="text-zinc-100">48 real videos</strong> appear in that training split,
            unseen real camera pipelines—such as modern laptop webcams, studio lighting, or skin
            smoothing—can trigger elevated false-positive probabilities.
          </p>
          <p className="mt-2.5 text-xs leading-relaxed text-zinc-400">
            See the <strong className="text-zinc-200">Benchmarks</strong> tab for exact measured
            out-of-distribution webcam diagnostics and v1 (Haar) vs. v2 (YuNet) metrics.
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
              FF++ to Celeb-DF v2 zero-shot transfer remains pending external dataset access.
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
