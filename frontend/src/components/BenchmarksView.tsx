import { useCallback, useEffect, useState } from "react";
import { fetchBenchmarks } from "../api";
import type {
  BenchmarksResponse,
  MeanStdMetric,
  OnnxBenchmarkReport,
  RunBenchmarkResult,
} from "../types";

function fmt(value: number | null | undefined, digits = 4): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return value.toFixed(digits);
}

function fmtMeanStd(metric: MeanStdMetric | undefined, digits = 4): string {
  if (!metric || typeof metric.mean !== "number") return "—";
  return `${metric.mean.toFixed(digits)} ± ${metric.std.toFixed(digits)}`;
}

function fmtPct(value: number | null | undefined, digits = 1): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

function renderRunRow(
  label: string,
  detector: string,
  run: RunBenchmarkResult | null,
) {
  return (
    <tr key={label} className="border-t border-white/[0.06]">
      <td className="py-3 pr-4 text-xs font-medium text-zinc-100">{label}</td>
      <td className="py-3 pr-4 font-mono text-[11px] text-zinc-400">{detector}</td>
      {run ? (
        <>
          <td className="py-3 pr-4 font-mono text-xs tabular-nums text-zinc-200">
            {fmt(run.val_metrics.roc_auc)}
          </td>
          <td className="py-3 pr-4 font-mono text-xs font-semibold tabular-nums text-[#d4cbff]">
            {fmt(run.test_metrics.roc_auc)}
          </td>
          <td className="py-3 pr-4 font-mono text-xs tabular-nums text-zinc-200">
            {fmt(run.test_metrics.f1)}
          </td>
          <td className="py-3 pr-4 font-mono text-xs tabular-nums text-zinc-200">
            {fmt(run.test_metrics.specificity)}
          </td>
          <td className="py-3 pr-4 font-mono text-xs tabular-nums text-zinc-200">
            {fmt(run.test_metrics.ece)}
          </td>
          <td className="py-3 pr-4 font-mono text-xs tabular-nums text-zinc-400">
            {fmt(run.threshold, 2)}
          </td>
          <td className="py-3 font-mono text-xs tabular-nums text-zinc-300">
            {run.val_no_face_count ?? 0} / {run.test_no_face_count ?? 0}
          </td>
        </>
      ) : (
        <td colSpan={7} className="py-3 font-mono text-xs text-zinc-500">
          Artifact not generated
        </td>
      )}
    </tr>
  );
}

function OnnxSectionCard({
  title,
  subtitle,
  report,
}: {
  title: string;
  subtitle: string;
  report: OnnxBenchmarkReport | null;
}) {
  if (!report) {
    return (
      <div className="rounded-xl border border-white/[0.08] bg-[#18181b] p-5">
        <div className="flex items-center justify-between gap-2">
          <div>
            <p className="font-mono text-[10px] tracking-[0.16em] text-zinc-500 uppercase">
              {subtitle}
            </p>
            <h4 className="font-display mt-0.5 text-lg text-zinc-200">{title}</h4>
          </div>
          <span className="rounded border border-white/[0.08] bg-[#141416] px-2.5 py-1 font-mono text-[10px] tracking-wider text-zinc-400 uppercase">
            Pending Artifact
          </span>
        </div>
        <p className="mt-3 text-xs text-zinc-400">
          No ONNX benchmark JSON recorded for this pipeline version yet.
        </p>
      </div>
    );
  }

  const fp32Profiles = report.fp32_benchmark?.profiles ?? {};
  const int8Profiles = report.int8_benchmark?.profiles ?? {};
  const profileKeys = Array.from(
    new Set([...Object.keys(fp32Profiles), ...Object.keys(int8Profiles)]),
  );
  const peakRss =
    report.fp32_benchmark?.peak_rss_mb ?? report.int8_benchmark?.peak_rss_mb ?? null;

  return (
    <div className="rounded-xl border border-white/[0.08] bg-[#18181b] p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="font-mono text-[10px] tracking-[0.16em] text-[#b8a9f5] uppercase">
            {subtitle}
          </p>
          <h4 className="font-display mt-0.5 text-lg text-zinc-100">{title}</h4>
          {report.hardware && (
            <p className="mt-0.5 font-mono text-[11px] text-zinc-400">{report.hardware}</p>
          )}
        </div>
        {typeof report.parity_passed === "boolean" && (
          <span
            className={`rounded border px-2.5 py-1 font-mono text-[10px] tracking-wider uppercase ${
              report.parity_passed
                ? "border-emerald-400/25 bg-emerald-400/12 text-emerald-200"
                : "border-rose-400/25 bg-rose-400/12 text-rose-200"
            }`}
          >
            {report.parity_passed ? "Parity Verified" : "Parity Failed"}
          </span>
        )}
      </div>

      <div className="mt-4 grid gap-3 sm:grid-cols-3">
        <div className="rounded-lg border border-white/[0.06] bg-[#141416] p-3">
          <p className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
            FP32 Weight Size
          </p>
          <p className="mt-1 font-mono text-base font-semibold tabular-nums text-zinc-100">
            {typeof report.fp32_size_mb === "number"
              ? `${report.fp32_size_mb.toFixed(2)} MB`
              : "—"}
          </p>
        </div>
        <div className="rounded-lg border border-white/[0.06] bg-[#141416] p-3">
          <p className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
            INT8 Quantized Size
          </p>
          <p className="mt-1 font-mono text-base font-semibold tabular-nums text-zinc-100">
            {typeof report.int8_size_mb === "number"
              ? `${report.int8_size_mb.toFixed(2)} MB`
              : "—"}
          </p>
        </div>
        <div className="rounded-lg border border-white/[0.06] bg-[#141416] p-3">
          <p className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
            Max Abs Parity Diff
          </p>
          <p className="mt-1 font-mono text-sm font-semibold tabular-nums text-zinc-100">
            {typeof report.parity_max_abs_diff === "number"
              ? report.parity_max_abs_diff.toExponential(2)
              : "—"}
          </p>
        </div>
      </div>

      {profileKeys.length > 0 && (
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left">
            <thead>
              <tr className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                <th className="pb-2 pr-4 font-medium">Profile</th>
                <th className="pb-2 pr-4 font-medium">Clips</th>
                <th className="pb-2 pr-4 font-medium">FP32 p50 / p95 (ms)</th>
                <th className="pb-2 font-medium">INT8 p50 / p95 (ms)</th>
              </tr>
            </thead>
            <tbody>
              {profileKeys.map((key) => {
                const fp = fp32Profiles[key];
                const q8 = int8Profiles[key];
                const clips = fp?.batch_clips ?? q8?.batch_clips;
                return (
                  <tr key={key} className="border-t border-white/[0.06]">
                    <td className="py-2.5 pr-4 font-mono text-xs text-zinc-200">{key}</td>
                    <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-zinc-400">
                      {clips ?? "—"}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-zinc-200">
                      {fp ? `${fp.p50_ms.toFixed(1)} / ${fp.p95_ms.toFixed(1)}` : "—"}
                    </td>
                    <td className="py-2.5 font-mono text-xs tabular-nums text-zinc-200">
                      {q8 ? `${q8.p50_ms.toFixed(1)} / ${q8.p95_ms.toFixed(1)}` : "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {peakRss !== null && (
        <p className="mt-2 font-mono text-[11px] tabular-nums text-zinc-500">
          Peak RSS: {peakRss.toFixed(2)} MB
        </p>
      )}

      {report.auc_comparison && Object.keys(report.auc_comparison).length > 0 && (
        <div className="mt-3 rounded-lg border border-white/[0.06] bg-[#141416] p-3 font-mono text-[11px] text-zinc-300">
          <span className="text-zinc-500 uppercase">AUC Parity Check: </span>
          {Object.entries(report.auc_comparison)
            .map(([k, v]) => {
              if (typeof v === "number") return `${k}=${v.toFixed(4)}`;
              if (v !== null && typeof v === "object") return `${k}=${JSON.stringify(v)}`;
              return `${k}=${String(v)}`;
            })
            .join(" · ")}
        </div>
      )}
    </div>
  );
}

export default function BenchmarksView() {
  const [data, setData] = useState<BenchmarksResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback((signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    fetchBenchmarks(signal)
      .then((res) => {
        if (!signal?.aborted) {
          setData(res);
        }
      })
      .catch((err) => {
        if (!signal?.aborted) {
          setError(err instanceof Error ? err.message : "Failed to load benchmarks.");
        }
      })
      .finally(() => {
        if (!signal?.aborted) {
          setLoading(false);
        }
      });
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    load(controller.signal);
    return () => controller.abort();
  }, [load]);

  if (loading && !data) {
    return (
      <div
        aria-busy="true"
        className="rounded-xl border border-white/[0.08] bg-[#18181b] p-8 text-center text-sm text-zinc-400"
      >
        Loading live benchmark artifacts from <span className="font-mono">/v1/benchmarks</span>…
      </div>
    );
  }

  if (error && !data) {
    return (
      <div
        role="alert"
        className="space-y-3 rounded-xl border border-rose-400/25 bg-rose-400/[0.06] p-6"
      >
        <p className="font-mono text-[10px] tracking-[0.16em] text-rose-300 uppercase">
          Benchmarks Unavailable
        </p>
        <p className="text-sm text-rose-200">{error}</p>
        <button
          type="button"
          onClick={() => load()}
          className="min-h-10 rounded-lg border border-white/[0.12] bg-[#18181b] px-4 text-xs font-medium text-zinc-100 hover:bg-[#222227]"
        >
          Retry
        </button>
      </div>
    );
  }

  if (!data) return null;

  const { v1, v2, ood_webcam_check: ood } = data;
  const ablationModes = v1.ablation
    ? Object.entries(v1.ablation.summary)
    : [];

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1.5">
          <p className="font-mono text-[10px] tracking-[0.18em] text-[#b8a9f5] uppercase">
            Live Evaluation Artifacts · GET /v1/benchmarks
          </p>
          <h2 className="font-display text-3xl text-zinc-100">Model Benchmarks &amp; Diagnostics</h2>
          <p className="max-w-2xl text-sm leading-relaxed text-zinc-400">
            All metrics below are loaded directly from saved evaluation JSON reports. Missing
            artifacts render as pending rather than estimated values.
          </p>
        </div>
        <button
          type="button"
          disabled={loading}
          onClick={() => load()}
          className="min-h-10 rounded-lg border border-white/[0.1] bg-[#18181b] px-3.5 font-mono text-xs text-zinc-200 hover:border-white/[0.18] hover:bg-[#202025] disabled:opacity-60"
        >
          {loading ? "Refreshing…" : "Refresh Metrics"}
        </button>
      </header>

      {/* Cross-dataset pending banner */}
      {v1.cross_dataset === null ? (
        <section
          aria-label="Cross-dataset generalization status"
          className="rounded-xl border border-amber-400/25 bg-amber-400/[0.06] px-5 py-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="font-mono text-[10px] tracking-[0.16em] text-amber-300 uppercase">
              Cross-Dataset Generalization · Pending External Access
            </p>
            <span className="rounded border border-amber-400/25 bg-amber-400/12 px-2 py-0.5 font-mono text-[10px] text-amber-200 uppercase">
              Pending
            </span>
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-zinc-300">
            Zero-shot FaceForensics++ &rarr; Celeb-DF v2 transfer evaluation (
            <span className="font-mono">cross_dataset.json</span>) is not yet available and awaits
            official dataset access.
          </p>
        </section>
      ) : (
        <section
          aria-label="Cross-dataset generalization results"
          className="rounded-xl border border-white/[0.08] bg-[#18181b] p-5"
        >
          <p className="font-mono text-[10px] tracking-[0.16em] text-[#b8a9f5] uppercase">
            Cross-Dataset Generalization
          </p>
          <pre className="mt-2 overflow-x-auto rounded-lg bg-[#141416] p-3 font-mono text-xs text-zinc-300">
            {JSON.stringify(v1.cross_dataset, null, 2)}
          </pre>
        </section>
      )}

      {/* v1 (Haar) vs v2 (YuNet) comparison table */}
      <section
        aria-labelledby="v1-v2-heading"
        className="rounded-xl border border-white/[0.08] bg-[#18181b] p-5"
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="font-mono text-[10px] tracking-[0.16em] text-[#b8a9f5] uppercase">
              Detector &amp; Backbone Comparison
            </p>
            <h3 id="v1-v2-heading" className="font-display mt-0.5 text-xl text-zinc-100">
              v1 (Haar) vs. v2 (YuNet) on DFDC Sample Split
            </h3>
          </div>
          <span className="rounded border border-white/[0.08] bg-[#141416] px-2.5 py-1 font-mono text-[10px] text-zinc-400">
            Val / Test No-Face Coverage
          </span>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[680px] text-left">
            <thead>
              <tr className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                <th className="pb-2.5 pr-4 font-medium">Run</th>
                <th className="pb-2.5 pr-4 font-medium">Detector</th>
                <th className="pb-2.5 pr-4 font-medium">Val AUC</th>
                <th className="pb-2.5 pr-4 font-medium">Test AUC</th>
                <th className="pb-2.5 pr-4 font-medium">Test F1</th>
                <th className="pb-2.5 pr-4 font-medium">Spec</th>
                <th className="pb-2.5 pr-4 font-medium">ECE</th>
                <th className="pb-2.5 pr-4 font-medium">Thr</th>
                <th className="pb-2.5 font-medium">No-Face (V/T)</th>
              </tr>
            </thead>
            <tbody>
              {renderRunRow("v1 Baseline (EfficientNet-B0)", "haar", v1.baseline)}
              {renderRunRow("v2 Baseline (EfficientNet-B0)", "yunet", v2.baseline)}
              {renderRunRow(
                "v2 VTT Appearance-Only (seed 42)",
                "yunet",
                v2.vtt_appearance_only_seed42,
              )}
              {renderRunRow("v2 VTT Fused (seed 42)", "yunet", v2.vtt_fused_seed42)}
            </tbody>
          </table>
        </div>
      </section>

      {/* v1 3-seed ablations & Calibration side by side */}
      <div className="grid gap-6 xl:grid-cols-12">
        <section
          aria-labelledby="ablation-heading"
          className="rounded-xl border border-white/[0.08] bg-[#18181b] p-5 xl:col-span-7"
        >
          <p className="font-mono text-[10px] tracking-[0.16em] text-[#b8a9f5] uppercase">
            v1 Multi-Seed Ablation (Haar · ViT-Tiny)
          </p>
          <h3 id="ablation-heading" className="font-display mt-0.5 text-xl text-zinc-100">
            3-Seed Stream Ablation Summary
          </h3>

          {v1.ablation ? (
            <>
              <div className="mt-4 overflow-x-auto">
                <table className="w-full min-w-[520px] text-left">
                  <thead>
                    <tr className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                      <th className="pb-2 pr-3 font-medium">Mode</th>
                      <th className="pb-2 pr-3 font-medium">ROC-AUC</th>
                      <th className="pb-2 pr-3 font-medium">F1</th>
                      <th className="pb-2 pr-3 font-medium">Spec</th>
                      <th className="pb-2 pr-3 font-medium">ECE</th>
                      <th className="pb-2 font-medium">n</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ablationModes.map(([mode, stats]) => (
                      <tr key={mode} className="border-t border-white/[0.06]">
                        <td className="py-2.5 pr-3 font-mono text-xs text-zinc-100">{mode}</td>
                        <td className="py-2.5 pr-3 font-mono text-xs tabular-nums text-zinc-200">
                          {fmtMeanStd(stats.roc_auc)}
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-xs tabular-nums text-zinc-200">
                          {fmtMeanStd(stats.f1)}
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-xs tabular-nums text-zinc-300">
                          {fmtMeanStd(stats.specificity)}
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-xs tabular-nums text-zinc-300">
                          {fmtMeanStd(stats.ece)}
                        </td>
                        <td className="py-2.5 font-mono text-xs tabular-nums text-zinc-400">
                          {stats.roc_auc?.n ?? "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p
                className={`mt-3 rounded-lg border px-3 py-2 text-xs ${
                  v1.ablation.fusion_beats_appearance_only
                    ? "border-emerald-400/25 bg-emerald-400/[0.07] text-emerald-200"
                    : "border-amber-400/25 bg-amber-400/[0.07] text-amber-200"
                }`}
              >
                {v1.ablation.fusion_beats_appearance_only
                  ? `Fused mode outperformed appearance_only (delta ROC-AUC: +${v1.ablation.delta_roc_auc_fused_vs_appearance.toFixed(4)}).`
                  : `Honest negative finding: Fused VTT did NOT beat appearance_only across 3 seeds (delta ROC-AUC: ${v1.ablation.delta_roc_auc_fused_vs_appearance.toFixed(4)}), and motion_only collapsed toward majority-class predictions.`}
              </p>
            </>
          ) : (
            <p className="mt-3 text-xs text-zinc-500">Ablation artifact not available.</p>
          )}
        </section>

        <section
          aria-labelledby="calibration-heading"
          className="rounded-xl border border-white/[0.08] bg-[#18181b] p-5 xl:col-span-5"
        >
          <p className="font-mono text-[10px] tracking-[0.16em] text-[#b8a9f5] uppercase">
            Post-Hoc Temperature Scaling
          </p>
          <h3 id="calibration-heading" className="font-display mt-0.5 text-xl text-zinc-100">
            Calibration &amp; Threshold Shift
          </h3>

          {v1.calibration ? (
            <div className="mt-4 space-y-3">
              <div className="grid grid-cols-2 gap-2.5">
                <div className="rounded-lg border border-white/[0.06] bg-[#141416] p-3">
                  <p className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                    Temperature (Val-Fit)
                  </p>
                  <p className="mt-1 font-mono text-base font-semibold tabular-nums text-zinc-100">
                    {v1.calibration.temperature.toFixed(4)}
                  </p>
                </div>
                <div className="rounded-lg border border-white/[0.06] bg-[#141416] p-3">
                  <p className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                    Threshold Shift
                  </p>
                  <p className="mt-1 font-mono text-base font-semibold tabular-nums text-zinc-100">
                    {v1.calibration.threshold_unscaled.toFixed(2)} &rarr;{" "}
                    {v1.calibration.threshold.toFixed(2)}
                  </p>
                </div>
              </div>

              <div className="rounded-lg border border-white/[0.06] bg-[#141416] p-3 font-mono text-xs tabular-nums">
                <div className="flex justify-between py-1 text-zinc-300">
                  <span className="text-zinc-400">Test ECE (Before &rarr; After)</span>
                  <span>
                    {v1.calibration.test_ece_before.toFixed(4)} &rarr;{" "}
                    <strong className="text-amber-200">
                      {v1.calibration.test_ece_after.toFixed(4)}
                    </strong>
                  </span>
                </div>
                <div className="flex justify-between border-t border-white/[0.06] py-1 text-zinc-300">
                  <span className="text-zinc-400">Specificity (Before &rarr; After)</span>
                  <span>
                    {fmt(v1.calibration.test_metrics_before_scaling.specificity)} &rarr;{" "}
                    {fmt(v1.calibration.test_metrics_after_scaling.specificity)}
                  </span>
                </div>
                <div className="flex justify-between border-t border-white/[0.06] py-1 text-zinc-300">
                  <span className="text-zinc-400">Accuracy (Before &rarr; After)</span>
                  <span>
                    {fmt(v1.calibration.test_metrics_before_scaling.accuracy)} &rarr;{" "}
                    {fmt(v1.calibration.test_metrics_after_scaling.accuracy)}
                  </span>
                </div>
              </div>

              {v1.calibration.test_ece_after > v1.calibration.test_ece_before && (
                <p className="rounded-lg border border-amber-400/25 bg-amber-400/[0.07] px-3 py-2 text-xs text-amber-200">
                  Validation-fit temperature scaling increased test ECE on this small split (
                  {v1.calibration.test_ece_before.toFixed(4)} &rarr;{" "}
                  {v1.calibration.test_ece_after.toFixed(4)}); unscaled probabilities remained
                  better calibrated.
                </p>
              )}
            </div>
          ) : (
            <p className="mt-3 text-xs text-zinc-500">Calibration artifact not available.</p>
          )}
        </section>
      </div>

      {/* Out-of-distribution MacBook webcam diagnostic */}
      <section
        aria-labelledby="ood-heading"
        className="rounded-xl border border-white/[0.08] bg-[#18181b] p-5"
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="font-mono text-[10px] tracking-[0.16em] text-amber-300 uppercase">
              Out-of-Distribution Diagnostic · Authentic MacBook Webcam Clip
            </p>
            <h3 id="ood-heading" className="font-display mt-0.5 text-xl text-zinc-100">
              Real-World Domain Shift Check
            </h3>
            <p className="mt-1 text-xs text-zinc-400">
              Faces detected:{" "}
              <span className="font-mono text-zinc-200">{ood.faces_detected}</span> across{" "}
              <span className="font-mono text-zinc-200">
                {ood.detectors_tested.join(" & ")}
              </span>{" "}
              · {ood.note}.
            </p>
          </div>
          <span className="rounded border border-rose-400/25 bg-rose-400/12 px-2.5 py-1 font-mono text-[10px] text-rose-200 uppercase">
            Domain Shift Warning
          </span>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[540px] text-left">
            <thead>
              <tr className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                <th className="pb-2 pr-4 font-medium">Checkpoint</th>
                <th className="pb-2 pr-4 font-medium">Detector</th>
                <th className="pb-2 pr-4 font-medium">P(fake) on Real Webcam Clip</th>
                <th className="pb-2 font-medium">Diagnostic Takeaway</th>
              </tr>
            </thead>
            <tbody className="text-xs">
              <tr className="border-t border-white/[0.06]">
                <td className="py-2.5 pr-4 font-medium text-zinc-200">v1 VTT Fused (seed 999)</td>
                <td className="py-2.5 pr-4 font-mono text-[11px] text-zinc-400">haar</td>
                <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-rose-300">
                  {fmtPct(ood.scores.v1_fused_seed999_haar, 2)}
                </td>
                <td className="py-2.5 text-zinc-400">False positive on unseen real camera sensor</td>
              </tr>
              <tr className="border-t border-white/[0.06]">
                <td className="py-2.5 pr-4 font-medium text-zinc-200">v1 Baseline EfficientNet-B0</td>
                <td className="py-2.5 pr-4 font-mono text-[11px] text-zinc-400">haar</td>
                <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-rose-300">
                  {fmtPct(ood.scores.v1_baseline_haar, 2)}
                </td>
                <td className="py-2.5 text-zinc-400">Overconfident on unseen real lighting</td>
              </tr>
              <tr className="border-t border-white/[0.06]">
                <td className="py-2.5 pr-4 font-medium text-zinc-200">v2 Baseline EfficientNet-B0</td>
                <td className="py-2.5 pr-4 font-mono text-[11px] text-zinc-400">yunet</td>
                <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-amber-200">
                  {fmtPct(ood.scores.v2_baseline_yunet, 2)}
                </td>
                <td className="py-2.5 text-zinc-400">
                  Inside default 35–65% uncertain band, yet above 0.21 DFDC val threshold
                </td>
              </tr>
              <tr className="border-t border-white/[0.06]">
                <td className="py-2.5 pr-4 font-medium text-zinc-200">v2 VTT Appearance-Only</td>
                <td className="py-2.5 pr-4 font-mono text-[11px] text-zinc-400">yunet</td>
                <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-rose-300">
                  {fmtPct(ood.scores.v2_appearance_only_yunet, 2)}
                </td>
                <td className="py-2.5 text-zinc-400">False positive without diverse real training set</td>
              </tr>
              <tr className="border-t border-white/[0.06]">
                <td className="py-2.5 pr-4 font-medium text-zinc-200">v2 VTT Fused</td>
                <td className="py-2.5 pr-4 font-mono text-[11px] text-zinc-400">yunet</td>
                <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-rose-300">
                  {fmtPct(ood.scores.v2_fused_yunet, 2)}
                </td>
                <td className="py-2.5 text-zinc-400">False positive driven by narrow 48-real-video split</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* ONNX deployment benchmarks */}
      <div className="grid gap-6 lg:grid-cols-2">
        <OnnxSectionCard
          title="v1 ONNX FP32 vs. INT8"
          subtitle="v1 Inference Runtime"
          report={v1.onnx_benchmark}
        />
        <OnnxSectionCard
          title="v2 Baseline ONNX FP32 vs. INT8"
          subtitle="v2 Inference Runtime"
          report={v2.onnx_benchmark}
        />
      </div>

      {/* Robustness under degradations */}
      <section
        aria-labelledby="robustness-heading"
        className="rounded-xl border border-white/[0.08] bg-[#18181b] p-5"
      >
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <p className="font-mono text-[10px] tracking-[0.16em] text-[#b8a9f5] uppercase">
              v1 Degradation Sweep (ffmpeg)
            </p>
            <h3 id="robustness-heading" className="font-display mt-0.5 text-xl text-zinc-100">
              Compression, Resolution &amp; Evasion Robustness
            </h3>
          </div>
          {v1.robustness && (
            <span className="font-mono text-xs tabular-nums text-zinc-400">
              Eval threshold: {v1.robustness.threshold.toFixed(2)}
            </span>
          )}
        </div>

        {v1.robustness && v1.robustness.conditions.length > 0 ? (
          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[640px] text-left">
              <thead>
                <tr className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                  <th className="pb-2 pr-4 font-medium">Condition</th>
                  <th className="pb-2 pr-4 font-medium">Evaluated</th>
                  <th className="pb-2 pr-4 font-medium">Face Failures</th>
                  <th className="pb-2 pr-4 font-medium">ROC-AUC</th>
                  <th className="pb-2 pr-4 font-medium">Recall</th>
                  <th className="pb-2 pr-4 font-medium">Specificity</th>
                  <th className="pb-2 font-medium">F1</th>
                </tr>
              </thead>
              <tbody>
                {v1.robustness.conditions.map((cond) => (
                  <tr key={cond.condition} className="border-t border-white/[0.06]">
                    <td className="py-2.5 pr-4 font-mono text-xs text-zinc-100">
                      {cond.condition}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-zinc-300">
                      {cond.evaluated_videos} / {cond.total_videos}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-zinc-300">
                      {cond.face_detection_failures} ({fmtPct(cond.face_failure_rate)})
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-xs font-semibold tabular-nums text-zinc-100">
                      {fmt(cond.roc_auc)}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-zinc-300">
                      {fmt(cond.recall)}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-zinc-300">
                      {fmt(cond.specificity)}
                    </td>
                    <td className="py-2.5 font-mono text-xs tabular-nums text-zinc-300">
                      {fmt(cond.f1)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="mt-3 text-xs text-zinc-500">Robustness artifact not available.</p>
        )}
      </section>
    </div>
  );
}
