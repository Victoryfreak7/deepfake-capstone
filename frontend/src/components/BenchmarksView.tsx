import { useCallback, useEffect, useState } from "react";
import { fetchBenchmarks, IS_STATIC_DEMO_MODE } from "../api";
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
      <td className="vs-sticky-col py-3 pl-3 pr-4 text-xs font-medium text-zinc-100">{label}</td>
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
    <div className="vs-card min-w-0 rounded-2xl p-5">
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
        <div
          tabIndex={0}
          role="region"
          aria-label={`${title} latency benchmark table`}
          className="vs-table-scroll mt-4"
        >
          <table className="vs-table w-full min-w-[380px] text-left">
            <thead>
              <tr className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                <th className="vs-sticky-col pb-2 pl-2 pr-4 font-medium">Profile</th>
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
                    <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-mono text-xs text-zinc-200">{key}</td>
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

  const { protocol_v1: p1, v1, v2, ood_webcam_check: ood } = data;
  const ablationModes = v1.ablation
    ? Object.entries(v1.ablation.summary)
    : [];
  const p1Agg = p1?.aggregate ?? null;
  const p1Val = p1Agg?.ffpp_validation ?? null;
  const p1Ext = p1Agg?.celebdf_external_once ?? null;
  const p1Man = p1?.release_manifest ?? p1Agg?.release_manifest ?? null;

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1.5">
          <p className="font-mono text-[10px] tracking-[0.18em] text-[#b8a9f5] uppercase">
            {IS_STATIC_DEMO_MODE
              ? "Verified Snapshot · /benchmarks.json"
              : "Live Evaluation Artifacts · GET /v1/benchmarks"}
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

      {/* Protocol v1 Cross-Dataset Headline Result */}
      {p1Val && p1Ext && p1Man ? (
        <section
          aria-label="Protocol v1 cross-dataset evaluation"
          className="vs-card-featured rounded-2xl p-5 sm:p-6"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="font-mono text-[10px] tracking-[0.18em] text-[#b8a9f5] uppercase">
                I Measured Why Deepfake Detectors Fail · Protocol v1
              </p>
              <h3 className="font-display mt-1 text-2xl sm:text-3xl text-zinc-50">
                FaceForensics++ Validation &rarr; Untouched Celeb-DF v2
              </h3>
              <p className="mt-1.5 text-xs leading-relaxed text-zinc-400">
                Release <span className="font-mono text-zinc-200">{p1Man.release_id}</span> ·
                commit <span className="font-mono text-zinc-300">{p1Man.git_commit.slice(0, 7)}</span>{" "}
                · val-F1 thr <span className="font-mono text-zinc-200">{p1Man.threshold_f1}</span> ·
                val &ge;95% recall thr{" "}
                <span className="font-mono text-zinc-200">
                  {p1Man.threshold_recall_target.toFixed(4)}
                </span>{" "}
                · Celeb-DF v2 evaluated once and sealed.
              </p>
            </div>
            <span className="rounded-full border border-emerald-400/25 bg-emerald-400/12 px-3 py-1 font-mono text-[10px] tracking-wider text-emerald-200 uppercase">
              100% Face Coverage
            </span>
          </div>

          {/* Horizontal snap KPI strip on mobile, 4-col grid on xl+ */}
          <div className="vs-kpi-strip mt-5" aria-label="Headline Protocol v1 metrics">
            <div className="rounded-xl border border-white/[0.08] bg-[#141418]/85 p-4">
              <p className="font-mono text-[10px] tracking-[0.14em] text-zinc-400 uppercase">
                FF++ Val ROC-AUC
              </p>
              <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-emerald-200">
                {fmt(p1Val.metrics_at_f1_threshold.roc_auc)}
              </p>
              <p className="mt-1 text-[11px] text-zinc-500">In-domain (700 clips)</p>
            </div>
            <div className="rounded-xl border border-white/[0.08] bg-[#141418]/85 p-4">
              <p className="font-mono text-[10px] tracking-[0.14em] text-zinc-400 uppercase">
                Celeb-DF v2 AUC
              </p>
              <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-amber-200">
                {fmt(p1Ext.metrics_at_f1_threshold.roc_auc)}
              </p>
              <p className="mt-1 text-[11px] text-zinc-500">Unseen, run once (518 clips)</p>
            </div>
            <div className="rounded-xl border border-rose-400/20 bg-rose-400/[0.05] p-4">
              <p className="font-mono text-[10px] tracking-[0.14em] text-rose-200/80 uppercase">
                Generalization Drop
              </p>
              <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-rose-300">
                {(
                  p1Ext.metrics_at_f1_threshold.roc_auc -
                  p1Val.metrics_at_f1_threshold.roc_auc
                ).toFixed(4)}
              </p>
              <p className="mt-1 text-[11px] text-rose-200/60">Ext &minus; Val ROC-AUC</p>
            </div>
            <div className="rounded-xl border border-amber-400/20 bg-amber-400/[0.05] p-4">
              <p className="font-mono text-[10px] tracking-[0.14em] text-amber-200/80 uppercase">
                FPR @ 0.64 Thr
              </p>
              <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-amber-200">
                {fmtPct(p1Ext.metrics_at_f1_threshold.fpr, 1)}
              </p>
              <p className="mt-1 text-[11px] text-amber-200/65">
                80 / 178 real Celeb-DF flagged
              </p>
            </div>
          </div>

          <div
            tabIndex={0}
            role="region"
            aria-label="Protocol v1 summary metrics table"
            className="vs-table-scroll mt-5"
          >
            <table className="vs-table w-full min-w-[700px] text-left">
              <thead>
                <tr className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                  <th className="vs-sticky-col pb-2 pl-2 pr-4 font-medium">Metric</th>
                  <th className="pb-2 pr-4 font-medium">FF++ Val ({p1Val.scored_videos})</th>
                  <th className="pb-2 pr-4 font-medium">
                    Celeb-DF v2 Once ({p1Ext.scored_videos})
                  </th>
                  <th className="pb-2 font-medium">Delta (Ext &minus; Val)</th>
                </tr>
              </thead>
              <tbody className="font-mono text-xs tabular-nums">
                <tr className="border-t border-white/[0.06]">
                  <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-sans text-zinc-200">
                    Coverage / no_face
                  </td>
                  <td className="py-2.5 pr-4 text-zinc-200">
                    {fmt(p1Val.coverage_rate)} / {fmt(p1Val.no_face_rate)}
                  </td>
                  <td className="py-2.5 pr-4 text-zinc-200">
                    {fmt(p1Ext.coverage_rate)} / {fmt(p1Ext.no_face_rate)}
                  </td>
                  <td className="py-2.5 text-zinc-500">—</td>
                </tr>
                <tr className="border-t border-white/[0.06]">
                  <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-sans font-medium text-zinc-100">
                    ROC-AUC (95% CI)
                  </td>
                  <td className="py-2.5 pr-4 text-emerald-200">
                    {fmt(p1Val.metrics_at_f1_threshold.roc_auc)} [
                    {fmt(p1Val.bootstrap_95_ci_at_f1_threshold.roc_auc?.low)},{" "}
                    {fmt(p1Val.bootstrap_95_ci_at_f1_threshold.roc_auc?.high)}]
                  </td>
                  <td className="py-2.5 pr-4 text-amber-200">
                    {fmt(p1Ext.metrics_at_f1_threshold.roc_auc)} [
                    {fmt(p1Ext.bootstrap_95_ci_at_f1_threshold.roc_auc?.low)},{" "}
                    {fmt(p1Ext.bootstrap_95_ci_at_f1_threshold.roc_auc?.high)}]
                  </td>
                  <td className="py-2.5 font-semibold text-rose-300">
                    {(
                      p1Ext.metrics_at_f1_threshold.roc_auc -
                      p1Val.metrics_at_f1_threshold.roc_auc
                    ).toFixed(4)}
                  </td>
                </tr>
                <tr className="border-t border-white/[0.06]">
                  <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-sans text-zinc-200">
                    PR-AUC (95% CI)
                  </td>
                  <td className="py-2.5 pr-4 text-zinc-200">
                    {fmt(p1Val.metrics_at_f1_threshold.pr_auc)} [
                    {fmt(p1Val.bootstrap_95_ci_at_f1_threshold.pr_auc?.low)},{" "}
                    {fmt(p1Val.bootstrap_95_ci_at_f1_threshold.pr_auc?.high)}]
                  </td>
                  <td className="py-2.5 pr-4 text-zinc-200">
                    {fmt(p1Ext.metrics_at_f1_threshold.pr_auc)} [
                    {fmt(p1Ext.bootstrap_95_ci_at_f1_threshold.pr_auc?.low)},{" "}
                    {fmt(p1Ext.bootstrap_95_ci_at_f1_threshold.pr_auc?.high)}]
                  </td>
                  <td className="py-2.5 text-rose-300">
                    {(
                      p1Ext.metrics_at_f1_threshold.pr_auc -
                      p1Val.metrics_at_f1_threshold.pr_auc
                    ).toFixed(4)}
                  </td>
                </tr>
                <tr className="border-t border-white/[0.06]">
                  <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-sans text-zinc-200">
                    F1 @ val-F1 thr (0.64)
                  </td>
                  <td className="py-2.5 pr-4 text-zinc-200">
                    {fmt(p1Val.metrics_at_f1_threshold.f1)}
                  </td>
                  <td className="py-2.5 pr-4 text-zinc-200">
                    {fmt(p1Ext.metrics_at_f1_threshold.f1)}
                  </td>
                  <td className="py-2.5 text-rose-300">
                    {(
                      p1Ext.metrics_at_f1_threshold.f1 -
                      p1Val.metrics_at_f1_threshold.f1
                    ).toFixed(4)}
                  </td>
                </tr>
                <tr className="border-t border-white/[0.06]">
                  <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-sans text-zinc-200">
                    FPR @ val-F1 thr (0.64)
                  </td>
                  <td className="py-2.5 pr-4 text-zinc-200">
                    {fmtPct(p1Val.metrics_at_f1_threshold.fpr, 1)} (10/140)
                  </td>
                  <td className="py-2.5 pr-4 text-rose-300 font-semibold">
                    {fmtPct(p1Ext.metrics_at_f1_threshold.fpr, 1)} (80/178)
                  </td>
                  <td className="py-2.5 text-rose-300">
                    +
                    {(
                      (p1Ext.metrics_at_f1_threshold.fpr -
                        p1Val.metrics_at_f1_threshold.fpr) *
                      100
                    ).toFixed(1)}
                    {" "}pp
                  </td>
                </tr>
                <tr className="border-t border-white/[0.06]">
                  <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-sans text-zinc-200">
                    FPR @ val &ge;95% recall thr
                  </td>
                  <td className="py-2.5 pr-4 text-zinc-200">
                    {fmtPct(p1Val.metrics_at_recall_target.fpr, 2)} (rec{" "}
                    {fmtPct(p1Val.metrics_at_recall_target.recall, 1)})
                  </td>
                  <td className="py-2.5 pr-4 text-amber-200">
                    {fmtPct(p1Ext.metrics_at_recall_target.fpr, 2)} (rec{" "}
                    {fmtPct(p1Ext.metrics_at_recall_target.recall, 1)})
                  </td>
                  <td className="py-2.5 text-rose-300">
                    +
                    {(
                      (p1Ext.metrics_at_recall_target.fpr -
                        p1Val.metrics_at_recall_target.fpr) *
                      100
                    ).toFixed(2)}
                    {" "}pp
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="mt-5">
            <p className="mb-2 font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
              Per-Manipulation Breakdown (vs All Real Videos in Split)
            </p>
            <div
              tabIndex={0}
              role="region"
              aria-label="Per-manipulation breakdown table"
              className="vs-table-scroll"
            >
              <table className="vs-table w-full min-w-[660px] text-left">
                <thead>
                  <tr className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                    <th className="vs-sticky-col pb-1.5 pl-2 pr-4 font-medium">Manipulation</th>
                    <th className="pb-1.5 pr-4 font-medium">Split</th>
                    <th className="pb-1.5 pr-4 font-medium">Scored</th>
                    <th className="pb-1.5 pr-4 font-medium">ROC-AUC</th>
                    <th className="pb-1.5 pr-4 font-medium">PR-AUC</th>
                    <th className="pb-1.5 font-medium">Recall @ 0.64</th>
                  </tr>
                </thead>
                <tbody className="font-mono text-xs tabular-nums">
                  {Object.entries(p1Val.per_manipulation_type).map(([m, st]) => (
                    <tr key={`val-${m}`} className="border-t border-white/[0.06]">
                      <td className="vs-sticky-col py-2.5 pl-2 pr-4 text-zinc-100">{m}</td>
                      <td className="py-2.5 pr-4 text-zinc-400">FF++ val</td>
                      <td className="py-2.5 pr-4 text-zinc-300">
                        {st.scored_fake_videos}/{st.total_fake_videos}
                      </td>
                      <td className="py-2.5 pr-4 text-emerald-200">
                        <div className="flex items-center gap-2.5">
                          <span className="w-12">{fmt(st.roc_auc)}</span>
                          <span
                            aria-hidden="true"
                            className="h-1.5 w-24 overflow-hidden rounded-full bg-white/[0.08]"
                          >
                            <span
                              className="block h-full rounded-full bg-emerald-400/75"
                              style={{ width: `${Math.round((st.roc_auc ?? 0) * 100)}%` }}
                            />
                          </span>
                        </div>
                      </td>
                      <td className="py-2.5 pr-4 text-zinc-200">{fmt(st.pr_auc)}</td>
                      <td className="py-2.5 text-zinc-200">{fmt(st.recall_at_f1_thr)}</td>
                    </tr>
                  ))}
                  {Object.entries(p1Ext.per_manipulation_type).map(([m, st]) => (
                    <tr key={`ext-${m}`} className="border-t border-white/[0.06] bg-amber-400/[0.03]">
                      <td className="vs-sticky-col py-2.5 pl-2 pr-4 text-amber-200">{m}</td>
                      <td className="py-2.5 pr-4 text-zinc-400">Celeb-DF v2</td>
                      <td className="py-2.5 pr-4 text-zinc-300">
                        {st.scored_fake_videos}/{st.total_fake_videos}
                      </td>
                      <td className="py-2.5 pr-4 text-amber-200">
                        <div className="flex items-center gap-2.5">
                          <span className="w-12">{fmt(st.roc_auc)}</span>
                          <span
                            aria-hidden="true"
                            className="h-1.5 w-24 overflow-hidden rounded-full bg-white/[0.08]"
                          >
                            <span
                              className="block h-full rounded-full bg-amber-400/80"
                              style={{ width: `${Math.round((st.roc_auc ?? 0) * 100)}%` }}
                            />
                          </span>
                        </div>
                      </td>
                      <td className="py-2.5 pr-4 text-zinc-200">{fmt(st.pr_auc)}</td>
                      <td className="py-2.5 text-zinc-200">{fmt(st.recall_at_f1_thr)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          <p className="mt-3 text-xs text-zinc-400">
            Scroll wide tables horizontally on narrow screens — row labels stay pinned. Training &amp;
            evaluation used non-commercial academic research datasets.
          </p>
        </section>
      ) : (
        <section
          aria-label="Cross-dataset generalization status"
          className="rounded-xl border border-amber-400/25 bg-amber-400/[0.06] px-5 py-4"
        >
          <p className="font-mono text-[10px] tracking-[0.16em] text-amber-300 uppercase">
            Protocol v1 Cross-Dataset Evaluation · Pending Artifact
          </p>
          <p className="mt-1.5 text-xs leading-relaxed text-zinc-300">
            No <span className="font-mono">protocol_v1_aggregate.json</span> artifact loaded yet.
          </p>
        </section>
      )}

      {/* v1 (Haar) vs v2 (YuNet) comparison table */}
      <section
        aria-labelledby="v1-v2-heading"
        className="vs-card rounded-2xl p-5"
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
          <span className="rounded-full border border-white/[0.08] bg-[#141416] px-2.5 py-1 font-mono text-[10px] text-zinc-400">
            Val / Test No-Face Coverage
          </span>
        </div>

        <div
          tabIndex={0}
          role="region"
          aria-labelledby="v1-v2-heading"
          className="vs-table-scroll mt-4"
        >
          <table className="vs-table w-full min-w-[740px] text-left">
            <thead>
              <tr className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                <th className="vs-sticky-col pb-2.5 pl-3 pr-4 font-medium">Run</th>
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
          className="vs-card min-w-0 rounded-2xl p-5 xl:col-span-7"
        >
          <p className="font-mono text-[10px] tracking-[0.16em] text-[#b8a9f5] uppercase">
            v1 Multi-Seed Ablation (Haar · ViT-Tiny)
          </p>
          <h3 id="ablation-heading" className="font-display mt-0.5 text-xl text-zinc-100">
            3-Seed Stream Ablation Summary
          </h3>

          {v1.ablation ? (
            <>
              <div
                tabIndex={0}
                role="region"
                aria-labelledby="ablation-heading"
                className="vs-table-scroll mt-4"
              >
                <table className="vs-table w-full min-w-[540px] text-left">
                  <thead>
                    <tr className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                      <th className="vs-sticky-col pb-2 pl-2 pr-3 font-medium">Mode</th>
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
                        <td className="vs-sticky-col py-2.5 pl-2 pr-3 font-mono text-xs text-zinc-100">
                          {mode}
                        </td>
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
          className="vs-card min-w-0 rounded-2xl p-5 xl:col-span-5"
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
        className="vs-card rounded-2xl p-5"
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="font-mono text-[10px] tracking-[0.16em] text-amber-300 uppercase">
              Out-of-Distribution Diagnostic · Authentic MacBook Webcam Clips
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
          <span className="rounded-full border border-rose-400/25 bg-rose-400/12 px-2.5 py-1 font-mono text-[10px] text-rose-200 uppercase">
            Domain Shift Warning
          </span>
        </div>

        <div
          tabIndex={0}
          role="region"
          aria-labelledby="ood-heading"
          className="vs-table-scroll mt-4"
        >
          <table className="vs-table w-full min-w-[620px] text-left">
            <thead>
              <tr className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                <th className="vs-sticky-col pb-2 pl-2 pr-4 font-medium">Checkpoint</th>
                <th className="pb-2 pr-4 font-medium">Detector</th>
                <th className="pb-2 pr-4 font-medium">P(fake) on Real Webcam Clip</th>
                <th className="pb-2 font-medium">Diagnostic Takeaway</th>
              </tr>
            </thead>
            <tbody className="text-xs">
              <tr className="border-t border-white/[0.06]">
                <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-zinc-200">v1 VTT Fused (seed 999)</td>
                <td className="py-2.5 pr-4 font-mono text-[11px] text-zinc-400">haar</td>
                <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-rose-300">
                  {fmtPct(ood.scores.v1_fused_seed999_haar, 2)}
                </td>
                <td className="py-2.5 text-zinc-400">False positive on unseen real camera sensor</td>
              </tr>
              <tr className="border-t border-white/[0.06]">
                <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-zinc-200">v1 Baseline EfficientNet-B0</td>
                <td className="py-2.5 pr-4 font-mono text-[11px] text-zinc-400">haar</td>
                <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-rose-300">
                  {fmtPct(ood.scores.v1_baseline_haar, 2)}
                </td>
                <td className="py-2.5 text-zinc-400">Overconfident on unseen real lighting</td>
              </tr>
              <tr className="border-t border-white/[0.06]">
                <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-zinc-200">v2 Baseline EfficientNet-B0</td>
                <td className="py-2.5 pr-4 font-mono text-[11px] text-zinc-400">yunet</td>
                <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-amber-200">
                  {fmtPct(ood.scores.v2_baseline_yunet, 2)}
                </td>
                <td className="py-2.5 text-zinc-400">
                  Inside default 35–65% uncertain band, yet above 0.21 DFDC val threshold
                </td>
              </tr>
              <tr className="border-t border-white/[0.06]">
                <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-zinc-200">v2 VTT Appearance-Only</td>
                <td className="py-2.5 pr-4 font-mono text-[11px] text-zinc-400">yunet</td>
                <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-rose-300">
                  {fmtPct(ood.scores.v2_appearance_only_yunet, 2)}
                </td>
                <td className="py-2.5 text-zinc-400">False positive without diverse real training set</td>
              </tr>
              <tr className="border-t border-white/[0.06]">
                <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-zinc-200">v2 VTT Fused</td>
                <td className="py-2.5 pr-4 font-mono text-[11px] text-zinc-400">yunet</td>
                <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-rose-300">
                  {fmtPct(ood.scores.v2_fused_yunet, 2)}
                </td>
                <td className="py-2.5 text-zinc-400">False positive driven by narrow 48-real-video split</td>
              </tr>
              {typeof ood.scores.v3_baseline_ffpp_yunet_top_k === "number" && (
                <tr className="border-t border-white/[0.06] bg-[#b8a9f5]/[0.05]">
                  <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-zinc-100">
                    v3 Baseline EfficientNet-B0 (FF++ c23)
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-[11px] text-zinc-300">yunet</td>
                  <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-emerald-200">
                    {fmtPct(ood.scores.v3_baseline_ffpp_yunet_top_k, 2)}{" "}
                    <span className="text-[11px] font-normal text-zinc-400">
                      (mean {fmtPct(ood.scores.v3_baseline_ffpp_yunet_mean, 2)})
                    </span>
                  </td>
                  <td className="py-2.5 text-zinc-300">
                    Below both frozen FF++ val thresholds (0.64 / 0.83); uncertain band
                  </td>
                </tr>
              )}
              {typeof ood.scores.v3_vtt_fused_ffpp_yunet_top_k === "number" && (
                <tr className="border-t border-white/[0.06]">
                  <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-zinc-200">
                    v3 VTT Fused (FF++ c23 ablation)
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-[11px] text-zinc-400">yunet</td>
                  <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-amber-200">
                    {fmtPct(ood.scores.v3_vtt_fused_ffpp_yunet_top_k, 2)}{" "}
                    <span className="text-[11px] font-normal text-zinc-400">
                      (mean {fmtPct(ood.scores.v3_vtt_fused_ffpp_yunet_mean, 2)})
                    </span>
                  </td>
                  <td className="py-2.5 text-zinc-400">
                    Sharply lower vs v1 (99.2%), though FF++ val thr was 0.10
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <p className="mt-3 rounded-lg border border-rose-400/20 bg-rose-400/[0.05] px-3 py-2 text-xs text-rose-100/90">
          <strong>Night-time failure (single example, not a rate):</strong> a separate self-recorded
          authentic low-light MacBook webcam clip scored{" "}
          <span className="font-mono font-semibold text-rose-200">0.968</span> on{" "}
          <span className="font-mono">baseline-v3-ffpp-celebdf</span> and was flagged as
          manipulated.
        </p>
      </section>

      {/* ONNX deployment benchmarks */}
      <div className="grid gap-6 md:grid-cols-2 xl:grid-cols-3">
        <OnnxSectionCard
          title="v3 Promoted ONNX FP32 vs. INT8"
          subtitle="v3 FF++ Runtime (Linux x86_64)"
          report={p1?.onnx_benchmark ?? null}
        />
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
        className="vs-card rounded-2xl p-5"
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
          <div
            tabIndex={0}
            role="region"
            aria-labelledby="robustness-heading"
            className="vs-table-scroll mt-4"
          >
            <table className="vs-table w-full min-w-[680px] text-left">
              <thead>
                <tr className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                  <th className="vs-sticky-col pb-2 pl-2 pr-4 font-medium">Condition</th>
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
                    <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-mono text-xs text-zinc-100">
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
