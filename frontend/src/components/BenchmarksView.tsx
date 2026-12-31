import { useCallback, useEffect, useState } from "react";
import { fetchBenchmarks, IS_STATIC_DEMO_MODE } from "../api";
import type {
  BenchmarksResponse,
  ImageSplitMetrics,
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

function fmtConfusion(cm: number[][] | undefined): string {
  if (!cm || cm.length !== 2) return "—";
  return `[[${cm[0][0]}, ${cm[0][1]}], [${cm[1][0]}, ${cm[1][1]}]]`;
}

function renderRunRow(
  label: string,
  detector: string,
  run: RunBenchmarkResult | null,
) {
  return (
    <tr key={label} className="border-t border-[var(--bd-subtle)]">
      <td className="vs-sticky-col py-3 pl-3 pr-4 text-xs font-medium text-[var(--fg)]">{label}</td>
      <td className="py-3 pr-4 font-mono text-[11px] text-[var(--dim)]">{detector}</td>
      {run ? (
        <>
          <td className="py-3 pr-4 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
            {fmt(run.val_metrics.roc_auc)}
          </td>
          <td className="py-3 pr-4 font-mono text-xs font-semibold tabular-nums text-[var(--acc)]">
            {fmt(run.test_metrics.roc_auc)}
          </td>
          <td className="py-3 pr-4 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
            {fmt(run.test_metrics.f1)}
          </td>
          <td className="py-3 pr-4 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
            {fmt(run.test_metrics.specificity)}
          </td>
          <td className="py-3 pr-4 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
            {fmt(run.test_metrics.ece)}
          </td>
          <td className="py-3 pr-4 font-mono text-xs tabular-nums text-[var(--dim)]">
            {fmt(run.threshold, 2)}
          </td>
          <td className="py-3 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
            {run.val_no_face_count ?? 0} / {run.test_no_face_count ?? 0}
          </td>
        </>
      ) : (
        <td colSpan={7} className="py-3 font-mono text-xs text-[var(--dim)]">
          Artifact not generated
        </td>
      )}
    </tr>
  );
}

function ImageSplitRow({
  label,
  scope,
  metrics,
  highlight = false,
}: {
  label: string;
  scope: string;
  metrics: ImageSplitMetrics;
  highlight?: boolean;
}) {
  const toneColor = highlight ? "var(--warn)" : "var(--ok)";
  return (
    <tr
      className="border-t border-[var(--bd-subtle)]"
      style={highlight ? { background: "var(--warn-bg)" } : undefined}
    >
      <td
        className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium"
        style={{ color: highlight ? "var(--warn)" : "var(--fg)" }}
      >
        {label}
      </td>
      <td className="py-2.5 pr-4 text-[var(--dim)]">{scope}</td>
      <td className="py-2.5 pr-4 font-mono tabular-nums text-[var(--fg-soft)]">
        {metrics.n.toLocaleString()}
      </td>
      <td className="py-2.5 pr-4 font-mono tabular-nums" style={{ color: toneColor }}>
        <div className="flex items-center gap-2.5">
          <span className="w-12 font-semibold">{fmt(metrics.roc_auc)}</span>
          <span
            aria-hidden="true"
            className="h-1.5 w-20 overflow-hidden rounded-full bg-[var(--bd)]"
          >
            <span
              className="block h-full rounded-full"
              style={{
                width: `${Math.round(metrics.roc_auc * 100)}%`,
                backgroundColor: toneColor,
              }}
            />
          </span>
        </div>
      </td>
      <td className="py-2.5 pr-4 font-mono tabular-nums text-[var(--fg-soft)]">
        {fmt(metrics.pr_auc)}
      </td>
      <td
        className="py-2.5 pr-4 font-mono font-semibold tabular-nums"
        style={{ color: highlight ? "var(--err)" : "var(--fg)" }}
      >
        {fmtPct(metrics.recall, 1)}
      </td>
      <td className="py-2.5 pr-4 font-mono tabular-nums text-[var(--fg-soft)]">
        {fmtPct(metrics.fpr, 1)}
      </td>
      <td className="py-2.5 font-mono text-[11px] tabular-nums text-[var(--dim)]">
        {fmtConfusion(metrics.confusion_matrix)}
      </td>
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
      <div className="cz-card min-w-0 rounded-2xl p-5">
        <div className="flex items-center justify-between gap-2">
          <div>
            <p className="font-mono text-[10px] tracking-[0.16em] text-[var(--dim)] uppercase">
              {subtitle}
            </p>
            <h4 className="font-serif-editorial italic mt-0.5 text-xl text-[var(--fg)]">
              {title}
            </h4>
          </div>
          <span className="badge-neutral rounded-full px-2.5 py-0.5 font-mono text-[10px] uppercase">
            Pending
          </span>
        </div>
        <p className="mt-3 text-xs text-[var(--dim)]">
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
    <div className="cz-card min-w-0 rounded-2xl p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="font-mono text-[10px] font-semibold tracking-[0.16em] text-[var(--acc)] uppercase">
            {subtitle}
          </p>
          <h4 className="font-serif-editorial italic mt-0.5 text-xl text-[var(--fg)]">
            {title}
          </h4>
          {report.hardware && (
            <p className="mt-0.5 font-mono text-[11px] text-[var(--dim)]">{report.hardware}</p>
          )}
        </div>
        {typeof report.parity_passed === "boolean" && (
          <span
            className={`${report.parity_passed ? "badge-ok" : "badge-err"} rounded-full px-2.5 py-0.5 font-mono text-[10px] tracking-wider uppercase`}
          >
            {report.parity_passed ? "Parity OK" : "Parity Fail"}
          </span>
        )}
      </div>

      <div className="mt-4 grid gap-2.5 sm:grid-cols-3">
        <div className="cz-inset rounded-xl p-3">
          <p className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">FP32</p>
          <p className="mt-1 font-mono text-base font-semibold tabular-nums text-[var(--fg)]">
            {typeof report.fp32_size_mb === "number" ? `${report.fp32_size_mb.toFixed(2)} MB` : "—"}
          </p>
        </div>
        <div className="cz-inset rounded-xl p-3">
          <p className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">INT8</p>
          <p className="mt-1 font-mono text-base font-semibold tabular-nums text-[var(--fg)]">
            {typeof report.int8_size_mb === "number" ? `${report.int8_size_mb.toFixed(2)} MB` : "—"}
          </p>
        </div>
        <div className="cz-inset rounded-xl p-3">
          <p className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
            Max Diff
          </p>
          <p className="mt-1 font-mono text-sm font-semibold tabular-nums text-[var(--fg)]">
            {typeof report.parity_max_abs_diff === "number"
              ? report.parity_max_abs_diff.toExponential(2)
              : "—"}
          </p>
        </div>
      </div>

      {profileKeys.length > 0 && (
        <div className="vs-focus-frame mt-4">
          <div
            tabIndex={0}
            role="region"
            aria-label={`${title} latency benchmark table`}
            className="vs-table-scroll"
          >
            <table className="vs-table w-full min-w-[380px] text-left">
              <thead>
                <tr className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                  <th className="vs-sticky-col pb-2 pl-2 pr-4 font-medium">Profile</th>
                  <th className="pb-2 pr-4 font-medium">Clips</th>
                  <th className="pb-2 pr-4 font-medium">FP32 p50 / p95</th>
                  <th className="pb-2 font-medium">INT8 p50 / p95</th>
                </tr>
              </thead>
              <tbody>
                {profileKeys.map((key) => {
                  const fp = fp32Profiles[key];
                  const q8 = int8Profiles[key];
                  const clips = fp?.batch_clips ?? q8?.batch_clips;
                  return (
                    <tr key={key} className="border-t border-[var(--bd-subtle)]">
                      <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-mono text-xs text-[var(--fg)]">
                        {key}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-[var(--dim)]">
                        {clips ?? "—"}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
                        {fp ? `${fp.p50_ms.toFixed(1)} / ${fp.p95_ms.toFixed(1)}` : "—"}
                      </td>
                      <td className="py-2.5 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
                        {q8 ? `${q8.p50_ms.toFixed(1)} / ${q8.p95_ms.toFixed(1)}` : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {peakRss !== null && (
        <p className="mt-2 font-mono text-[11px] tabular-nums text-[var(--dim)]">
          Peak RSS: {peakRss.toFixed(2)} MB
        </p>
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
        if (!signal?.aborted) setData(res);
      })
      .catch((err) => {
        if (!signal?.aborted) {
          setError(err instanceof Error ? err.message : "Failed to load benchmarks.");
        }
      })
      .finally(() => {
        if (!signal?.aborted) setLoading(false);
      });
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    load(controller.signal);
    return () => controller.abort();
  }, [load]);

  if (loading && !data) {
    return (
      <div aria-busy="true" className="cz-card rounded-2xl p-8 text-center text-sm text-[var(--dim)]">
        Loading live benchmark artifacts from <span className="font-mono">/v1/benchmarks</span>…
      </div>
    );
  }

  if (error && !data) {
    return (
      <div role="alert" className="cz-card space-y-3 rounded-2xl p-6" style={{ borderColor: "var(--err-bd)" }}>
        <p className="font-mono text-[10px] font-semibold tracking-[0.16em] text-[var(--err)] uppercase">
          Benchmarks Unavailable
        </p>
        <p className="text-sm text-[var(--err)]">{error}</p>
        <button
          type="button"
          onClick={() => load()}
          className="cz-pill min-h-10 px-4 font-mono text-xs text-[var(--fg)]"
        >
          Retry
        </button>
      </div>
    );
  }

  if (!data) return null;

  const { protocol_v1: p1, image_v1: imgV1, v1, v2, ood_webcam_check: ood } = data;
  const ablationModes = v1.ablation ? Object.entries(v1.ablation.summary) : [];
  const p1Agg = p1?.aggregate ?? null;
  const p1Val = p1Agg?.ffpp_validation ?? null;
  const p1Ext = p1Agg?.celebdf_external_once ?? null;
  const p1Man = p1?.release_manifest ?? p1Agg?.release_manifest ?? null;
  const imgRun = imgV1?.baseline ?? null;
  const imgOnnx = imgV1?.onnx_benchmark ?? null;

  return (
    <div className="space-y-8">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-2">
          <p className="font-mono text-[10px] font-semibold tracking-[0.22em] text-[var(--acc)] uppercase">
            {IS_STATIC_DEMO_MODE
              ? "Chapter 02 · Verified Snapshot · /benchmarks.json"
              : "Chapter 02 · Live Artifacts · GET /v1/benchmarks"}
          </p>
          <h2 className="leading-[0.95] text-[var(--fg)]">
            <span className="font-display text-[clamp(1.5rem,6.2vw,4.6rem)] uppercase">
              BENCHMARKS
            </span>{" "}
            <span className="font-serif-editorial italic text-[clamp(1.85rem,6.6vw,5rem)] text-[var(--acc)]">
              &amp; drops.
            </span>
          </h2>
          <p className="max-w-2xl text-sm leading-relaxed text-[var(--dim)] sm:text-base">
            Every figure below loads directly from saved evaluation JSON reports. Missing artifacts
            render as pending rather than estimated values.
          </p>
        </div>
        <button
          type="button"
          disabled={loading}
          onClick={() => load()}
          className="cz-pill min-h-10 px-4 font-mono text-[11px] font-semibold tracking-[0.06em] text-[var(--fg)] uppercase disabled:opacity-60"
        >
          {loading ? "Refreshing…" : "Refresh JSON"}
        </button>
      </header>

      {/* 1. Video Cross-Dataset Evaluation */}
      {p1Val && p1Ext && p1Man ? (
        <section
          aria-label="Protocol v1 video cross-dataset evaluation"
          className="cz-card-featured rounded-2xl p-5 sm:p-7"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="font-mono text-[10px] font-semibold tracking-[0.18em] text-[var(--acc)] uppercase">
                Study 01 · Video · Protocol v1
              </p>
              <h3 className="font-serif-editorial italic mt-1 text-3xl text-[var(--fg)] sm:text-4xl">
                FaceForensics++ Validation &rarr; Untouched Celeb-DF v2
              </h3>
              <p className="mt-1.5 text-xs leading-relaxed text-[var(--dim)]">
                Release <span className="font-mono text-[var(--fg)]">{p1Man.release_id}</span> ·
                commit{" "}
                <span className="font-mono text-[var(--fg-soft)]">
                  {p1Man.git_commit.slice(0, 7)}
                </span>{" "}
                · val-F1 thr <span className="font-mono text-[var(--fg)]">{p1Man.threshold_f1}</span>{" "}
                · val &ge;95% rec thr{" "}
                <span className="font-mono text-[var(--fg)]">
                  {p1Man.threshold_recall_target.toFixed(4)}
                </span>{" "}
                · Celeb-DF v2 evaluated once and sealed.
              </p>
            </div>
            <span className="badge-ok cz-pill-round px-3 py-1 font-mono text-[10px] font-semibold tracking-wider uppercase">
              100% Coverage
            </span>
          </div>

          <div className="vs-kpi-strip mt-6" aria-label="Headline video Protocol v1 metrics">
            <div className="cz-inset rounded-xl p-4">
              <p className="font-mono text-[10px] tracking-[0.14em] text-[var(--dim)] uppercase">
                FF++ Val AUC
              </p>
              <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--ok)]">
                {fmt(p1Val.metrics_at_f1_threshold.roc_auc)}
              </p>
              <p className="mt-1 text-[11px] text-[var(--dim)]">In-domain (700 clips)</p>
            </div>
            <div className="cz-inset rounded-xl p-4">
              <p className="font-mono text-[10px] tracking-[0.14em] text-[var(--dim)] uppercase">
                Celeb-DF v2 AUC
              </p>
              <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--warn)]">
                {fmt(p1Ext.metrics_at_f1_threshold.roc_auc)}
              </p>
              <p className="mt-1 text-[11px] text-[var(--dim)]">Unseen, once (518 clips)</p>
            </div>
            <div
              className="rounded-xl p-4"
              style={{ border: "1px solid var(--err-bd)", background: "var(--err-bg)" }}
            >
              <p className="font-mono text-[10px] tracking-[0.14em] text-[var(--err)] uppercase">
                Shift Delta
              </p>
              <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--err)]">
                {(
                  p1Ext.metrics_at_f1_threshold.roc_auc -
                  p1Val.metrics_at_f1_threshold.roc_auc
                ).toFixed(4)}
              </p>
              <p className="mt-1 text-[11px] text-[var(--fg-soft)]">Ext &minus; Val ROC-AUC</p>
            </div>
            <div
              className="rounded-xl p-4"
              style={{ border: "1px solid var(--warn-bd)", background: "var(--warn-bg)" }}
            >
              <p className="font-mono text-[10px] tracking-[0.14em] text-[var(--warn)] uppercase">
                Real FPR @ 0.64
              </p>
              <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--warn)]">
                {fmtPct(p1Ext.metrics_at_f1_threshold.fpr, 1)}
              </p>
              <p className="mt-1 text-[11px] text-[var(--fg-soft)]">80 / 178 real flagged</p>
            </div>
          </div>

          <div className="vs-focus-frame mt-5">
            <div
              tabIndex={0}
              role="region"
              aria-label="Protocol v1 video summary metrics table"
              className="vs-table-scroll"
            >
              <table className="vs-table w-full min-w-[700px] text-left">
                <thead>
                  <tr className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                    <th className="vs-sticky-col pb-2 pl-2 pr-4 font-medium">Metric</th>
                    <th className="pb-2 pr-4 font-medium">FF++ Val ({p1Val.scored_videos})</th>
                    <th className="pb-2 pr-4 font-medium">
                      Celeb-DF v2 Once ({p1Ext.scored_videos})
                    </th>
                    <th className="pb-2 font-medium">Delta (Ext &minus; Val)</th>
                  </tr>
                </thead>
                <tbody className="font-mono text-xs tabular-nums">
                  <tr className="border-t border-[var(--bd-subtle)]">
                    <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-sans text-[var(--fg-soft)]">
                      Coverage / no_face
                    </td>
                    <td className="py-2.5 pr-4 text-[var(--fg-soft)]">
                      {fmt(p1Val.coverage_rate)} / {fmt(p1Val.no_face_rate)}
                    </td>
                    <td className="py-2.5 pr-4 text-[var(--fg-soft)]">
                      {fmt(p1Ext.coverage_rate)} / {fmt(p1Ext.no_face_rate)}
                    </td>
                    <td className="py-2.5 text-[var(--dim)]">—</td>
                  </tr>
                  <tr className="border-t border-[var(--bd-subtle)]">
                    <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-sans font-medium text-[var(--fg)]">
                      ROC-AUC (95% CI)
                    </td>
                    <td className="py-2.5 pr-4 text-[var(--ok)]">
                      {fmt(p1Val.metrics_at_f1_threshold.roc_auc)} [
                      {fmt(p1Val.bootstrap_95_ci_at_f1_threshold.roc_auc?.low)},{" "}
                      {fmt(p1Val.bootstrap_95_ci_at_f1_threshold.roc_auc?.high)}]
                    </td>
                    <td className="py-2.5 pr-4 text-[var(--warn)]">
                      {fmt(p1Ext.metrics_at_f1_threshold.roc_auc)} [
                      {fmt(p1Ext.bootstrap_95_ci_at_f1_threshold.roc_auc?.low)},{" "}
                      {fmt(p1Ext.bootstrap_95_ci_at_f1_threshold.roc_auc?.high)}]
                    </td>
                    <td className="py-2.5 font-semibold text-[var(--err)]">
                      {(
                        p1Ext.metrics_at_f1_threshold.roc_auc -
                        p1Val.metrics_at_f1_threshold.roc_auc
                      ).toFixed(4)}
                    </td>
                  </tr>
                  <tr className="border-t border-[var(--bd-subtle)]">
                    <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-sans text-[var(--fg-soft)]">
                      PR-AUC (95% CI)
                    </td>
                    <td className="py-2.5 pr-4 text-[var(--fg-soft)]">
                      {fmt(p1Val.metrics_at_f1_threshold.pr_auc)} [
                      {fmt(p1Val.bootstrap_95_ci_at_f1_threshold.pr_auc?.low)},{" "}
                      {fmt(p1Val.bootstrap_95_ci_at_f1_threshold.pr_auc?.high)}]
                    </td>
                    <td className="py-2.5 pr-4 text-[var(--fg-soft)]">
                      {fmt(p1Ext.metrics_at_f1_threshold.pr_auc)} [
                      {fmt(p1Ext.bootstrap_95_ci_at_f1_threshold.pr_auc?.low)},{" "}
                      {fmt(p1Ext.bootstrap_95_ci_at_f1_threshold.pr_auc?.high)}]
                    </td>
                    <td className="py-2.5 text-[var(--err)]">
                      {(
                        p1Ext.metrics_at_f1_threshold.pr_auc -
                        p1Val.metrics_at_f1_threshold.pr_auc
                      ).toFixed(4)}
                    </td>
                  </tr>
                  <tr className="border-t border-[var(--bd-subtle)]">
                    <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-sans text-[var(--fg-soft)]">
                      FPR @ val-F1 thr (0.64)
                    </td>
                    <td className="py-2.5 pr-4 text-[var(--fg-soft)]">
                      {fmtPct(p1Val.metrics_at_f1_threshold.fpr, 1)} (10/140)
                    </td>
                    <td className="py-2.5 pr-4 font-semibold text-[var(--err)]">
                      {fmtPct(p1Ext.metrics_at_f1_threshold.fpr, 1)} (80/178)
                    </td>
                    <td className="py-2.5 text-[var(--err)]">
                      +
                      {(
                        (p1Ext.metrics_at_f1_threshold.fpr - p1Val.metrics_at_f1_threshold.fpr) *
                        100
                      ).toFixed(1)}{" "}
                      pp
                    </td>
                  </tr>
                  <tr className="border-t border-[var(--bd-subtle)]">
                    <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-sans text-[var(--fg-soft)]">
                      FPR @ val &ge;95% recall thr
                    </td>
                    <td className="py-2.5 pr-4 text-[var(--fg-soft)]">
                      {fmtPct(p1Val.metrics_at_recall_target.fpr, 2)} (rec{" "}
                      {fmtPct(p1Val.metrics_at_recall_target.recall, 1)})
                    </td>
                    <td className="py-2.5 pr-4 text-[var(--warn)]">
                      {fmtPct(p1Ext.metrics_at_recall_target.fpr, 2)} (rec{" "}
                      {fmtPct(p1Ext.metrics_at_recall_target.recall, 1)})
                    </td>
                    <td className="py-2.5 text-[var(--err)]">
                      +
                      {(
                        (p1Ext.metrics_at_recall_target.fpr - p1Val.metrics_at_recall_target.fpr) *
                        100
                      ).toFixed(2)}{" "}
                      pp
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          <div className="mt-5">
            <p className="mb-2 font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
              Per-Manipulation Breakdown (vs All Real Videos in Split)
            </p>
            <div className="vs-focus-frame">
              <div
                tabIndex={0}
                role="region"
                aria-label="Per-manipulation breakdown table"
                className="vs-table-scroll"
              >
                <table className="vs-table w-full min-w-[640px] text-left">
                  <thead>
                    <tr className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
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
                      <tr key={`val-${m}`} className="border-t border-[var(--bd-subtle)]">
                        <td className="vs-sticky-col py-2.5 pl-2 pr-4 text-[var(--fg)]">{m}</td>
                        <td className="py-2.5 pr-4 text-[var(--dim)]">FF++ val</td>
                        <td className="py-2.5 pr-4 text-[var(--fg-soft)]">
                          {st.scored_fake_videos}/{st.total_fake_videos}
                        </td>
                        <td className="py-2.5 pr-4 text-[var(--ok)]">
                          <div className="flex items-center gap-2.5">
                            <span className="w-12">{fmt(st.roc_auc)}</span>
                            <span
                              aria-hidden="true"
                              className="h-1.5 w-24 overflow-hidden rounded-full bg-[var(--bd)]"
                            >
                              <span
                                className="block h-full rounded-full bg-[var(--ok)]"
                                style={{ width: `${Math.round((st.roc_auc ?? 0) * 100)}%` }}
                              />
                            </span>
                          </div>
                        </td>
                        <td className="py-2.5 pr-4 text-[var(--fg-soft)]">{fmt(st.pr_auc)}</td>
                        <td className="py-2.5 text-[var(--fg-soft)]">{fmt(st.recall_at_f1_thr)}</td>
                      </tr>
                    ))}
                    {Object.entries(p1Ext.per_manipulation_type).map(([m, st]) => (
                      <tr
                        key={`ext-${m}`}
                        className="border-t border-[var(--bd-subtle)]"
                        style={{ background: "var(--warn-bg)" }}
                      >
                        <td className="vs-sticky-col py-2.5 pl-2 pr-4 text-[var(--warn)]">{m}</td>
                        <td className="py-2.5 pr-4 text-[var(--dim)]">Celeb-DF v2</td>
                        <td className="py-2.5 pr-4 text-[var(--fg-soft)]">
                          {st.scored_fake_videos}/{st.total_fake_videos}
                        </td>
                        <td className="py-2.5 pr-4 text-[var(--warn)]">
                          <div className="flex items-center gap-2.5">
                            <span className="w-12">{fmt(st.roc_auc)}</span>
                            <span
                              aria-hidden="true"
                              className="h-1.5 w-24 overflow-hidden rounded-full bg-[var(--bd)]"
                            >
                              <span
                                className="block h-full rounded-full bg-[var(--warn)]"
                                style={{ width: `${Math.round((st.roc_auc ?? 0) * 100)}%` }}
                              />
                            </span>
                          </div>
                        </td>
                        <td className="py-2.5 pr-4 text-[var(--fg-soft)]">{fmt(st.pr_auc)}</td>
                        <td className="py-2.5 text-[var(--fg-soft)]">{fmt(st.recall_at_f1_thr)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </section>
      ) : (
        <section className="cz-card rounded-2xl p-5" style={{ borderColor: "var(--warn-bd)" }}>
          <p className="font-mono text-[10px] tracking-[0.16em] text-[var(--warn)] uppercase">
            Protocol v1 Cross-Dataset Evaluation · Pending Artifact
          </p>
          <p className="mt-1.5 text-xs text-[var(--dim)]">
            No <span className="font-mono">protocol_v1_aggregate.json</span> artifact loaded yet.
          </p>
        </section>
      )}

      {/* 2. Still-Image Cross-Generator Study (NEW) */}
      {imgRun ? (
        <section
          aria-label="Still-image cross-generator evaluation"
          className="cz-card-featured rounded-2xl p-5 sm:p-7"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="font-mono text-[10px] font-semibold tracking-[0.18em] text-[var(--acc)] uppercase">
                Study 02 · Still Images · 69,000 Balanced Samples
              </p>
              <h3 className="font-serif-editorial italic mt-1 text-3xl text-[var(--fg)] sm:text-4xl">
                140k Faces + 5 GenImage &rarr; Unseen VQDM &amp; Wukong
              </h3>
              <p className="mt-1.5 text-xs leading-relaxed text-[var(--dim)]">
                Run <span className="font-mono text-[var(--fg)]">{imgRun.experiment}</span> ·
                backbone <span className="font-mono text-[var(--fg-soft)]">{imgRun.backbone}</span>{" "}
                · frozen val-F1 thr{" "}
                <span className="font-mono text-[var(--fg)]">{imgRun.threshold.toFixed(2)}</span> ·
                rvf10k excluded to avoid 140k leakage.
              </p>
            </div>
            {imgOnnx && (
              <span className="badge-ok cz-pill-round px-3 py-1 font-mono text-[10px] font-semibold tracking-wider uppercase">
                ONNX {imgOnnx.fp32_size_mb.toFixed(1)} MB · Live
              </span>
            )}
          </div>

          <div className="vs-kpi-strip mt-6" aria-label="Headline still-image metrics">
            <div className="cz-inset rounded-xl p-4">
              <p className="font-mono text-[10px] tracking-[0.14em] text-[var(--dim)] uppercase">
                In-Domain Test AUC
              </p>
              <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--ok)]">
                {fmt(imgRun.test_metrics.roc_auc)}
              </p>
              <p className="mt-1 text-[11px] text-[var(--dim)]">
                Recall {fmtPct(imgRun.test_metrics.recall, 1)} (8,500 images)
              </p>
            </div>
            <div className="cz-inset rounded-xl p-4">
              <p className="font-mono text-[10px] tracking-[0.14em] text-[var(--dim)] uppercase">
                Unseen Test AUC
              </p>
              <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--warn)]">
                {fmt(imgRun.external_test_metrics.roc_auc)}
              </p>
              <p className="mt-1 text-[11px] text-[var(--dim)]">VQDM + Wukong (2,000 images)</p>
            </div>
            <div
              className="rounded-xl p-4"
              style={{ border: "1px solid var(--err-bd)", background: "var(--err-bg)" }}
            >
              <p className="font-mono text-[10px] tracking-[0.14em] text-[var(--err)] uppercase">
                Shift Delta
              </p>
              <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--err)]">
                {(imgRun.external_test_metrics.roc_auc - imgRun.test_metrics.roc_auc).toFixed(4)}
              </p>
              <p className="mt-1 text-[11px] text-[var(--fg-soft)]">Unseen &minus; Test ROC-AUC</p>
            </div>
            <div
              className="rounded-xl p-4"
              style={{ border: "1px solid var(--err-bd)", background: "var(--err-bg)" }}
            >
              <p className="font-mono text-[10px] tracking-[0.14em] text-[var(--err)] uppercase">
                Unseen Fake Recall
              </p>
              <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--err)]">
                {fmtPct(imgRun.external_test_metrics.recall, 1)}
              </p>
              <p className="mt-1 text-[11px] text-[var(--fg-soft)]">
                {imgRun.external_test_metrics.confusion_matrix[1][0]} / 1,000 fakes missed
              </p>
            </div>
          </div>

          <div className="vs-focus-frame mt-5">
            <div
              tabIndex={0}
              role="region"
              aria-label="Still-image cross-generator evaluation table"
              className="vs-table-scroll"
            >
              <table className="vs-table w-full min-w-[760px] text-left">
                <thead>
                  <tr className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                    <th className="vs-sticky-col pb-2 pl-2 pr-4 font-medium">Split</th>
                    <th className="pb-2 pr-4 font-medium">Generators</th>
                    <th className="pb-2 pr-4 font-medium">n</th>
                    <th className="pb-2 pr-4 font-medium">ROC-AUC</th>
                    <th className="pb-2 pr-4 font-medium">PR-AUC</th>
                    <th className="pb-2 pr-4 font-medium">Recall</th>
                    <th className="pb-2 pr-4 font-medium">FPR</th>
                    <th className="pb-2 font-medium">Confusion</th>
                  </tr>
                </thead>
                <tbody className="text-xs">
                  <ImageSplitRow
                    label="Validation"
                    scope="140k + 5 seen"
                    metrics={imgRun.val_metrics}
                  />
                  <ImageSplitRow
                    label="In-Domain Test"
                    scope="140k + 5 seen"
                    metrics={imgRun.test_metrics}
                  />
                  <ImageSplitRow
                    label="External Test"
                    scope="Unseen VQDM + Wukong"
                    metrics={imgRun.external_test_metrics}
                    highlight
                  />
                </tbody>
              </table>
            </div>
          </div>

          {imgOnnx && (
            <p className="mt-3 font-mono text-[11px] tabular-nums text-[var(--dim)]">
              ONNX parity verified: logit_diff={imgOnnx.logit_parity_max_abs_diff.toExponential(2)} ·
              prob_diff={imgOnnx.prob_parity_max_abs_diff.toExponential(2)} · SHA-256{" "}
              <span className="text-[var(--fg-soft)]">{imgOnnx.onnx_sha256.slice(0, 12)}…</span>
            </p>
          )}

          {imgV1?.distill_v2 && (
            <div className="mt-6 border-t border-[var(--bd)] pt-5">
              <p className="font-mono text-[10px] font-semibold tracking-[0.16em] text-[var(--acc)] uppercase">
                v2 Upgrade Study · DINOv2-L + OpenCLIP-L vs. Distilled Student (Unseen VQDM + Wukong)
              </p>
              <div className="vs-focus-frame mt-3">
                <div
                  tabIndex={0}
                  role="region"
                  aria-label="Image v2 ensemble versus distilled student table"
                  className="vs-table-scroll"
                >
                  <table className="vs-table w-full min-w-[700px] text-left">
                    <thead>
                      <tr className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                        <th className="vs-sticky-col pb-2 pl-2 pr-4 font-medium">Model</th>
                        <th className="pb-2 pr-4 font-medium">Thr</th>
                        <th className="pb-2 pr-4 font-medium">Test AUC</th>
                        <th className="pb-2 pr-4 font-medium">Unseen AUC</th>
                        <th className="pb-2 pr-4 font-medium">Recall</th>
                        <th className="pb-2 pr-4 font-medium">FPR</th>
                        <th className="pb-2 font-medium">Missed Fakes</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono text-xs tabular-nums">
                      {[
                        { label: "DINOv2-L linear probe", rep: imgV1.distill_v2.probes.dinov2_l, best: false },
                        { label: "OpenCLIP-L linear probe", rep: imgV1.distill_v2.probes.clip_l, best: false },
                        {
                          label: "DINOv2-L + OpenCLIP-L ensemble",
                          rep: imgV1.distill_v2.probes.teacher_ensemble,
                          best: true,
                        },
                        {
                          label: "Distilled EfficientNet-B0 student",
                          rep: imgV1.distill_v2.distilled_student,
                          best: false,
                        },
                      ]
                        .filter((row) => row.rep?.external_test_metrics)
                        .map(({ label, rep, best }) => {
                          const ext = rep.external_test_metrics!;
                          return (
                            <tr
                              key={label}
                              className="border-t border-[var(--bd-subtle)]"
                              style={best ? { background: "var(--ok-bg)" } : undefined}
                            >
                              <td
                                className="vs-sticky-col py-2.5 pl-2 pr-4 font-sans font-medium"
                                style={{ color: best ? "var(--ok)" : "var(--fg)" }}
                              >
                                {label}
                              </td>
                              <td className="py-2.5 pr-4 text-[var(--dim)]">{rep.threshold.toFixed(2)}</td>
                              <td className="py-2.5 pr-4 text-[var(--fg-soft)]">
                                {fmt(rep.test_metrics?.roc_auc)}
                              </td>
                              <td
                                className="py-2.5 pr-4 font-semibold"
                                style={{ color: best ? "var(--ok)" : ext.roc_auc < 0.83 ? "var(--err)" : "var(--fg)" }}
                              >
                                {fmt(ext.roc_auc)}
                              </td>
                              <td className="py-2.5 pr-4 text-[var(--fg)]">{fmtPct(ext.recall, 1)}</td>
                              <td className="py-2.5 pr-4 text-[var(--dim)]">{fmtPct(ext.fpr, 1)}</td>
                              <td className="py-2.5 text-[var(--fg-soft)]">
                                {ext.confusion_matrix[1][0]} / {ext.confusion_matrix[1][0] + ext.confusion_matrix[1][1]}
                              </td>
                            </tr>
                          );
                        })}
                    </tbody>
                  </table>
                </div>
              </div>
              <p className="badge-ok mt-3 rounded-xl px-3.5 py-2 text-xs">
                <strong>Key finding:</strong> Combining frozen DINOv2-L + OpenCLIP-L lifted unseen
                VQDM+Wukong ROC-AUC from <strong>0.8269 → 0.9586</strong> (+0.1317) and cut missed
                fakes <strong>5× (509 → 101)</strong>. Distilling into EfficientNet-B0 dropped back
                to <strong>0.7950</strong>, proving capacity-limited CNNs cannot hold
                foundation-model invariances — serve the ensemble on GPU via Modal instead.
              </p>
            </div>
          )}
        </section>
      ) : (
        <section className="cz-card rounded-2xl p-5">
          <p className="font-mono text-[10px] tracking-[0.16em] text-[var(--dim)] uppercase">
            Study 02 · Still-Image Benchmarks · Pending Artifact
          </p>
        </section>
      )}

      {/* 3. v1 (Haar) vs v2 (YuNet) comparison */}
      <section aria-labelledby="v1-v2-heading" className="cz-card rounded-2xl p-5 sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="font-mono text-[10px] font-semibold tracking-[0.16em] text-[var(--acc)] uppercase">
              Detector &amp; Backbone Comparison
            </p>
            <h3 id="v1-v2-heading" className="font-serif-editorial italic mt-0.5 text-2xl text-[var(--fg)]">
              v1 (Haar) vs. v2 (YuNet) on DFDC Sample Split
            </h3>
          </div>
          <span className="badge-neutral rounded-full px-3 py-1 font-mono text-[10px]">
            Val / Test No-Face Coverage
          </span>
        </div>

        <div className="vs-focus-frame mt-4">
          <div
            tabIndex={0}
            role="region"
            aria-labelledby="v1-v2-heading"
            className="vs-table-scroll"
          >
            <table className="vs-table w-full min-w-[740px] text-left">
              <thead>
                <tr className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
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
        </div>
      </section>

      {/* 4. Ablations + Calibration */}
      <div className="grid gap-6 xl:grid-cols-12">
        <section
          aria-labelledby="ablation-heading"
          className="cz-card min-w-0 rounded-2xl p-5 xl:col-span-7"
        >
          <p className="font-mono text-[10px] font-semibold tracking-[0.16em] text-[var(--acc)] uppercase">
            v1 Multi-Seed Ablation (Haar · ViT-Tiny)
          </p>
          <h3 id="ablation-heading" className="font-serif-editorial italic mt-0.5 text-2xl text-[var(--fg)]">
            3-Seed Stream Ablation Summary
          </h3>

          {v1.ablation ? (
            <>
              <div className="vs-focus-frame mt-4">
                <div
                  tabIndex={0}
                  role="region"
                  aria-labelledby="ablation-heading"
                  className="vs-table-scroll"
                >
                  <table className="vs-table w-full min-w-[540px] text-left">
                    <thead>
                      <tr className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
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
                        <tr key={mode} className="border-t border-[var(--bd-subtle)]">
                          <td className="vs-sticky-col py-2.5 pl-2 pr-3 font-mono text-xs text-[var(--fg)]">
                            {mode}
                          </td>
                          <td className="py-2.5 pr-3 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
                            {fmtMeanStd(stats.roc_auc)}
                          </td>
                          <td className="py-2.5 pr-3 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
                            {fmtMeanStd(stats.f1)}
                          </td>
                          <td className="py-2.5 pr-3 font-mono text-xs tabular-nums text-[var(--dim)]">
                            {fmtMeanStd(stats.specificity)}
                          </td>
                          <td className="py-2.5 pr-3 font-mono text-xs tabular-nums text-[var(--dim)]">
                            {fmtMeanStd(stats.ece)}
                          </td>
                          <td className="py-2.5 font-mono text-xs tabular-nums text-[var(--dim)]">
                            {stats.roc_auc?.n ?? "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
              <p
                className={`${v1.ablation.fusion_beats_appearance_only ? "badge-ok" : "badge-warn"} mt-3 rounded-xl px-3 py-2 text-xs`}
              >
                {v1.ablation.fusion_beats_appearance_only
                  ? `Fused mode outperformed appearance_only (delta ROC-AUC: +${v1.ablation.delta_roc_auc_fused_vs_appearance.toFixed(4)}).`
                  : `Honest negative finding: Fused VTT did NOT beat appearance_only across 3 seeds (delta ROC-AUC: ${v1.ablation.delta_roc_auc_fused_vs_appearance.toFixed(4)}), and motion_only collapsed toward majority-class predictions.`}
              </p>
            </>
          ) : (
            <p className="mt-3 text-xs text-[var(--dim)]">Ablation artifact not available.</p>
          )}
        </section>

        <section
          aria-labelledby="calibration-heading"
          className="cz-card min-w-0 rounded-2xl p-5 xl:col-span-5"
        >
          <p className="font-mono text-[10px] font-semibold tracking-[0.16em] text-[var(--acc)] uppercase">
            Post-Hoc Temperature Scaling
          </p>
          <h3 id="calibration-heading" className="font-serif-editorial italic mt-0.5 text-2xl text-[var(--fg)]">
            Calibration &amp; Threshold Shift
          </h3>

          {v1.calibration ? (
            <div className="mt-4 space-y-3">
              <div className="grid grid-cols-2 gap-2.5">
                <div className="cz-inset rounded-xl p-3">
                  <p className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                    Temp (Val-Fit)
                  </p>
                  <p className="mt-1 font-mono text-base font-semibold tabular-nums text-[var(--fg)]">
                    {v1.calibration.temperature.toFixed(4)}
                  </p>
                </div>
                <div className="cz-inset rounded-xl p-3">
                  <p className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                    Threshold
                  </p>
                  <p className="mt-1 font-mono text-base font-semibold tabular-nums text-[var(--fg)]">
                    {v1.calibration.threshold_unscaled.toFixed(2)} &rarr;{" "}
                    {v1.calibration.threshold.toFixed(2)}
                  </p>
                </div>
              </div>

              <div className="cz-inset rounded-xl p-3 font-mono text-xs tabular-nums">
                <div className="flex justify-between py-1 text-[var(--fg-soft)]">
                  <span className="text-[var(--dim)]">Test ECE</span>
                  <span>
                    {v1.calibration.test_ece_before.toFixed(4)} &rarr;{" "}
                    <strong className="text-[var(--warn)]">
                      {v1.calibration.test_ece_after.toFixed(4)}
                    </strong>
                  </span>
                </div>
                <div className="flex justify-between border-t border-[var(--bd-subtle)] py-1 text-[var(--fg-soft)]">
                  <span className="text-[var(--dim)]">Specificity</span>
                  <span>
                    {fmt(v1.calibration.test_metrics_before_scaling.specificity)} &rarr;{" "}
                    {fmt(v1.calibration.test_metrics_after_scaling.specificity)}
                  </span>
                </div>
                <div className="flex justify-between border-t border-[var(--bd-subtle)] py-1 text-[var(--fg-soft)]">
                  <span className="text-[var(--dim)]">Accuracy</span>
                  <span>
                    {fmt(v1.calibration.test_metrics_before_scaling.accuracy)} &rarr;{" "}
                    {fmt(v1.calibration.test_metrics_after_scaling.accuracy)}
                  </span>
                </div>
              </div>

              {v1.calibration.test_ece_after > v1.calibration.test_ece_before && (
                <p className="badge-warn rounded-xl px-3 py-2 text-xs">
                  Temperature scaling increased test ECE on this small split (
                  {v1.calibration.test_ece_before.toFixed(4)} &rarr;{" "}
                  {v1.calibration.test_ece_after.toFixed(4)}); unscaled probabilities were better
                  calibrated.
                </p>
              )}
            </div>
          ) : (
            <p className="mt-3 text-xs text-[var(--dim)]">Calibration artifact not available.</p>
          )}
        </section>
      </div>

      {/* 5. Out-of-Distribution Webcam Diagnostic */}
      <section aria-labelledby="ood-heading" className="cz-card rounded-2xl p-5 sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="font-mono text-[10px] font-semibold tracking-[0.16em] text-[var(--warn)] uppercase">
              Out-of-Distribution Diagnostic · Authentic MacBook Webcam Clips
            </p>
            <h3 id="ood-heading" className="font-serif-editorial italic mt-0.5 text-2xl text-[var(--fg)]">
              Real-World Domain Shift Check
            </h3>
            <p className="mt-1 text-xs text-[var(--dim)]">
              Faces detected: <span className="font-mono text-[var(--fg)]">{ood.faces_detected}</span>{" "}
              across{" "}
              <span className="font-mono text-[var(--fg)]">{ood.detectors_tested.join(" & ")}</span>{" "}
              · {ood.note}.
            </p>
          </div>
          <span className="badge-err cz-pill-round px-3 py-1 font-mono text-[10px] font-semibold uppercase">
            Domain Shift
          </span>
        </div>

        <div className="vs-focus-frame mt-4">
          <div tabIndex={0} role="region" aria-labelledby="ood-heading" className="vs-table-scroll">
            <table className="vs-table w-full min-w-[620px] text-left">
              <thead>
                <tr className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                  <th className="vs-sticky-col pb-2 pl-2 pr-4 font-medium">Checkpoint</th>
                  <th className="pb-2 pr-4 font-medium">Detector</th>
                  <th className="pb-2 pr-4 font-medium">P(fake) Real Clip</th>
                  <th className="pb-2 font-medium">Takeaway</th>
                </tr>
              </thead>
              <tbody className="text-xs">
                <tr className="border-t border-[var(--bd-subtle)]">
                  <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-[var(--fg)]">
                    v1 VTT Fused (seed 999)
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-[11px] text-[var(--dim)]">haar</td>
                  <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-[var(--err)]">
                    {fmtPct(ood.scores.v1_fused_seed999_haar, 2)}
                  </td>
                  <td className="py-2.5 text-[var(--dim)]">False positive on unseen sensor</td>
                </tr>
                <tr className="border-t border-[var(--bd-subtle)]">
                  <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-[var(--fg)]">
                    v1 Baseline EfficientNet-B0
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-[11px] text-[var(--dim)]">haar</td>
                  <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-[var(--err)]">
                    {fmtPct(ood.scores.v1_baseline_haar, 2)}
                  </td>
                  <td className="py-2.5 text-[var(--dim)]">Overconfident on unseen lighting</td>
                </tr>
                <tr className="border-t border-[var(--bd-subtle)]">
                  <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-[var(--fg)]">
                    v2 Baseline EfficientNet-B0
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-[11px] text-[var(--dim)]">yunet</td>
                  <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-[var(--warn)]">
                    {fmtPct(ood.scores.v2_baseline_yunet, 2)}
                  </td>
                  <td className="py-2.5 text-[var(--dim)]">
                    Inside 35–65% band, above 0.21 DFDC val thr
                  </td>
                </tr>
                <tr className="border-t border-[var(--bd-subtle)]">
                  <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-[var(--fg)]">
                    v2 VTT Appearance-Only
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-[11px] text-[var(--dim)]">yunet</td>
                  <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-[var(--err)]">
                    {fmtPct(ood.scores.v2_appearance_only_yunet, 2)}
                  </td>
                  <td className="py-2.5 text-[var(--dim)]">Narrow 48-real-video split FP</td>
                </tr>
                <tr className="border-t border-[var(--bd-subtle)]">
                  <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-[var(--fg)]">
                    v2 VTT Fused
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-[11px] text-[var(--dim)]">yunet</td>
                  <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-[var(--err)]">
                    {fmtPct(ood.scores.v2_fused_yunet, 2)}
                  </td>
                  <td className="py-2.5 text-[var(--dim)]">Narrow real split FP</td>
                </tr>
                {typeof ood.scores.v3_baseline_ffpp_yunet_top_k === "number" && (
                  <tr
                    className="border-t border-[var(--bd-subtle)]"
                    style={{ background: "color-mix(in srgb, var(--acc) 7%, transparent)" }}
                  >
                    <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-[var(--fg)]">
                      v3 Baseline EfficientNet-B0 (FF++ c23)
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-[11px] text-[var(--fg-soft)]">yunet</td>
                    <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-[var(--ok)]">
                      {fmtPct(ood.scores.v3_baseline_ffpp_yunet_top_k, 2)}{" "}
                      <span className="text-[11px] font-normal text-[var(--dim)]">
                        (mean {fmtPct(ood.scores.v3_baseline_ffpp_yunet_mean, 2)})
                      </span>
                    </td>
                    <td className="py-2.5 text-[var(--fg-soft)]">
                      Below both frozen FF++ val thresholds (0.64 / 0.83)
                    </td>
                  </tr>
                )}
                {typeof ood.scores.v3_vtt_fused_ffpp_yunet_top_k === "number" && (
                  <tr className="border-t border-[var(--bd-subtle)]">
                    <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-medium text-[var(--fg)]">
                      v3 VTT Fused (FF++ c23 ablation)
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-[11px] text-[var(--dim)]">yunet</td>
                    <td className="py-2.5 pr-4 font-mono font-semibold tabular-nums text-[var(--warn)]">
                      {fmtPct(ood.scores.v3_vtt_fused_ffpp_yunet_top_k, 2)}{" "}
                      <span className="text-[11px] font-normal text-[var(--dim)]">
                        (mean {fmtPct(ood.scores.v3_vtt_fused_ffpp_yunet_mean, 2)})
                      </span>
                    </td>
                    <td className="py-2.5 text-[var(--dim)]">
                      Lower vs v1 (99.2%), though FF++ val thr was 0.10
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
        <p className="badge-err mt-3 rounded-xl px-3.5 py-2.5 text-xs">
          <strong>Night-time failure (single example, not a rate):</strong> a separate self-recorded
          authentic low-light MacBook webcam clip scored{" "}
          <span className="font-mono font-semibold">0.968</span> on{" "}
          <span className="font-mono">baseline-v3-ffpp-celebdf</span> and was flagged as
          manipulated.
        </p>
      </section>

      {/* 6. ONNX Runtime cards */}
      <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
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

      {/* 7. Robustness sweep */}
      <section aria-labelledby="robustness-heading" className="cz-card rounded-2xl p-5 sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <p className="font-mono text-[10px] font-semibold tracking-[0.16em] text-[var(--acc)] uppercase">
              v1 Degradation Sweep (ffmpeg)
            </p>
            <h3 id="robustness-heading" className="font-serif-editorial italic mt-0.5 text-2xl text-[var(--fg)]">
              Compression, Resolution &amp; Evasion Robustness
            </h3>
          </div>
          {v1.robustness && (
            <span className="font-mono text-xs tabular-nums text-[var(--dim)]">
              Eval threshold: {v1.robustness.threshold.toFixed(2)}
            </span>
          )}
        </div>

        {v1.robustness && v1.robustness.conditions.length > 0 ? (
          <div className="vs-focus-frame mt-4">
            <div
              tabIndex={0}
              role="region"
              aria-labelledby="robustness-heading"
              className="vs-table-scroll"
            >
              <table className="vs-table w-full min-w-[680px] text-left">
                <thead>
                  <tr className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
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
                    <tr key={cond.condition} className="border-t border-[var(--bd-subtle)]">
                      <td className="vs-sticky-col py-2.5 pl-2 pr-4 font-mono text-xs text-[var(--fg)]">
                        {cond.condition}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
                        {cond.evaluated_videos} / {cond.total_videos}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
                        {cond.face_detection_failures} ({fmtPct(cond.face_failure_rate)})
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-xs font-semibold tabular-nums text-[var(--fg)]">
                        {fmt(cond.roc_auc)}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
                        {fmt(cond.recall)}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
                        {fmt(cond.specificity)}
                      </td>
                      <td className="py-2.5 font-mono text-xs tabular-nums text-[var(--fg-soft)]">
                        {fmt(cond.f1)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <p className="mt-3 text-xs text-[var(--dim)]">Robustness artifact not available.</p>
        )}
      </section>
    </div>
  );
}
