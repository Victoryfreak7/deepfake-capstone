export type Verdict =
  | "likely_manipulated"
  | "uncertain"
  | "likely_authentic"
  | "no_face";

export type JobStatus =
  | "pending_upload"
  | "queued"
  | "processing"
  | "completed"
  | "no_face"
  | "failed";

export interface SegmentScore {
  start_sec: number;
  end_sec: number;
  score: number;
  appearance_score?: number;
  motion_score?: number;
}

export interface C2paMetadata {
  available: boolean;
  status: "present" | "absent" | "unavailable" | "error";
  active_manifest: string | null;
  claim_generator: string | null;
  title: string | null;
  issuer: string | null;
  validation_state: string | null;
  validation_codes: string[];
  assertions: string[];
  note: string;
}

export interface InferenceResultJson {
  model_version: string;
  status: "ok" | "no_face";
  verdict: Verdict;
  probability: number | null;
  stream_scores: {
    appearance?: number | null;
    motion?: number | null;
  };
  segments: SegmentScore[];
  metadata?: {
    c2pa?: C2paMetadata;
    [key: string]: unknown;
  };
}

export interface CitedSegment {
  start_sec: number;
  end_sec: number;
  score: number;
  note: string;
}

export interface ExplanationOutput {
  summary: string;
  confidence_note: string;
  cited_segments: CitedSegment[];
  disclaimer: string;
  mode: string;
  validation_passed: boolean;
  fallback_reason?: string | null;
  latency_ms: number;
  estimated_cost_usd: number;
}

export interface JobRecord {
  id: string;
  owner_id: string;
  status: JobStatus;
  storage_key: string;
  model_version: string;
  result_json: InferenceResultJson | null;
  explanation_json: ExplanationOutput | null;
  error: string | null;
  consent_at: string;
  expires_at: string;
  created_at: string;
  completed_at: string | null;
}

export interface CreateJobResponse {
  job: JobRecord;
  upload: {
    url: string;
    fields: Record<string, string>;
  };
  max_upload_bytes: number;
}

export interface UserInfo {
  id: string;
  email: string;
}

export interface ClassificationMetrics {
  accuracy: number;
  roc_auc: number;
  precision: number;
  recall: number;
  specificity: number;
  f1: number;
  threshold: number;
  ece: number;
  confusion_matrix?: number[][];
  support_real?: number;
  support_fake?: number;
}

export interface RunBenchmarkResult {
  model: string;
  mode?: string;
  seed: number;
  device?: string;
  amp?: boolean;
  batch_size?: number;
  threshold_selected_on?: string;
  threshold: number;
  val_metrics: ClassificationMetrics;
  test_metrics: ClassificationMetrics;
  val_no_face_count?: number;
  test_no_face_count?: number;
  checkpoint_path?: string;
}

export interface MeanStdMetric {
  mean: number;
  std: number;
  n: number;
}

export interface AblationModeSummary {
  accuracy: MeanStdMetric;
  roc_auc: MeanStdMetric;
  precision: MeanStdMetric;
  recall: MeanStdMetric;
  specificity: MeanStdMetric;
  f1: MeanStdMetric;
  ece: MeanStdMetric;
}

export interface AblationReport {
  summary: Record<string, AblationModeSummary>;
  fusion_beats_appearance_only: boolean;
  delta_roc_auc_fused_vs_appearance: number;
  baseline?: RunBenchmarkResult | null;
}

export interface RobustnessCondition {
  condition: string;
  total_videos: number;
  evaluated_videos: number;
  face_detection_failures: number;
  face_failure_rate: number;
  decode_failures: number;
  roc_auc: number | null;
  recall: number | null;
  specificity: number | null;
  f1: number | null;
  accuracy: number | null;
}

export interface RobustnessReport {
  threshold: number;
  conditions: RobustnessCondition[];
  plot_path?: string | null;
}

export interface CalibrationReport {
  source_run_json?: string;
  fitted_on?: string;
  temperature: number;
  test_ece_before: number;
  test_ece_after: number;
  threshold_unscaled: number;
  threshold: number;
  test_metrics_before_scaling: ClassificationMetrics;
  test_metrics_after_scaling: ClassificationMetrics;
  plots?: Record<string, string | null>;
  saliency?: {
    correct?: unknown[];
    wrong?: unknown[];
    grid_path?: string | null;
    examples?: unknown[];
  } | null;
}

export interface OnnxLatencyProfile {
  runs: number;
  batch_clips: number;
  p50_ms: number;
  p95_ms: number;
  mean_ms: number;
}

export interface OnnxBenchmarkDetail {
  hardware?: string;
  peak_rss_mb?: number;
  profiles?: Record<string, OnnxLatencyProfile>;
}

export interface OnnxBenchmarkReport {
  onnx_path?: string;
  fp32_size_mb?: number;
  parity_max_abs_diff?: number;
  parity_atol?: number;
  parity_passed?: boolean;
  int8_path?: string | null;
  int8_size_mb?: number | null;
  hardware?: string;
  fp32_benchmark?: OnnxBenchmarkDetail | null;
  int8_benchmark?: OnnxBenchmarkDetail | null;
  auc_comparison?: Record<string, unknown> | null;
  [key: string]: unknown;
}

export interface BootstrapCI {
  point: number;
  low: number;
  high: number;
  n_resamples: number;
  ci: number;
}

export interface SystemMetricsWithFpr extends ClassificationMetrics {
  pr_auc: number;
  fpr: number;
}

export interface ManipulationStats {
  total_fake_videos: number;
  scored_fake_videos: number;
  no_face_fake_videos: number;
  roc_auc: number | null;
  pr_auc: number | null;
  recall_at_f1_thr: number | null;
  recall_at_target_thr: number | null;
}

export interface ProtocolV1Summary {
  metrics_scope: string;
  total_videos: number;
  scored_videos: number;
  no_face_count: number;
  decode_error_count: number;
  coverage_rate: number;
  no_face_rate: number;
  target_recall: number;
  threshold_f1: number;
  threshold_recall_target: number;
  metrics_at_f1_threshold: SystemMetricsWithFpr;
  metrics_at_recall_target: SystemMetricsWithFpr;
  bootstrap_95_ci_at_f1_threshold: Record<string, BootstrapCI>;
  bootstrap_95_ci_at_recall_target: Record<string, BootstrapCI>;
  per_manipulation_type: Record<string, ManipulationStats>;
}

export interface ProtocolV1ReleaseManifest {
  protocol_version: string;
  release_id: string;
  frozen_at_utc: string;
  git_commit: string;
  onnx_filename: string;
  onnx_sha256: string;
  checkpoint_sha256: string;
  yunet_sha256?: string | null;
  selection_metric: string;
  target_recall: number;
  threshold_f1: number;
  threshold_recall_target: number;
  ffpp_val_coverage_rate: number;
  ffpp_val_roc_auc: number;
}

export interface ProtocolV1Benchmarks {
  release_manifest: ProtocolV1ReleaseManifest | null;
  aggregate: {
    protocol_version: string;
    release_manifest: ProtocolV1ReleaseManifest;
    ffpp_validation: ProtocolV1Summary;
    celebdf_external_once: ProtocolV1Summary;
  } | null;
  onnx_benchmark: OnnxBenchmarkReport | null;
  ffpp_val_summary: ProtocolV1Summary | null;
  celebdf_eval_lock: Record<string, unknown> | null;
}

export interface OODWebcamCheck {
  faces_detected: string;
  detectors_tested: string[];
  scores: {
    v1_fused_seed999_haar: number;
    v1_baseline_haar: number;
    v2_baseline_yunet: number;
    v2_appearance_only_yunet: number;
    v2_fused_yunet: number;
    v3_baseline_ffpp_yunet_top_k?: number | null;
    v3_baseline_ffpp_yunet_mean?: number | null;
    v3_vtt_fused_ffpp_yunet_top_k?: number | null;
    v3_vtt_fused_ffpp_yunet_mean?: number | null;
  };
  note: string;
}

export interface ImageSplitMetrics {
  n: number;
  threshold: number;
  roc_auc: number;
  pr_auc: number;
  f1: number;
  recall: number;
  specificity: number;
  fpr: number;
  confusion_matrix: number[][];
}

export interface ImageBaselineReport {
  experiment: string;
  backbone: string;
  seed: number;
  threshold_selected_on: string;
  threshold: number;
  val_metrics: ImageSplitMetrics;
  test_metrics: ImageSplitMetrics;
  external_test_metrics: ImageSplitMetrics;
}

export interface ImageOnnxBenchmark {
  model: string;
  backbone: string;
  checkpoint_sha256: string;
  onnx_filename: string;
  onnx_sha256: string;
  fp32_size_mb: number;
  image_size: number;
  logit_parity_max_abs_diff: number;
  prob_parity_max_abs_diff: number;
  parity_atol: number;
  parity_passed: boolean;
}

export interface ImageProbeReport {
  model: string;
  threshold_selected_on: string;
  threshold: number;
  val_metrics: ImageSplitMetrics;
  test_metrics?: ImageSplitMetrics;
  external_test_metrics?: ImageSplitMetrics;
}

export interface ImageDistillV2Report {
  experiment: string;
  seed: number;
  aug_views: number;
  probes: Record<string, ImageProbeReport>;
  distilled_student: ImageProbeReport & {
    backbone: string;
    kd_alpha: number;
    kd_temperature: number;
  };
}

export interface ImageV1Benchmarks {
  baseline: ImageBaselineReport | null;
  onnx_benchmark: ImageOnnxBenchmark | null;
  distill_v2?: ImageDistillV2Report | null;
}

export interface BenchmarksResponse {
  protocol_v1: ProtocolV1Benchmarks;
  image_v1?: ImageV1Benchmarks | null;
  v1: {
    baseline: RunBenchmarkResult | null;
    ablation: AblationReport | null;
    robustness: RobustnessReport | null;
    calibration: CalibrationReport | null;
    onnx_benchmark: OnnxBenchmarkReport | null;
    cross_dataset: Record<string, unknown> | null;
  };
  v2: {
    baseline: RunBenchmarkResult | null;
    vtt_appearance_only_seed42: RunBenchmarkResult | null;
    vtt_fused_seed42: RunBenchmarkResult | null;
    onnx_benchmark: OnnxBenchmarkReport | null;
  };
  ood_webcam_check: OODWebcamCheck;
}
