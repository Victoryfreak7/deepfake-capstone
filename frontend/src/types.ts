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

export interface OODWebcamCheck {
  faces_detected: string;
  detectors_tested: string[];
  scores: {
    v1_fused_seed999_haar: number;
    v1_baseline_haar: number;
    v2_baseline_yunet: number;
    v2_appearance_only_yunet: number;
    v2_fused_yunet: number;
  };
  note: string;
}

export interface BenchmarksResponse {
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
