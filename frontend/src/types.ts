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
  metadata?: Record<string, unknown>;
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
