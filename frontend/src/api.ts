import type {
  BenchmarksResponse,
  CreateJobResponse,
  ExplanationOutput,
  JobRecord,
  UserInfo,
} from "./types";

const ENV_API_BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim().replace(/\/$/, "") || "";
const IS_LOCAL_HOST =
  typeof window !== "undefined" &&
  (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1");
export const IS_STATIC_DEMO_MODE = !ENV_API_BASE && !IS_LOCAL_HOST;
const API_BASE = ENV_API_BASE || (IS_LOCAL_HOST ? "http://localhost:8000" : "");
const TOKEN_STORAGE_KEY = "deepfake_capstone_jwt";
const SESSION_EXPIRED_MESSAGE = "Your session has expired. Please sign in again.";

export type SessionExpiredHandler = (message: string) => void;

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export class SessionExpiredError extends ApiError {
  constructor(message: string = SESSION_EXPIRED_MESSAGE) {
    super(message, 401);
    this.name = "SessionExpiredError";
  }
}

let sessionExpiredHandler: SessionExpiredHandler | null = null;

export function setSessionExpiredHandler(
  handler: SessionExpiredHandler | null,
): () => void {
  sessionExpiredHandler = handler;
  return () => {
    if (sessionExpiredHandler === handler) {
      sessionExpiredHandler = null;
    }
  };
}

export function getStoredToken(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setStoredToken(token: string | null): void {
  try {
    if (token) {
      sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
    } else {
      sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  } catch {
    // ignore storage access restrictions
  }
}

export function resolveApiUrl(url: string): string {
  if (url.startsWith("/")) {
    return `${API_BASE}${url}`;
  }
  return url;
}

function isPublicAuthPath(path: string): boolean {
  return path.startsWith("/v1/auth/login") || path.startsWith("/v1/auth/register");
}

async function apiRequest<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getStoredToken();
  const headers = new Headers(init.headers);
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const resp = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!resp.ok) {
    let detail = `Request failed (${resp.status})`;
    try {
      const payload = (await resp.json()) as { detail?: string };
      if (payload.detail) detail = payload.detail;
    } catch {
      // ignore non-JSON error
    }

    if (resp.status === 401 && !isPublicAuthPath(path)) {
      const currentToken = getStoredToken();
      if (!token || currentToken === token) {
        setStoredToken(null);
      }
      // Only trigger session expiration if a newer token has not already replaced the expired one.
      if (!token || getStoredToken() === null) {
        sessionExpiredHandler?.(SESSION_EXPIRED_MESSAGE);
        throw new SessionExpiredError(SESSION_EXPIRED_MESSAGE);
      }
    }

    throw new ApiError(detail, resp.status);
  }
  if (resp.status === 204) {
    return undefined as T;
  }
  return (await resp.json()) as T;
}

export async function registerUser(email: string, password: string): Promise<UserInfo> {
  return apiRequest<UserInfo>("/v1/auth/register", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
}

export async function loginUser(email: string, password: string): Promise<{ access_token: string }> {
  return apiRequest<{ access_token: string }>("/v1/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
}

export async function fetchCurrentUser(signal?: AbortSignal): Promise<UserInfo> {
  return apiRequest<UserInfo>("/v1/auth/me", { signal });
}

export async function fetchBenchmarks(signal?: AbortSignal): Promise<BenchmarksResponse> {
  if (IS_STATIC_DEMO_MODE) {
    const resp = await fetch("/benchmarks.json", { signal });
    if (!resp.ok) {
      throw new ApiError(`Failed to load static benchmarks snapshot (${resp.status})`, resp.status);
    }
    return (await resp.json()) as BenchmarksResponse;
  }
  return apiRequest<BenchmarksResponse>("/v1/benchmarks", { signal });
}

export async function createJob(
  filename: string,
  contentType: string,
  consent: boolean,
): Promise<CreateJobResponse> {
  return apiRequest<CreateJobResponse>("/v1/jobs", {
    method: "POST",
    body: JSON.stringify({ filename, content_type: contentType, consent }),
  });
}

function uploadPutAttempt(
  url: string,
  contentType: string,
  file: File,
  onProgress: (percent: number) => void,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", url, true);
    xhr.timeout = 180_000;
    xhr.setRequestHeader("Content-Type", contentType);
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        onProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress(100);
        resolve();
        return;
      }
      const raw = (xhr.responseText || "").trim().slice(0, 200);
      const err = new ApiError(
        `Private storage upload failed (${xhr.status})${raw ? `: ${raw}` : "."}`,
        xhr.status,
      );
      reject(err);
    };
    xhr.onerror = () =>
      reject(new ApiError("Network error uploading file to storage (connection dropped).", 0));
    xhr.ontimeout = () =>
      reject(new ApiError("Storage upload timed out after 3 minutes.", 408));
    xhr.onabort = () => reject(new ApiError("Upload was aborted.", -1));
    xhr.send(file);
  });
}

async function uploadPutWithProgress(
  url: string,
  contentType: string,
  file: File,
  onProgress: (percent: number) => void,
): Promise<void> {
  const maxAttempts = 3;
  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    try {
      await uploadPutAttempt(url, contentType, file, onProgress);
      return;
    } catch (err) {
      const status = err instanceof ApiError ? err.status : -1;
      const retryable = status === 0 || status === 408 || status === 429 || status >= 500;
      if (!retryable || attempt === maxAttempts) {
        throw err;
      }
      onProgress(0);
      await new Promise((r) => window.setTimeout(r, 1200 * attempt));
    }
  }
}

export async function uploadToPresignedPost(
  url: string,
  fields: Record<string, string>,
  file: File,
  onProgress: (percent: number) => void,
): Promise<void> {
  if (fields.provider === "vercel_blob") {
    const token = getStoredToken();
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (token) headers.Authorization = `Bearer ${token}`;
    const signResp = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify({ job_id: fields.job_id }),
    });
    if (!signResp.ok) {
      let detail = `Failed to authorize upload (${signResp.status})`;
      try {
        const parsed = (await signResp.json()) as { detail?: string };
        if (parsed.detail) detail = parsed.detail;
      } catch {
        // ignore non-JSON response
      }
      throw new Error(detail);
    }
    const signed = (await signResp.json()) as { url: string; content_type: string };
    await uploadPutWithProgress(signed.url, signed.content_type, file, onProgress);
    return;
  }

  return new Promise((resolve, reject) => {
    const formData = new FormData();
    Object.entries(fields).forEach(([key, val]) => formData.append(key, val));
    formData.append("file", file);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", resolveApiUrl(url), true);
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        onProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress(100);
        resolve();
        return;
      }
      let detail = `Storage upload failed with status ${xhr.status}`;
      try {
        const parsed = JSON.parse(xhr.responseText) as { detail?: string };
        if (parsed.detail) detail = parsed.detail;
      } catch {
        // ignore non-JSON storage response
      }
      reject(new Error(detail));
    };
    xhr.onerror = () => reject(new Error("Network error uploading file to storage."));
    xhr.onabort = () => reject(new Error("Upload was aborted."));
    xhr.send(formData);
  });
}

export async function startJob(jobId: string): Promise<JobRecord> {
  return apiRequest<JobRecord>(`/v1/jobs/${jobId}/start`, { method: "POST" });
}

export async function listJobs(signal?: AbortSignal): Promise<JobRecord[]> {
  const data = await apiRequest<{ jobs: JobRecord[] }>("/v1/jobs", { signal });
  return data.jobs;
}

export async function getJob(jobId: string, signal?: AbortSignal): Promise<JobRecord> {
  return apiRequest<JobRecord>(`/v1/jobs/${jobId}`, { signal });
}

export async function getVideoUrl(jobId: string, signal?: AbortSignal): Promise<string> {
  const data = await apiRequest<{ url: string }>(`/v1/jobs/${jobId}/video-url`, { signal });
  if (data.url.startsWith("/api/blob-video-url")) {
    const token = getStoredToken();
    const headers = new Headers();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const signResp = await fetch(data.url, { headers, signal });
    if (!signResp.ok) {
      throw new ApiError(`Failed to authorize video playback (${signResp.status})`, signResp.status);
    }
    const signed = (await signResp.json()) as { url: string };
    return signed.url;
  }
  return resolveApiUrl(data.url);
}

export async function requestExplanation(
  jobId: string,
  signal?: AbortSignal,
): Promise<ExplanationOutput> {
  return apiRequest<ExplanationOutput>(`/v1/jobs/${jobId}/explain`, {
    method: "POST",
    signal,
  });
}

export async function deleteJob(jobId: string): Promise<void> {
  return apiRequest<void>(`/v1/jobs/${jobId}`, { method: "DELETE" });
}
