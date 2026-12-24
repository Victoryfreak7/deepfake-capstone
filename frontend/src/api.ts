import type {
  CreateJobResponse,
  ExplanationOutput,
  JobRecord,
  UserInfo,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") || "http://localhost:8000";
const TOKEN_STORAGE_KEY = "deepfake_capstone_jwt";

export function getStoredToken(): string | null {
  return sessionStorage.getItem(TOKEN_STORAGE_KEY);
}

export function setStoredToken(token: string | null): void {
  if (token) {
    sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
  } else {
    sessionStorage.removeItem(TOKEN_STORAGE_KEY);
  }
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
    throw new Error(detail);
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

export async function fetchCurrentUser(): Promise<UserInfo> {
  return apiRequest<UserInfo>("/v1/auth/me");
}

export async function createJob(filename: string, contentType: string, consent: boolean): Promise<CreateJobResponse> {
  return apiRequest<CreateJobResponse>("/v1/jobs", {
    method: "POST",
    body: JSON.stringify({ filename, content_type: contentType, consent }),
  });
}

export function uploadToPresignedPost(
  url: string,
  fields: Record<string, string>,
  file: File,
  onProgress: (percent: number) => void,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    Object.entries(fields).forEach(([key, val]) => formData.append(key, val));
    formData.append("file", file);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", url, true);
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        onProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress(100);
        resolve();
      } else {
        reject(new Error(`Storage upload failed with status ${xhr.status}`));
      }
    };
    xhr.onerror = () => reject(new Error("Network error uploading file to storage."));
    xhr.send(formData);
  });
}

export async function startJob(jobId: string): Promise<JobRecord> {
  return apiRequest<JobRecord>(`/v1/jobs/${jobId}/start`, { method: "POST" });
}

export async function listJobs(): Promise<JobRecord[]> {
  const data = await apiRequest<{ jobs: JobRecord[] }>("/v1/jobs");
  return data.jobs;
}

export async function getJob(jobId: string): Promise<JobRecord> {
  return apiRequest<JobRecord>(`/v1/jobs/${jobId}`);
}

export async function getVideoUrl(jobId: string): Promise<string> {
  const data = await apiRequest<{ url: string }>(`/v1/jobs/${jobId}/video-url`);
  return data.url;
}

export async function requestExplanation(jobId: string): Promise<ExplanationOutput> {
  return apiRequest<ExplanationOutput>(`/v1/jobs/${jobId}/explain`, { method: "POST" });
}

export async function deleteJob(jobId: string): Promise<void> {
  return apiRequest<void>(`/v1/jobs/${jobId}`, { method: "DELETE" });
}
