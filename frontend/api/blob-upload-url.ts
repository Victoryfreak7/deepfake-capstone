import { issueSignedToken, presignUrl } from "@vercel/blob";

const MAX_UPLOAD_BYTES = 104_857_600; // 100 MiB
const URL_TTL_MS = 5 * 60 * 1000;
const EXT_TO_CONTENT_TYPE: Record<string, string> = {
  ".mp4": "video/mp4",
  ".mov": "video/quicktime",
  ".webm": "video/webm",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".png": "image/png",
  ".webp": "image/webp",
};

function getBackendBaseUrl(): string {
  return (process.env.BACKEND_API_URL || process.env.VITE_API_BASE_URL || "")
    .trim()
    .replace(/\/$/, "");
}

function inferContentType(storageKey: string): string | null {
  const lower = storageKey.toLowerCase();
  for (const [ext, mime] of Object.entries(EXT_TO_CONTENT_TYPE)) {
    if (lower.endsWith(ext)) return mime;
  }
  return null;
}

export default {
  async fetch(request: Request): Promise<Response> {
    if (request.method !== "POST") {
      return Response.json({ detail: "Method not allowed." }, { status: 405 });
    }

    const backendUrl = getBackendBaseUrl();
    if (!backendUrl) {
      return Response.json(
        { detail: "BACKEND_API_URL is not configured." },
        { status: 500 },
      );
    }

    const authHeader = request.headers.get("authorization");
    if (!authHeader || !authHeader.startsWith("Bearer ")) {
      return Response.json({ detail: "Authentication required." }, { status: 401 });
    }

    let jobId = "";
    try {
      const body = (await request.json()) as { job_id?: unknown };
      if (typeof body.job_id === "string" && body.job_id.trim()) {
        jobId = body.job_id.trim();
      }
    } catch {
      return Response.json({ detail: "Invalid JSON body." }, { status: 400 });
    }
    if (!jobId) {
      return Response.json({ detail: "job_id is required." }, { status: 400 });
    }

    const jobResp = await fetch(`${backendUrl}/v1/jobs/${encodeURIComponent(jobId)}`, {
      headers: { Authorization: authHeader },
    });
    if (!jobResp.ok) {
      return Response.json(
        { detail: "Job not found or unauthorized." },
        { status: jobResp.status },
      );
    }

    const job = (await jobResp.json()) as {
      id?: string;
      owner_id?: string;
      status?: string;
      storage_key?: string;
    };
    const storageKey = job.storage_key || "";
    if (job.status !== "pending_upload") {
      return Response.json(
        { detail: `Job is not awaiting upload (status: ${job.status}).` },
        { status: 409 },
      );
    }
    if (!job.owner_id || !job.id || !storageKey.startsWith(`uploads/${job.owner_id}/${job.id}/source.`)) {
      return Response.json({ detail: "Invalid job storage key." }, { status: 403 });
    }

    const contentType = inferContentType(storageKey);
    if (!contentType) {
      return Response.json({ detail: "Unsupported video extension." }, { status: 400 });
    }

    const validUntil = Date.now() + URL_TTL_MS;
    const token = await issueSignedToken({
      pathname: storageKey,
      operations: ["put"],
      allowedContentTypes: [contentType],
      maximumSizeInBytes: MAX_UPLOAD_BYTES,
      validUntil,
    });
    const { presignedUrl } = await presignUrl(token, {
      operation: "put",
      pathname: storageKey,
      access: "private",
      allowedContentTypes: [contentType],
      maximumSizeInBytes: MAX_UPLOAD_BYTES,
      addRandomSuffix: false,
      allowOverwrite: true,
      validUntil,
    });

    return Response.json({
      url: presignedUrl,
      content_type: contentType,
      expires_in_seconds: 300,
    });
  },
};
