import { issueSignedToken, presignUrl } from "@vercel/blob";

const URL_TTL_MS = 5 * 60 * 1000;

function getBackendBaseUrl(): string {
  return (process.env.BACKEND_API_URL || process.env.VITE_API_BASE_URL || "")
    .trim()
    .replace(/\/$/, "");
}

export default {
  async fetch(request: Request): Promise<Response> {
    if (request.method !== "GET") {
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

    const reqUrl = new URL(request.url);
    const jobId = (reqUrl.searchParams.get("job_id") || "").trim();
    if (!jobId) {
      return Response.json({ detail: "job_id query param is required." }, { status: 400 });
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
      storage_key?: string;
    };
    const storageKey = job.storage_key || "";
    // Strictly restrict signed reads to the authenticated user's upload prefix (never models/*).
    if (!job.owner_id || !job.id || !storageKey.startsWith(`uploads/${job.owner_id}/${job.id}/source.`)) {
      return Response.json({ detail: "Invalid job storage key." }, { status: 403 });
    }

    const validUntil = Date.now() + URL_TTL_MS;
    const token = await issueSignedToken({
      pathname: storageKey,
      operations: ["get"],
      validUntil,
    });
    const { presignedUrl } = await presignUrl(token, {
      operation: "get",
      pathname: storageKey,
      access: "private",
      validUntil,
    });

    return Response.json({
      url: presignedUrl,
      expires_in_seconds: 300,
    });
  },
};
