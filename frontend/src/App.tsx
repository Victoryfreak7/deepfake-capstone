import { FormEvent, useEffect, useId, useRef, useState } from "react";
import {
  createJob,
  deleteJob,
  fetchCurrentUser,
  getJob,
  getStoredToken,
  getVideoUrl,
  listJobs,
  loginUser,
  registerUser,
  requestExplanation,
  setStoredToken,
  startJob,
  uploadToPresignedPost,
} from "./api";
import type { JobRecord, UserInfo, Verdict } from "./types";

const ALLOWED_EXTENSIONS = [".mp4", ".mov", ".webm"];
const MAX_LOCAL_MB = 100;

function formatPercent(value: number | null | undefined): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "N/A";
  return `${(value * 100).toFixed(1)}%`;
}

function verdictMeta(verdict: Verdict | undefined): { label: string; badgeClass: string; note: string } {
  switch (verdict) {
    case "likely_manipulated":
      return {
        label: "Likely Manipulated",
        badgeClass: "bg-rose-500/20 text-rose-200 border-rose-400/40",
        note: "Elevated statistical manipulation score across face-tracked segments. Statistical evidence is not proof.",
      };
    case "likely_authentic":
      return {
        label: "Likely Authentic",
        badgeClass: "bg-emerald-500/20 text-emerald-200 border-emerald-400/40",
        note: "Low statistical manipulation score across evaluated clips. Does not guarantee authenticity.",
      };
    case "uncertain":
      return {
        label: "Uncertain (Borderline Confidence)",
        badgeClass: "bg-amber-500/20 text-amber-200 border-amber-400/40",
        note: "Model probability falls within the uncertain band; treat output as inconclusive.",
      };
    default:
      return {
        label: "No Face Detected",
        badgeClass: "bg-slate-700/60 text-slate-200 border-slate-500/50",
        note: "No analyzable face sequence was detected, so no score was computed.",
      };
  }
}

export default function App() {
  const [user, setUser] = useState<UserInfo | null>(null);
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [authBusy, setAuthBusy] = useState(false);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [consent, setConsent] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number>(0);
  const [uploadPhase, setUploadPhase] = useState<"idle" | "uploading" | "queued">("idle");
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [activeJob, setActiveJob] = useState<JobRecord | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [explainBusy, setExplainBusy] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");
  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const deleteDialogRef = useRef<HTMLDialogElement | null>(null);

  const emailId = useId();
  const pwdId = useId();
  const pwdHintId = useId();
  const fileId = useId();
  const consentId = useId();
  const progressId = useId();

  useEffect(() => {
    const token = getStoredToken();
    if (!token) return;
    fetchCurrentUser()
      .then((me) => {
        setUser(me);
        return listJobs();
      })
      .then((items) => {
        setJobs(items);
        if (items.length > 0) setActiveJob(items[0]);
      })
      .catch(() => {
        setStoredToken(null);
      });
  }, []);

  useEffect(() => {
    if (!activeJob) {
      setVideoUrl(null);
      return;
    }
    if (activeJob.status === "completed" || activeJob.status === "no_face") {
      getVideoUrl(activeJob.id)
        .then(setVideoUrl)
        .catch(() => setVideoUrl(null));
    } else {
      setVideoUrl(null);
    }

    if (activeJob.status !== "queued" && activeJob.status !== "processing") {
      return;
    }
    const timer = window.setInterval(() => {
      getJob(activeJob.id)
        .then((updated) => {
          setActiveJob(updated);
          setJobs((prev) => prev.map((j) => (j.id === updated.id ? updated : j)));
          if (updated.status === "completed" || updated.status === "no_face" || updated.status === "failed") {
            setStatusMessage(`Analysis finished with status ${updated.status}.`);
          }
        })
        .catch(() => {});
    }, 2000);
    return () => window.clearInterval(timer);
  }, [activeJob?.id, activeJob?.status]);

  async function handleAuthSubmit(e: FormEvent) {
    e.preventDefault();
    setAuthError(null);
    setAuthBusy(true);
    try {
      if (authMode === "register") {
        await registerUser(email, password);
      }
      const { access_token } = await loginUser(email, password);
      setStoredToken(access_token);
      const me = await fetchCurrentUser();
      setUser(me);
      const items = await listJobs();
      setJobs(items);
      if (items.length > 0) setActiveJob(items[0]);
      setStatusMessage("Signed in successfully.");
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setAuthBusy(false);
    }
  }

  function handleLogout() {
    setStoredToken(null);
    setUser(null);
    setJobs([]);
    setActiveJob(null);
    setVideoUrl(null);
    setStatusMessage("Signed out.");
  }

  async function handleUploadSubmit(e: FormEvent) {
    e.preventDefault();
    setUploadError(null);
    if (!selectedFile) {
      setUploadError("Please choose an MP4, MOV, or WebM video.");
      return;
    }
    const lowerName = selectedFile.name.toLowerCase();
    if (!ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext))) {
      setUploadError("Unsupported file extension. Allowed: .mp4, .mov, .webm.");
      return;
    }
    if (selectedFile.size > MAX_LOCAL_MB * 1024 * 1024) {
      setUploadError(`File exceeds ${MAX_LOCAL_MB} MB upload limit.`);
      return;
    }
    if (!consent) {
      setUploadError("Explicit consent is required before uploading.");
      return;
    }

    const mime = selectedFile.type || (lowerName.endsWith(".webm") ? "video/webm" : lowerName.endsWith(".mov") ? "video/quicktime" : "video/mp4");
    setUploadPhase("uploading");
    setUploadProgress(0);
    try {
      const created = await createJob(selectedFile.name, mime, true);
      await uploadToPresignedPost(created.upload.url, created.upload.fields, selectedFile, setUploadProgress);
      setUploadPhase("queued");
      const started = await startJob(created.job.id);
      setActiveJob(started);
      setJobs((prev) => [started, ...prev.filter((j) => j.id !== started.id)]);
      setSelectedFile(null);
      setConsent(false);
      setStatusMessage("Video uploaded and queued for worker analysis.");
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploadPhase("idle");
    }
  }

  async function handleGenerateExplanation() {
    if (!activeJob) return;
    setExplainBusy(true);
    try {
      const explanation = await requestExplanation(activeJob.id);
      const updated = { ...activeJob, explanation_json: explanation };
      setActiveJob(updated);
      setJobs((prev) => prev.map((j) => (j.id === updated.id ? updated : j)));
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Failed to generate explanation.");
    } finally {
      setExplainBusy(false);
    }
  }

  function seekToSegment(startSec: number) {
    if (!videoRef.current) return;
    videoRef.current.currentTime = startSec;
    videoRef.current.play().catch(() => {});
  }

  function openDeleteConfirm(jobId: string) {
    setPendingDeleteId(jobId);
    deleteDialogRef.current?.showModal();
  }

  async function confirmDelete() {
    if (!pendingDeleteId) return;
    const id = pendingDeleteId;
    deleteDialogRef.current?.close();
    setPendingDeleteId(null);
    await deleteJob(id);
    const remaining = jobs.filter((j) => j.id !== id);
    setJobs(remaining);
    if (activeJob?.id === id) {
      setActiveJob(remaining[0] ?? null);
    }
    setStatusMessage("Deleted video, derived frames, and job results.");
  }

  const verdictInfo = activeJob?.result_json ? verdictMeta(activeJob.result_json.verdict) : null;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <a
        href="#main-content"
        className="visually-hidden rounded bg-sky-400 px-3 py-2 font-semibold text-slate-950 focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50"
      >
        Skip to main content
      </a>

      <header className="border-b border-slate-800 bg-slate-900/70 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4 sm:px-6">
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-white">Deepfake Triage Studio</h1>
            <p className="text-xs text-slate-400">Dual-Stream Vision-Temporal Transformer · Statistical Screening Only</p>
          </div>
          {user && (
            <nav aria-label="Account navigation" className="flex items-center gap-3">
              <span className="text-sm text-slate-300">{user.email}</span>
              <button
                type="button"
                onClick={handleLogout}
                className="min-h-10 rounded-lg border border-slate-700 px-3 py-1.5 text-sm font-medium text-slate-200 hover:bg-slate-800"
              >
                Sign out
              </button>
            </nav>
          )}
        </div>
      </header>

      <div role="status" aria-live="polite" className="visually-hidden">
        {statusMessage}
      </div>

      <main id="main-content" tabIndex={-1} className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
        {!user ? (
          <section className="mx-auto max-w-md rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl">
            <div className="mb-4 flex gap-2" role="tablist" aria-label="Authentication mode">
              <button
                type="button"
                role="tab"
                aria-selected={authMode === "login"}
                onClick={() => {
                  setAuthMode("login");
                  setAuthError(null);
                }}
                className={`min-h-10 flex-1 rounded-lg text-sm font-medium ${
                  authMode === "login" ? "bg-sky-500 text-slate-950" : "bg-slate-800 text-slate-300"
                }`}
              >
                Sign in
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={authMode === "register"}
                onClick={() => {
                  setAuthMode("register");
                  setAuthError(null);
                }}
                className={`min-h-10 flex-1 rounded-lg text-sm font-medium ${
                  authMode === "register" ? "bg-sky-500 text-slate-950" : "bg-slate-800 text-slate-300"
                }`}
              >
                Create account
              </button>
            </div>

            <form onSubmit={handleAuthSubmit} className="space-y-4">
              <div className="flex flex-col gap-1.5">
                <label htmlFor={emailId} className="text-sm font-medium text-slate-200">
                  Email address
                </label>
                <input
                  id={emailId}
                  name="email"
                  type="email"
                  required
                  autoComplete="email"
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="min-h-11 rounded-lg border border-slate-700 bg-slate-950 px-3 text-slate-100"
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <label htmlFor={pwdId} className="text-sm font-medium text-slate-200">
                  Password
                </label>
                <span id={pwdHintId} className="text-xs text-slate-400">
                  Minimum 8 characters. Short-lived session JWT is stored in sessionStorage only.
                </span>
                <div className="flex gap-2">
                  <input
                    id={pwdId}
                    name="password"
                    type={showPassword ? "text" : "password"}
                    required
                    minLength={8}
                    autoComplete={authMode === "login" ? "current-password" : "new-password"}
                    aria-describedby={pwdHintId}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    className="min-h-11 flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 text-slate-100"
                  />
                  <button
                    type="button"
                    aria-pressed={showPassword}
                    aria-label={showPassword ? "Hide password" : "Show password"}
                    onClick={() => setShowPassword((v) => !v)}
                    className="min-h-11 rounded-lg border border-slate-700 px-3 text-xs text-slate-300 hover:bg-slate-800"
                  >
                    {showPassword ? "Hide" : "Show"}
                  </button>
                </div>
              </div>

              {authError && (
                <p role="alert" className="rounded-lg border border-rose-500/40 bg-rose-950/60 px-3 py-2 text-sm text-rose-200">
                  {authError}
                </p>
              )}

              <button
                type="submit"
                disabled={authBusy}
                className="min-h-11 w-full rounded-lg bg-sky-400 px-4 font-semibold text-slate-950 hover:bg-sky-300 disabled:opacity-60"
              >
                {authBusy ? "Submitting..." : authMode === "login" ? "Sign in" : "Create account"}
              </button>
            </form>
          </section>
        ) : (
          <div className="grid gap-6 lg:grid-cols-12">
            <div className="space-y-6 lg:col-span-5">
              <section className="rounded-2xl border border-slate-800 bg-slate-900/80 p-5">
                <h2 className="text-base font-semibold text-white">Upload Video for Screening</h2>
                <p className="mt-1 text-xs text-slate-400">
                  MP4, MOV, or WebM · max 60s · max 1080p · max 60 fps · raw uploads auto-expire in 24h.
                </p>

                <form onSubmit={handleUploadSubmit} className="mt-4 space-y-4">
                  <div className="flex flex-col gap-1.5">
                    <label htmlFor={fileId} className="text-sm font-medium text-slate-200">
                      Video file
                    </label>
                    <input
                      id={fileId}
                      name="video"
                      type="file"
                      accept=".mp4,.mov,.webm,video/mp4,video/quicktime,video/webm"
                      onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
                      className="min-h-11 rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm text-slate-200 file:mr-3 file:rounded file:border-0 file:bg-slate-800 file:px-3 file:py-1.5 file:text-xs file:text-slate-100"
                    />
                  </div>

                  <div className="flex items-start gap-2.5">
                    <input
                      id={consentId}
                      name="consent"
                      type="checkbox"
                      checked={consent}
                      onChange={(e) => setConsent(e.target.checked)}
                      className="mt-1 h-4 w-4 accent-sky-400"
                    />
                    <label htmlFor={consentId} className="text-xs leading-relaxed text-slate-300">
                      I confirm I am authorized to upload this video for statistical deepfake screening, and I understand the raw upload expires automatically within 24 hours.
                    </label>
                  </div>

                  {uploadPhase !== "idle" && (
                    <div className="space-y-1">
                      <label htmlFor={progressId} className="flex justify-between text-xs text-slate-300">
                        <span>{uploadPhase === "uploading" ? "Uploading to private storage..." : "Queueing worker..."}</span>
                        <span>{uploadProgress}%</span>
                      </label>
                      <progress
                        id={progressId}
                        className="upload-progress"
                        max={100}
                        value={uploadPhase === "uploading" ? uploadProgress : undefined}
                      />
                    </div>
                  )}

                  {uploadError && (
                    <p role="alert" className="rounded-lg border border-rose-500/40 bg-rose-950/60 px-3 py-2 text-xs text-rose-200">
                      {uploadError}
                    </p>
                  )}

                  <button
                    type="submit"
                    disabled={uploadPhase !== "idle"}
                    className="min-h-11 w-full rounded-lg bg-sky-400 px-4 text-sm font-semibold text-slate-950 hover:bg-sky-300 disabled:opacity-60"
                  >
                    Upload & Analyze
                  </button>
                </form>
              </section>

              <section className="rounded-2xl border border-slate-800 bg-slate-900/80 p-5">
                <h2 className="text-base font-semibold text-white">Your Jobs</h2>
                {jobs.length === 0 ? (
                  <p className="mt-2 text-sm text-slate-400">No jobs yet.</p>
                ) : (
                  <ul className="mt-3 space-y-2">
                    {jobs.map((job) => (
                      <li key={job.id}>
                        <button
                          type="button"
                          onClick={() => setActiveJob(job)}
                          className={`flex w-full items-center justify-between rounded-lg border px-3 py-2.5 text-left text-xs ${
                            activeJob?.id === job.id
                              ? "border-sky-400/60 bg-sky-500/10 text-white"
                              : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                          }`}
                        >
                          <span className="truncate font-mono">{job.id.slice(0, 8)}…</span>
                          <span className="rounded bg-slate-800 px-2 py-0.5 capitalize">{job.status}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </section>
            </div>

            <div className="lg:col-span-7">
              {!activeJob ? (
                <div className="rounded-2xl border border-dashed border-slate-800 p-10 text-center text-sm text-slate-400">
                  Upload a video or select a job to view analysis results.
                </div>
              ) : (
                <section className="space-y-5 rounded-2xl border border-slate-800 bg-slate-900/80 p-6">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <h2 className="text-base font-semibold text-white">Analysis Result</h2>
                      <p className="text-xs text-slate-400">
                        Job <span className="font-mono">{activeJob.id}</span> · Status:{" "}
                        <span className="font-medium text-slate-200">{activeJob.status}</span>
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => openDeleteConfirm(activeJob.id)}
                      className="min-h-10 rounded-lg border border-rose-500/40 px-3 text-xs font-medium text-rose-200 hover:bg-rose-950/60"
                    >
                      Delete Upload & Result
                    </button>
                  </div>

                  {(activeJob.status === "queued" || activeJob.status === "processing") && (
                    <div className="rounded-xl border border-sky-500/30 bg-sky-950/30 p-4 text-sm text-sky-200">
                      Job is <span className="font-semibold">{activeJob.status}</span> in worker queue. Checking every 2s…
                    </div>
                  )}

                  {activeJob.status === "failed" && (
                    <div role="alert" className="rounded-xl border border-rose-500/40 bg-rose-950/50 p-4 text-sm text-rose-200">
                      <p className="font-semibold">Validation or Processing Failed</p>
                      <p className="mt-1 text-xs">{activeJob.error || "Unknown error."}</p>
                    </div>
                  )}

                  {activeJob.result_json && verdictInfo && (
                    <>
                      <div className={`rounded-xl border p-4 ${verdictInfo.badgeClass}`}>
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-base font-semibold">{verdictInfo.label}</span>
                          {activeJob.result_json.probability !== null && (
                            <span className="font-mono text-lg font-bold">
                              {formatPercent(activeJob.result_json.probability)}
                            </span>
                          )}
                        </div>
                        <p className="mt-1 text-xs opacity-90">{verdictInfo.note}</p>
                      </div>

                      {activeJob.result_json.status === "ok" && (
                        <div className="grid gap-3 sm:grid-cols-2">
                          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                            <p className="text-xs text-slate-400">Appearance Stream (ViT)</p>
                            <p className="mt-1 font-mono text-base font-semibold text-white">
                              {formatPercent(activeJob.result_json.stream_scores?.appearance)}
                            </p>
                          </div>
                          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                            <p className="text-xs text-slate-400">Residual Motion Stream</p>
                            <p className="mt-1 font-mono text-base font-semibold text-white">
                              {formatPercent(activeJob.result_json.stream_scores?.motion)}
                            </p>
                          </div>
                        </div>
                      )}

                      {videoUrl && (
                        <div className="space-y-2">
                          <h3 className="text-sm font-medium text-slate-200">Private Video Playback</h3>
                          <video
                            ref={videoRef}
                            src={videoUrl}
                            controls
                            preload="metadata"
                            className="max-h-80 w-full rounded-xl border border-slate-800 bg-black"
                          />
                        </div>
                      )}

                      {activeJob.result_json.segments.length > 0 && (
                        <div className="space-y-2">
                          <h3 className="text-sm font-medium text-slate-200">
                            Suspicious Segment Timeline (click to seek)
                          </h3>
                          <div className="grid gap-2 sm:grid-cols-2">
                            {activeJob.result_json.segments.map((seg, idx) => (
                              <button
                                key={`${seg.start_sec}-${seg.end_sec}-${idx}`}
                                type="button"
                                onClick={() => seekToSegment(seg.start_sec)}
                                className="flex min-h-11 items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-left text-xs hover:border-sky-400/60"
                              >
                                <span className="font-mono text-slate-200">
                                  {seg.start_sec.toFixed(2)}s – {seg.end_sec.toFixed(2)}s
                                </span>
                                <span
                                  className={`rounded px-2 py-0.5 font-mono font-semibold ${
                                    seg.score >= 0.65
                                      ? "bg-rose-500/20 text-rose-200"
                                      : seg.score >= 0.35
                                        ? "bg-amber-500/20 text-amber-200"
                                        : "bg-emerald-500/20 text-emerald-200"
                                  }`}
                                >
                                  {(seg.score * 100).toFixed(1)}%
                                </span>
                              </button>
                            ))}
                          </div>
                        </div>
                      )}

                      <div className="space-y-2 border-t border-slate-800 pt-4">
                        <div className="flex items-center justify-between">
                          <h3 className="text-sm font-medium text-slate-200">Grounded Plain-Language Summary</h3>
                          <button
                            type="button"
                            disabled={explainBusy}
                            onClick={handleGenerateExplanation}
                            className="min-h-10 rounded-lg border border-slate-700 px-3 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-60"
                          >
                            {explainBusy ? "Summarizing..." : "Refresh Summary"}
                          </button>
                        </div>
                        {activeJob.explanation_json && (
                          <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4 text-xs leading-relaxed text-slate-200">
                            <p>{activeJob.explanation_json.summary}</p>
                            <p className="mt-2 text-slate-400">{activeJob.explanation_json.disclaimer}</p>
                          </div>
                        )}
                      </div>
                    </>
                  )}
                </section>
              )}
            </div>
          </div>
        )}
      </main>

      <dialog
        ref={deleteDialogRef}
        aria-labelledby="delete-dialog-title"
        className="m-auto max-w-md rounded-2xl border border-slate-700 bg-slate-900 p-6 text-slate-100 backdrop:bg-black/70"
      >
        <h2 id="delete-dialog-title" className="text-base font-semibold text-white">
          Delete upload and analysis?
        </h2>
        <p className="mt-2 text-sm text-slate-300">
          This permanently deletes the raw video from storage, any derived artifacts, and the job result record.
        </p>
        <div className="mt-5 flex justify-end gap-3">
          <button
            type="button"
            onClick={() => deleteDialogRef.current?.close()}
            className="min-h-10 rounded-lg border border-slate-700 px-4 text-sm text-slate-200 hover:bg-slate-800"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={confirmDelete}
            className="min-h-10 rounded-lg bg-rose-500 px-4 text-sm font-semibold text-white hover:bg-rose-400"
          >
            Delete Permanently
          </button>
        </div>
      </dialog>
    </div>
  );
}
