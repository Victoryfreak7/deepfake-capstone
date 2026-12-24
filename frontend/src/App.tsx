import { FormEvent, KeyboardEvent, useCallback, useEffect, useId, useRef, useState } from "react";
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
  SessionExpiredError,
  setSessionExpiredHandler,
  setStoredToken,
  startJob,
  uploadToPresignedPost,
} from "./api";
import SegmentTimeline from "./components/SegmentTimeline";
import type { JobRecord, SegmentScore, UserInfo, Verdict } from "./types";

const ALLOWED_EXTENSIONS = [".mp4", ".mov", ".webm"];
const MAX_LOCAL_MB = 100;

function formatPercent(value: number | null | undefined): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "N/A";
  return `${(value * 100).toFixed(1)}%`;
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function verdictMeta(verdict: Verdict | undefined): {
  label: string;
  badgeClass: string;
  note: string;
} {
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
        note: "Low statistical manipulation score across evaluated clips. Statistical evidence is not proof and does not guarantee authenticity.",
      };
    case "uncertain":
      return {
        label: "Uncertain (Borderline Confidence)",
        badgeClass: "bg-amber-500/20 text-amber-200 border-amber-400/40",
        note: "Model probability falls within the uncertain band; treat output as inconclusive statistical evidence, not proof.",
      };
    default:
      return {
        label: "No Face Detected",
        badgeClass: "bg-slate-700/60 text-slate-200 border-slate-500/50",
        note: "No analyzable face sequence was detected, so no score was computed. Statistical evidence is not proof.",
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
  const [videoError, setVideoError] = useState<string | null>(null);
  const [currentVideoTime, setCurrentVideoTime] = useState<number>(0);
  const [hasVideoPosition, setHasVideoPosition] = useState<boolean>(false);
  const [videoDuration, setVideoDuration] = useState<number>(0);

  const [explainBusy, setExplainBusy] = useState(false);
  const [explainError, setExplainError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");
  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const deleteDialogRef = useRef<HTMLDialogElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const loginTabRef = useRef<HTMLButtonElement | null>(null);
  const registerTabRef = useRef<HTMLButtonElement | null>(null);
  const pendingSeekRef = useRef<number | null>(null);
  const autoExplainAttemptedRef = useRef<Set<string>>(new Set());

  const loginTabId = useId();
  const registerTabId = useId();
  const authPanelId = useId();
  const emailId = useId();
  const pwdId = useId();
  const pwdHintId = useId();
  const fileId = useId();
  const fileHintId = useId();
  const consentId = useId();
  const progressId = useId();

  const resetAuthenticatedState = useCallback((notice: string, authNotice: string | null = null) => {
    setStoredToken(null);
    setUser(null);
    setPassword("");
    setShowPassword(false);
    setAuthMode("login");
    setAuthError(authNotice);
    setJobs([]);
    setActiveJob(null);
    setVideoUrl(null);
    setVideoError(null);
    setCurrentVideoTime(0);
    setHasVideoPosition(false);
    setVideoDuration(0);
    setSelectedFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
    setConsent(false);
    setUploadProgress(0);
    setUploadPhase("idle");
    setUploadError(null);
    setExplainBusy(false);
    setExplainError(null);
    setActionError(null);
    setDeleteBusy(false);
    setPendingDeleteId(null);
    pendingSeekRef.current = null;
    autoExplainAttemptedRef.current.clear();
    deleteDialogRef.current?.close();
    setStatusMessage(notice);
  }, []);

  useEffect(() => {
    return setSessionExpiredHandler((message) => {
      resetAuthenticatedState(message, message);
    });
  }, [resetAuthenticatedState]);

  useEffect(() => {
    const token = getStoredToken();
    if (!token) return;

    const controller = new AbortController();
    fetchCurrentUser(controller.signal)
      .then((me) => {
        if (controller.signal.aborted) return;
        setUser(me);
        return listJobs(controller.signal);
      })
      .then((items) => {
        if (!items || controller.signal.aborted) return;
        setJobs(items);
        if (items.length > 0) setActiveJob(items[0]);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        if (!(err instanceof SessionExpiredError)) {
          setStoredToken(null);
        }
      });

    return () => controller.abort();
  }, []);

  // Reset per-job playback & transient error UI when selecting another job.
  useEffect(() => {
    setCurrentVideoTime(0);
    setHasVideoPosition(false);
    setVideoDuration(0);
    setVideoError(null);
    setExplainError(null);
    setActionError(null);
    pendingSeekRef.current = null;
  }, [activeJob?.id]);

  // Fetch video URL for finished jobs and poll queued/processing jobs.
  useEffect(() => {
    if (!activeJob) {
      setVideoUrl(null);
      return;
    }

    const jobId = activeJob.id;
    const videoController = new AbortController();

    if (activeJob.status === "completed" || activeJob.status === "no_face") {
      getVideoUrl(jobId, videoController.signal)
        .then((url) => {
          if (!videoController.signal.aborted) {
            setVideoUrl(url);
            setVideoError(null);
          }
        })
        .catch((err) => {
          if (videoController.signal.aborted) return;
          setVideoUrl(null);
          if (!(err instanceof SessionExpiredError)) {
            setVideoError(
              "Video playback is unavailable (the raw upload may have expired or been deleted).",
            );
          }
        });
    } else {
      setVideoUrl(null);
    }

    if (activeJob.status !== "queued" && activeJob.status !== "processing") {
      return () => videoController.abort();
    }

    let cancelled = false;
    const timer = window.setInterval(() => {
      getJob(jobId)
        .then((updated) => {
          if (cancelled) return;
          setJobs((prev) => prev.map((j) => (j.id === updated.id ? updated : j)));
          setActiveJob((prev) => (prev && prev.id === updated.id ? updated : prev));
          if (
            updated.status === "completed" ||
            updated.status === "no_face" ||
            updated.status === "failed"
          ) {
            setStatusMessage(`Analysis finished with status ${updated.status}.`);
          }
        })
        .catch(() => {
          // 401 is handled globally via setSessionExpiredHandler; transient errors retry on next tick.
        });
    }, 2000);

    return () => {
      cancelled = true;
      videoController.abort();
      window.clearInterval(timer);
    };
  }, [activeJob?.id, activeJob?.status]);

  // Auto-request grounded explanation once when a completed/no_face job has result_json but no explanation_json.
  useEffect(() => {
    if (!activeJob) return;
    const isFinished = activeJob.status === "completed" || activeJob.status === "no_face";
    if (!isFinished || !activeJob.result_json || activeJob.explanation_json) {
      return;
    }

    const jobId = activeJob.id;
    if (autoExplainAttemptedRef.current.has(jobId)) {
      return;
    }

    let settled = false;
    const controller = new AbortController();
    autoExplainAttemptedRef.current.add(jobId);
    setExplainBusy(true);
    setExplainError(null);

    requestExplanation(jobId, controller.signal)
      .then((explanation) => {
        settled = true;
        if (controller.signal.aborted) return;
        setJobs((prev) =>
          prev.map((j) => (j.id === jobId ? { ...j, explanation_json: explanation } : j)),
        );
        setActiveJob((prev) =>
          prev && prev.id === jobId ? { ...prev, explanation_json: explanation } : prev,
        );
        setStatusMessage("Grounded plain-language summary generated.");
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        settled = true;
        if (!(err instanceof SessionExpiredError)) {
          setExplainError(
            err instanceof Error ? err.message : "Failed to generate summary.",
          );
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setExplainBusy(false);
        }
      });

    return () => {
      controller.abort();
      if (!settled) {
        autoExplainAttemptedRef.current.delete(jobId);
      }
      setExplainBusy(false);
    };
  }, [activeJob?.id, activeJob?.status, activeJob?.result_json, activeJob?.explanation_json]);

  function handleAuthTabKeyDown(event: KeyboardEvent<HTMLButtonElement>) {
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      const nextMode = authMode === "login" ? "register" : "login";
      setAuthMode(nextMode);
      setAuthError(null);
      if (nextMode === "login") {
        loginTabRef.current?.focus();
      } else {
        registerTabRef.current?.focus();
      }
    } else if (event.key === "Home") {
      event.preventDefault();
      setAuthMode("login");
      setAuthError(null);
      loginTabRef.current?.focus();
    } else if (event.key === "End") {
      event.preventDefault();
      setAuthMode("register");
      setAuthError(null);
      registerTabRef.current?.focus();
    }
  }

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
      setPassword("");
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
    resetAuthenticatedState("Signed out.", null);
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

    const mime =
      selectedFile.type ||
      (lowerName.endsWith(".webm")
        ? "video/webm"
        : lowerName.endsWith(".mov")
          ? "video/quicktime"
          : "video/mp4");
    setUploadPhase("uploading");
    setUploadProgress(0);
    try {
      const created = await createJob(selectedFile.name, mime, consent);
      await uploadToPresignedPost(
        created.upload.url,
        created.upload.fields,
        selectedFile,
        setUploadProgress,
      );
      setUploadPhase("queued");
      const started = await startJob(created.job.id);
      setActiveJob(started);
      setJobs((prev) => [started, ...prev.filter((j) => j.id !== started.id)]);
      setSelectedFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      setConsent(false);
      setStatusMessage("Video uploaded and queued for worker analysis.");
    } catch (err) {
      if (!(err instanceof SessionExpiredError)) {
        setUploadError(err instanceof Error ? err.message : "Upload failed.");
      }
    } finally {
      setUploadPhase("idle");
    }
  }

  async function handleGenerateExplanation() {
    if (!activeJob) return;
    const jobId = activeJob.id;
    autoExplainAttemptedRef.current.add(jobId);
    setExplainBusy(true);
    setExplainError(null);
    try {
      const explanation = await requestExplanation(jobId);
      setJobs((prev) =>
        prev.map((j) => (j.id === jobId ? { ...j, explanation_json: explanation } : j)),
      );
      setActiveJob((prev) =>
        prev && prev.id === jobId ? { ...prev, explanation_json: explanation } : prev,
      );
      setStatusMessage("Summary refreshed.");
    } catch (err) {
      if (!(err instanceof SessionExpiredError)) {
        const msg = err instanceof Error ? err.message : "Failed to generate explanation.";
        setExplainError(msg);
        setStatusMessage(msg);
      }
    } finally {
      setExplainBusy(false);
    }
  }

  function seekToTimestamp(startSec: number, labelScore?: number) {
    const targetSec = Math.max(0, startSec);
    if (!videoUrl) {
      setStatusMessage("Video playback is unavailable for seeking.");
      return;
    }

    setCurrentVideoTime(targetSec);
    setHasVideoPosition(true);

    const video = videoRef.current;
    if (!video) return;

    if (video.readyState === 0) {
      pendingSeekRef.current = targetSec;
      video.load();
    } else {
      pendingSeekRef.current = null;
      video.currentTime = targetSec;
      video.play().catch(() => {});
    }

    video.scrollIntoView({ behavior: "smooth", block: "nearest" });
    const scoreSuffix =
      typeof labelScore === "number" ? ` (score ${(labelScore * 100).toFixed(1)}%)` : "";
    setStatusMessage(`Seeking video to ${targetSec.toFixed(2)}s${scoreSuffix}.`);
  }

  function handleSeekSegment(segment: SegmentScore) {
    seekToTimestamp(segment.start_sec, segment.score);
  }

  function handleVideoLoadedMetadata() {
    const video = videoRef.current;
    if (!video) return;
    if (Number.isFinite(video.duration) && video.duration > 0) {
      setVideoDuration(video.duration);
    }
    if (pendingSeekRef.current !== null) {
      const target = pendingSeekRef.current;
      pendingSeekRef.current = null;
      video.currentTime = target;
      setCurrentVideoTime(target);
      setHasVideoPosition(true);
      video.play().catch(() => {});
    }
  }

  function handleVideoDurationChange() {
    const video = videoRef.current;
    if (video && Number.isFinite(video.duration) && video.duration > 0) {
      setVideoDuration(video.duration);
    }
  }

  function handleVideoTimeUpdate() {
    const video = videoRef.current;
    if (!video) return;
    setCurrentVideoTime(video.currentTime);
    if (video.currentTime > 0 || !video.paused) {
      setHasVideoPosition(true);
    }
  }

  function openDeleteConfirm(jobId: string) {
    setActionError(null);
    setPendingDeleteId(jobId);
    deleteDialogRef.current?.showModal();
  }

  async function confirmDelete() {
    if (!pendingDeleteId) return;
    const id = pendingDeleteId;
    setDeleteBusy(true);
    setActionError(null);
    try {
      await deleteJob(id);
      deleteDialogRef.current?.close();
      setPendingDeleteId(null);
      autoExplainAttemptedRef.current.delete(id);
      setJobs((prev) => {
        const remaining = prev.filter((j) => j.id !== id);
        setActiveJob((current) => (current?.id === id ? remaining[0] ?? null : current));
        return remaining;
      });
      setStatusMessage("Deleted video, derived frames, and job results.");
    } catch (err) {
      deleteDialogRef.current?.close();
      setPendingDeleteId(null);
      if (!(err instanceof SessionExpiredError)) {
        const msg = err instanceof Error ? err.message : "Failed to delete job.";
        setActionError(msg);
        setStatusMessage(msg);
      }
    } finally {
      setDeleteBusy(false);
    }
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
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6">
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-white">
              Deepfake Triage Studio
            </h1>
            <p className="text-xs text-slate-400">
              Dual-Stream Vision-Temporal Transformer · Statistical evidence only, not forensic proof
            </p>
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

      <div role="status" aria-live="polite" aria-atomic="true" className="visually-hidden">
        {statusMessage}
      </div>

      <main id="main-content" tabIndex={-1} className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
        {!user ? (
          <section
            aria-label="Authentication"
            className="mx-auto max-w-md rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl"
          >
            <div className="mb-4 flex gap-2" role="tablist" aria-label="Authentication mode">
              <button
                ref={loginTabRef}
                id={loginTabId}
                type="button"
                role="tab"
                aria-selected={authMode === "login"}
                aria-controls={authPanelId}
                tabIndex={authMode === "login" ? 0 : -1}
                onClick={() => {
                  setAuthMode("login");
                  setAuthError(null);
                }}
                onKeyDown={handleAuthTabKeyDown}
                className={`min-h-10 flex-1 rounded-lg text-sm font-medium ${
                  authMode === "login"
                    ? "bg-sky-500 text-slate-950"
                    : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                }`}
              >
                Sign in
              </button>
              <button
                ref={registerTabRef}
                id={registerTabId}
                type="button"
                role="tab"
                aria-selected={authMode === "register"}
                aria-controls={authPanelId}
                tabIndex={authMode === "register" ? 0 : -1}
                onClick={() => {
                  setAuthMode("register");
                  setAuthError(null);
                }}
                onKeyDown={handleAuthTabKeyDown}
                className={`min-h-10 flex-1 rounded-lg text-sm font-medium ${
                  authMode === "register"
                    ? "bg-sky-500 text-slate-950"
                    : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                }`}
              >
                Create account
              </button>
            </div>

            <div
              id={authPanelId}
              role="tabpanel"
              aria-labelledby={authMode === "login" ? loginTabId : registerTabId}
            >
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
                    aria-invalid={authError ? true : undefined}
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
                      aria-invalid={authError ? true : undefined}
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
                  <p
                    role="alert"
                    className="rounded-lg border border-rose-500/40 bg-rose-950/60 px-3 py-2 text-sm text-rose-200"
                  >
                    {authError}
                  </p>
                )}

                <button
                  type="submit"
                  disabled={authBusy}
                  className="min-h-11 w-full rounded-lg bg-sky-400 px-4 font-semibold text-slate-950 hover:bg-sky-300 disabled:opacity-60"
                >
                  {authBusy
                    ? "Submitting..."
                    : authMode === "login"
                      ? "Sign in"
                      : "Create account"}
                </button>
              </form>
            </div>
          </section>
        ) : (
          <div className="grid gap-6 lg:grid-cols-12">
            <div className="space-y-6 lg:col-span-5">
              <section
                aria-labelledby="upload-heading"
                className="rounded-2xl border border-slate-800 bg-slate-900/80 p-5"
              >
                <h2 id="upload-heading" className="text-base font-semibold text-white">
                  Upload Video for Screening
                </h2>
                <p id={fileHintId} className="mt-1 text-xs text-slate-400">
                  MP4, MOV, or WebM · max 60s · max 1080p · max 60 fps · raw uploads auto-expire in 24h.
                </p>

                <form onSubmit={handleUploadSubmit} className="mt-4 space-y-4">
                  <div className="flex flex-col gap-1.5">
                    <label htmlFor={fileId} className="text-sm font-medium text-slate-200">
                      Video file
                    </label>
                    <input
                      ref={fileInputRef}
                      id={fileId}
                      name="video"
                      type="file"
                      accept=".mp4,.mov,.webm,video/mp4,video/quicktime,video/webm"
                      aria-describedby={fileHintId}
                      onChange={(e) => {
                        setSelectedFile(e.target.files?.[0] ?? null);
                        setUploadError(null);
                      }}
                      className="min-h-11 rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm text-slate-200 file:mr-3 file:rounded file:border-0 file:bg-slate-800 file:px-3 file:py-1.5 file:text-xs file:text-slate-100"
                    />
                    {selectedFile && (
                      <p className="text-xs text-slate-300">
                        Selected:{" "}
                        <span className="font-mono text-slate-100">{selectedFile.name}</span> (
                        {formatFileSize(selectedFile.size)})
                      </p>
                    )}
                  </div>

                  <div className="flex items-start gap-3">
                    <input
                      id={consentId}
                      name="consent"
                      type="checkbox"
                      checked={consent}
                      onChange={(e) => setConsent(e.target.checked)}
                      className="mt-0.5 h-5 w-5 shrink-0 cursor-pointer accent-sky-400"
                    />
                    <label
                      htmlFor={consentId}
                      className="cursor-pointer text-xs leading-relaxed text-slate-300"
                    >
                      I confirm I am authorized to upload this video for statistical deepfake
                      screening, and I understand the raw upload expires automatically within 24
                      hours.
                    </label>
                  </div>

                  {uploadPhase !== "idle" && (
                    <div className="space-y-1">
                      <label htmlFor={progressId} className="flex justify-between text-xs text-slate-300">
                        <span>
                          {uploadPhase === "uploading"
                            ? "Uploading to private storage..."
                            : "Queueing worker..."}
                        </span>
                        <span>{uploadProgress}%</span>
                      </label>
                      <progress
                        id={progressId}
                        className="upload-progress"
                        max={100}
                        aria-valuetext={`${uploadProgress}%`}
                        value={uploadPhase === "uploading" ? uploadProgress : undefined}
                      />
                    </div>
                  )}

                  {uploadError && (
                    <p
                      role="alert"
                      className="rounded-lg border border-rose-500/40 bg-rose-950/60 px-3 py-2 text-xs text-rose-200"
                    >
                      {uploadError}
                    </p>
                  )}

                  <button
                    type="submit"
                    disabled={uploadPhase !== "idle"}
                    className="min-h-11 w-full rounded-lg bg-sky-400 px-4 text-sm font-semibold text-slate-950 hover:bg-sky-300 disabled:opacity-60"
                  >
                    {uploadPhase === "idle" ? "Upload & Analyze" : "Uploading..."}
                  </button>
                </form>
              </section>

              <section
                aria-labelledby="jobs-heading"
                className="rounded-2xl border border-slate-800 bg-slate-900/80 p-5"
              >
                <h2 id="jobs-heading" className="text-base font-semibold text-white">
                  Your Jobs
                </h2>
                {jobs.length === 0 ? (
                  <p className="mt-2 text-sm text-slate-400">No jobs yet.</p>
                ) : (
                  <ul className="mt-3 space-y-2" aria-label="Submitted screening jobs">
                    {jobs.map((job) => {
                      const isSelected = activeJob?.id === job.id;
                      return (
                        <li key={job.id}>
                          <button
                            type="button"
                            aria-current={isSelected ? "true" : undefined}
                            onClick={() => setActiveJob(job)}
                            className={`flex min-h-11 w-full items-center justify-between gap-2 rounded-lg border px-3 py-2 text-left text-xs ${
                              isSelected
                                ? "border-sky-400/70 bg-sky-500/15 text-white"
                                : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                            }`}
                          >
                            <div className="min-w-0">
                              <span className="block truncate font-mono">{job.id.slice(0, 8)}…</span>
                              <span className="block text-[11px] text-slate-400">
                                {new Date(job.created_at).toLocaleString()}
                              </span>
                            </div>
                            <span className="shrink-0 rounded bg-slate-800 px-2 py-0.5 capitalize">
                              {job.status.replace("_", " ")}
                            </span>
                          </button>
                        </li>
                      );
                    })}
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
                <section
                  aria-labelledby="result-heading"
                  className="space-y-5 rounded-2xl border border-slate-800 bg-slate-900/80 p-6"
                >
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <h2 id="result-heading" className="text-base font-semibold text-white">
                        Analysis Result
                      </h2>
                      <p className="text-xs text-slate-400">
                        Job <span className="font-mono">{activeJob.id}</span> · Status:{" "}
                        <span className="font-medium text-slate-200">{activeJob.status}</span>
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={deleteBusy}
                      onClick={() => openDeleteConfirm(activeJob.id)}
                      className="min-h-10 rounded-lg border border-rose-500/40 px-3 text-xs font-medium text-rose-200 hover:bg-rose-950/60 disabled:opacity-60"
                    >
                      Delete Upload & Result
                    </button>
                  </div>

                  {actionError && (
                    <div
                      role="alert"
                      className="rounded-xl border border-rose-500/40 bg-rose-950/50 p-3 text-xs text-rose-200"
                    >
                      {actionError}
                    </div>
                  )}

                  {(activeJob.status === "queued" || activeJob.status === "processing") && (
                    <div
                      role="status"
                      className="rounded-xl border border-sky-500/30 bg-sky-950/30 p-4 text-sm text-sky-200"
                    >
                      Job is <span className="font-semibold">{activeJob.status}</span> in worker
                      queue. Checking every 2s…
                    </div>
                  )}

                  {activeJob.status === "failed" && (
                    <div
                      role="alert"
                      className="rounded-xl border border-rose-500/40 bg-rose-950/50 p-4 text-sm text-rose-200"
                    >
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

                      {videoUrl ? (
                        <div className="space-y-2">
                          <h3 className="text-sm font-medium text-slate-200">
                            Private Video Playback
                          </h3>
                          <video
                            ref={videoRef}
                            src={videoUrl}
                            controls
                            preload="metadata"
                            aria-label="Private uploaded video playback for segment inspection"
                            onLoadedMetadata={handleVideoLoadedMetadata}
                            onDurationChange={handleVideoDurationChange}
                            onTimeUpdate={handleVideoTimeUpdate}
                            onPlay={() => setHasVideoPosition(true)}
                            onSeeked={handleVideoTimeUpdate}
                            onError={() =>
                              setVideoError("Unable to load video playback stream.")
                            }
                            className="max-h-80 w-full rounded-xl border border-slate-800 bg-black"
                          />
                        </div>
                      ) : (
                        videoError && (
                          <p className="rounded-xl border border-slate-800 bg-slate-950/60 px-3 py-2 text-xs text-slate-400">
                            {videoError}
                          </p>
                        )
                      )}

                      {activeJob.result_json.segments.length > 0 && (
                        <SegmentTimeline
                          segments={activeJob.result_json.segments}
                          currentTime={currentVideoTime}
                          hasVideoPosition={hasVideoPosition}
                          videoDuration={videoDuration}
                          canSeek={Boolean(videoUrl)}
                          onSeek={handleSeekSegment}
                        />
                      )}

                      <div className="space-y-3 border-t border-slate-800 pt-4">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h3 className="text-sm font-medium text-slate-200">
                            Grounded Plain-Language Summary
                          </h3>
                          <button
                            type="button"
                            disabled={explainBusy}
                            onClick={handleGenerateExplanation}
                            className="min-h-10 rounded-lg border border-slate-700 px-3 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-60"
                          >
                            {explainBusy ? "Summarizing..." : "Refresh Summary"}
                          </button>
                        </div>

                        {explainBusy && !activeJob.explanation_json && (
                          <p
                            aria-busy="true"
                            className="rounded-xl border border-slate-800 bg-slate-950/70 p-4 text-xs text-slate-300"
                          >
                            Generating grounded statistical summary…
                          </p>
                        )}

                        {explainError && (
                          <p
                            role="alert"
                            className="rounded-xl border border-rose-500/40 bg-rose-950/50 p-3 text-xs text-rose-200"
                          >
                            {explainError}
                          </p>
                        )}

                        {activeJob.explanation_json && (
                          <div className="space-y-2.5 rounded-xl border border-slate-800 bg-slate-950/70 p-4 text-xs leading-relaxed text-slate-200">
                            <p>{activeJob.explanation_json.summary}</p>
                            {activeJob.explanation_json.confidence_note && (
                              <p className="text-slate-300">
                                {activeJob.explanation_json.confidence_note}
                              </p>
                            )}
                            {activeJob.explanation_json.cited_segments.length > 0 && (
                              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                                <span className="text-[11px] text-slate-400">
                                  Cited clips:
                                </span>
                                {activeJob.explanation_json.cited_segments.map((cited, idx) => (
                                  <button
                                    key={`cited-${cited.start_sec}-${cited.end_sec}-${idx}`}
                                    type="button"
                                    aria-label={`Seek to cited clip ${cited.start_sec.toFixed(2)} to ${cited.end_sec.toFixed(2)} seconds, score ${(cited.score * 100).toFixed(1)}%`}
                                    onClick={() => seekToTimestamp(cited.start_sec, cited.score)}
                                    className="min-h-10 rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-[11px] text-slate-200 hover:border-sky-400/60"
                                  >
                                    {cited.start_sec.toFixed(2)}s–{cited.end_sec.toFixed(2)}s (
                                    {(cited.score * 100).toFixed(1)}%)
                                  </button>
                                ))}
                              </div>
                            )}
                            <p className="border-t border-slate-800/80 pt-2 text-slate-400">
                              {activeJob.explanation_json.disclaimer}
                            </p>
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
        aria-describedby="delete-dialog-desc"
        onClose={() => setPendingDeleteId(null)}
        className="m-auto max-w-md rounded-2xl border border-slate-700 bg-slate-900 p-6 text-slate-100 backdrop:bg-black/70"
      >
        <h2 id="delete-dialog-title" className="text-base font-semibold text-white">
          Delete upload and analysis?
        </h2>
        <p id="delete-dialog-desc" className="mt-2 text-sm text-slate-300">
          This permanently deletes the raw video from storage, any derived artifacts, and the job
          result record.
        </p>
        <div className="mt-5 flex justify-end gap-3">
          <button
            type="button"
            disabled={deleteBusy}
            onClick={() => deleteDialogRef.current?.close()}
            className="min-h-10 rounded-lg border border-slate-700 px-4 text-sm text-slate-200 hover:bg-slate-800 disabled:opacity-60"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={deleteBusy}
            onClick={confirmDelete}
            className="min-h-10 rounded-lg bg-rose-500 px-4 text-sm font-semibold text-white hover:bg-rose-400 disabled:opacity-60"
          >
            {deleteBusy ? "Deleting..." : "Delete Permanently"}
          </button>
        </div>
      </dialog>
    </div>
  );
}
