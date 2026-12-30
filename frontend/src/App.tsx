import { FormEvent, KeyboardEvent, useCallback, useEffect, useId, useRef, useState } from "react";
import {
  createJob,
  deleteJob,
  fetchCurrentUser,
  getJob,
  getStoredToken,
  getVideoUrl,
  IS_STATIC_DEMO_MODE,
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
import AboutLimitsView from "./components/AboutLimitsView";
import BenchmarksView from "./components/BenchmarksView";
import ChapterBridge from "./components/ChapterBridge";
import SegmentTimeline from "./components/SegmentTimeline";
import type { JobRecord, JobStatus, SegmentScore, UserInfo, Verdict } from "./types";

type ActiveTab = "analyze" | "benchmarks" | "about";

const ALLOWED_EXTENSIONS = [".mp4", ".mov", ".webm", ".jpg", ".jpeg", ".png", ".webp"];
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

function jobStatusBadgeClass(status: JobStatus): string {
  switch (status) {
    case "completed":
      return "border-emerald-400/25 bg-emerald-400/12 text-emerald-200";
    case "queued":
    case "processing":
      return "border-amber-400/25 bg-amber-400/12 text-amber-200";
    case "failed":
      return "border-rose-400/25 bg-rose-400/12 text-rose-200";
    default:
      return "border-white/[0.1] bg-zinc-500/15 text-zinc-300";
  }
}

function verdictMeta(verdict: Verdict | undefined): {
  label: string;
  badgeClass: string;
  pillClass: string;
  note: string;
} {
  switch (verdict) {
    case "likely_manipulated":
      return {
        label: "Likely Manipulated",
        badgeClass: "border-rose-400/25 bg-rose-400/[0.08] text-rose-100",
        pillClass: "border-rose-400/30 bg-rose-400/15 text-rose-200",
        note: "Elevated statistical manipulation score across face-tracked segments. Statistical evidence is not proof.",
      };
    case "likely_authentic":
      return {
        label: "Likely Authentic",
        badgeClass: "border-emerald-400/25 bg-emerald-400/[0.08] text-emerald-100",
        pillClass: "border-emerald-400/30 bg-emerald-400/15 text-emerald-200",
        note: "Low statistical manipulation score across evaluated clips. Statistical evidence is not proof and does not guarantee authenticity.",
      };
    case "uncertain":
      return {
        label: "Uncertain (Borderline Confidence)",
        badgeClass: "border-amber-400/25 bg-amber-400/[0.08] text-amber-100",
        pillClass: "border-amber-400/30 bg-amber-400/15 text-amber-200",
        note: "Model probability falls within the uncertain band; treat output as inconclusive statistical evidence, not proof.",
      };
    default:
      return {
        label: "No Face Detected",
        badgeClass: "border-white/[0.12] bg-zinc-500/10 text-zinc-200",
        pillClass: "border-white/[0.12] bg-zinc-500/15 text-zinc-300",
        note: "No analyzable face sequence was detected, so no score was computed. Statistical evidence is not proof.",
      };
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>(
    IS_STATIC_DEMO_MODE ? "benchmarks" : "analyze",
  );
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
      setActiveTab("analyze");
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
          setExplainError(err instanceof Error ? err.message : "Failed to generate summary.");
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
      setUploadError("Unsupported file extension. Allowed: .mp4, .mov, .webm, .jpg, .jpeg, .png, .webp.");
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
          : lowerName.endsWith(".png")
            ? "image/png"
            : lowerName.endsWith(".webp")
              ? "image/webp"
              : lowerName.endsWith(".jpg") || lowerName.endsWith(".jpeg")
                ? "image/jpeg"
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
      setStatusMessage(
        started.status === "queued" || started.status === "processing"
          ? "Video uploaded and queued for worker analysis."
          : `Analysis finished (${started.status}).`,
      );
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

  useEffect(() => {
    const supportsScrollTargetGroup =
      typeof CSS !== "undefined" &&
      typeof CSS.supports === "function" &&
      CSS.supports("scroll-target-group: auto");

    const sectionIds: { id: string; tab: ActiveTab }[] = [
      { id: "section-analyze", tab: "analyze" },
      { id: "section-benchmarks", tab: "benchmarks" },
      { id: "section-about", tab: "about" },
    ];

    if (supportsScrollTargetGroup) {
      const syncAria = () => {
        const navLinks = document.querySelectorAll<HTMLAnchorElement>(".vs-scrollspy-nav a");
        const activeLink = document.querySelector<HTMLAnchorElement>(
          ".vs-scrollspy-nav a:target-current",
        );
        navLinks.forEach((link) => {
          const isCurrent = link === activeLink;
          link.setAttribute("aria-current", isCurrent ? "true" : "false");
          if (isCurrent) {
            const href = link.getAttribute("href") ?? "";
            const match = sectionIds.find((item) => `#${item.id}` === href);
            if (match) setActiveTab(match.tab);
          }
        });
      };
      syncAria();
      document.addEventListener("scrollend", syncAria);
      return () => document.removeEventListener("scrollend", syncAria);
    }

    const elements = sectionIds
      .map((item) => document.getElementById(item.id))
      .filter((el): el is HTMLElement => el !== null);
    if (elements.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.find((entry) => entry.isIntersecting);
        if (!visible) return;
        const match = sectionIds.find((item) => item.id === visible.target.id);
        if (!match) return;
        setActiveTab(match.tab);
        document.querySelectorAll<HTMLAnchorElement>(".vs-scrollspy-nav a").forEach((link) => {
          const isCurrent = link.getAttribute("href") === `#${match.id}`;
          link.classList.toggle("target-current", isCurrent);
          link.setAttribute("aria-current", isCurrent ? "true" : "false");
        });
      },
      { rootMargin: "-35% 0px -55% 0px", threshold: 0 },
    );
    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, []);

  const scrollToSection = useCallback((targetId: string) => {
    const el = document.getElementById(targetId);
    if (!el) return;
    el.scrollIntoView({ behavior: "smooth", block: "start" });
    el.focus({ preventScroll: true });
    if (targetId === "section-analyze") setActiveTab("analyze");
    else if (targetId === "section-benchmarks") setActiveTab("benchmarks");
    else if (targetId === "section-about") setActiveTab("about");
  }, []);

  const navItems: { id: ActiveTab; sectionId: string; label: string; eyebrow: string }[] = [
    { id: "analyze", sectionId: "section-analyze", label: "Analyze", eyebrow: "01" },
    { id: "benchmarks", sectionId: "section-benchmarks", label: "Benchmarks", eyebrow: "02" },
    { id: "about", sectionId: "section-about", label: "About / Limits", eyebrow: "03" },
  ];

  return (
    <div className="vs-shell-bg min-h-screen text-zinc-100">
      <a
        href="#main-content"
        className="visually-hidden rounded bg-[#b8a9f5] px-3 py-2 font-semibold text-[#141416] focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50"
      >
        Skip to main content
      </a>

      {/* Sleek Apple-style sticky frosted top navigation bar */}
      <header className="sticky top-0 z-40 border-b border-white/[0.08] bg-[#111114]/78 backdrop-blur-xl">
        <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          <a
            href="#hero"
            onClick={(e) => {
              e.preventDefault();
              window.scrollTo({ top: 0, behavior: "smooth" });
            }}
            className="flex shrink-0 items-center gap-2.5 text-zinc-100 transition-opacity hover:opacity-85"
          >
            <span
              aria-hidden="true"
              className="flex h-7 w-7 items-center justify-center rounded-md border border-[#b8a9f5]/35 bg-[#a78bfa]/15 text-[#c8bcff]"
            >
              <svg
                viewBox="0 0 20 20"
                fill="none"
                className="h-3.5 w-3.5"
                stroke="currentColor"
                strokeWidth="1.6"
              >
                <rect x="3" y="3" width="14" height="14" rx="2.5" />
                <path d="M5.5 14.5L14.5 5.5" />
              </svg>
            </span>
            <span className="font-display text-lg leading-none">VeritasScan</span>
          </a>

          <nav
            aria-label="Workspace navigation"
            className="vs-scrollspy-nav vs-h-scroll flex flex-nowrap items-center gap-1 overflow-x-auto pb-0"
          >
            {navItems.map((item) => {
              const isCurrent = activeTab === item.id;
              return (
                <a
                  key={item.id}
                  href={`#${item.sectionId}`}
                  aria-current={isCurrent ? "true" : "false"}
                  onClick={(e) => {
                    e.preventDefault();
                    scrollToSection(item.sectionId);
                  }}
                  className="inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border border-transparent px-3 text-xs font-medium text-zinc-400 transition-all hover:text-white"
                >
                  <span className="vs-nav-eyebrow hidden font-mono text-[10px] tabular-nums text-zinc-500 sm:inline">
                    {item.eyebrow}
                  </span>
                  <span>{item.label}</span>
                </a>
              );
            })}
          </nav>

          <div className="flex shrink-0 items-center gap-2">
            <a
              href="https://github.com/Victoryfreak7/deepfake-capstone"
              target="_blank"
              rel="noreferrer"
              className="hidden h-8 items-center rounded-full border border-white/[0.1] px-3 text-[11px] font-medium text-zinc-300 transition-colors hover:border-white/[0.2] hover:text-white sm:inline-flex"
            >
              GitHub
            </a>
            {user ? (
              <button
                type="button"
                onClick={handleLogout}
                className="h-8 rounded-full border border-white/[0.12] bg-white/[0.04] px-3 text-[11px] font-medium text-zinc-100 transition-colors hover:bg-white/[0.1]"
              >
                Sign out
              </button>
            ) : (
              <button
                type="button"
                onClick={() => scrollToSection("section-analyze")}
                className="h-8 rounded-full bg-white px-3.5 text-[11px] font-semibold text-[#111114] transition-colors hover:bg-zinc-200"
              >
                Sign in
              </button>
            )}
          </div>
        </div>
      </header>

      <div role="status" aria-live="polite" aria-atomic="true" className="visually-hidden">
        {statusMessage}
      </div>

      {/* Apple-style centered hero */}
      <section
        id="hero"
        aria-label="VeritasScan introduction"
        className="vs-hero-halo relative flex min-h-[78vh] flex-col items-center justify-center border-b border-white/[0.06] px-6 py-20 text-center"
      >
        <p className="font-mono text-[11px] tracking-[0.26em] text-[#b8a9f5] uppercase">
          VeritasScan &middot; Protocol v1
        </p>
        <h1 className="font-display mx-auto mt-4 max-w-4xl bg-gradient-to-b from-white via-zinc-100 to-zinc-400 bg-clip-text text-5xl leading-[1.03] tracking-tight text-transparent sm:text-7xl md:text-[5.5rem]">
          I measured why deepfake detectors fail.
        </h1>
        <p className="mx-auto mt-6 max-w-2xl text-sm leading-relaxed text-zinc-400 sm:text-lg">
          FaceForensics++ trained. Untouched Celeb-DF v2 tested once. An honest ONNX screening
          service built to expose dataset shift—never claim forensic proof.
        </p>

        <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
          <button
            type="button"
            onClick={() => scrollToSection("section-analyze")}
            className="inline-flex min-h-11 items-center gap-2 rounded-full bg-white px-6 text-xs font-semibold text-[#111114] transition-transform hover:scale-[1.02] hover:bg-zinc-200"
          >
            <span>Screen a Video</span>
            <span aria-hidden="true">&darr;</span>
          </button>
          <button
            type="button"
            onClick={() => scrollToSection("section-benchmarks")}
            className="inline-flex min-h-11 items-center gap-2 rounded-full border border-white/[0.16] bg-white/[0.04] px-6 text-xs font-medium text-zinc-100 backdrop-blur-sm transition-colors hover:border-white/[0.3] hover:bg-white/[0.09]"
          >
            <span>See the Drop</span>
            <span aria-hidden="true">&rarr;</span>
          </button>
        </div>

        <div className="mt-14 grid w-full max-w-3xl grid-cols-3 divide-x divide-white/[0.08] rounded-2xl border border-white/[0.08] bg-[#141418]/70 backdrop-blur-md">
          <div className="px-3 py-5 sm:px-6">
            <p className="font-mono text-2xl font-semibold tabular-nums text-emerald-200 sm:text-4xl">
              0.99
            </p>
            <p className="mt-1 font-mono text-[9px] tracking-[0.14em] text-zinc-400 uppercase sm:text-[10px]">
              In-domain AUC
            </p>
          </div>
          <div className="px-3 py-5 sm:px-6">
            <p className="font-mono text-2xl font-semibold tabular-nums text-amber-200 sm:text-4xl">
              0.75
            </p>
            <p className="mt-1 font-mono text-[9px] tracking-[0.14em] text-zinc-400 uppercase sm:text-[10px]">
              Unseen Celeb-DF
            </p>
          </div>
          <div className="px-3 py-5 sm:px-6">
            <p className="font-mono text-2xl font-semibold tabular-nums text-rose-300 sm:text-4xl">
              45%
            </p>
            <p className="mt-1 font-mono text-[9px] tracking-[0.14em] text-zinc-400 uppercase sm:text-[10px]">
              Real FPR @ 0.64
            </p>
          </div>
        </div>
      </section>

      {/* Main Content Workspace — vertical chapters separated by scroll-scrubbed horizontal runways */}
      <main id="main-content" tabIndex={-1} className="min-w-0">
        <section
          id="section-analyze"
          tabIndex={-1}
          aria-label="01 Analyze video clips"
          className="mx-auto max-w-6xl scroll-mt-20 px-4 py-16 sm:px-8 sm:py-24"
        >
          {!user ? (
            <div className="space-y-6">
              <header className="space-y-1.5">
                <p className="font-mono text-[10px] tracking-[0.18em] text-[#b8a9f5] uppercase">
                  Statistical Video Screening · Private Session
                </p>
                <h2 className="font-display text-3xl text-zinc-100">
                  Authenticate to Screen Video Clips
                </h2>
                <p className="max-w-xl text-sm leading-relaxed text-zinc-400">
                  Upload short facial clips for reproducible ONNX screening, segment-level playback
                  inspection, and grounded plain-language summaries. Compare results against the
                  published limits and failure analysis; outputs are statistical evidence, never
                  forensic proof.
                </p>
              </header>

              {IS_STATIC_DEMO_MODE && (
                <div
                  role="note"
                  className="max-w-xl rounded-xl border border-amber-400/25 bg-amber-400/[0.06] px-4 py-3 text-xs leading-relaxed text-amber-100"
                >
                  <strong className="font-mono text-[10px] tracking-[0.14em] text-amber-300 uppercase">
                    Static Showcase Mode ·{" "}
                  </strong>
                  No backend API URL (<span className="font-mono">VITE_API_BASE_URL</span>) is
                  connected to this static deployment. Browse verified Protocol v1 results in{" "}
                  <strong>Benchmarks</strong> and limits in <strong>About / Limits</strong>, or run
                  the FastAPI/ONNX backend locally/on Docker to screen video clips.
                </div>
              )}

              <section
                aria-label="Authentication"
                className="max-w-md rounded-xl border border-white/[0.08] bg-[#18181b] p-6"
              >
                <div
                  className="mb-5 flex gap-1.5 rounded-lg border border-white/[0.06] bg-[#141416] p-1"
                  role="tablist"
                  aria-label="Authentication mode"
                >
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
                    className={`min-h-9 flex-1 rounded-md text-xs font-medium transition-colors ${
                      authMode === "login"
                        ? "bg-[#b8a9f5] text-[#141416]"
                        : "text-zinc-400 hover:text-zinc-200"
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
                    className={`min-h-9 flex-1 rounded-md text-xs font-medium transition-colors ${
                      authMode === "register"
                        ? "bg-[#b8a9f5] text-[#141416]"
                        : "text-zinc-400 hover:text-zinc-200"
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
                      <label htmlFor={emailId} className="text-xs font-medium text-zinc-200">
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
                        className="min-h-11 rounded-lg border border-white/[0.1] bg-[#121214] px-3 text-sm text-zinc-100 placeholder:text-zinc-600"
                      />
                    </div>

                    <div className="flex flex-col gap-1.5">
                      <label htmlFor={pwdId} className="text-xs font-medium text-zinc-200">
                        Password
                      </label>
                      <span id={pwdHintId} className="text-[11px] leading-relaxed text-zinc-400">
                        Minimum 8 characters. Short-lived session JWT is stored in sessionStorage
                        only.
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
                          className="min-h-11 flex-1 rounded-lg border border-white/[0.1] bg-[#121214] px-3 text-sm text-zinc-100"
                        />
                        <button
                          type="button"
                          aria-pressed={showPassword}
                          aria-label={showPassword ? "Hide password" : "Show password"}
                          onClick={() => setShowPassword((v) => !v)}
                          className="min-h-11 rounded-lg border border-white/[0.1] bg-[#141416] px-3 font-mono text-[11px] text-zinc-300 hover:bg-[#202025]"
                        >
                          {showPassword ? "Hide" : "Show"}
                        </button>
                      </div>
                    </div>

                    {authError && (
                      <p
                        role="alert"
                        className="rounded-lg border border-rose-400/25 bg-rose-400/10 px-3 py-2 text-xs text-rose-200"
                      >
                        {authError}
                      </p>
                    )}

                    <button
                      type="submit"
                      disabled={authBusy}
                      className="min-h-11 w-full rounded-lg bg-[#b8a9f5] px-4 text-sm font-semibold text-[#141416] hover:bg-[#c8bbf8] disabled:opacity-60"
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
            </div>
          ) : (
            <div className="space-y-6">
              <header className="flex flex-wrap items-end justify-between gap-3">
                <div className="space-y-1">
                  <p className="font-mono text-[10px] tracking-[0.18em] text-[#b8a9f5] uppercase">
                    Analyze Workspace · Statistical Screening Only
                  </p>
                  <h2 className="font-display text-3xl text-zinc-100">Video Triage &amp; Review</h2>
                </div>
                <span className="rounded-md border border-white/[0.08] bg-[#18181b] px-3 py-1.5 font-mono text-[11px] text-zinc-400">
                  Statistical evidence, never forensic proof
                </span>
              </header>

              <div className="grid gap-6 lg:grid-cols-12">
                <div className="space-y-6 lg:col-span-5">
                  <section
                    aria-labelledby="upload-heading"
                    className="rounded-xl border border-white/[0.08] bg-[#18181b] p-5"
                  >
                    <p className="font-mono text-[10px] tracking-[0.16em] text-[#b8a9f5] uppercase">
                      New Submission
                    </p>
                    <h3 id="upload-heading" className="font-display mt-0.5 text-xl text-zinc-100">
                      Upload Video for Screening
                    </h3>
                    <p id={fileHintId} className="mt-1 text-xs text-zinc-400">
                      MP4, MOV, or WebM · max 60s · max 1080p · max 60 fps · raw uploads auto-expire
                      in 24h.
                    </p>

                    <form onSubmit={handleUploadSubmit} className="mt-4 space-y-4">
                      <div className="flex flex-col gap-1.5">
                        <label htmlFor={fileId} className="text-xs font-medium text-zinc-200">
                          Video file
                        </label>
                        <input
                          ref={fileInputRef}
                          id={fileId}
                          name="video"
                          type="file"
                          accept=".mp4,.mov,.webm,.jpg,.jpeg,.png,.webp,video/mp4,video/quicktime,video/webm,image/jpeg,image/png,image/webp"
                          aria-describedby={fileHintId}
                          onChange={(e) => {
                            setSelectedFile(e.target.files?.[0] ?? null);
                            setUploadError(null);
                          }}
                          className="min-h-11 rounded-lg border border-white/[0.1] bg-[#121214] p-2 text-xs text-zinc-200 file:mr-3 file:rounded-md file:border file:border-white/[0.08] file:bg-[#1f1f24] file:px-3 file:py-1.5 file:text-xs file:text-zinc-100"
                        />
                        {selectedFile && (
                          <p className="text-xs text-zinc-300">
                            Selected:{" "}
                            <span className="font-mono text-zinc-100">{selectedFile.name}</span> (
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
                          className="mt-0.5 h-5 w-5 shrink-0 cursor-pointer accent-[#b8a9f5]"
                        />
                        <label
                          htmlFor={consentId}
                          className="cursor-pointer text-xs leading-relaxed text-zinc-300"
                        >
                          I confirm I am authorized to upload this video for statistical deepfake
                          screening, and I understand the raw upload expires automatically within 24
                          hours.
                        </label>
                      </div>

                      {uploadPhase !== "idle" && (
                        <div className="space-y-1.5">
                          <label
                            htmlFor={progressId}
                            className="flex justify-between font-mono text-[11px] tabular-nums text-zinc-300"
                          >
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
                          className="rounded-lg border border-rose-400/25 bg-rose-400/10 px-3 py-2 text-xs text-rose-200"
                        >
                          {uploadError}
                        </p>
                      )}

                      <button
                        type="submit"
                        disabled={uploadPhase !== "idle"}
                        className="min-h-11 w-full rounded-lg bg-[#b8a9f5] px-4 text-sm font-semibold text-[#141416] hover:bg-[#c8bbf8] disabled:opacity-60"
                      >
                        {uploadPhase === "idle" ? "Upload & Analyze" : "Uploading..."}
                      </button>
                    </form>
                  </section>

                  <section
                    aria-labelledby="jobs-heading"
                    className="rounded-xl border border-white/[0.08] bg-[#18181b] p-5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <p className="font-mono text-[10px] tracking-[0.16em] text-zinc-500 uppercase">
                          History
                        </p>
                        <h3 id="jobs-heading" className="font-display mt-0.5 text-xl text-zinc-100">
                          Your Jobs
                        </h3>
                      </div>
                      <span className="font-mono text-[11px] tabular-nums text-zinc-500">
                        {jobs.length} total
                      </span>
                    </div>

                    {jobs.length === 0 ? (
                      <p className="mt-3 text-sm text-zinc-400">No screening jobs yet.</p>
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
                                className={`flex min-h-11 w-full items-center justify-between gap-2 rounded-lg border px-3 py-2 text-left text-xs transition-colors ${
                                  isSelected
                                    ? "border-[#a78bfa]/40 bg-[#a78bfa]/12 text-zinc-50"
                                    : "border-white/[0.06] bg-[#141416] text-zinc-300 hover:border-white/[0.14]"
                                }`}
                              >
                                <div className="min-w-0">
                                  <span className="block truncate font-mono text-zinc-100">
                                    {job.id.slice(0, 8)}…
                                  </span>
                                  <span className="block font-mono text-[10px] tabular-nums text-zinc-500">
                                    {new Date(job.created_at).toLocaleString()}
                                  </span>
                                </div>
                                <span
                                  className={`shrink-0 rounded border px-2 py-0.5 font-mono text-[10px] capitalize ${jobStatusBadgeClass(job.status)}`}
                                >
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
                    <div className="rounded-xl border border-dashed border-white/[0.1] bg-[#18181b]/50 p-10 text-center text-sm text-zinc-400">
                      Upload a video or select a job to inspect screening scores and segment risk.
                    </div>
                  ) : (
                    <section
                      aria-labelledby="result-heading"
                      className="space-y-5 rounded-xl border border-white/[0.08] bg-[#18181b] p-6"
                    >
                      <div className="flex flex-wrap items-start justify-between gap-3">
                        <div>
                          <p className="font-mono text-[10px] tracking-[0.16em] text-[#b8a9f5] uppercase">
                            Screening Report
                          </p>
                          <h3 id="result-heading" className="font-display mt-0.5 text-2xl text-zinc-100">
                            Analysis Result
                          </h3>
                          <p className="mt-0.5 font-mono text-[11px] text-zinc-400">
                            Job {activeJob.id} · Status:{" "}
                            <span className="text-zinc-200">{activeJob.status}</span>
                          </p>
                        </div>
                        <button
                          type="button"
                          disabled={deleteBusy}
                          onClick={() => openDeleteConfirm(activeJob.id)}
                          className="min-h-10 rounded-lg border border-rose-400/30 bg-rose-400/[0.06] px-3 text-xs font-medium text-rose-200 hover:bg-rose-400/15 disabled:opacity-60"
                        >
                          Delete Upload &amp; Result
                        </button>
                      </div>

                      {actionError && (
                        <div
                          role="alert"
                          className="rounded-lg border border-rose-400/25 bg-rose-400/10 p-3 text-xs text-rose-200"
                        >
                          {actionError}
                        </div>
                      )}

                      {(activeJob.status === "queued" || activeJob.status === "processing") && (
                        <div
                          role="status"
                          className="rounded-xl border border-amber-400/25 bg-amber-400/[0.07] p-4 text-sm text-amber-200"
                        >
                          Job is <span className="font-semibold">{activeJob.status}</span> in worker
                          queue. Checking every 2s…
                        </div>
                      )}

                      {activeJob.status === "failed" && (
                        <div
                          role="alert"
                          className="rounded-xl border border-rose-400/25 bg-rose-400/10 p-4 text-sm text-rose-200"
                        >
                          <p className="font-semibold">Validation or Processing Failed</p>
                          <p className="mt-1 text-xs">{activeJob.error || "Unknown error."}</p>
                        </div>
                      )}

                      {activeJob.result_json && verdictInfo && (
                        <>
                          <div className={`rounded-xl border p-4 ${verdictInfo.badgeClass}`}>
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="flex items-center gap-2.5">
                                <span
                                  className={`rounded border px-2 py-0.5 font-mono text-[10px] tracking-wider uppercase ${verdictInfo.pillClass}`}
                                >
                                  Verdict
                                </span>
                                <span className="font-display text-xl text-zinc-100">
                                  {verdictInfo.label}
                                </span>
                              </div>
                              {activeJob.result_json.probability !== null && (
                                <span className="font-mono text-xl font-semibold tabular-nums text-zinc-100">
                                  {formatPercent(activeJob.result_json.probability)}
                                </span>
                              )}
                            </div>
                            <p className="mt-2 text-xs leading-relaxed opacity-90">
                              {verdictInfo.note}
                            </p>
                          </div>

                          {activeJob.result_json.status === "ok" && (
                            <div className="grid gap-3 sm:grid-cols-2">
                              <div className="rounded-xl border border-white/[0.06] bg-[#141416] p-3.5">
                                <p className="font-mono text-[10px] tracking-wider text-zinc-400 uppercase">
                                  Appearance Stream (ViT)
                                </p>
                                <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-zinc-100">
                                  {formatPercent(activeJob.result_json.stream_scores?.appearance)}
                                </p>
                              </div>
                              <div className="rounded-xl border border-white/[0.06] bg-[#141416] p-3.5">
                                <p className="font-mono text-[10px] tracking-wider text-zinc-400 uppercase">
                                  Residual Motion Stream
                                </p>
                                <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-zinc-100">
                                  {formatPercent(activeJob.result_json.stream_scores?.motion)}
                                </p>
                              </div>
                            </div>
                          )}

                          {activeJob.result_json.metadata?.c2pa && (
                            <div className="rounded-xl border border-white/[0.06] bg-[#141416] p-3.5">
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <p className="font-mono text-[10px] tracking-wider text-zinc-400 uppercase">
                                  Content Credentials (C2PA)
                                </p>
                                <span
                                  className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-wider ${
                                    activeJob.result_json.metadata.c2pa.status === "present"
                                      ? "border-[#b8a9f5]/40 bg-[#b8a9f5]/10 text-[#d8cffb]"
                                      : "border-white/[0.1] bg-white/[0.03] text-zinc-300"
                                  }`}
                                >
                                  {activeJob.result_json.metadata.c2pa.status === "present"
                                    ? `Present${
                                        activeJob.result_json.metadata.c2pa.validation_state
                                          ? ` · ${activeJob.result_json.metadata.c2pa.validation_state}`
                                          : ""
                                      }`
                                    : activeJob.result_json.metadata.c2pa.status === "absent"
                                      ? "Not Present"
                                      : activeJob.result_json.metadata.c2pa.status === "unavailable"
                                        ? "Unavailable"
                                        : "Read Error"}
                                </span>
                              </div>
                              {activeJob.result_json.metadata.c2pa.status === "present" && (
                                <dl className="mt-2 grid gap-1.5 font-mono text-[11px] text-zinc-300 sm:grid-cols-2">
                                  {activeJob.result_json.metadata.c2pa.issuer && (
                                    <div>
                                      <dt className="text-zinc-500">Issuer</dt>
                                      <dd className="truncate">{activeJob.result_json.metadata.c2pa.issuer}</dd>
                                    </div>
                                  )}
                                  {activeJob.result_json.metadata.c2pa.claim_generator && (
                                    <div>
                                      <dt className="text-zinc-500">Claim Generator</dt>
                                      <dd className="truncate">{activeJob.result_json.metadata.c2pa.claim_generator}</dd>
                                    </div>
                                  )}
                                </dl>
                              )}
                              <p className="mt-2 text-xs text-zinc-400">
                                {activeJob.result_json.metadata.c2pa.note}
                              </p>
                            </div>
                          )}

                          {videoUrl ? (
                            <div className="space-y-2">
                              <p className="font-mono text-[10px] tracking-[0.16em] text-zinc-400 uppercase">
                                Private Video Playback
                              </p>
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
                                className="max-h-80 w-full rounded-xl border border-white/[0.08] bg-black"
                              />
                            </div>
                          ) : (
                            videoError && (
                              <p className="rounded-xl border border-white/[0.08] bg-[#141416] px-3 py-2 text-xs text-zinc-400">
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

                          <div className="space-y-3 border-t border-white/[0.08] pt-4">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div>
                                <p className="font-mono text-[10px] tracking-[0.16em] text-[#b8a9f5] uppercase">
                                  Explainer Output
                                </p>
                                <h4 className="font-display text-lg text-zinc-100">
                                  Grounded Plain-Language Summary
                                </h4>
                              </div>
                              <button
                                type="button"
                                disabled={explainBusy}
                                onClick={handleGenerateExplanation}
                                className="min-h-10 rounded-lg border border-white/[0.1] bg-[#141416] px-3 font-mono text-xs text-zinc-200 hover:border-white/[0.18] hover:bg-[#202025] disabled:opacity-60"
                              >
                                {explainBusy ? "Summarizing..." : "Refresh Summary"}
                              </button>
                            </div>

                            {explainBusy && !activeJob.explanation_json && (
                              <p
                                aria-busy="true"
                                className="rounded-xl border border-white/[0.08] bg-[#141416] p-4 text-xs text-zinc-300"
                              >
                                Generating grounded statistical summary…
                              </p>
                            )}

                            {explainError && (
                              <p
                                role="alert"
                                className="rounded-xl border border-rose-400/25 bg-rose-400/10 p-3 text-xs text-rose-200"
                              >
                                {explainError}
                              </p>
                            )}

                            {activeJob.explanation_json && (
                              <div className="space-y-2.5 rounded-xl border border-white/[0.08] bg-[#141416] p-4 text-xs leading-relaxed text-zinc-200">
                                <p>{activeJob.explanation_json.summary}</p>
                                {activeJob.explanation_json.confidence_note && (
                                  <p className="text-zinc-300">
                                    {activeJob.explanation_json.confidence_note}
                                  </p>
                                )}
                                {activeJob.explanation_json.cited_segments.length > 0 && (
                                  <div className="flex flex-wrap items-center gap-1.5 pt-1">
                                    <span className="font-mono text-[10px] tracking-wider text-zinc-500 uppercase">
                                      Cited clips:
                                    </span>
                                    {activeJob.explanation_json.cited_segments.map((cited, idx) => (
                                      <button
                                        key={`cited-${cited.start_sec}-${cited.end_sec}-${idx}`}
                                        type="button"
                                        aria-label={`Seek to cited clip ${cited.start_sec.toFixed(2)} to ${cited.end_sec.toFixed(2)} seconds, score ${(cited.score * 100).toFixed(1)}%`}
                                        onClick={() => seekToTimestamp(cited.start_sec, cited.score)}
                                        className="min-h-10 rounded border border-white/[0.1] bg-[#18181b] px-2.5 py-1.5 font-mono text-[11px] tabular-nums text-zinc-200 hover:border-[#b8a9f5]/50"
                                      >
                                        {cited.start_sec.toFixed(2)}s–{cited.end_sec.toFixed(2)}s (
                                        {(cited.score * 100).toFixed(1)}%)
                                      </button>
                                    ))}
                                  </div>
                                )}
                                <p className="border-t border-white/[0.06] pt-2 text-zinc-400">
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
            </div>
          )}
        </section>

        <ChapterBridge
          currentEyebrow="01"
          currentTitle="Analyze"
          currentTagline="Direct private uploads, C2PA inspection, YuNet + EfficientNet-B0 FP32 ONNX screening, and instant deletion."
          nextEyebrow="02"
          nextTitle="Benchmarks"
          nextDescription="What happened when the model left FaceForensics++ and faced untouched Celeb-DF v2 for the first and only time."
          nextStatValue="0.9896 → 0.7539"
          nextStatLabel="ROC-AUC shift (Δ −0.2357)"
          nextTargetId="section-benchmarks"
          previewChips={["44.9% FPR @ 0.64", "Per-manipulation bars", "ONNX FP32 vs INT8"]}
          onJump={scrollToSection}
        />

        <section
          id="section-benchmarks"
          tabIndex={-1}
          aria-label="02 Benchmarks and diagnostics"
          className="mx-auto max-w-6xl scroll-mt-20 px-4 py-16 sm:px-8 sm:py-24"
        >
          <BenchmarksView />
        </section>

        <ChapterBridge
          currentEyebrow="02"
          currentTitle="Benchmarks"
          currentTagline="Simple EfficientNet-B0 beat the dual-stream transformer ablation, yet still failed on unseen generators."
          nextEyebrow="03"
          nextTitle="About / Limits"
          nextDescription="Where this system must never be trusted, why Celeb-DF v2 stays sealed, and how user uploads expire automatically."
          nextStatValue="0.968"
          nextStatLabel="Single real night-time webcam clip (FP)"
          nextTargetId="section-about"
          previewChips={["Non-proof notice", "Academic license", "24h auto-delete"]}
          onJump={scrollToSection}
        />

        <section
          id="section-about"
          tabIndex={-1}
          aria-label="03 About and screening limits"
          className="mx-auto max-w-6xl scroll-mt-20 px-4 py-16 pb-24 sm:px-8 sm:py-24"
        >
          <AboutLimitsView />
          <div className="mt-12 flex flex-wrap items-center justify-between gap-4 border-t border-white/[0.08] pt-8">
            <p className="text-xs text-zinc-500">
              VeritasScan · Statistical screening signals, never forensic proof.
            </p>
            <button
              type="button"
              onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}
              className="inline-flex min-h-10 items-center rounded-full border border-white/[0.12] bg-white/[0.04] px-5 font-mono text-xs text-zinc-200 transition-colors hover:border-white/[0.25] hover:text-white"
            >
              &uarr; Back to top
            </button>
          </div>
        </section>
      </main>

      <dialog
        ref={deleteDialogRef}
        aria-labelledby="delete-dialog-title"
        aria-describedby="delete-dialog-desc"
        onClose={() => setPendingDeleteId(null)}
        className="m-auto max-w-md rounded-xl border border-white/[0.12] bg-[#18181b] p-6 text-zinc-100 backdrop:bg-black/75"
      >
        <h2 id="delete-dialog-title" className="font-display text-xl text-zinc-100">
          Delete upload and analysis?
        </h2>
        <p id="delete-dialog-desc" className="mt-2 text-sm text-zinc-300">
          This permanently deletes the raw video from storage, any derived artifacts, and the job
          result record.
        </p>
        <div className="mt-5 flex justify-end gap-3">
          <button
            type="button"
            disabled={deleteBusy}
            onClick={() => deleteDialogRef.current?.close()}
            className="min-h-10 rounded-lg border border-white/[0.1] px-4 text-xs font-medium text-zinc-200 hover:bg-white/[0.05] disabled:opacity-60"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={deleteBusy}
            onClick={confirmDelete}
            className="min-h-10 rounded-lg bg-rose-500 px-4 text-xs font-semibold text-white hover:bg-rose-400 disabled:opacity-60"
          >
            {deleteBusy ? "Deleting..." : "Delete Permanently"}
          </button>
        </div>
      </dialog>
    </div>
  );
}
