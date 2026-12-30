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
import StrataSection from "./components/StrataSection";
import { ScrollWaveProgress, WaveDivider } from "./components/WaveDivider";
import type { JobRecord, JobStatus, SegmentScore, UserInfo, Verdict } from "./types";

type ActiveTab = "analyze" | "benchmarks" | "about";
type ThemeMode = "black" | "light";

const ALLOWED_EXTENSIONS = [".mp4", ".mov", ".webm", ".jpg", ".jpeg", ".png", ".webp"];
const IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];
const MAX_LOCAL_MB = 100;
const THEME_STORAGE_KEY = "vs_theme";

function isImagePath(storageKey: string): boolean {
  const lower = storageKey.toLowerCase();
  return IMAGE_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

function formatPercent(value: number | null | undefined): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "N/A";
  return `${(value * 100).toFixed(1)}%`;
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function jobStatusBadgeClass(status: JobStatus): string {
  switch (status) {
    case "completed":
      return "badge-ok";
    case "queued":
    case "processing":
      return "badge-warn";
    case "failed":
      return "badge-err";
    default:
      return "badge-neutral";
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
        badgeClass: "badge-err",
        pillClass: "badge-err",
        note: "Elevated statistical manipulation score. Statistical evidence is not forensic proof.",
      };
    case "likely_authentic":
      return {
        label: "Likely Authentic",
        badgeClass: "badge-ok",
        pillClass: "badge-ok",
        note: "Low statistical manipulation score. Statistical evidence is not proof and cannot guarantee authenticity.",
      };
    case "uncertain":
      return {
        label: "Uncertain (Borderline)",
        badgeClass: "badge-warn",
        pillClass: "badge-warn",
        note: "Score falls inside the uncertain confidence band; treat as inconclusive statistical evidence, not proof.",
      };
    default:
      return {
        label: "No Face Detected",
        badgeClass: "badge-neutral",
        pillClass: "badge-neutral",
        note: "No analyzable face sequence was detected, so no score was computed.",
      };
  }
}

function getInitialTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "black") return saved;
  } catch {
    // ignore storage restrictions
  }
  return "black";
}

export default function App() {
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [scrollProgress, setScrollProgress] = useState(0);
  const [scrollPx, setScrollPx] = useState(0);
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
  const [mediaUrl, setMediaUrl] = useState<string | null>(null);
  const [mediaError, setMediaError] = useState<string | null>(null);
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

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  useEffect(() => {
    let rafId = 0;
    const onScroll = () => {
      if (rafId) return;
      rafId = window.requestAnimationFrame(() => {
        rafId = 0;
        const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
        const y = Math.max(0, window.scrollY);
        setScrollPx(Math.min(9999, Math.round(y)));
        setScrollProgress(Math.min(1, y / maxScroll));
      });
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, []);

  const resetAuthenticatedState = useCallback((notice: string, authNotice: string | null = null) => {
    setStoredToken(null);
    setUser(null);
    setPassword("");
    setShowPassword(false);
    setAuthMode("login");
    setAuthError(authNotice);
    setJobs([]);
    setActiveJob(null);
    setMediaUrl(null);
    setMediaError(null);
    setCurrentVideoTime(0);
    setHasVideoPosition(false);
    setVideoDuration(0);
    setSelectedFile(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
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
        if (!(err instanceof SessionExpiredError)) setStoredToken(null);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    setCurrentVideoTime(0);
    setHasVideoPosition(false);
    setVideoDuration(0);
    setMediaError(null);
    setExplainError(null);
    setActionError(null);
    pendingSeekRef.current = null;
  }, [activeJob?.id]);

  useEffect(() => {
    if (!activeJob) {
      setMediaUrl(null);
      return;
    }

    const jobId = activeJob.id;
    const mediaController = new AbortController();

    if (activeJob.status === "completed" || activeJob.status === "no_face") {
      getVideoUrl(jobId, mediaController.signal)
        .then((url) => {
          if (!mediaController.signal.aborted) {
            setMediaUrl(url);
            setMediaError(null);
          }
        })
        .catch((err) => {
          if (mediaController.signal.aborted) return;
          setMediaUrl(null);
          if (!(err instanceof SessionExpiredError)) {
            setMediaError(
              "Media preview is unavailable (the raw upload may have expired or been deleted).",
            );
          }
        });
    } else {
      setMediaUrl(null);
    }

    if (activeJob.status !== "queued" && activeJob.status !== "processing") {
      return () => mediaController.abort();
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
          // 401 handled globally; transient errors retry on next tick.
        });
    }, 2000);

    return () => {
      cancelled = true;
      mediaController.abort();
      window.clearInterval(timer);
    };
  }, [activeJob?.id, activeJob?.status]);

  useEffect(() => {
    if (!activeJob) return;
    const isFinished = activeJob.status === "completed" || activeJob.status === "no_face";
    if (!isFinished || !activeJob.result_json || activeJob.explanation_json) return;

    const jobId = activeJob.id;
    if (autoExplainAttemptedRef.current.has(jobId)) return;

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
        if (!controller.signal.aborted) setExplainBusy(false);
      });

    return () => {
      controller.abort();
      if (!settled) autoExplainAttemptedRef.current.delete(jobId);
      setExplainBusy(false);
    };
  }, [activeJob?.id, activeJob?.status, activeJob?.result_json, activeJob?.explanation_json]);

  function handleAuthTabKeyDown(event: KeyboardEvent<HTMLButtonElement>) {
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      const nextMode = authMode === "login" ? "register" : "login";
      setAuthMode(nextMode);
      setAuthError(null);
      if (nextMode === "login") loginTabRef.current?.focus();
      else registerTabRef.current?.focus();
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
      if (authMode === "register") await registerUser(email, password);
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
      setUploadError("Please choose an MP4, MOV, WebM video or JPG, PNG, WebP image.");
      return;
    }
    const lowerName = selectedFile.name.toLowerCase();
    if (!ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext))) {
      setUploadError(
        "Unsupported file extension. Allowed: .mp4, .mov, .webm, .jpg, .jpeg, .png, .webp.",
      );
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
      if (fileInputRef.current) fileInputRef.current.value = "";
      setConsent(false);
      setStatusMessage(
        started.status === "queued" || started.status === "processing"
          ? "Media uploaded and queued for analysis."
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
    if (!mediaUrl) {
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
    if (Number.isFinite(video.duration) && video.duration > 0) setVideoDuration(video.duration);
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
    if (video.currentTime > 0 || !video.paused) setHasVideoPosition(true);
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
      setStatusMessage("Deleted media upload, derived artifacts, and job results.");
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

  useEffect(() => {
    const sectionIds: { id: string; tab: ActiveTab }[] = [
      { id: "section-analyze", tab: "analyze" },
      { id: "section-benchmarks", tab: "benchmarks" },
      { id: "section-about", tab: "about" },
    ];
    const elements = sectionIds
      .map((item) => document.getElementById(item.id))
      .filter((el): el is HTMLElement => el !== null);
    if (elements.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.find((entry) => entry.isIntersecting);
        if (!visible) return;
        const match = sectionIds.find((item) => item.id === visible.target.id);
        if (match) setActiveTab(match.tab);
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

  const verdictInfo = activeJob?.result_json ? verdictMeta(activeJob.result_json.verdict) : null;
  const activeIsImage = activeJob
    ? activeJob.result_json?.metadata?.media_type === "image" || isImagePath(activeJob.storage_key)
    : false;
  const activeMeta = activeJob?.result_json?.metadata ?? {};
  const isSingleStreamVideo =
    !activeIsImage &&
    (activeMeta.schema === "single_stream_baseline" ||
      activeJob?.result_json?.stream_scores?.motion == null);

  const navItems: { id: ActiveTab; sectionId: string; label: string; eyebrow: string }[] = [
    { id: "analyze", sectionId: "section-analyze", label: "Analyze", eyebrow: "01" },
    { id: "benchmarks", sectionId: "section-benchmarks", label: "Benchmarks", eyebrow: "02" },
    { id: "about", sectionId: "section-about", label: "Limits", eyebrow: "03" },
  ];

  const scrollLabel = String(scrollPx).padStart(4, "0");

  return (
    <div className="relative min-h-screen text-[var(--fg)]">
      {/* Subtle archival film grain */}
      <div className="cz-grain" aria-hidden="true" />

      <a
        href="#main-content"
        className="visually-hidden rounded-full bg-[var(--acc)] px-4 py-2 font-mono text-xs font-bold text-[var(--acc-fg)] focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-[70]"
      >
        Skip to main content
      </a>

      {/* Floating organic glass pill navbar inspired by celezen4dcache */}
      <header className="pointer-events-none fixed top-0 right-0 left-0 z-50">
        <div className="mx-auto flex h-[58px] max-w-[1440px] items-center justify-between gap-2 px-3 sm:px-6 lg:px-10">
          {/* Left brand pill */}
          <a
            href="#hero"
            onClick={(e) => {
              e.preventDefault();
              window.scrollTo({ top: 0, behavior: "smooth" });
            }}
            className="cz-pill pointer-events-auto inline-flex h-9 shrink-0 items-center gap-2 px-3.5 font-mono text-[10px] font-semibold tracking-[0.14em] text-[var(--fg)] uppercase"
          >
            <span aria-hidden="true" className="h-1.5 w-1.5 rounded-full bg-[var(--acc)]" />
            <span className="hidden sm:inline">VERITASSCAN // V1</span>
            <span className="sm:hidden">VERITASSCAN</span>
          </a>

          {/* Center scroll telemetry HUD pill (desktop only) */}
          <div
            aria-hidden="true"
            className="cz-pill pointer-events-none hidden h-9 items-center gap-3 px-4 font-mono text-[10px] font-semibold tracking-[0.14em] text-[var(--dim)] uppercase tabular-nums xl:inline-flex"
          >
            <span>
              SHIFT <strong className="text-[var(--fg)]">&minus;0.24</strong> AUC
            </span>
            <span className="opacity-30">|</span>
            <span>SCROLL {scrollLabel}</span>
          </div>

          {/* Center-right nav pill group */}
          <nav
            aria-label="Workspace navigation"
            className="cz-pill vs-scrollspy-nav pointer-events-auto hidden h-9 items-center gap-0.5 p-1 md:inline-flex"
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
                  className="inline-flex h-7 items-center gap-1.5 whitespace-nowrap rounded-full px-3 font-mono text-[10px] font-semibold tracking-[0.1em] text-[var(--dim)] uppercase transition-colors hover:text-[var(--fg)]"
                >
                  <span className="vs-nav-eyebrow tabular-nums">{item.eyebrow}</span>
                  <span>{item.label}</span>
                </a>
              );
            })}
          </nav>

          {/* Right controls: Black/Light organic toggle + GitHub + Auth */}
          <div className="pointer-events-auto flex shrink-0 items-center gap-1.5 sm:gap-2">
            <div
              role="group"
              aria-label="Color theme"
              className="cz-pill inline-flex h-9 items-center p-1"
            >
              {(["black", "light"] as const).map((mode) => {
                const active = theme === mode;
                return (
                  <button
                    key={mode}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setTheme(mode)}
                    className={`cz-pill-round h-7 px-2.5 font-mono text-[10px] font-semibold tracking-[0.06em] capitalize transition-colors ${
                      active
                        ? "bg-[var(--fg)] text-[var(--bg)]"
                        : "text-[var(--dim)] hover:text-[var(--fg)]"
                    }`}
                  >
                    {mode}
                  </button>
                );
              })}
            </div>

            <a
              href="https://github.com/Victoryfreak7/deepfake-capstone"
              target="_blank"
              rel="noreferrer"
              aria-label="View VeritasScan on GitHub"
              className="cz-pill hidden h-9 items-center px-3 font-mono text-[10px] font-semibold tracking-[0.08em] text-[var(--fg-soft)] uppercase sm:inline-flex"
            >
              GitHub
            </a>

            {user ? (
              <button
                type="button"
                onClick={handleLogout}
                className="cz-pill h-9 px-3 font-mono text-[10px] font-semibold tracking-[0.08em] text-[var(--fg)] uppercase"
              >
                Out
              </button>
            ) : (
              <button
                type="button"
                onClick={() => scrollToSection("section-analyze")}
                className="cz-pill h-9 px-3.5 font-mono text-[10px] font-semibold tracking-[0.08em] text-[var(--fg)] uppercase"
              >
                Sign in
              </button>
            )}
          </div>
        </div>
        <ScrollWaveProgress progress={scrollProgress} />
      </header>

      <div role="status" aria-live="polite" aria-atomic="true" className="visually-hidden">
        {statusMessage}
      </div>

      {/* Optical Editorial Hero */}
      <section
        id="hero"
        aria-label="VeritasScan introduction"
        className="relative flex min-h-[92svh] flex-col items-center justify-center overflow-hidden px-5 pt-24 pb-16 text-center sm:px-8"
      >
        {/* Optical lens flare / black-hole photon ring backdrop */}
        <div className="cz-lens" aria-hidden="true">
          <div className="cz-lens-beam" />
          <div className="cz-lens-core" />
          <div className="cz-lens-ring-lg" />
          <div className="cz-lens-ring-sm" />
        </div>

        {/* Viewfinder corner registration marks */}
        <span aria-hidden="true" className="cz-reg top-20 left-5 border-t border-l sm:left-10" />
        <span aria-hidden="true" className="cz-reg top-20 right-5 border-t border-r sm:right-10" />
        <span aria-hidden="true" className="cz-reg bottom-8 left-5 border-b border-l sm:left-10" />
        <span aria-hidden="true" className="cz-reg bottom-8 right-5 border-b border-r sm:right-10" />

        <div className="relative z-10 mx-auto w-full min-w-0 max-w-6xl">
          <p className="font-mono text-[10px] font-semibold tracking-[0.26em] text-[var(--acc)] uppercase">
            I measured why &middot; Dual-Modality Screening Lab
          </p>

          <h1 className="mt-6 select-none leading-[0.92] tracking-tight text-[var(--fg)]">
            <span className="font-display block text-[clamp(1.75rem,8.4vw,6.8rem)] uppercase">
              DEEPFAKE
            </span>
            <span className="font-serif-editorial italic my-[-0.04em] block text-[clamp(2.8rem,10vw,8.2rem)] text-[var(--acc)]">
              detectors
            </span>
            <span className="font-display block text-[clamp(1.85rem,8.4vw,6.8rem)] uppercase">
              FAIL.
            </span>
          </h1>

          <p className="mx-auto mt-7 max-w-2xl text-sm leading-relaxed text-[var(--dim)] sm:text-base">
            Tested honestly across both <strong className="text-[var(--fg-soft)]">video</strong>{" "}
            (FF++ &rarr; sealed Celeb-DF v2) and{" "}
            <strong className="text-[var(--fg-soft)]">still images</strong> (140k + GenImage &rarr;
            unseen VQDM &amp; Wukong). Upload media to run live FP32 ONNX screening—never claim
            forensic proof.
          </p>

          <div className="mt-9 flex flex-wrap items-center justify-center gap-5">
            <button
              type="button"
              onClick={() => scrollToSection("section-analyze")}
              className="cz-cta inline-flex min-h-12 items-center gap-2 whitespace-nowrap px-8 text-[11px]"
            >
              <span>Screen Media</span>
              <span aria-hidden="true">↗</span>
            </button>

            <button
              type="button"
              onClick={() => scrollToSection("section-benchmarks")}
              className="whitespace-nowrap border-b border-[var(--bd-strong)] pb-1 font-mono text-[11px] font-semibold tracking-[0.14em] text-[var(--fg)] uppercase transition-colors hover:border-[var(--acc)] hover:text-[var(--acc)]"
            >
              Read Benchmarks ↓
            </button>

            <span className="font-serif-editorial italic text-base text-[var(--dim)]">
              2 modalities &middot; 2 ONNX models &middot; 74,518 samples
            </span>
          </div>

          {/* Dual-Modality Hero Telemetry Strip */}
          <div className="vs-kpi-strip mx-auto mt-12 w-full max-w-4xl text-left">
            <div className="cz-card rounded-2xl p-4">
              <p className="font-mono text-[9px] font-semibold tracking-[0.16em] text-[var(--dim)] uppercase">
                Video In-Domain
              </p>
              <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[var(--ok)]">
                0.9896
              </p>
              <p className="mt-0.5 text-[11px] text-[var(--dim)]">FF++ val ROC-AUC</p>
            </div>
            <div className="cz-card rounded-2xl p-4">
              <p className="font-mono text-[9px] font-semibold tracking-[0.16em] text-[var(--dim)] uppercase">
                Video Sealed Shift
              </p>
              <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[var(--warn)]">
                0.7539
              </p>
              <p className="mt-0.5 text-[11px] text-[var(--err)]">44.9% real FPR @ 0.64</p>
            </div>
            <div className="cz-card rounded-2xl p-4">
              <p className="font-mono text-[9px] font-semibold tracking-[0.16em] text-[var(--dim)] uppercase">
                Image In-Domain
              </p>
              <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[var(--ok)]">
                0.9975
              </p>
              <p className="mt-0.5 text-[11px] text-[var(--dim)]">140k + 5 GenImage</p>
            </div>
            <div className="cz-card rounded-2xl p-4">
              <p className="font-mono text-[9px] font-semibold tracking-[0.16em] text-[var(--dim)] uppercase">
                Image Unseen Shift
              </p>
              <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[var(--warn)]">
                0.8269
              </p>
              <p className="mt-0.5 text-[11px] text-[var(--err)]">49.1% VQDM+Wukong rec</p>
            </div>
          </div>
        </div>
      </section>

      <WaveDivider />

      <StrataSection />

      {/* Main Content Workspace */}
      <main id="main-content" tabIndex={-1} className="min-w-0">
        {/* Chapter 01: Analyze (Video + Still Image) */}
        <section
          id="section-analyze"
          tabIndex={-1}
          aria-label="01 Analyze video or image"
          className="mx-auto max-w-6xl scroll-mt-24 px-4 py-16 sm:px-8 sm:py-24"
        >
          {!user ? (
            <div className="grid items-start gap-10 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,0.9fr)]">
              <header className="space-y-4">
                <p className="font-mono text-[10px] font-semibold tracking-[0.22em] text-[var(--acc)] uppercase">
                  Chapter 01 · Private Screening Session
                </p>
                <h2 className="leading-[0.95] text-[var(--fg)]">
                  <span className="font-display block text-[clamp(2.4rem,6vw,4.8rem)] uppercase">
                    ANALYZE
                  </span>
                  <span className="font-serif-editorial italic block text-[clamp(2.6rem,6.4vw,5.2rem)] text-[var(--acc)]">
                    video &amp; stills.
                  </span>
                </h2>
                <p className="max-w-xl text-sm leading-relaxed text-[var(--dim)] sm:text-base">
                  Upload a short facial clip (<span className="font-mono text-[var(--fg-soft)]">.mp4 / .mov / .webm</span>)
                  or a still image (<span className="font-mono text-[var(--fg-soft)]">.jpg / .png / .webp</span>).
                  Videos route to <span className="font-mono">baseline-v3-ffpp-celebdf</span>; stills route
                  directly to <span className="font-mono">image-v1-140k-genimage-b0</span> with YuNet crop
                  and full-image fallback.
                </p>

                {IS_STATIC_DEMO_MODE && (
                  <div
                    role="note"
                    className="badge-warn max-w-xl rounded-xl px-4 py-3 text-xs leading-relaxed"
                  >
                    <strong className="font-mono text-[10px] tracking-[0.14em] uppercase">
                      Static Showcase Mode ·{" "}
                    </strong>
                    No backend API URL (<span className="font-mono">VITE_API_BASE_URL</span>) is
                    connected. Explore verified results in <strong>Benchmarks</strong> and{" "}
                    <strong>Limits</strong>.
                  </div>
                )}
              </header>

              <section aria-label="Authentication" className="cz-card w-full max-w-md rounded-2xl p-6 lg:justify-self-end">
                <div
                  className="cz-inset mb-5 flex gap-1.5 rounded-xl p-1"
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
                    className={`min-h-9 flex-1 rounded-lg font-mono text-[11px] font-semibold tracking-[0.06em] uppercase transition-colors ${
                      authMode === "login"
                        ? "bg-[var(--fg)] text-[var(--bg)]"
                        : "text-[var(--dim)] hover:text-[var(--fg)]"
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
                    className={`min-h-9 flex-1 rounded-lg font-mono text-[11px] font-semibold tracking-[0.06em] uppercase transition-colors ${
                      authMode === "register"
                        ? "bg-[var(--fg)] text-[var(--bg)]"
                        : "text-[var(--dim)] hover:text-[var(--fg)]"
                    }`}
                  >
                    Create
                  </button>
                </div>

                <div
                  id={authPanelId}
                  role="tabpanel"
                  aria-labelledby={authMode === "login" ? loginTabId : registerTabId}
                >
                  <form onSubmit={handleAuthSubmit} className="space-y-4">
                    <div className="flex flex-col gap-1.5">
                      <label htmlFor={emailId} className="font-mono text-[10px] font-semibold tracking-[0.12em] text-[var(--dim)] uppercase">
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
                        className="cz-inset min-h-11 rounded-xl px-3.5 text-sm text-[var(--fg)] placeholder:text-[var(--dim)]"
                      />
                    </div>

                    <div className="flex flex-col gap-1.5">
                      <label htmlFor={pwdId} className="font-mono text-[10px] font-semibold tracking-[0.12em] text-[var(--dim)] uppercase">
                        Password
                      </label>
                      <span id={pwdHintId} className="text-[11px] leading-relaxed text-[var(--dim)]">
                        Minimum 8 characters. Session JWT lives in sessionStorage only.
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
                          className="cz-inset min-h-11 flex-1 rounded-xl px-3.5 text-sm text-[var(--fg)]"
                        />
                        <button
                          type="button"
                          aria-pressed={showPassword}
                          aria-label={showPassword ? "Hide password" : "Show password"}
                          onClick={() => setShowPassword((v) => !v)}
                          className="cz-pill min-h-11 px-3 font-mono text-[10px] font-semibold text-[var(--fg-soft)] uppercase"
                        >
                          {showPassword ? "Hide" : "Show"}
                        </button>
                      </div>
                    </div>

                    {authError && (
                      <p role="alert" className="badge-err rounded-xl px-3 py-2 text-xs">
                        {authError}
                      </p>
                    )}

                    <button
                      type="submit"
                      disabled={authBusy}
                      className="min-h-11 w-full rounded-full bg-[var(--acc)] px-5 font-mono text-xs font-bold tracking-[0.1em] text-[var(--acc-fg)] uppercase transition-opacity hover:opacity-90 disabled:opacity-60"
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
                <div>
                  <p className="font-mono text-[10px] font-semibold tracking-[0.22em] text-[var(--acc)] uppercase">
                    Chapter 01 · Active Session ({user.email})
                  </p>
                  <h2 className="leading-[0.95] text-[var(--fg)]">
                    <span className="font-display text-[clamp(2rem,5vw,3.6rem)] uppercase">
                      MEDIA
                    </span>{" "}
                    <span className="font-serif-editorial italic text-[clamp(2.2rem,5.4vw,4rem)] text-[var(--acc)]">
                      triage &amp; review.
                    </span>
                  </h2>
                </div>
                <span className="cz-pill px-3.5 py-1.5 font-mono text-[10px] font-semibold tracking-[0.08em] text-[var(--dim)] uppercase">
                  Statistical evidence, never proof
                </span>
              </header>

              <div className="grid gap-6 lg:grid-cols-12">
                <div className="space-y-6 lg:col-span-5">
                  <section aria-labelledby="upload-heading" className="cz-card rounded-2xl p-5">
                    <p className="font-mono text-[10px] font-semibold tracking-[0.16em] text-[var(--acc)] uppercase">
                      New Submission
                    </p>
                    <h3 id="upload-heading" className="font-serif-editorial italic mt-0.5 text-2xl text-[var(--fg)]">
                      Upload Video or Still Image
                    </h3>
                    <p id={fileHintId} className="mt-1 text-xs leading-relaxed text-[var(--dim)]">
                      <strong className="text-[var(--fg-soft)]">Video:</strong> MP4, MOV, WebM (max
                      60s, 1080p, 60fps).{" "}
                      <strong className="text-[var(--fg-soft)]">Image:</strong> JPG, PNG, WebP. Max
                      100 MB · auto-expires in 24h.
                    </p>

                    <form onSubmit={handleUploadSubmit} className="mt-4 space-y-4">
                      <div className="flex flex-col gap-1.5">
                        <label htmlFor={fileId} className="font-mono text-[10px] font-semibold tracking-[0.12em] text-[var(--dim)] uppercase">
                          Media file
                        </label>
                        <input
                          ref={fileInputRef}
                          id={fileId}
                          name="media"
                          type="file"
                          accept=".mp4,.mov,.webm,.jpg,.jpeg,.png,.webp,video/mp4,video/quicktime,video/webm,image/jpeg,image/png,image/webp"
                          aria-describedby={fileHintId}
                          onChange={(e) => {
                            setSelectedFile(e.target.files?.[0] ?? null);
                            setUploadError(null);
                          }}
                          className="cz-inset min-h-11 rounded-xl p-2 text-xs text-[var(--fg-soft)] file:mr-3 file:rounded-full file:border file:border-[var(--bd)] file:bg-[var(--card-elev)] file:px-3 file:py-1.5 file:font-mono file:text-[10px] file:text-[var(--fg)] file:uppercase"
                        />
                        {selectedFile && (
                          <p className="text-xs text-[var(--fg-soft)]">
                            Selected:{" "}
                            <span className="font-mono text-[var(--fg)]">{selectedFile.name}</span>{" "}
                            ({formatFileSize(selectedFile.size)})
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
                          className="mt-0.5 h-5 w-5 shrink-0 cursor-pointer accent-[var(--acc)]"
                        />
                        <label
                          htmlFor={consentId}
                          className="cursor-pointer text-xs leading-relaxed text-[var(--fg-soft)]"
                        >
                          I confirm I am authorized to upload this media for statistical deepfake
                          screening, and understand the raw upload expires automatically in 24h.
                        </label>
                      </div>

                      {uploadPhase !== "idle" && (
                        <div className="space-y-1.5">
                          <label
                            htmlFor={progressId}
                            className="flex justify-between font-mono text-[11px] tabular-nums text-[var(--fg-soft)]"
                          >
                            <span>
                              {uploadPhase === "uploading"
                                ? "Uploading to private storage..."
                                : "Running inference..."}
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
                        <p role="alert" className="badge-err rounded-xl px-3 py-2 text-xs">
                          {uploadError}
                        </p>
                      )}

                      <button
                        type="submit"
                        disabled={uploadPhase !== "idle"}
                        className="min-h-11 w-full rounded-full bg-[var(--acc)] px-5 font-mono text-xs font-bold tracking-[0.1em] text-[var(--acc-fg)] uppercase transition-opacity hover:opacity-90 disabled:opacity-60"
                      >
                        {uploadPhase === "idle" ? "Upload & Screen" : "Processing..."}
                      </button>
                    </form>
                  </section>

                  <section aria-labelledby="jobs-heading" className="cz-card rounded-2xl p-5">
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <p className="font-mono text-[10px] tracking-[0.16em] text-[var(--dim)] uppercase">
                          History
                        </p>
                        <h3 id="jobs-heading" className="font-serif-editorial italic mt-0.5 text-2xl text-[var(--fg)]">
                          Your Jobs
                        </h3>
                      </div>
                      <span className="font-mono text-[11px] tabular-nums text-[var(--dim)]">
                        {jobs.length} total
                      </span>
                    </div>

                    {jobs.length === 0 ? (
                      <p className="mt-3 text-sm text-[var(--dim)]">No screening jobs yet.</p>
                    ) : (
                      <ul className="mt-3 space-y-2" aria-label="Submitted screening jobs">
                        {jobs.map((job) => {
                          const isSelected = activeJob?.id === job.id;
                          const isImg = isImagePath(job.storage_key);
                          return (
                            <li key={job.id}>
                              <button
                                type="button"
                                aria-current={isSelected ? "true" : undefined}
                                onClick={() => setActiveJob(job)}
                                className={`flex min-h-11 w-full items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left text-xs transition-colors ${
                                  isSelected
                                    ? "border-[var(--acc)] bg-[color-mix(in_srgb,var(--acc)_12%,transparent)] text-[var(--fg)]"
                                    : "border-[var(--bd-subtle)] bg-[var(--inset)] text-[var(--fg-soft)] hover:border-[var(--bd-strong)]"
                                }`}
                              >
                                <div className="min-w-0">
                                  <div className="flex items-center gap-2">
                                    <span className="badge-neutral rounded px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase">
                                      {isImg ? "IMG" : "VID"}
                                    </span>
                                    <span className="truncate font-mono text-[var(--fg)]">
                                      {job.id.slice(0, 8)}…
                                    </span>
                                  </div>
                                  <span className="mt-0.5 block font-mono text-[10px] tabular-nums text-[var(--dim)]">
                                    {new Date(job.created_at).toLocaleString()}
                                  </span>
                                </div>
                                <span
                                  className={`shrink-0 rounded-full px-2 py-0.5 font-mono text-[10px] capitalize ${jobStatusBadgeClass(job.status)}`}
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
                    <div className="cz-card flex min-h-64 items-center justify-center rounded-2xl border-dashed p-10 text-center text-sm text-[var(--dim)]">
                      Upload a video or still image, or select a job, to inspect screening scores.
                    </div>
                  ) : (
                    <section
                      aria-labelledby="result-heading"
                      className="cz-card space-y-5 rounded-2xl p-6"
                    >
                      <div className="flex flex-wrap items-start justify-between gap-3">
                        <div>
                          <p className="font-mono text-[10px] font-semibold tracking-[0.16em] text-[var(--acc)] uppercase">
                            {activeIsImage ? "Still-Image Report" : "Video Report"} ·{" "}
                            {activeJob.model_version}
                          </p>
                          <h3 id="result-heading" className="font-serif-editorial italic mt-0.5 text-3xl text-[var(--fg)]">
                            Analysis Result
                          </h3>
                          <p className="mt-0.5 font-mono text-[11px] text-[var(--dim)]">
                            Job {activeJob.id} · Status:{" "}
                            <span className="text-[var(--fg)]">{activeJob.status}</span>
                          </p>
                        </div>
                        <button
                          type="button"
                          disabled={deleteBusy}
                          onClick={() => openDeleteConfirm(activeJob.id)}
                          className="badge-err min-h-10 rounded-full px-4 font-mono text-[10px] font-semibold uppercase disabled:opacity-60"
                        >
                          Delete Upload
                        </button>
                      </div>

                      {actionError && (
                        <div role="alert" className="badge-err rounded-xl p-3 text-xs">
                          {actionError}
                        </div>
                      )}

                      {(activeJob.status === "queued" || activeJob.status === "processing") && (
                        <div role="status" className="badge-warn rounded-xl p-4 text-sm">
                          Job is <span className="font-semibold">{activeJob.status}</span>. Checking
                          every 2s…
                        </div>
                      )}

                      {activeJob.status === "failed" && (
                        <div role="alert" className="badge-err rounded-xl p-4 text-sm">
                          <p className="font-semibold">Validation or Processing Failed</p>
                          <p className="mt-1 text-xs">{activeJob.error || "Unknown error."}</p>
                        </div>
                      )}

                      {activeJob.result_json && verdictInfo && (
                        <>
                          <div className={`${verdictInfo.badgeClass} rounded-xl p-4`}>
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="flex items-center gap-2.5">
                                <span
                                  className={`${verdictInfo.pillClass} rounded-full px-2.5 py-0.5 font-mono text-[10px] font-semibold tracking-wider uppercase`}
                                >
                                  Verdict
                                </span>
                                <span className="font-serif-editorial italic text-2xl text-[var(--fg)]">
                                  {verdictInfo.label}
                                </span>
                              </div>
                              {activeJob.result_json.probability !== null && (
                                <span className="font-mono text-2xl font-semibold tabular-nums text-[var(--fg)]">
                                  {formatPercent(activeJob.result_json.probability)}
                                </span>
                              )}
                            </div>
                            <p className="mt-2 text-xs leading-relaxed opacity-90">
                              {verdictInfo.note}
                            </p>
                          </div>

                          {activeJob.result_json.status === "ok" && activeIsImage && (
                            <div className="grid gap-3 sm:grid-cols-3">
                              <div className="cz-inset rounded-xl p-3.5">
                                <p className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                                  Crop Mode
                                </p>
                                <p className="mt-1 font-mono text-sm font-semibold text-[var(--fg)]">
                                  {activeMeta.crop_mode === "face"
                                    ? "YuNet Face Crop"
                                    : activeMeta.crop_mode === "full_image"
                                      ? "Full-Image Fallback"
                                      : "Standard"}
                                </p>
                              </div>
                              <div className="cz-inset rounded-xl p-3.5">
                                <p className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                                  Decision Thr
                                </p>
                                <p className="mt-1 font-mono text-sm font-semibold tabular-nums text-[var(--fg)]">
                                  {typeof activeMeta.threshold === "number"
                                    ? activeMeta.threshold.toFixed(2)
                                    : "0.52"}
                                </p>
                              </div>
                              <div className="cz-inset rounded-xl p-3.5">
                                <p className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                                  Dimensions
                                </p>
                                <p className="mt-1 font-mono text-sm font-semibold tabular-nums text-[var(--fg)]">
                                  {typeof activeMeta.width === "number" &&
                                  typeof activeMeta.height === "number"
                                    ? `${activeMeta.width}×${activeMeta.height}`
                                    : "—"}
                                </p>
                              </div>
                            </div>
                          )}

                          {activeJob.result_json.status === "ok" &&
                            !activeIsImage &&
                            (isSingleStreamVideo ? (
                              <div className="grid gap-3 sm:grid-cols-2">
                                <div className="cz-inset rounded-xl p-3.5">
                                  <p className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                                    EfficientNet-B0 Frame-Avg
                                  </p>
                                  <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--fg)]">
                                    {formatPercent(
                                      activeJob.result_json.stream_scores?.appearance ??
                                        activeJob.result_json.probability,
                                    )}
                                  </p>
                                </div>
                                <div className="cz-inset rounded-xl p-3.5">
                                  <p className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                                    Face-Tracked Clips
                                  </p>
                                  <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--fg)]">
                                    {typeof activeMeta.face_detected_clips === "number" &&
                                    typeof activeMeta.total_clips === "number"
                                      ? `${activeMeta.face_detected_clips} / ${activeMeta.total_clips}`
                                      : `${activeJob.result_json.segments.length}`}
                                  </p>
                                </div>
                              </div>
                            ) : (
                              <div className="grid gap-3 sm:grid-cols-2">
                                <div className="cz-inset rounded-xl p-3.5">
                                  <p className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                                    Appearance Stream (ViT)
                                  </p>
                                  <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--fg)]">
                                    {formatPercent(activeJob.result_json.stream_scores?.appearance)}
                                  </p>
                                </div>
                                <div className="cz-inset rounded-xl p-3.5">
                                  <p className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                                    Residual Motion Stream
                                  </p>
                                  <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--fg)]">
                                    {formatPercent(activeJob.result_json.stream_scores?.motion)}
                                  </p>
                                </div>
                              </div>
                            ))}

                          {activeJob.result_json.metadata?.c2pa && (
                            <div className="cz-inset rounded-xl p-3.5">
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <p className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                                  Content Credentials (C2PA)
                                </p>
                                <span
                                  className={`${
                                    activeJob.result_json.metadata.c2pa.status === "present"
                                      ? "badge-acc"
                                      : "badge-neutral"
                                  } rounded-full px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase`}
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
                              <p className="mt-2 text-xs text-[var(--dim)]">
                                {activeJob.result_json.metadata.c2pa.note}
                              </p>
                            </div>
                          )}

                          {mediaUrl ? (
                            activeIsImage ? (
                              <div className="space-y-2">
                                <p className="font-mono text-[10px] tracking-[0.16em] text-[var(--dim)] uppercase">
                                  Private Image Preview
                                </p>
                                <div className="cz-inset flex max-h-96 items-center justify-center overflow-hidden rounded-xl p-2">
                                  <img
                                    src={mediaUrl}
                                    alt="Uploaded image preview"
                                    className="max-h-88 w-auto rounded-lg object-contain"
                                    onError={() =>
                                      setMediaError("Unable to load uploaded image preview.")
                                    }
                                  />
                                </div>
                              </div>
                            ) : (
                              <div className="space-y-2">
                                <p className="font-mono text-[10px] tracking-[0.16em] text-[var(--dim)] uppercase">
                                  Private Video Playback
                                </p>
                                <video
                                  ref={videoRef}
                                  src={mediaUrl}
                                  controls
                                  preload="metadata"
                                  aria-label="Private uploaded video playback for segment inspection"
                                  onLoadedMetadata={handleVideoLoadedMetadata}
                                  onDurationChange={handleVideoDurationChange}
                                  onTimeUpdate={handleVideoTimeUpdate}
                                  onPlay={() => setHasVideoPosition(true)}
                                  onSeeked={handleVideoTimeUpdate}
                                  onError={() =>
                                    setMediaError("Unable to load video playback stream.")
                                  }
                                  className="max-h-80 w-full rounded-xl border border-[var(--bd)] bg-black"
                                />
                              </div>
                            )
                          ) : (
                            mediaError && (
                              <p className="cz-inset rounded-xl px-3 py-2 text-xs text-[var(--dim)]">
                                {mediaError}
                              </p>
                            )
                          )}

                          {!activeIsImage && activeJob.result_json.segments.length > 0 && (
                            <SegmentTimeline
                              segments={activeJob.result_json.segments}
                              currentTime={currentVideoTime}
                              hasVideoPosition={hasVideoPosition}
                              videoDuration={videoDuration}
                              canSeek={Boolean(mediaUrl)}
                              onSeek={handleSeekSegment}
                            />
                          )}

                          <div className="space-y-3 border-t border-[var(--bd-subtle)] pt-4">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div>
                                <p className="font-mono text-[10px] font-semibold tracking-[0.16em] text-[var(--acc)] uppercase">
                                  Explainer Output
                                </p>
                                <h4 className="font-serif-editorial italic text-xl text-[var(--fg)]">
                                  Grounded Plain-Language Summary
                                </h4>
                              </div>
                              <button
                                type="button"
                                disabled={explainBusy}
                                onClick={handleGenerateExplanation}
                                className="cz-pill min-h-9 px-3.5 font-mono text-[10px] font-semibold text-[var(--fg)] uppercase disabled:opacity-60"
                              >
                                {explainBusy ? "Summarizing..." : "Refresh"}
                              </button>
                            </div>

                            {explainBusy && !activeJob.explanation_json && (
                              <p aria-busy="true" className="cz-inset rounded-xl p-4 text-xs text-[var(--dim)]">
                                Generating grounded statistical summary…
                              </p>
                            )}

                            {explainError && (
                              <p role="alert" className="badge-err rounded-xl p-3 text-xs">
                                {explainError}
                              </p>
                            )}

                            {activeJob.explanation_json && (
                              <div className="cz-inset space-y-2.5 rounded-xl p-4 text-xs leading-relaxed text-[var(--fg-soft)]">
                                <p>{activeJob.explanation_json.summary}</p>
                                {activeJob.explanation_json.confidence_note && (
                                  <p className="text-[var(--dim)]">
                                    {activeJob.explanation_json.confidence_note}
                                  </p>
                                )}
                                {activeJob.explanation_json.cited_segments.length > 0 && (
                                  <div className="flex flex-wrap items-center gap-1.5 pt-1">
                                    <span className="font-mono text-[10px] tracking-wider text-[var(--dim)] uppercase">
                                      Cited clips:
                                    </span>
                                    {activeJob.explanation_json.cited_segments.map((cited, idx) => (
                                      <button
                                        key={`cited-${cited.start_sec}-${cited.end_sec}-${idx}`}
                                        type="button"
                                        onClick={() => seekToTimestamp(cited.start_sec, cited.score)}
                                        className="cz-pill min-h-9 px-3 font-mono text-[10px] tabular-nums text-[var(--fg)]"
                                      >
                                        {cited.start_sec.toFixed(2)}s–{cited.end_sec.toFixed(2)}s (
                                        {(cited.score * 100).toFixed(1)}%)
                                      </button>
                                    ))}
                                  </div>
                                )}
                                <p className="border-t border-[var(--bd-subtle)] pt-2 text-[var(--dim)]">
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
          currentTagline="Direct private uploads for video and still images, C2PA metadata inspection, locked FP32 ONNX models, and instant deletion."
          nextEyebrow="02"
          nextTitle="Benchmarks"
          nextDescription="What happened when both video and still-image models met unseen synthesis generators."
          nextStatValue="−0.2357 / −0.1706"
          nextStatLabel="Video Celeb-DF v2 & image VQDM+Wukong AUC drops"
          nextTargetId="section-benchmarks"
          previewChips={["44.9% real FPR", "49.1% unseen recall", "ONNX parity locked"]}
          onJump={scrollToSection}
        />

        <WaveDivider />

        {/* Chapter 02: Benchmarks */}
        <section
          id="section-benchmarks"
          tabIndex={-1}
          aria-label="02 Benchmarks and diagnostics"
          className="mx-auto max-w-6xl scroll-mt-24 px-4 py-16 sm:px-8 sm:py-24"
        >
          <BenchmarksView />
        </section>

        <ChapterBridge
          currentEyebrow="02"
          currentTitle="Benchmarks"
          currentTagline="Simple EfficientNet-B0 outperformed dual-stream VTT, yet still collapsed across unseen generators."
          nextEyebrow="03"
          nextTitle="Limits"
          nextDescription="Where VeritasScan must never be trusted, why Celeb-DF v2 stays sealed, and how every deployed artifact is locked."
          nextStatValue="0.968"
          nextStatLabel="Single real low-light webcam clip (FP)"
          nextTargetId="section-about"
          previewChips={["Non-proof notice", "SHA-256 colophon", "24h auto-delete"]}
          onJump={scrollToSection}
        />

        <WaveDivider />

        {/* Chapter 03: About / Limits & Colophon */}
        <section
          id="section-about"
          tabIndex={-1}
          aria-label="03 About, limits, and colophon"
          className="mx-auto max-w-6xl scroll-mt-24 px-4 py-16 pb-24 sm:px-8 sm:py-24"
        >
          <AboutLimitsView />
          <footer className="mt-14 flex flex-wrap items-center justify-between gap-4 border-t border-[var(--bd)] pt-8">
            <p className="font-mono text-[10px] tracking-[0.12em] text-[var(--dim)] uppercase">
              VeritasScan &middot; Statistical screening signals, never forensic proof.
            </p>
            <button
              type="button"
              onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}
              className="cz-pill min-h-10 px-5 font-mono text-[10px] font-semibold tracking-[0.12em] text-[var(--fg)] uppercase"
            >
              Return to surface &uarr;
            </button>
          </footer>
        </section>
      </main>

      {/* Mobile floating quick-jump pill (matching reference #jump) */}
      <button
        type="button"
        onClick={() =>
          scrollProgress > 0.72
            ? window.scrollTo({ top: 0, behavior: "smooth" })
            : scrollToSection(activeTab === "analyze" ? "section-benchmarks" : "section-about")
        }
        className="cz-pill fixed right-4 bottom-4 z-40 inline-flex h-10 items-center gap-1.5 px-4 font-mono text-[10px] font-semibold tracking-[0.1em] text-[var(--fg)] uppercase md:hidden"
      >
        {scrollProgress > 0.72
          ? "Top ↑"
          : activeTab === "analyze"
            ? "Benchmarks ↓"
            : "Limits ↓"}
      </button>

      <dialog
        ref={deleteDialogRef}
        aria-labelledby="delete-dialog-title"
        aria-describedby="delete-dialog-desc"
        onClose={() => setPendingDeleteId(null)}
        className="cz-card m-auto max-w-md rounded-2xl p-6 text-[var(--fg)] backdrop:bg-black/75"
      >
        <h2 id="delete-dialog-title" className="font-serif-editorial italic text-2xl text-[var(--fg)]">
          Delete upload and analysis?
        </h2>
        <p id="delete-dialog-desc" className="mt-2 text-sm text-[var(--dim)]">
          This permanently deletes the raw media upload from storage, any derived artifacts, and the
          job result record.
        </p>
        <div className="mt-5 flex justify-end gap-3">
          <button
            type="button"
            disabled={deleteBusy}
            onClick={() => deleteDialogRef.current?.close()}
            className="cz-pill min-h-10 px-4 font-mono text-[10px] font-semibold text-[var(--fg)] uppercase disabled:opacity-60"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={deleteBusy}
            onClick={confirmDelete}
            className="min-h-10 rounded-full bg-rose-600 px-5 font-mono text-[10px] font-bold text-white uppercase hover:bg-rose-500 disabled:opacity-60"
          >
            {deleteBusy ? "Deleting..." : "Delete"}
          </button>
        </div>
      </dialog>
    </div>
  );
}
