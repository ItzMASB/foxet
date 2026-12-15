import { useRef, useState } from "react";
import {
  AlertTriangle,
  Clock,
  FolderOpen,
  RefreshCw,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import { createJob } from "../api/client";
import type {
  FFmpegHealthReport,
  GenerationSettings,
  HookMode,
  JobStatus,
  PaceMode,
  ProjectSummary,
  SettingsResponse,
  VideoFormat,
} from "../types/contract";

interface CreateScreenProps {
  settingsSummary: SettingsResponse | null;
  ffmpegHealth: FFmpegHealthReport | null;
  recheckingFfmpeg: boolean;
  recentProjects: ProjectSummary[];
  openingProjectId: string | null;
  onRecheckFfmpeg: () => void;
  onOpenSettings: () => void;
  onJobStarted: (job: JobStatus) => void;
  onOpenProject: (projectId: string) => void;
}

const FORMAT_OPTIONS: Array<{ value: VideoFormat; label: string }> = [
  { value: "16:9", label: "16:9 (YouTube)" },
  { value: "9:16", label: "9:16 (Shorts)" },
  { value: "1:1", label: "1:1 (Square)" },
];

const PACE_OPTIONS: Array<{ value: PaceMode; label: string }> = [
  { value: "relaxed", label: "Relaxed" },
  { value: "balanced", label: "Balanced" },
  { value: "dynamic", label: "Dynamic" },
];

const HOOK_OPTIONS: Array<{ value: HookMode; label: string }> = [
  { value: "punchy_30s", label: "Punchy (30s)" },
  { value: "normal", label: "Normal" },
];

export function CreateScreen({
  settingsSummary,
  ffmpegHealth,
  recheckingFfmpeg,
  recentProjects,
  openingProjectId,
  onRecheckFfmpeg,
  onOpenSettings,
  onJobStarted,
  onOpenProject,
}: CreateScreenProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [projectName, setProjectName] = useState("");
  const [genSettings, setGenSettings] = useState<GenerationSettings>({
    format: "16:9",
    pace: "balanced",
    hook: "punchy_30s",
  });
  const [isDragging, setIsDragging] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const acceptFile = (file: File | undefined | null) => {
    if (!file) {
      return;
    }
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".mp3") && !lower.endsWith(".wav")) {
      setError("Only .mp3 and .wav audio files are supported.");
      return;
    }
    setError(null);
    setSelectedFile(file);
    if (!projectName.trim()) {
      setProjectName(file.name.replace(/\.(mp3|wav)$/i, ""));
    }
  };

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!selectedFile) {
      setError("Please select an MP3 or WAV voiceover file first.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const job = await createJob({
        file: selectedFile,
        settings: genSettings,
        projectName,
      });
      onJobStarted(job);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to start generation job."
      );
    } finally {
      setSubmitting(false);
    }
  };

  const showFfmpegBanner =
    ffmpegHealth !== null &&
    (!ffmpegHealth.available || ffmpegHealth.safe_single_thread);

  const configuredProviders = [
    settingsSummary?.keys.coverr.configured ? "Coverr" : null,
    settingsSummary?.keys.pixabay.configured ? "Pixabay" : null,
    settingsSummary?.keys.gemini.configured ? "Gemini" : null,
  ].filter(Boolean);

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      {showFfmpegBanner && ffmpegHealth && (
        <div
          role="alert"
          className={`glass-card flex flex-wrap items-center justify-between gap-4 p-4 ${
            !ffmpegHealth.available
              ? "border-rose-500/40 bg-rose-500/10 dark:border-rose-500/40 dark:bg-rose-500/10"
              : "border-amber-500/40 bg-amber-500/10 dark:border-amber-500/40 dark:bg-amber-500/10"
          }`}
        >
          <div className="flex items-start gap-3">
            <AlertTriangle
              className={`mt-0.5 h-5 w-5 shrink-0 ${
                !ffmpegHealth.available ? "text-rose-500" : "text-amber-500"
              }`}
            />
            <div>
              <p className="text-sm font-semibold text-slate-900 dark:text-white">
                {!ffmpegHealth.available
                  ? "FFmpeg is unavailable for video export"
                  : "FFmpeg running in single-threaded safe mode"}
              </p>
              <p className="mt-0.5 text-xs text-slate-700 dark:text-slate-300">
                {ffmpegHealth.diagnostics}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onRecheckFfmpeg}
            disabled={recheckingFfmpeg}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white/80 px-3 py-1.5 text-xs font-semibold text-slate-800 transition hover:bg-white disabled:opacity-50 dark:border-white/15 dark:bg-slate-900/80 dark:text-slate-100"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${recheckingFfmpeg ? "animate-spin" : ""}`}
            />
            <span>Check again</span>
          </button>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Create New B-Roll Project
          </h1>
          <p className="mt-0.5 text-sm text-slate-600 dark:text-slate-400">
            Drop a voiceover track and Foxet will transcribe, pace, match commercial-safe clips, and prepare an editor-ready timeline.
          </p>
        </div>
        <button
          type="button"
          onClick={onOpenSettings}
          className="glass-panel px-3.5 py-2 text-xs font-medium text-slate-700 hover:border-amber-500/50 dark:text-slate-200"
        >
          {configuredProviders.length > 0
            ? `${configuredProviders.join(" · ")} · ${settingsSummary?.visual_scoring_mode ?? "lite"}`
            : "Configure API Keys"}
        </button>
      </div>

      <form onSubmit={handleSubmit} className="space-y-5">
        <section className="glass-card p-5">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Project Settings
            </h2>
            <span className="text-xs text-slate-500 dark:text-slate-400">
              Word-accurate pacing
            </span>
          </div>

          <div className="grid gap-4 lg:grid-cols-3">
            <div className="space-y-1.5">
              <span className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                FORMAT
              </span>
              <div
                role="group"
                aria-label="FORMAT"
                className="grid grid-cols-1 gap-1.5 rounded-xl border border-slate-200/80 bg-slate-100/70 p-1 dark:border-white/10 dark:bg-slate-950/60"
              >
                {FORMAT_OPTIONS.map((opt) => {
                  const active = genSettings.format === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      aria-pressed={active}
                      onClick={() =>
                        setGenSettings((prev) => ({ ...prev, format: opt.value }))
                      }
                      className={`rounded-lg px-3 py-1.5 text-left text-xs font-medium transition ${
                        active
                          ? "bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-white"
                          : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-1.5">
              <span className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                PACE
              </span>
              <div
                role="group"
                aria-label="PACE"
                className="grid grid-cols-1 gap-1.5 rounded-xl border border-slate-200/80 bg-slate-100/70 p-1 dark:border-white/10 dark:bg-slate-950/60"
              >
                {PACE_OPTIONS.map((opt) => {
                  const active = genSettings.pace === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      aria-pressed={active}
                      onClick={() =>
                        setGenSettings((prev) => ({ ...prev, pace: opt.value }))
                      }
                      className={`rounded-lg px-3 py-1.5 text-left text-xs font-medium transition ${
                        active
                          ? "bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-white"
                          : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-1.5">
              <span className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                HOOK
              </span>
              <div
                role="group"
                aria-label="HOOK"
                className="grid grid-cols-1 gap-1.5 rounded-xl border border-slate-200/80 bg-slate-100/70 p-1 dark:border-white/10 dark:bg-slate-950/60"
              >
                {HOOK_OPTIONS.map((opt) => {
                  const active = genSettings.hook === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      aria-pressed={active}
                      onClick={() =>
                        setGenSettings((prev) => ({ ...prev, hook: opt.value }))
                      }
                      className={`rounded-lg px-3 py-1.5 text-left text-xs font-medium transition ${
                        active
                          ? "bg-white text-slate-900 shadow-sm dark:bg-slate-800 dark:text-white"
                          : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </section>

        <section className="glass-card space-y-5 p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900 dark:text-white">
                From Audio
              </h2>
              <p className="text-xs text-slate-600 dark:text-slate-400">
                Local word-level Whisper timestamps keep every cut synced to speech pauses and punctuation.
              </p>
            </div>
            <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2.5 py-1 text-[11px] font-medium text-amber-700 dark:text-amber-300">
              <Sparkles className="h-3 w-3" />
              MP3 / WAV
            </span>
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              acceptFile(e.dataTransfer.files?.[0]);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-10 text-center transition ${
              isDragging
                ? "border-amber-500 bg-amber-500/10"
                : "border-slate-300 bg-white/50 hover:border-amber-400/70 dark:border-white/15 dark:bg-slate-950/50 dark:hover:border-amber-400/50"
            }`}
          >
            <input
              ref={fileInputRef}
              aria-label="Audio file input"
              type="file"
              accept=".mp3,.wav,audio/mpeg,audio/wav"
              className="hidden"
              onChange={(e) => acceptFile(e.target.files?.[0])}
            />
            <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-amber-500/20 to-rose-500/20 text-amber-600 dark:text-amber-300">
              <UploadCloud className="h-6 w-6" />
            </div>
            {selectedFile ? (
              <div className="space-y-1">
                <p className="text-sm font-semibold text-amber-700 dark:text-amber-300">
                  {selectedFile.name}
                </p>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  {(selectedFile.size / 1024).toFixed(1)} KB · Click or drop to replace
                </p>
              </div>
            ) : (
              <div className="space-y-1">
                <p className="text-sm font-medium text-slate-800 dark:text-slate-100">
                  Drop your voiceover here, or click to browse
                </p>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Processed locally on your machine—nothing uploaded until query generation
                </p>
              </div>
            )}
          </div>

          <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
            <div className="flex-1">
              <label
                htmlFor="project-name"
                className="block text-xs font-medium text-slate-600 dark:text-slate-300"
              >
                Project Name
              </label>
              <input
                id="project-name"
                type="text"
                value={projectName}
                onChange={(e) => setProjectName(e.target.value)}
                placeholder="Optional project title"
                className="mt-1 w-full rounded-xl border border-slate-300 bg-white/80 px-3 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-amber-500 focus:outline-none dark:border-white/10 dark:bg-slate-950/70 dark:text-slate-100 dark:placeholder:text-slate-500"
              />
            </div>
            <button
              type="submit"
              disabled={submitting || !selectedFile}
              className="rounded-xl bg-gradient-to-r from-amber-500 to-rose-500 px-6 py-2.5 text-sm font-semibold text-white shadow-md transition hover:opacity-95 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting ? "Starting Project..." : "Generate Project"}
            </button>
          </div>

          {error && (
            <div
              role="alert"
              className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs font-medium text-rose-700 dark:text-rose-200"
            >
              {error}
            </div>
          )}
        </section>
      </form>

      {recentProjects.length > 0 && (
        <section className="glass-card p-5">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Recent Projects
            </h2>
            <span className="text-xs text-slate-500 dark:text-slate-400">
              Click to reopen in Editor
            </span>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {recentProjects.map((proj) => (
              <button
                key={proj.id}
                type="button"
                disabled={openingProjectId === proj.id}
                onClick={() => onOpenProject(proj.id)}
                className="glass-panel flex flex-col justify-between p-3.5 text-left transition hover:border-amber-500/50 disabled:opacity-60"
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <span className="line-clamp-1 text-sm font-semibold text-slate-900 dark:text-white">
                      {proj.name}
                    </span>
                    <span className="shrink-0 rounded bg-slate-200/80 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-slate-700 dark:bg-white/10 dark:text-slate-300">
                      {proj.format}
                    </span>
                  </div>
                  <div className="mt-1.5 flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
                    <Clock className="h-3 w-3" />
                    <span>{proj.duration_sec.toFixed(1)}s</span>
                    <span>·</span>
                    <span>{proj.scene_count} clips</span>
                  </div>
                </div>
                <div className="mt-3 flex items-center justify-between text-[11px]">
                  <span className="inline-flex items-center gap-1 text-amber-700 dark:text-amber-300">
                    <FolderOpen className="h-3 w-3" />
                    <span>{openingProjectId === proj.id ? "Opening..." : "Open in Editor"}</span>
                  </span>
                  {proj.latest_export_status && (
                    <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 capitalize text-emerald-700 dark:text-emerald-300">
                      {proj.latest_export_status}
                    </span>
                  )}
                </div>
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
