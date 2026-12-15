import { useRef, useState } from "react";
import { createJob } from "../api/client";
import type {
  GenerationSettings,
  HookMode,
  JobStatus,
  PaceMode,
  SettingsResponse,
  VideoFormat,
} from "../types/contract";

interface CreateScreenProps {
  settingsSummary: SettingsResponse | null;
  onOpenSettings: () => void;
  onJobStarted: (job: JobStatus) => void;
}

const FORMAT_OPTIONS: Array<{ value: VideoFormat; label: string; hint: string }> = [
  { value: "16:9", label: "16:9 Landscape", hint: "YouTube / Desktop" },
  { value: "9:16", label: "9:16 Vertical", hint: "Reels / Shorts" },
  { value: "1:1", label: "1:1 Square", hint: "Social Feeds" },
];

const PACE_OPTIONS: Array<{ value: PaceMode; label: string; hint: string }> = [
  { value: "relaxed", label: "Relaxed", hint: "6–10s per shot" },
  { value: "balanced", label: "Balanced", hint: "3.5–6s per shot" },
  { value: "dynamic", label: "Dynamic", hint: "2–3.5s per shot" },
];

const HOOK_OPTIONS: Array<{ value: HookMode; label: string; hint: string }> = [
  {
    value: "punchy_30s",
    label: "Punchy First 30s",
    hint: "Faster cuts in the opening 30 seconds",
  },
  {
    value: "normal",
    label: "Normal",
    hint: "Uniform pace from start to finish",
  },
];

export function CreateScreen({
  settingsSummary,
  onOpenSettings,
  onJobStarted,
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
      setError("Only .mp3 and .wav audio files are supported in Phase 1.");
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

  const configuredProviders = [
    settingsSummary?.keys.pexels.configured ? "Pexels" : null,
    settingsSummary?.keys.pixabay.configured ? "Pixabay" : null,
    settingsSummary?.keys.gemini.configured ? "Gemini" : null,
  ].filter(Boolean);

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/70 px-5 py-4">
        <div>
          <p className="text-sm font-medium text-slate-200">
            Local Provider Configuration
          </p>
          <p className="text-xs text-slate-400">
            {configuredProviders.length > 0
              ? `Configured: ${configuredProviders.join(", ")} · Story model: ${settingsSummary?.gemini_model}`
              : "No API keys saved yet — local Whisper & keyword fallback still work; add Pexels/Pixabay keys for B-roll clips."}
          </p>
        </div>
        <button
          type="button"
          onClick={onOpenSettings}
          className="rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-sm font-medium text-slate-100 transition hover:border-amber-400/60 hover:bg-slate-700"
        >
          API Settings
        </button>
      </div>

      <form
        onSubmit={handleSubmit}
        className="space-y-6 rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-xl"
      >
        <div>
          <label className="block text-sm font-medium text-slate-200">
            Voiceover Audio (.mp3 or .wav)
          </label>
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
            className={`mt-2 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition ${
              isDragging
                ? "border-amber-400 bg-amber-500/10"
                : "border-slate-700 bg-slate-950/70 hover:border-slate-500"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".mp3,.wav,audio/mpeg,audio/wav"
              className="hidden"
              onChange={(e) => acceptFile(e.target.files?.[0])}
            />
            {selectedFile ? (
              <div className="space-y-1">
                <p className="text-sm font-semibold text-amber-300">
                  {selectedFile.name}
                </p>
                <p className="text-xs text-slate-400">
                  {(selectedFile.size / 1024).toFixed(1)} KB · Click or drop to
                  replace
                </p>
              </div>
            ) : (
              <div className="space-y-1">
                <p className="text-sm font-medium text-slate-200">
                  Drop an MP3 or WAV voiceover here, or click to browse
                </p>
                <p className="text-xs text-slate-500">
                  Transcribed locally with faster-whisper word timestamps
                </p>
              </div>
            )}
          </div>
        </div>

        <div>
          <label
            htmlFor="project-name"
            className="block text-sm font-medium text-slate-200"
          >
            Project Name
          </label>
          <input
            id="project-name"
            type="text"
            value={projectName}
            onChange={(e) => setProjectName(e.target.value)}
            placeholder="Optional project title"
            className="mt-1.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-amber-400 focus:outline-none"
          />
        </div>

        <div className="space-y-2">
          <span className="block text-sm font-medium text-slate-200">
            Video Format
          </span>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
            {FORMAT_OPTIONS.map((option) => {
              const active = genSettings.format === option.value;
              return (
                <button
                  key={option.value}
                  type="button"
                  onClick={() =>
                    setGenSettings((prev) => ({ ...prev, format: option.value }))
                  }
                  className={`rounded-xl border p-3 text-left transition ${
                    active
                      ? "border-amber-400 bg-amber-500/15 text-white"
                      : "border-slate-800 bg-slate-950 text-slate-300 hover:border-slate-600"
                  }`}
                >
                  <div className="text-sm font-semibold">{option.label}</div>
                  <div className="mt-0.5 text-xs text-slate-400">
                    {option.hint}
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        <div className="space-y-2">
          <span className="block text-sm font-medium text-slate-200">
            Scene Pacing
          </span>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
            {PACE_OPTIONS.map((option) => {
              const active = genSettings.pace === option.value;
              return (
                <button
                  key={option.value}
                  type="button"
                  onClick={() =>
                    setGenSettings((prev) => ({ ...prev, pace: option.value }))
                  }
                  className={`rounded-xl border p-3 text-left transition ${
                    active
                      ? "border-amber-400 bg-amber-500/15 text-white"
                      : "border-slate-800 bg-slate-950 text-slate-300 hover:border-slate-600"
                  }`}
                >
                  <div className="text-sm font-semibold">{option.label}</div>
                  <div className="mt-0.5 text-xs text-slate-400">
                    {option.hint}
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        <div className="space-y-2">
          <span className="block text-sm font-medium text-slate-200">
            Opening Hook Mode
          </span>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {HOOK_OPTIONS.map((option) => {
              const active = genSettings.hook === option.value;
              return (
                <button
                  key={option.value}
                  type="button"
                  onClick={() =>
                    setGenSettings((prev) => ({ ...prev, hook: option.value }))
                  }
                  className={`rounded-xl border p-3 text-left transition ${
                    active
                      ? "border-amber-400 bg-amber-500/15 text-white"
                      : "border-slate-800 bg-slate-950 text-slate-300 hover:border-slate-600"
                  }`}
                >
                  <div className="text-sm font-semibold">{option.label}</div>
                  <div className="mt-0.5 text-xs text-slate-400">
                    {option.hint}
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-200">
            {error}
          </div>
        )}

        <div className="flex items-center justify-end pt-2">
          <button
            type="submit"
            disabled={submitting || !selectedFile}
            className="rounded-xl bg-amber-500 px-6 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-amber-400 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {submitting ? "Uploading & Starting..." : "Generate Timeline"}
          </button>
        </div>
      </form>
    </div>
  );
}
