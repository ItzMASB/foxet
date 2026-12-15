import { useState } from "react";
import { KeyRound, X } from "lucide-react";
import { updateSettings } from "../api/client";
import type {
  SettingsResponse,
  SettingsUpdateRequest,
  VisualScoringMode,
} from "../types/contract";

interface SettingsModalProps {
  isOpen: boolean;
  settings: SettingsResponse | null;
  onClose: () => void;
  onSaved: (updated: SettingsResponse) => void;
}

export function SettingsModal({
  isOpen,
  settings,
  onClose,
  onSaved,
}: SettingsModalProps) {
  const [coverrKey, setCoverrKey] = useState("");
  const [pixabayKey, setPixabayKey] = useState("");
  const [geminiKey, setGeminiKey] = useState("");
  const [geminiModel, setGeminiModel] = useState(
    settings?.gemini_model_override ?? ""
  );
  const [visualScoringMode, setVisualScoringMode] = useState<VisualScoringMode>(
    settings?.visual_scoring_mode ?? "lite"
  );
  const [clearFlags, setClearFlags] = useState<{
    coverr: boolean;
    pixabay: boolean;
    gemini: boolean;
  }>({ coverr: false, pixabay: false, gemini: false });
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!isOpen) {
    return null;
  }

  const handleSave = async (event: React.FormEvent) => {
    event.preventDefault();
    setSaving(true);
    setError(null);

    const payload: SettingsUpdateRequest = {};

    if (clearFlags.coverr) {
      payload.coverr_api_key = "";
    } else if (coverrKey.trim()) {
      payload.coverr_api_key = coverrKey.trim();
    }

    if (clearFlags.pixabay) {
      payload.pixabay_api_key = "";
    } else if (pixabayKey.trim()) {
      payload.pixabay_api_key = pixabayKey.trim();
    }

    if (clearFlags.gemini) {
      payload.gemini_api_key = "";
    } else if (geminiKey.trim()) {
      payload.gemini_api_key = geminiKey.trim();
    }

    const trimmedModel = geminiModel.trim();
    if (trimmedModel !== (settings?.gemini_model_override ?? "")) {
      payload.gemini_model = trimmedModel;
    }

    if (visualScoringMode !== (settings?.visual_scoring_mode ?? "lite")) {
      payload.visual_scoring_mode = visualScoringMode;
    }

    try {
      const updated = await updateSettings(payload);
      setCoverrKey("");
      setPixabayKey("");
      setGeminiKey("");
      setClearFlags({ coverr: false, pixabay: false, gemini: false });
      onSaved(updated);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save settings");
    } finally {
      setSaving(false);
    }
  };

  const renderKeyField = (params: {
    id: string;
    label: string;
    hint: string;
    configured: boolean;
    masked: string | null;
    value: string;
    cleared: boolean;
    onChange: (next: string) => void;
    onToggleClear: () => void;
  }) => (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <label
          htmlFor={params.id}
          className="text-sm font-medium text-slate-800 dark:text-slate-200"
        >
          {params.label}
        </label>
        <div className="flex items-center gap-2 text-xs">
          {params.cleared ? (
            <span className="rounded-md bg-amber-500/15 px-2 py-0.5 text-amber-700 dark:text-amber-300">
              Will clear on save
            </span>
          ) : params.configured ? (
            <span className="rounded-md bg-emerald-500/15 px-2 py-0.5 font-mono text-emerald-700 dark:text-emerald-300">
              Saved ({params.masked})
            </span>
          ) : (
            <span className="rounded-md bg-slate-200/80 px-2 py-0.5 text-slate-600 dark:bg-slate-800 dark:text-slate-400">
              Not set
            </span>
          )}
          {params.configured && (
            <button
              type="button"
              onClick={params.onToggleClear}
              className="text-slate-500 underline hover:text-rose-500 dark:text-slate-400 dark:hover:text-rose-300"
            >
              {params.cleared ? "Undo" : "Clear"}
            </button>
          )}
        </div>
      </div>
      <input
        id={params.id}
        type="password"
        autoComplete="off"
        disabled={params.cleared}
        value={params.value}
        onChange={(e) => params.onChange(e.target.value)}
        placeholder={
          params.configured
            ? `Configured (${params.masked}) — enter new key to replace`
            : params.hint
        }
        className="w-full rounded-xl border border-slate-300 bg-white/80 px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-amber-500 focus:outline-none disabled:opacity-50 dark:border-white/10 dark:bg-slate-950/70 dark:text-slate-100 dark:placeholder:text-slate-500"
      />
    </div>
  );

  const availableModels = settings?.available_gemini_models ?? [
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
  ];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4 backdrop-blur-md"
      role="dialog"
      aria-modal="true"
      aria-labelledby="settings-modal-title"
    >
      <div className="glass-card w-full max-w-lg p-6">
        <div className="mb-5 flex items-start justify-between">
          <div className="flex items-start gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-amber-500/15 text-amber-600 dark:text-amber-300">
              <KeyRound className="h-4 w-4" />
            </div>
            <div>
              <h2
                id="settings-modal-title"
                className="text-lg font-semibold text-slate-900 dark:text-white"
              >
                Local API Keys &amp; Scoring
              </h2>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                Stored only in your local Foxet app data config and always masked
                in API responses.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close settings"
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-200/70 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-white/10 dark:hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSave} className="space-y-4">
          {renderKeyField({
            id: "coverr-key",
            label: "Coverr API Key",
            hint: "Enter Coverr API key",
            configured: settings?.keys.coverr.configured ?? false,
            masked: settings?.keys.coverr.masked ?? null,
            value: coverrKey,
            cleared: clearFlags.coverr,
            onChange: setCoverrKey,
            onToggleClear: () =>
              setClearFlags((prev) => ({ ...prev, coverr: !prev.coverr })),
          })}

          {renderKeyField({
            id: "pixabay-key",
            label: "Pixabay API Key",
            hint: "Enter Pixabay API key",
            configured: settings?.keys.pixabay.configured ?? false,
            masked: settings?.keys.pixabay.masked ?? null,
            value: pixabayKey,
            cleared: clearFlags.pixabay,
            onChange: setPixabayKey,
            onToggleClear: () =>
              setClearFlags((prev) => ({ ...prev, pixabay: !prev.pixabay })),
          })}

          {renderKeyField({
            id: "gemini-key",
            label: "Google Gemini API Key",
            hint: "Optional — falls back to local keyword extraction if empty",
            configured: settings?.keys.gemini.configured ?? false,
            masked: settings?.keys.gemini.masked ?? null,
            value: geminiKey,
            cleared: clearFlags.gemini,
            onChange: setGeminiKey,
            onToggleClear: () =>
              setClearFlags((prev) => ({ ...prev, gemini: !prev.gemini })),
          })}

          <div className="space-y-2 border-t border-slate-200/80 pt-4 dark:border-white/10">
            <div className="flex items-center justify-between">
              <label
                htmlFor="gemini-model-input"
                className="text-sm font-medium text-slate-800 dark:text-slate-200"
              >
                Gemini Model Override
              </label>
              <span className="text-xs text-slate-500 dark:text-slate-400">
                Default: {settings?.default_gemini_model ?? "gemini-3.5-flash-lite"}
              </span>
            </div>
            <div className="flex flex-wrap gap-2">
              {availableModels.map((modelName) => {
                const active =
                  (geminiModel.trim() ||
                    settings?.default_gemini_model ||
                    "gemini-3.5-flash-lite") === modelName;
                return (
                  <button
                    key={modelName}
                    type="button"
                    onClick={() =>
                      setGeminiModel(
                        modelName === settings?.default_gemini_model
                          ? ""
                          : modelName
                      )
                    }
                    className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                      active
                        ? "border-amber-500 bg-amber-500/15 text-amber-800 dark:border-amber-400 dark:text-amber-200"
                        : "border-slate-300 bg-white/70 text-slate-600 hover:border-slate-400 dark:border-white/10 dark:bg-slate-950/70 dark:text-slate-300"
                    }`}
                  >
                    {modelName}
                  </button>
                );
              })}
            </div>
            <input
              id="gemini-model-input"
              type="text"
              value={geminiModel}
              onChange={(e) => setGeminiModel(e.target.value)}
              placeholder={`Leave blank for default (${settings?.default_gemini_model ?? "gemini-3.5-flash-lite"})`}
              className="w-full rounded-xl border border-slate-300 bg-white/80 px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-amber-500 focus:outline-none dark:border-white/10 dark:bg-slate-950/70 dark:text-slate-100 dark:placeholder:text-slate-500"
            />
          </div>

          <div className="space-y-2 border-t border-slate-200/80 pt-4 dark:border-white/10">
            <div className="flex items-center justify-between">
              <span className="text-sm font-medium text-slate-800 dark:text-slate-200">
                Visual Scoring Mode
              </span>
              <span className="text-xs text-slate-500 dark:text-slate-400">
                Default: {settings?.default_visual_scoring_mode ?? "lite"}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2">
              {(["gemini_vision", "lite", "full"] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setVisualScoringMode(mode)}
                  className={`rounded-xl border px-3 py-2 text-left text-xs transition ${
                    visualScoringMode === mode
                      ? "border-amber-500 bg-amber-500/15 text-amber-900 dark:border-amber-400 dark:text-amber-100"
                      : "border-slate-300 bg-white/70 text-slate-600 hover:border-slate-400 dark:border-white/10 dark:bg-slate-950/70 dark:text-slate-300"
                  }`}
                >
                  <div className="font-semibold uppercase">
                    {mode === "gemini_vision" ? "AI Vision" : mode}
                  </div>
                  <div className="text-[11px] text-slate-500 dark:text-slate-400">
                    {mode === "gemini_vision"
                      ? "Multimodal AI frame check"
                      : mode === "full"
                      ? "Local OpenCLIP frame scoring"
                      : "Fast metadata & semantic scoring"}
                  </div>
                </button>
              ))}
            </div>
          </div>

          {error && (
            <p className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-200">
              {error}
            </p>
          )}

          <div className="flex justify-end gap-3 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-xl border border-slate-300 px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-100 dark:border-white/10 dark:text-slate-300 dark:hover:bg-white/10"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={saving}
              className="rounded-xl bg-gradient-to-r from-amber-500 to-rose-500 px-4 py-2 text-sm font-semibold text-white shadow-sm transition hover:opacity-95 disabled:opacity-50"
            >
              {saving ? "Saving..." : "Save Settings"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
