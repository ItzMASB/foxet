import {
  AlertTriangle,
  Download,
  Loader2,
  RefreshCw,
  Sparkles,
  X,
} from "lucide-react";
import { useState } from "react";
import {
  relaunchDesktopApp,
  type DesktopUpdateHandle,
  type DesktopUpdateProgress,
} from "../lib/desktop";

interface UpdateBannerProps {
  update: DesktopUpdateHandle | null;
  onDismiss: () => void;
  onRestart?: () => Promise<void> | void;
}

export function UpdateBanner({
  update,
  onDismiss,
  onRestart,
}: UpdateBannerProps) {
  const [phase, setPhase] = useState<
    "idle" | "downloading" | "installed" | "error"
  >("idle");
  const [progress, setProgress] = useState<DesktopUpdateProgress | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  if (!update) {
    return null;
  }

  const pct =
    progress && progress.totalBytes && progress.totalBytes > 0
      ? Math.min(
          100,
          Math.round((progress.downloadedBytes / progress.totalBytes) * 100),
        )
      : null;

  const handleInstall = async () => {
    setPhase("downloading");
    setErrorMessage(null);
    setProgress({ downloadedBytes: 0, totalBytes: null });
    try {
      await update.downloadAndInstall((nextProgress) => {
        setProgress(nextProgress);
      });
      setPhase("installed");
    } catch (err) {
      setPhase("error");
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to download update.",
      );
    }
  };

  const handleRestart = async () => {
    if (onRestart) {
      await onRestart();
      return;
    }
    await relaunchDesktopApp();
  };

  const notesExcerpt = update.body
    ? update.body.trim().split("\n").slice(0, 2).join(" · ")
    : "";

  return (
    <div
      role="region"
      aria-label="Application update banner"
      className="glass-panel mb-5 border-amber-400/45 bg-amber-50/80 p-3.5 dark:border-amber-400/30 dark:bg-amber-500/10"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 flex-1 items-start gap-3">
          <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-amber-500/15 text-amber-600 dark:text-amber-300">
            <Sparkles className="h-4 w-4" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <p className="text-sm font-semibold text-slate-900 dark:text-white">
                Foxet v{update.version} is available
              </p>
              <span className="rounded-full bg-slate-900/10 px-2 py-0.5 text-[11px] font-medium text-slate-700 dark:bg-white/10 dark:text-slate-200">
                Current v{update.currentVersion}
              </span>
            </div>
            {notesExcerpt && (
              <p className="mt-0.5 truncate text-xs text-slate-600 dark:text-slate-300">
                {notesExcerpt}
              </p>
            )}
            {phase === "downloading" && (
              <div className="mt-2 space-y-1">
                <div className="flex items-center justify-between text-[11px] font-medium text-amber-800 dark:text-amber-200">
                  <span>Downloading & installing update...</span>
                  <span>
                    {pct !== null
                      ? `${pct}%`
                      : progress
                        ? `${(progress.downloadedBytes / (1024 * 1024)).toFixed(1)} MB`
                        : "Starting..."}
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200/80 dark:bg-slate-800">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-amber-500 to-orange-500 transition-all duration-200"
                    style={{ width: `${pct ?? 35}%` }}
                  />
                </div>
              </div>
            )}
            {phase === "error" && errorMessage && (
              <p className="mt-1.5 inline-flex items-center gap-1.5 text-xs text-rose-700 dark:text-rose-300">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                <span>{errorMessage}</span>
              </p>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2">
          {phase === "installed" ? (
            <button
              type="button"
              onClick={() => void handleRestart()}
              className="primary-gradient-btn inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>Restart to Update</span>
            </button>
          ) : (
            <button
              type="button"
              disabled={phase === "downloading"}
              onClick={() => void handleInstall()}
              className="primary-gradient-btn inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold disabled:opacity-60"
            >
              {phase === "downloading" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Download className="h-3.5 w-3.5" />
              )}
              <span>
                {phase === "downloading"
                  ? "Installing..."
                  : "Download & Install"}
              </span>
            </button>
          )}

          {phase !== "downloading" && (
            <button
              type="button"
              aria-label="Dismiss update banner"
              onClick={onDismiss}
              className="glass-btn inline-flex h-8 w-8 items-center justify-center p-0"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
