import {
  BookOpen,
  ClipboardCopy,
  Film,
  FolderKanban,
  Loader2,
  Moon,
  PlusCircle,
  RefreshCw,
  Settings,
  Sun,
} from "lucide-react";
import type { ThemeMode } from "../hooks/useTheme";
import { FoxetLogo } from "./FoxetLogo";

export type ActiveNavView =
  | "create"
  | "projects"
  | "progress"
  | "editor"
  | "how_to_use"
  | "settings";

interface SidebarProps {
  activeView: ActiveNavView;
  projectsCount: number;
  hasLoadedProject: boolean;
  hasActiveJob: boolean;
  theme: ThemeMode;
  copyingDiagnostics: boolean;
  appVersion?: string;
  isDesktopRuntime?: boolean;
  checkingUpdate?: boolean;
  updateStatusText?: string | null;
  onCheckUpdates?: () => void;
  onNavigate: (view: ActiveNavView) => void;
  onOpenSettings: () => void;
  onCopyDiagnostics: () => void;
  onChangeTheme: (mode: ThemeMode) => void;
}

export function Sidebar({
  activeView,
  projectsCount,
  hasLoadedProject,
  hasActiveJob,
  theme,
  copyingDiagnostics,
  appVersion = "1.0.0",
  isDesktopRuntime = false,
  checkingUpdate = false,
  updateStatusText = null,
  onCheckUpdates,
  onNavigate,
  onOpenSettings,
  onCopyDiagnostics,
  onChangeTheme,
}: SidebarProps) {
  const navBtnClass = (selected: boolean, disabled = false) =>
    `flex w-full items-center gap-2.5 rounded-xl px-3 py-2.5 text-sm font-medium transition ${
      disabled
        ? "cursor-not-allowed text-slate-400 opacity-50 dark:text-slate-600"
        : selected
          ? "bg-gradient-to-r from-amber-500/20 to-rose-500/15 text-amber-700 ring-1 ring-amber-500/30 dark:text-amber-200 dark:ring-amber-400/30"
          : "text-slate-600 hover:bg-slate-200/60 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-white/10 dark:hover:text-white"
    }`;

  return (
    <aside className="glass-card flex w-full shrink-0 flex-col justify-between p-4 lg:sticky lg:top-6 lg:h-[calc(100vh-3rem)] lg:w-64">
      <div className="space-y-6">
        <div className="px-1">
          <FoxetLogo />
        </div>

        <nav aria-label="Primary navigation" className="space-y-1.5">
          <button
            type="button"
            onClick={() => onNavigate("create")}
            className={navBtnClass(
              activeView === "create" || activeView === "progress"
            )}
          >
            <PlusCircle className="h-4 w-4" />
            <span>Create</span>
            {hasActiveJob && activeView === "progress" && (
              <span className="ml-auto h-2 w-2 rounded-full bg-amber-500" />
            )}
          </button>

          <button
            type="button"
            onClick={() => onNavigate("projects")}
            className={navBtnClass(activeView === "projects")}
          >
            <FolderKanban className="h-4 w-4" />
            <span>Projects</span>
            <span className="ml-auto rounded-full bg-slate-900/10 px-2 py-0.5 text-[11px] font-semibold tabular-nums text-slate-700 dark:bg-white/10 dark:text-slate-200">
              {projectsCount}
            </span>
          </button>

          <button
            type="button"
            disabled={!hasLoadedProject}
            onClick={() => {
              if (hasLoadedProject) {
                onNavigate("editor");
              }
            }}
            className={navBtnClass(activeView === "editor", !hasLoadedProject)}
          >
            <Film className="h-4 w-4" />
            <span>Editor</span>
          </button>

          <button
            type="button"
            onClick={() => onNavigate("how_to_use")}
            className={navBtnClass(activeView === "how_to_use")}
          >
            <BookOpen className="h-4 w-4" />
            <span>How to use</span>
          </button>
        </nav>
      </div>

      <div className="mt-6 space-y-2 border-t border-slate-200/80 pt-4 dark:border-white/10">
        <button
          type="button"
          onClick={onOpenSettings}
          className={`flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-sm font-medium transition ${
            activeView === "settings"
              ? "bg-amber-500/15 text-amber-800 shadow-sm dark:bg-amber-400/15 dark:text-amber-200"
              : "text-slate-600 hover:bg-slate-200/60 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-white/10 dark:hover:text-white"
          }`}
        >
          <Settings className="h-4 w-4" />
          <span>Settings</span>
        </button>

        <button
          type="button"
          onClick={onCopyDiagnostics}
          disabled={copyingDiagnostics}
          className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-sm font-medium text-slate-600 transition hover:bg-slate-200/60 hover:text-slate-900 disabled:opacity-50 dark:text-slate-300 dark:hover:bg-white/10 dark:hover:text-white"
        >
          <ClipboardCopy className="h-4 w-4" />
          <span>{copyingDiagnostics ? "Copying..." : "Copy diagnostics"}</span>
        </button>

        <div
          role="group"
          aria-label="Color theme"
          className="grid grid-cols-2 gap-1 rounded-xl border border-slate-200/80 bg-slate-100/80 p-1 dark:border-white/10 dark:bg-slate-950/70"
        >
          <button
            type="button"
            aria-pressed={theme === "light"}
            onClick={() => onChangeTheme("light")}
            className={`flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-xs font-medium transition ${
              theme === "light"
                ? "bg-white text-slate-900 shadow-sm"
                : "text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200"
            }`}
          >
            <Sun className="h-3.5 w-3.5" />
            <span>Light</span>
          </button>
          <button
            type="button"
            aria-pressed={theme === "dark"}
            onClick={() => onChangeTheme("dark")}
            className={`flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-xs font-medium transition ${
              theme === "dark"
                ? "bg-slate-800 text-white shadow-sm"
                : "text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200"
            }`}
          >
            <Moon className="h-3.5 w-3.5" />
            <span>Dark</span>
          </button>
        </div>

        {isDesktopRuntime && onCheckUpdates ? (
          <div className="space-y-1 pt-1">
            <button
              type="button"
              disabled={checkingUpdate}
              onClick={onCheckUpdates}
              className="flex w-full items-center justify-between rounded-xl px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-200/60 hover:text-slate-900 disabled:opacity-60 dark:text-slate-300 dark:hover:bg-white/10 dark:hover:text-white"
            >
              <span className="inline-flex items-center gap-2">
                {checkingUpdate ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-500" />
                ) : (
                  <RefreshCw className="h-3.5 w-3.5" />
                )}
                <span>{checkingUpdate ? "Checking updates..." : "Check for Updates"}</span>
              </span>
            </button>
            {updateStatusText && (
              <p className="px-3 text-[11px] text-slate-500 dark:text-slate-400">
                {updateStatusText}
              </p>
            )}
          </div>
        ) : (
          <div className="px-2 pt-1">
            <span className="inline-flex items-center rounded-full border border-slate-300/80 bg-slate-200/50 px-2 py-0.5 text-[10px] font-medium text-slate-600 dark:border-white/10 dark:bg-white/5 dark:text-slate-400">
              Web Dev Mode
            </span>
          </div>
        )}

        <div className="flex items-center justify-between px-2 pt-1 text-[11px] text-slate-500 dark:text-slate-500">
          <span>Foxet v{appVersion}</span>
          <span className="font-mono">127.0.0.1</span>
        </div>
      </div>
    </aside>
  );
}
