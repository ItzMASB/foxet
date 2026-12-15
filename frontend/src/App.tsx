import { useCallback, useEffect, useState } from "react";
import {
  getDiagnosticsText,
  getFfmpegHealth,
  getSettings,
  getTimeline,
  listProjects,
} from "./api/client";
import { CreateScreen } from "./components/CreateScreen";
import { EditorScreen } from "./components/EditorScreen";
import { HowToUseScreen } from "./components/HowToUseScreen";
import { ProgressScreen } from "./components/ProgressScreen";
import { SettingsModal } from "./components/SettingsModal";
import { type ActiveNavView, Sidebar } from "./components/Sidebar";
import { Toast, type ToastMessage } from "./components/Toast";
import { useTheme } from "./hooks/useTheme";
import type {
  FFmpegHealthReport,
  JobStatus,
  ProjectSummary,
  SettingsResponse,
  Timeline,
} from "./types/contract";

export function App() {
  const { theme, setTheme } = useTheme();
  const [activeView, setActiveView] = useState<ActiveNavView>("create");
  const [settings, setSettings] = useState<SettingsResponse | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [ffmpegHealth, setFfmpegHealth] = useState<FFmpegHealthReport | null>(
    null
  );
  const [recheckingFfmpeg, setRecheckingFfmpeg] = useState(false);
  const [recentProjects, setRecentProjects] = useState<ProjectSummary[]>([]);
  const [openingProjectId, setOpeningProjectId] = useState<string | null>(null);

  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [loadedTimeline, setLoadedTimeline] = useState<Timeline | null>(null);
  const [copyingDiagnostics, setCopyingDiagnostics] = useState(false);
  const [toast, setToast] = useState<ToastMessage | null>(null);

  const showToast = useCallback(
    (message: string, tone: ToastMessage["tone"] = "info") => {
      setToast({ message, tone });
    },
    []
  );

  useEffect(() => {
    if (!toast) {
      return;
    }
    const timer = window.setTimeout(() => setToast(null), 3500);
    return () => window.clearTimeout(timer);
  }, [toast]);

  const refreshRecentProjects = useCallback(async () => {
    try {
      const projects = await listProjects();
      setRecentProjects(projects);
    } catch {
      // Ignore transient offline preview errors.
    }
  }, []);

  useEffect(() => {
    getSettings()
      .then(setSettings)
      .catch(() => {});
    getFfmpegHealth(false)
      .then(setFfmpegHealth)
      .catch(() => {});
    void refreshRecentProjects();
  }, [refreshRecentProjects]);

  const handleRecheckFfmpeg = async () => {
    setRecheckingFfmpeg(true);
    try {
      const report = await getFfmpegHealth(true);
      setFfmpegHealth(report);
      showToast(
        report.available
          ? "FFmpeg health check passed."
          : "FFmpeg check still reports an issue.",
        report.available ? "success" : "error"
      );
    } catch (err) {
      showToast(
        err instanceof Error ? err.message : "Failed to recheck FFmpeg.",
        "error"
      );
    } finally {
      setRecheckingFfmpeg(false);
    }
  };

  const handleOpenProject = async (projectId: string) => {
    setOpeningProjectId(projectId);
    try {
      const tl = await getTimeline(projectId);
      setLoadedTimeline(tl);
      setActiveJob(null);
      setActiveView("editor");
    } catch (err) {
      showToast(
        err instanceof Error ? err.message : "Failed to open project.",
        "error"
      );
    } finally {
      setOpeningProjectId(null);
    }
  };

  const handleCopyDiagnostics = async () => {
    setCopyingDiagnostics(true);
    try {
      const text = await getDiagnosticsText();
      await navigator.clipboard.writeText(text);
      showToast("Sanitized diagnostics copied to clipboard.", "success");
    } catch (err) {
      showToast(
        err instanceof Error ? err.message : "Failed to copy diagnostics.",
        "error"
      );
    } finally {
      setCopyingDiagnostics(false);
    }
  };

  const handleNavigate = (view: ActiveNavView) => {
    if (view === "create") {
      void refreshRecentProjects();
      if (activeJob && activeJob.status !== "completed" && activeJob.status !== "failed") {
        setActiveView("progress");
        return;
      }
      setActiveJob(null);
    }
    setActiveView(view);
  };

  return (
    <div className="foxet-bg min-h-screen px-4 py-6 sm:px-6">
      <div className="mx-auto flex max-w-7xl flex-col gap-6 lg:flex-row">
        <Sidebar
          activeView={activeView}
          hasLoadedProject={loadedTimeline !== null}
          hasActiveJob={
            activeJob !== null &&
            activeJob.status !== "completed" &&
            activeJob.status !== "failed"
          }
          theme={theme}
          copyingDiagnostics={copyingDiagnostics}
          onNavigate={handleNavigate}
          onOpenSettings={() => setSettingsOpen(true)}
          onCopyDiagnostics={() => {
            void handleCopyDiagnostics();
          }}
          onChangeTheme={setTheme}
        />

        <main className="min-w-0 flex-1 pb-12">
          {activeView === "progress" && activeJob ? (
            <ProgressScreen
              initialJob={activeJob}
              onComplete={(tl) => {
                setLoadedTimeline(tl);
                setActiveJob(null);
                setActiveView("editor");
                void refreshRecentProjects();
              }}
              onBackToCreate={() => {
                setActiveJob(null);
                setActiveView("create");
              }}
            />
          ) : activeView === "editor" && loadedTimeline ? (
            <EditorScreen
              timeline={loadedTimeline}
              onTimelineUpdated={(updated) => {
                setLoadedTimeline(updated);
                void refreshRecentProjects();
              }}
              onNotify={showToast}
            />
          ) : activeView === "how_to_use" ? (
            <HowToUseScreen onOpenSettings={() => setSettingsOpen(true)} />
          ) : (
            <CreateScreen
              settingsSummary={settings}
              ffmpegHealth={ffmpegHealth}
              recheckingFfmpeg={recheckingFfmpeg}
              recentProjects={recentProjects}
              openingProjectId={openingProjectId}
              onRecheckFfmpeg={() => {
                void handleRecheckFfmpeg();
              }}
              onOpenSettings={() => setSettingsOpen(true)}
              onJobStarted={(job) => {
                setActiveJob(job);
                setActiveView("progress");
              }}
              onOpenProject={(id) => {
                void handleOpenProject(id);
              }}
            />
          )}
        </main>
      </div>

      <SettingsModal
        key={settingsOpen ? "open" : "closed"}
        isOpen={settingsOpen}
        settings={settings}
        onClose={() => setSettingsOpen(false)}
        onSaved={(updated) => {
          setSettings(updated);
          showToast("Settings saved locally.", "success");
        }}
      />

      <Toast toast={toast} onDismiss={() => setToast(null)} />
    </div>
  );
}

export default App;
