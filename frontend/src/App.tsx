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
import { FoxetLogo } from "./components/FoxetLogo";
import { HowToUseScreen } from "./components/HowToUseScreen";
import { ProgressScreen } from "./components/ProgressScreen";
import { ProjectsScreen } from "./components/ProjectsScreen";
import { SettingsScreen } from "./components/SettingsScreen";
import { type ActiveNavView, Sidebar } from "./components/Sidebar";
import { Toast, type ToastMessage } from "./components/Toast";
import { UpdateBanner } from "./components/UpdateBanner";
import { useTheme } from "./hooks/useTheme";
import {
  checkForAppUpdate,
  getCachedAppVersion,
  isTauriRuntime,
  waitForDesktopBackend,
  type DesktopUpdateHandle,
} from "./lib/desktop";
import { formatBytes } from "./utils/format";
import type {
  FFmpegHealthReport,
  JobStatus,
  ProjectSummary,
  SettingsResponse,
  Timeline,
} from "./types/contract";

export function App() {
  const { theme, setTheme } = useTheme();
  const isDesktop = isTauriRuntime();
  const [desktopReady, setDesktopReady] = useState(() => !isDesktop);
  const [desktopBootError, setDesktopBootError] = useState<string | null>(null);
  const [appVersion, setAppVersion] = useState(() => getCachedAppVersion());
  const [availableUpdate, setAvailableUpdate] =
    useState<DesktopUpdateHandle | null>(null);
  const [updateDismissed, setUpdateDismissed] = useState(false);
  const [checkingUpdate, setCheckingUpdate] = useState(false);
  const [updateStatusText, setUpdateStatusText] = useState<string | null>(null);

  const [activeView, setActiveView] = useState<ActiveNavView>("create");
  const [settings, setSettings] = useState<SettingsResponse | null>(null);
  const [projectsLoading, setProjectsLoading] = useState(false);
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

  const loadInitialWorkspaceData = useCallback(() => {
    getSettings()
      .then(setSettings)
      .catch(() => {});
    getFfmpegHealth(false)
      .then(setFfmpegHealth)
      .catch(() => {});
    void refreshRecentProjects();
  }, [refreshRecentProjects]);

  useEffect(() => {
    if (!isDesktop) {
      loadInitialWorkspaceData();
      return;
    }

    let cancelled = false;
    waitForDesktopBackend()
      .then((status) => {
        if (cancelled) {
          return;
        }
        if (status.version) {
          setAppVersion(status.version);
        }
        setDesktopReady(true);
        loadInitialWorkspaceData();
        checkForAppUpdate()
          .then((found) => {
            if (!cancelled && found) {
              setAvailableUpdate(found);
              setUpdateDismissed(false);
            }
          })
          .catch(() => {
            // Offline or unsigned prerelease check should remain non-intrusive.
          });
      })
      .catch((err) => {
        if (!cancelled) {
          setDesktopBootError(
            err instanceof Error
              ? err.message
              : "Failed to start local Foxet backend."
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, [isDesktop, loadInitialWorkspaceData]);

  const handleManualCheckUpdates = async () => {
    setCheckingUpdate(true);
    setUpdateStatusText(null);
    try {
      const found = await checkForAppUpdate();
      if (found) {
        setAvailableUpdate(found);
        setUpdateDismissed(false);
        setUpdateStatusText(`Update v${found.version} ready`);
      } else {
        setUpdateStatusText("Up to date");
        showToast(`Foxet v${appVersion} is up to date.`, "success");
      }
    } catch (err) {
      setUpdateStatusText("Update check failed");
      showToast(
        err instanceof Error ? err.message : "Unable to check for updates.",
        "error"
      );
    } finally {
      setCheckingUpdate(false);
    }
  };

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
    if (view === "create" || view === "projects") {
      void refreshRecentProjects();
      if (
        view === "create" &&
        activeJob &&
        activeJob.status !== "completed" &&
        activeJob.status !== "failed"
      ) {
        setActiveView("progress");
        return;
      }
      if (view === "create") {
        setActiveJob(null);
      }
    }
    setActiveView(view);
  };

  const handleBeforeDeleteProject = async (projectId: string) => {
    if (loadedTimeline?.project.id === projectId) {
      setLoadedTimeline(null);
      // Allow React to unmount <video>/<audio> players so OS file handles close before DELETE.
      await new Promise<void>((resolve) => {
        window.setTimeout(resolve, 25);
      });
    }
  };

  if (isDesktop && !desktopReady) {
    return (
      <div className="foxet-bg flex min-h-screen items-center justify-center px-6">
        <div className="glass-card w-full max-w-md space-y-4 p-8 text-center">
          <div className="mx-auto flex justify-center">
            <FoxetLogo />
          </div>
          {desktopBootError ? (
            <div className="space-y-3">
              <p className="text-sm font-semibold text-rose-700 dark:text-rose-300">
                Could not start local Foxet engine
              </p>
              <p className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-700 dark:text-rose-200">
                {desktopBootError}
              </p>
              <button
                type="button"
                onClick={() => window.location.reload()}
                className="primary-gradient-btn px-4 py-2 text-xs font-semibold"
              >
                Retry Launch
              </button>
            </div>
          ) : (
            <div className="space-y-2">
              <p className="text-sm font-semibold text-slate-800 dark:text-slate-100">
                Starting local Foxet engine...
              </p>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Initializing 127.0.0.1 backend and FFmpeg hardware check
              </p>
            </div>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="foxet-bg min-h-screen px-4 py-6 sm:px-6">
      <div className="mx-auto flex max-w-7xl flex-col gap-6 lg:flex-row">
        <Sidebar
          activeView={activeView}
          projectsCount={recentProjects.length}
          hasLoadedProject={loadedTimeline !== null}
          hasActiveJob={
            activeJob !== null &&
            activeJob.status !== "completed" &&
            activeJob.status !== "failed"
          }
          theme={theme}
          copyingDiagnostics={copyingDiagnostics}
          appVersion={appVersion}
          isDesktopRuntime={isDesktop}
          checkingUpdate={checkingUpdate}
          updateStatusText={updateStatusText}
          onCheckUpdates={() => {
            void handleManualCheckUpdates();
          }}
          onNavigate={handleNavigate}
          onOpenSettings={() => setActiveView("settings")}
          onCopyDiagnostics={() => {
            void handleCopyDiagnostics();
          }}
          onChangeTheme={setTheme}
        />

        <main className="min-w-0 flex-1 pb-12">
          <UpdateBanner
            update={updateDismissed ? null : availableUpdate}
            onDismiss={() => setUpdateDismissed(true)}
          />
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
          ) : activeView === "projects" ? (
            <ProjectsScreen
              projects={recentProjects}
              loading={projectsLoading}
              activeEditorProjectId={loadedTimeline?.project.id ?? null}
              openingProjectId={openingProjectId}
              onRefresh={async () => {
                setProjectsLoading(true);
                try {
                  await refreshRecentProjects();
                } finally {
                  setProjectsLoading(false);
                }
              }}
              onOpenProject={(id) => {
                void handleOpenProject(id);
              }}
              onCreateNew={() => handleNavigate("create")}
              onBeforeDeleteProject={handleBeforeDeleteProject}
              onProjectRenamed={(updated) => {
                setRecentProjects((prev) =>
                  prev.map((item) => (item.id === updated.id ? updated : item)),
                );
                if (loadedTimeline?.project.id === updated.id) {
                  setLoadedTimeline((prev) =>
                    prev
                      ? {
                          ...prev,
                          project: { ...prev.project, name: updated.name },
                        }
                      : null,
                  );
                }
                showToast(`Renamed project to '${updated.name}'.`, "success");
              }}
              onProjectDeleted={(deletedId, deletedName, freedBytes) => {
                setRecentProjects((prev) =>
                  prev.filter((item) => item.id !== deletedId),
                );
                if (activeJob?.project_id === deletedId) {
                  setActiveJob(null);
                }
                void refreshRecentProjects();
                showToast(
                  `Deleted '${deletedName}' and freed ${formatBytes(freedBytes)}`,
                  "success",
                );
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
          ) : activeView === "settings" ? (
            <SettingsScreen
              settings={settings}
              onSettingsSaved={(updated, notice) => {
                setSettings(updated);
                showToast(notice ?? "Settings saved locally.", "success");
              }}
            />
          ) : activeView === "how_to_use" ? (
            <HowToUseScreen
              onOpenSettings={() => setActiveView("settings")}
            />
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
              onOpenSettings={() => setActiveView("settings")}
              onOpenProjects={() => handleNavigate("projects")}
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

      <Toast toast={toast} onDismiss={() => setToast(null)} />
    </div>
  );
}

export default App;
