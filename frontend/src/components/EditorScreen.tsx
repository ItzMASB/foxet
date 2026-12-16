import { useEffect, useState } from "react";
import {
  Archive,
  CheckCircle2,
  ClipboardCopy,
  Download,
  Film,
  Image as ImageIcon,
  Save,
  SlidersHorizontal,
  XCircle,
  AlertTriangle,
} from "lucide-react";
import {
  buildExportZip,
  cancelExport,
  getExportStatus,
  getExportZipDownloadUrl,
  saveTimeline,
  startExport,
  uploadSceneClip,
} from "../api/client";
import { useSmoothEta } from "../hooks/useSmoothEta";
import type {
  ExportStatus,
  MediaClip,
  ResolutionPreset,
  Timeline,
} from "../types/contract";
import { formatDurationShort } from "../utils/format";
import { SceneCard } from "./SceneCard";

const SCENES_PER_PAGE = 40;

interface EditorScreenProps {
  timeline: Timeline;
  onTimelineUpdated: (updated: Timeline) => void;
  onNotify: (message: string, tone?: "info" | "success" | "error") => void;
}

export function EditorScreen({
  timeline,
  onTimelineUpdated,
  onNotify,
}: EditorScreenProps) {
  const [draft, setDraft] = useState<Timeline>(timeline);
  const [hasUnsavedChanges, setHasUnsavedChanges] = useState(false);
  const [reviewFilterOnly, setReviewFilterOnly] = useState(false);
  const [visibleCount, setVisibleCount] = useState(SCENES_PER_PAGE);
  const [savingEdits, setSavingEdits] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  const [resolutionPreset, setResolutionPreset] =
    useState<ResolutionPreset>("1080p");
  const [exportStatus, setExportStatus] = useState<ExportStatus | null>(null);
  const [exportEtaReceivedAt, setExportEtaReceivedAt] = useState<number | null>(
    null,
  );
  const [exportError, setExportError] = useState<string | null>(null);
  const [startingExport, setStartingExport] = useState(false);
  const [buildingZip, setBuildingZip] = useState(false);
  const [noMatchConfirmOpen, setNoMatchConfirmOpen] = useState(false);

  useEffect(() => {
    setDraft(timeline);
    setHasUnsavedChanges(false);
    setSaveError(null);
    setVisibleCount(SCENES_PER_PAGE);
  }, [timeline]);

  useEffect(() => {
    setVisibleCount(SCENES_PER_PAGE);
  }, [reviewFilterOnly]);

  useEffect(() => {
    if (
      !exportStatus ||
      exportStatus.status === "completed" ||
      exportStatus.status === "failed" ||
      exportStatus.status === "cancelled"
    ) {
      return;
    }

    let cancelled = false;
    const poll = async () => {
      try {
        const latest = await getExportStatus(exportStatus.export_id);
        if (!cancelled) {
          const latestEta = latest.eta_seconds ?? latest.eta_sec ?? null;
          setExportEtaReceivedAt(latestEta !== null ? Date.now() : null);
          setExportStatus(latest);
          setExportError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setExportError(
            err instanceof Error ? err.message : "Failed to poll export status"
          );
        }
      }
    };

    const timer = window.setInterval(poll, 600);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [exportStatus]);

  const handleSwapAlternate = (sceneId: string, chosenAlt: MediaClip) => {
    setDraft((prev) => ({
      ...prev,
      scenes: prev.scenes.map((scene) => {
        if (scene.id !== sceneId) {
          return scene;
        }
        const remainingAlternates = scene.alternates.filter(
          (c) => c.id !== chosenAlt.id
        );
        if (scene.selected_clip) {
          remainingAlternates.unshift(scene.selected_clip);
        }
        return {
          ...scene,
          selected_clip: chosenAlt,
          alternates: remainingAlternates,
          match_score: chosenAlt.match_score,
          source_attribution: chosenAlt.attribution,
          needs_review: false,
          review_reason: null,
        };
      }),
    }));
    setHasUnsavedChanges(true);
    setSaveError(null);
  };

  const handleChangeTrimStart = (sceneId: string, trimStartSec: number) => {
    setDraft((prev) => ({
      ...prev,
      scenes: prev.scenes.map((scene) => {
        if (scene.id !== sceneId || !scene.selected_clip) {
          return scene;
        }
        return {
          ...scene,
          selected_clip: {
            ...scene.selected_clip,
            trim_start_sec: trimStartSec,
          },
        };
      }),
    }));
    setHasUnsavedChanges(true);
    setSaveError(null);
  };

  const handleClearNeedsReview = (sceneId: string) => {
    setDraft((prev) => ({
      ...prev,
      scenes: prev.scenes.map((scene) =>
        scene.id === sceneId
          ? { ...scene, needs_review: false, review_reason: null }
          : scene
      ),
    }));
    setHasUnsavedChanges(true);
    setSaveError(null);
  };

  const handleSelectCustomCandidate = (sceneId: string, candidate: MediaClip) => {
    setDraft((prev) => ({
      ...prev,
      scenes: prev.scenes.map((scene) => {
        if (scene.id !== sceneId) {
          return scene;
        }
        const remainingAlternates = scene.alternates.filter(
          (c) => c.id !== candidate.id
        );
        if (
          scene.selected_clip &&
          scene.selected_clip.id !== candidate.id
        ) {
          remainingAlternates.unshift(scene.selected_clip);
        }
        return {
          ...scene,
          selected_clip: candidate,
          alternates: remainingAlternates,
          match_score: candidate.match_score,
          source_attribution: candidate.attribution,
          needs_review: false,
          review_reason: null,
        };
      }),
    }));
    setHasUnsavedChanges(true);
    setSaveError(null);
  };

  const handleUploadLocalClip = async (sceneId: string, file: File) => {
    const response = await uploadSceneClip(draft.project.id, sceneId, file);
    setDraft(response.timeline);
    setHasUnsavedChanges(false);
    setSaveError(null);
    onTimelineUpdated(response.timeline);
    onNotify(
      `Uploaded local clip '${file.name}' to Scene ${response.scene.index + 1}.`,
      "success"
    );
  };

  const persistEdits = async (): Promise<Timeline | null> => {
    setSavingEdits(true);
    setSaveError(null);
    try {
      const saved = await saveTimeline(draft.project.id, draft);
      setDraft(saved);
      setHasUnsavedChanges(false);
      onTimelineUpdated(saved);
      onNotify("Timeline edits saved.", "success");
      return saved;
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : "Failed to save timeline edits.";
      setSaveError(msg);
      return null;
    } finally {
      setSavingEdits(false);
    }
  };

  const missingClipScenes = draft.scenes.filter(
    (scene) => scene.selected_clip === null
  );

  const runExportNow = async () => {
    setNoMatchConfirmOpen(false);
    setExportError(null);
    setSaveError(null);

    let activeTimeline = draft;
    if (hasUnsavedChanges) {
      const saved = await persistEdits();
      if (!saved) {
        setExportError("Save failed — fix timeline errors before exporting.");
        return;
      }
      activeTimeline = saved;
    }

    setStartingExport(true);
    try {
      const started = await startExport(activeTimeline.project.id, {
        resolution_preset: resolutionPreset,
        fps: 30,
      });
      const initialEta = started.eta_seconds ?? started.eta_sec ?? null;
      setExportEtaReceivedAt(initialEta !== null ? Date.now() : null);
      setExportStatus(started);
    } catch (err) {
      setExportError(
        err instanceof Error ? err.message : "Failed to start export"
      );
    } finally {
      setStartingExport(false);
    }
  };

  const handleExport = async () => {
    if (missingClipScenes.length > 0) {
      setNoMatchConfirmOpen(true);
      return;
    }
    await runExportNow();
  };

  const handleCancelExport = async () => {
    if (!exportStatus) {
      return;
    }
    try {
      const updated = await cancelExport(exportStatus.export_id);
      setExportStatus(updated);
    } catch (err) {
      setExportError(
        err instanceof Error ? err.message : "Failed to cancel export"
      );
    }
  };

  const handleBuildZip = async () => {
    if (!exportStatus) {
      return;
    }
    setBuildingZip(true);
    setExportError(null);
    try {
      const res = await buildExportZip(exportStatus.export_id);
      setExportStatus((prev) =>
        prev ? { ...prev, zip_ready: res.zip_ready, zip_path: res.zip_path } : prev
      );
      onNotify("Export ZIP built and ready for download.", "success");
    } catch (err) {
      setExportError(
        err instanceof Error ? err.message : "Failed to build export ZIP"
      );
    } finally {
      setBuildingZip(false);
    }
  };

  const handleCopyPath = async () => {
    if (!exportStatus?.output_dir) {
      return;
    }
    try {
      await navigator.clipboard.writeText(exportStatus.output_dir);
      onNotify("Export folder path copied to clipboard.", "success");
    } catch {
      onNotify("Unable to copy path to clipboard.", "error");
    }
  };

  const totalClips = draft.scenes.length;
  const realPhotosCount = draft.scenes.filter(
    (s) => s.selected_clip?.media_type === "image"
  ).length;
  const toReviewCount = draft.scenes.filter((s) => s.needs_review).length;

  const displayedScenes = reviewFilterOnly
    ? draft.scenes.filter((s) => s.needs_review)
    : draft.scenes;
  const visibleScenes = displayedScenes.slice(0, visibleCount);

  const isExportActive =
    exportStatus?.status === "queued" || exportStatus?.status === "running";
  const rawExportEta =
    exportStatus?.eta_seconds ?? exportStatus?.eta_sec ?? null;
  const smoothExportEta = useSmoothEta(
    rawExportEta,
    exportEtaReceivedAt,
    Boolean(isExportActive),
  );

  return (
    <div className="mx-auto grid max-w-6xl gap-6 lg:grid-cols-[340px_1fr] lg:items-start">
      {draft.metadata.warnings.length > 0 && (
        <section
          role="alert"
          data-testid="timeline-warnings-banner"
          className="glass-card border-amber-500/40 bg-amber-500/10 p-4 lg:col-span-2"
        >
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-300" />
            <div className="space-y-1 text-xs text-amber-900 dark:text-amber-100">
              <p className="font-semibold">
                Pipeline warnings ({draft.metadata.warnings.length})
              </p>
              <ul className="list-disc space-y-0.5 pl-4">
                {draft.metadata.warnings.map((warning, idx) => (
                  <li key={`${idx}-${warning}`}>{warning}</li>
                ))}
              </ul>
            </div>
          </div>
        </section>
      )}

      <div className="space-y-4 lg:sticky lg:top-6">
        <section className="glass-card space-y-4 p-5">
          <div>
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700 dark:text-emerald-300">
              <CheckCircle2 className="h-3 w-3" />
              Your video is ready
            </span>
            <h1 className="mt-2 text-lg font-bold text-slate-900 dark:text-white">
              {draft.project.name}
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {draft.settings.format} · {draft.settings.pace} ·{" "}
              {draft.settings.hook} · {draft.metadata.visual_scoring_mode} mode
            </p>
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              {draft.metadata.story_theme && (
                <span className="rounded-full bg-amber-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800 dark:bg-amber-400/15 dark:text-amber-300">
                  Theme: {draft.metadata.story_theme}
                </span>
              )}
              <span className="rounded-full bg-slate-900/10 px-2.5 py-0.5 text-[11px] font-semibold text-slate-700 dark:bg-white/10 dark:text-slate-200">
                Scoring:{" "}
                {draft.metadata.visual_scoring_mode === "full" ||
                draft.metadata.visual_scoring_mode === "gemini_vision"
                  ? "Best (AI Vision)"
                  : "Lite"}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2">
            <div className="glass-panel p-2.5 text-center">
              <div className="flex items-center justify-center gap-1 text-slate-500 dark:text-slate-400">
                <Film className="h-3.5 w-3.5" />
              </div>
              <div className="mt-1 font-mono text-sm font-bold text-slate-900 dark:text-white">
                {totalClips}
              </div>
              <div className="text-[10px] text-slate-500 dark:text-slate-400">
                {draft.project.audio.duration_sec.toFixed(1)}s total
              </div>
            </div>

            <div className="glass-panel p-2.5 text-center">
              <div className="flex items-center justify-center gap-1 text-sky-600 dark:text-sky-300">
                <ImageIcon className="h-3.5 w-3.5" />
              </div>
              <div className="mt-1 font-mono text-sm font-bold text-slate-900 dark:text-white">
                {realPhotosCount}
              </div>
              <div className="text-[10px] text-slate-500 dark:text-slate-400">
                real photos
              </div>
            </div>

            <button
              type="button"
              onClick={() => setReviewFilterOnly((prev) => !prev)}
              aria-pressed={reviewFilterOnly}
              className={`glass-panel p-2.5 text-center transition ${
                reviewFilterOnly
                  ? "ring-2 ring-amber-500"
                  : "hover:border-amber-500/50"
              }`}
            >
              <div className="flex items-center justify-center gap-1 text-amber-600 dark:text-amber-300">
                <SlidersHorizontal className="h-3.5 w-3.5" />
              </div>
              <div className="mt-1 font-mono text-sm font-bold text-slate-900 dark:text-white">
                {toReviewCount}
              </div>
              <div className="text-[10px] text-slate-500 dark:text-slate-400">
                to review
              </div>
            </button>
          </div>
        </section>

        <section className="glass-card space-y-4 p-5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Export Package
            </h2>
            {hasUnsavedChanges && (
              <span className="rounded-full bg-amber-500/20 px-2 py-0.5 text-[10px] font-semibold text-amber-700 dark:text-amber-300">
                Unsaved edits
              </span>
            )}
          </div>

          <div>
            <label
              htmlFor="export-resolution"
              className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400"
            >
              Resolution
            </label>
            <select
              id="export-resolution"
              value={resolutionPreset}
              disabled={isExportActive}
              onChange={(e) =>
                setResolutionPreset(e.target.value as ResolutionPreset)
              }
              className="mt-1 w-full rounded-xl border border-slate-300 bg-white/80 px-3 py-2 text-xs font-medium text-slate-900 focus:border-amber-500 focus:outline-none dark:border-white/15 dark:bg-slate-950/70 dark:text-slate-100"
            >
              <option value="1080p">1080p Full HD</option>
              <option value="720p">720p HD</option>
              <option value="360p">360p Fast Preview</option>
            </select>
          </div>

          <div className="grid grid-cols-2 gap-2.5">
            <button
              type="button"
              onClick={handleExport}
              disabled={startingExport || savingEdits || isExportActive}
              className="rounded-xl bg-gradient-to-r from-amber-500 to-rose-500 px-4 py-2.5 text-xs font-semibold text-white shadow-md transition hover:opacity-95 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {startingExport
                ? "Starting..."
                : isExportActive
                  ? "Exporting..."
                  : "Export"}
            </button>

            <button
              type="button"
              onClick={() => {
                void persistEdits();
              }}
              disabled={!hasUnsavedChanges || savingEdits}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-300 bg-white/80 px-3 py-2.5 text-xs font-semibold text-slate-800 transition hover:bg-white disabled:cursor-not-allowed disabled:opacity-50 dark:border-white/15 dark:bg-slate-950/70 dark:text-slate-100 dark:hover:bg-white/10"
            >
              <Save className="h-3.5 w-3.5" />
              <span>{savingEdits ? "Saving..." : "Save edits"}</span>
            </button>
          </div>

          {saveError && (
            <p
              role="alert"
              className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-700 dark:text-rose-200"
            >
              {saveError}
            </p>
          )}

          {exportError && (
            <p
              role="alert"
              className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-700 dark:text-rose-200"
            >
              {exportError}
            </p>
          )}

          {exportStatus && (
            <div className="glass-panel space-y-3 p-3.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold capitalize text-slate-900 dark:text-white">
                  {exportStatus.status} · {exportStatus.completed_clips}/
                  {exportStatus.total_clips} clips
                </span>
                <span className="font-mono text-slate-600 dark:text-slate-300">
                  {exportStatus.progress_percent}%
                </span>
              </div>

              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                <div
                  className={`h-full transition-all duration-300 ${
                    exportStatus.status === "failed"
                      ? "bg-rose-500"
                      : "bg-gradient-to-r from-emerald-500 to-teal-400"
                  }`}
                  style={{ width: `${exportStatus.progress_percent}%` }}
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 dark:text-slate-400">
                <span>
                  Encoder:{" "}
                  <strong className="font-mono text-slate-800 dark:text-slate-200">
                    {exportStatus.active_encoder ?? "benchmarking"}
                  </strong>
                </span>
                {isExportActive && (
                  <span>
                    {smoothExportEta === null
                      ? "Estimating..."
                      : `ETA ${formatDurationShort(smoothExportEta)}`}
                  </span>
                )}
              </div>

              {exportStatus.black_filler_count > 0 && (
                <p className="text-[11px] font-medium text-amber-700 dark:text-amber-300">
                  Black filler fallbacks: {exportStatus.black_filler_count}
                </p>
              )}

              {isExportActive && (
                <button
                  type="button"
                  onClick={handleCancelExport}
                  className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/10 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-500/20 dark:text-rose-200"
                >
                  <XCircle className="h-3.5 w-3.5" />
                  <span>Cancel</span>
                </button>
              )}

              {exportStatus.status === "completed" && (
                <div className="space-y-2 border-t border-slate-200/80 pt-2.5 dark:border-white/10">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-[10px] text-slate-600 dark:text-slate-300">
                      {exportStatus.output_dir}
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        void handleCopyPath();
                      }}
                      className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-300 px-2 py-1 text-[10px] font-semibold text-slate-700 hover:bg-slate-100 dark:border-white/15 dark:text-slate-200 dark:hover:bg-white/10"
                    >
                      <ClipboardCopy className="h-3 w-3" />
                      <span>Copy path</span>
                    </button>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={handleBuildZip}
                      disabled={buildingZip}
                      className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl border border-amber-500/50 bg-amber-500/15 px-3 py-1.5 text-xs font-semibold text-amber-800 hover:bg-amber-500/25 disabled:opacity-50 dark:text-amber-200"
                    >
                      <Archive className="h-3.5 w-3.5" />
                      <span>
                        {buildingZip
                          ? "Building ZIP..."
                          : exportStatus.zip_ready
                            ? "Rebuild ZIP"
                            : "Build ZIP"}
                      </span>
                    </button>

                    {exportStatus.zip_ready && (
                      <a
                        href={getExportZipDownloadUrl(exportStatus.export_id)}
                        download
                        className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                      >
                        <Download className="h-3.5 w-3.5" />
                        <span>Download ZIP</span>
                      </a>
                    )}
                  </div>
                </div>
              )}

              {exportStatus.error && (
                <p className="text-xs text-rose-700 dark:text-rose-300">
                  {exportStatus.error}
                </p>
              )}
            </div>
          )}
        </section>
      </div>

      <div className="space-y-4">
        {reviewFilterOnly && (
          <div className="glass-panel flex items-center justify-between px-4 py-2.5 text-xs">
            <span className="font-medium text-slate-700 dark:text-slate-200">
              Showing {displayedScenes.length} scene
              {displayedScenes.length === 1 ? "" : "s"} needing review
            </span>
            <button
              type="button"
              onClick={() => setReviewFilterOnly(false)}
              className="font-semibold text-amber-700 underline dark:text-amber-300"
            >
              Show all scenes
            </button>
          </div>
        )}

        {displayedScenes.length === 0 ? (
          <div className="glass-card p-8 text-center text-sm text-slate-600 dark:text-slate-300">
            All scenes have been reviewed!
          </div>
        ) : (
          <>
            {visibleScenes.map((scene) => (
              <SceneCard
                key={scene.id}
                projectId={draft.project.id}
                scene={scene}
                onSwapAlternate={handleSwapAlternate}
                onChangeTrimStart={handleChangeTrimStart}
                onClearNeedsReview={handleClearNeedsReview}
                onSelectCustomCandidate={handleSelectCustomCandidate}
                onUploadLocalClip={handleUploadLocalClip}
              />
            ))}
            {displayedScenes.length > visibleScenes.length && (
              <div
                data-testid="scene-pagination-bar"
                className="glass-card flex flex-wrap items-center justify-between gap-3 p-4"
              >
                <span className="text-xs font-medium text-slate-600 dark:text-slate-300">
                  Showing {visibleScenes.length} of {displayedScenes.length}{" "}
                  scenes
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      setVisibleCount((prev) => prev + SCENES_PER_PAGE)
                    }
                    className="rounded-xl border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 dark:border-white/15 dark:text-slate-200 dark:hover:bg-white/10"
                  >
                    Show {Math.min(SCENES_PER_PAGE, displayedScenes.length - visibleScenes.length)} more
                  </button>
                  <button
                    type="button"
                    onClick={() => setVisibleCount(displayedScenes.length)}
                    className="rounded-xl bg-amber-500/15 px-3 py-1.5 text-xs font-semibold text-amber-800 hover:bg-amber-500/25 dark:text-amber-200"
                  >
                    Show all ({displayedScenes.length})
                  </button>
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {noMatchConfirmOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4 backdrop-blur-sm">
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="no-match-export-title"
            className="glass-card w-full max-w-md space-y-4 p-6"
          >
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-amber-500/15 text-amber-600 dark:text-amber-300">
                <AlertTriangle className="h-5 w-5" />
              </div>
              <div>
                <h2
                  id="no-match-export-title"
                  className="text-base font-bold text-slate-900 dark:text-white"
                >
                  {missingClipScenes.length} scene
                  {missingClipScenes.length === 1 ? " has" : "s have"} no matched clip
                </h2>
                <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                  Scenes with NO MATCH render black filler frames unless you add
                  a custom search clip or upload a local video/image first.
                </p>
                <p className="mt-2 rounded-lg bg-amber-500/10 px-3 py-2 text-xs font-medium text-amber-800 dark:text-amber-200">
                  Missing clips:{" "}
                  {missingClipScenes
                    .map((scene) => `Scene ${scene.index + 1}`)
                    .join(", ")}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => {
                  setNoMatchConfirmOpen(false);
                  setReviewFilterOnly(true);
                }}
                className="glass-btn px-4 py-2 text-xs font-semibold"
              >
                Review Missing Scenes
              </button>
              <button
                type="button"
                onClick={() => void runExportNow()}
                className="primary-gradient-btn px-4 py-2 text-xs font-semibold"
              >
                Export Anyway
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
