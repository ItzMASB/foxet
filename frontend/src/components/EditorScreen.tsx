import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Archive,
  CheckCircle2,
  ClipboardCopy,
  Download,
  FileText,
  Film,
  Image as ImageIcon,
  RefreshCw,
  Save,
  SlidersHorizontal,
  Upload,
  X,
  XCircle,
  AlertTriangle,
} from "lucide-react";
import {
  buildExportZip,
  cancelExport,
  exportSceneBlueprint,
  getExportStatus,
  getExportZipDownloadUrl,
  importSceneBlueprint,
  rerollWeakScenes,
  saveTimeline,
  startExport,
  uploadSceneClip,
} from "../api/client";
import { useSmoothEta } from "../hooks/useSmoothEta";
import type {
  ExportStatus,
  MediaClip,
  ResolutionPreset,
  Scene,
  SceneBlueprintExportResponse,
  SceneBlueprintImportRequest,
  Timeline,
} from "../types/contract";
import { formatDurationShort } from "../utils/format";
import { SceneCard } from "./SceneCard";

const SCENES_PER_PAGE = 40;
type SceneFilterMode = "all" | "flagged" | "photos";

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
  const [filterMode, setFilterMode] = useState<SceneFilterMode>("all");
  const [focusedSceneId, setFocusedSceneId] = useState<string | null>(null);
  const [visibleCount, setVisibleCount] = useState(SCENES_PER_PAGE);
  const [savingEdits, setSavingEdits] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [rerollingWeak, setRerollingWeak] = useState(false);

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

  const [blueprintModalMode, setBlueprintModalMode] = useState<
    "export" | "import" | null
  >(null);
  const [blueprintData, setBlueprintData] =
    useState<SceneBlueprintExportResponse | null>(null);
  const [blueprintLoading, setBlueprintLoading] = useState(false);
  const [blueprintError, setBlueprintError] = useState<string | null>(null);
  const [blueprintImportText, setBlueprintImportText] = useState("");
  const [blueprintRerollAfterImport, setBlueprintRerollAfterImport] =
    useState(true);
  const [blueprintApplying, setBlueprintApplying] = useState(false);

  useEffect(() => {
    setDraft(timeline);
    setHasUnsavedChanges(false);
    setSaveError(null);
    setFocusedSceneId(null);
    setVisibleCount(SCENES_PER_PAGE);
  }, [timeline]);

  useEffect(() => {
    setVisibleCount(SCENES_PER_PAGE);
  }, [filterMode]);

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
          low_confidence: false,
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
          ? {
              ...scene,
              needs_review: false,
              low_confidence: false,
              review_reason: null,
            }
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
          low_confidence: false,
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

  const isFlaggedScene = useCallback(
    (scene: Scene) =>
      Boolean(
        scene.needs_review ||
          scene.low_confidence ||
          scene.selected_clip === null,
      ),
    [],
  );

  const handleRerollWeakScenes = async () => {
    setRerollingWeak(true);
    setExportError(null);
    setSaveError(null);
    try {
      if (hasUnsavedChanges) {
        const saved = await persistEdits();
        if (!saved) {
          return;
        }
      }
      const res = await rerollWeakScenes(draft.project.id);
      setDraft(res.timeline);
      setHasUnsavedChanges(false);
      onTimelineUpdated(res.timeline);
      const rerolledCount = res.rerolled_scene_ids.length;
      onNotify(
        `Re-rolled ${rerolledCount} weak scene${rerolledCount === 1 ? "" : "s"} (${res.improved_count} improved, ${res.remaining_weak_count} remaining).`,
        res.improved_count > 0 ? "success" : "info",
      );
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : "Failed to re-roll weak scenes.";
      setSaveError(msg);
      onNotify(msg, "error");
    } finally {
      setRerollingWeak(false);
    }
  };

  const handleOpenExportBlueprint = async () => {
    setBlueprintModalMode("export");
    setBlueprintLoading(true);
    setBlueprintError(null);
    try {
      if (hasUnsavedChanges) {
        const saved = await persistEdits();
        if (!saved) {
          setBlueprintError(
            "Failed to save pending edits before exporting blueprint.",
          );
          setBlueprintLoading(false);
          return;
        }
      }
      const data = await exportSceneBlueprint(draft.project.id);
      setBlueprintData(data);
    } catch (err) {
      setBlueprintError(
        err instanceof Error ? err.message : "Failed to load scene blueprint.",
      );
    } finally {
      setBlueprintLoading(false);
    }
  };

  const handleOpenImportBlueprint = () => {
    setBlueprintModalMode("import");
    setBlueprintError(null);
  };

  const handleCopyBlueprintText = async (text: string, label: string) => {
    try {
      await navigator.clipboard.writeText(text);
      onNotify(label, "success");
    } catch {
      onNotify("Unable to copy to clipboard.", "error");
    }
  };

  const handleDownloadBlueprintJson = () => {
    if (!blueprintData || typeof URL.createObjectURL !== "function") {
      return;
    }
    const blob = new Blob([JSON.stringify(blueprintData, null, 2)], {
      type: "application/json",
    });
    const objectUrl = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = `foxet-blueprint-${draft.project.id}.json`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  };

  const handleBlueprintFileChange = (
    e: React.ChangeEvent<HTMLInputElement>,
  ) => {
    const file = e.target.files?.[0];
    if (!file) {
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setBlueprintImportText(reader.result);
        setBlueprintError(null);
      }
    };
    reader.readAsText(file);
    e.target.value = "";
  };

  const handleApplyBlueprintImport = async () => {
    setBlueprintApplying(true);
    setBlueprintError(null);
    try {
      let parsed: Partial<SceneBlueprintImportRequest>;
      try {
        parsed = JSON.parse(
          blueprintImportText,
        ) as Partial<SceneBlueprintImportRequest>;
      } catch {
        setBlueprintError("Invalid JSON. Please paste valid blueprint JSON.");
        return;
      }
      if (!parsed || !Array.isArray(parsed.scenes) || parsed.scenes.length === 0) {
        setBlueprintError(
          "Blueprint JSON must include a non-empty 'scenes' array.",
        );
        return;
      }
      const res = await importSceneBlueprint(draft.project.id, {
        story_theme:
          typeof parsed.story_theme === "string"
            ? parsed.story_theme
            : undefined,
        scenes: parsed.scenes,
        reroll_after_import: blueprintRerollAfterImport,
      });
      setDraft(res.timeline);
      setHasUnsavedChanges(false);
      onTimelineUpdated(res.timeline);
      setBlueprintModalMode(null);
      const updatedCount = res.updated_scene_ids.length;
      const rerolledCount = res.rerolled_scene_ids.length;
      onNotify(
        `Applied blueprint to ${updatedCount} scene(s)${
          rerolledCount > 0 ? ` and refreshed ${rerolledCount} clip(s)` : ""
        }.`,
        "success",
      );
    } catch (err) {
      setBlueprintError(
        err instanceof Error ? err.message : "Failed to apply scene blueprint.",
      );
    } finally {
      setBlueprintApplying(false);
    }
  };

  const totalClips = draft.scenes.length;
  const realPhotosCount = draft.scenes.filter(
    (s) => s.selected_clip?.media_type === "image"
  ).length;
  const toReviewCount = draft.scenes.filter((s) => s.needs_review).length;
  const flaggedScenes = useMemo(
    () => draft.scenes.filter(isFlaggedScene),
    [draft.scenes, isFlaggedScene],
  );
  const flaggedCount = flaggedScenes.length;

  const displayedScenes = useMemo(() => {
    if (filterMode === "flagged") {
      return flaggedScenes;
    }
    if (filterMode === "photos") {
      return draft.scenes.filter(
        (s) => s.selected_clip?.media_type === "image",
      );
    }
    return draft.scenes;
  }, [draft.scenes, filterMode, flaggedScenes]);

  const visibleScenes = displayedScenes.slice(0, visibleCount);

  useEffect(() => {
    if (noMatchConfirmOpen || blueprintModalMode !== null) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey) {
        return;
      }
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      const key = event.key.toLowerCase();
      if (key !== "j" && key !== "k") {
        return;
      }
      if (flaggedScenes.length === 0) {
        return;
      }
      const currentIdx = focusedSceneId
        ? flaggedScenes.findIndex((s) => s.id === focusedSceneId)
        : -1;
      const nextIdx =
        key === "j"
          ? currentIdx === -1
            ? 0
            : (currentIdx + 1) % flaggedScenes.length
          : currentIdx <= 0
            ? flaggedScenes.length - 1
            : currentIdx - 1;
      const targetScene = flaggedScenes[nextIdx];
      setFocusedSceneId(targetScene.id);

      if (filterMode === "photos") {
        setFilterMode("flagged");
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    blueprintModalMode,
    filterMode,
    flaggedScenes,
    focusedSceneId,
    noMatchConfirmOpen,
  ]);

  useEffect(() => {
    if (!focusedSceneId) {
      return;
    }
    const displayedIdx = displayedScenes.findIndex(
      (s) => s.id === focusedSceneId,
    );
    if (displayedIdx >= visibleCount) {
      setVisibleCount(displayedIdx + SCENES_PER_PAGE);
      return;
    }
    const el = document.querySelector(`[data-scene-id="${focusedSceneId}"]`);
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [displayedScenes, focusedSceneId, visibleCount]);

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
              onClick={() =>
                setFilterMode((prev) =>
                  prev === "flagged" ? "all" : "flagged",
                )
              }
              aria-pressed={filterMode === "flagged"}
              className={`glass-panel p-2.5 text-center transition ${
                filterMode === "flagged"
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
        <div
          data-testid="scene-filter-toolbar"
          className="glass-panel flex flex-wrap items-center justify-between gap-2.5 px-3.5 py-2.5"
        >
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => setFilterMode("all")}
              aria-pressed={filterMode === "all"}
              className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                filterMode === "all"
                  ? "bg-slate-900 text-white dark:bg-white dark:text-slate-900"
                  : "text-slate-600 hover:bg-slate-200/70 dark:text-slate-300 dark:hover:bg-white/10"
              }`}
            >
              All ({totalClips})
            </button>
            <button
              type="button"
              onClick={() => setFilterMode("flagged")}
              aria-pressed={filterMode === "flagged"}
              className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                filterMode === "flagged"
                  ? "bg-amber-600 text-white"
                  : "text-slate-600 hover:bg-slate-200/70 dark:text-slate-300 dark:hover:bg-white/10"
              }`}
            >
              Needs Review / Low Confidence ({flaggedCount})
            </button>
            <button
              type="button"
              onClick={() => setFilterMode("photos")}
              aria-pressed={filterMode === "photos"}
              className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                filterMode === "photos"
                  ? "bg-sky-600 text-white"
                  : "text-slate-600 hover:bg-slate-200/70 dark:text-slate-300 dark:hover:bg-white/10"
              }`}
            >
              Real Photos ({realPhotosCount})
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {flaggedCount > 0 && (
              <span className="hidden text-[11px] font-medium text-slate-500 dark:text-slate-400 sm:inline">
                J / K: jump flagged
              </span>
            )}
            <button
              type="button"
              onClick={() => void handleRerollWeakScenes()}
              disabled={
                rerollingWeak ||
                flaggedCount === 0 ||
                isExportActive ||
                savingEdits
              }
              title={
                flaggedCount === 0
                  ? "No flagged or low-confidence scenes to re-roll"
                  : "Re-generate queries and re-search clips for flagged scenes"
              }
              className="glass-btn inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-semibold disabled:cursor-not-allowed disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${rerollingWeak ? "animate-spin" : ""}`}
              />
              <span>
                {rerollingWeak ? "Re-rolling..." : "Re-roll Weak Scenes"}
              </span>
            </button>
            <button
              type="button"
              onClick={() => void handleOpenExportBlueprint()}
              disabled={blueprintLoading}
              className="glass-btn inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-semibold disabled:opacity-50"
            >
              <FileText className="h-3.5 w-3.5" />
              <span>Export Blueprint</span>
            </button>
            <button
              type="button"
              onClick={handleOpenImportBlueprint}
              className="glass-btn inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-semibold"
            >
              <Upload className="h-3.5 w-3.5" />
              <span>Import Blueprint</span>
            </button>
          </div>
        </div>

        {displayedScenes.length === 0 ? (
          <div className="glass-card space-y-2 p-8 text-center text-sm text-slate-600 dark:text-slate-300">
            <p>
              {filterMode === "flagged"
                ? "All scenes have been reviewed!"
                : filterMode === "photos"
                  ? "No real photo scenes in this timeline."
                  : "No scenes in this timeline."}
            </p>
            {filterMode !== "all" && (
              <button
                type="button"
                onClick={() => setFilterMode("all")}
                className="text-xs font-semibold text-amber-700 underline dark:text-amber-300"
              >
                Show all scenes
              </button>
            )}
          </div>
        ) : (
          <>
            {visibleScenes.map((scene) => (
              <SceneCard
                key={scene.id}
                projectId={draft.project.id}
                scene={scene}
                isFocused={scene.id === focusedSceneId}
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
                  setFilterMode("flagged");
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

      {blueprintModalMode && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4 backdrop-blur-sm">
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="blueprint-modal-title"
            className="glass-card max-h-[90vh] w-full max-w-2xl space-y-4 overflow-y-auto p-6"
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <h2
                  id="blueprint-modal-title"
                  className="text-base font-bold text-slate-900 dark:text-white"
                >
                  {blueprintModalMode === "export"
                    ? "Export Scene Blueprint"
                    : "Import Scene Blueprint"}
                </h2>
                <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                  {blueprintModalMode === "export"
                    ? "Share paced scenes and timestamps with Gemini or Antigravity, then re-import updated queries."
                    : "Paste edited blueprint JSON or load a .json file to update queries and visual targets."}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setBlueprintModalMode(null)}
                aria-label="Close blueprint modal"
                className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-200/70 dark:text-slate-300 dark:hover:bg-white/10"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {blueprintError && (
              <p
                role="alert"
                className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-700 dark:text-rose-200"
              >
                {blueprintError}
              </p>
            )}

            {blueprintModalMode === "export" ? (
              blueprintLoading ? (
                <div className="py-8 text-center text-xs text-slate-500 dark:text-slate-400">
                  Loading scene blueprint...
                </div>
              ) : blueprintData ? (
                <div className="space-y-4">
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <label
                        htmlFor="blueprint-paste-prompt"
                        className="text-xs font-semibold text-slate-700 dark:text-slate-200"
                      >
                        Ready-to-Paste AI Prompt
                      </label>
                      <button
                        type="button"
                        onClick={() =>
                          void handleCopyBlueprintText(
                            blueprintData.paste_prompt,
                            "Blueprint prompt copied to clipboard.",
                          )
                        }
                        className="glass-btn inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-semibold"
                      >
                        <ClipboardCopy className="h-3 w-3" />
                        <span>Copy Prompt</span>
                      </button>
                    </div>
                    <textarea
                      id="blueprint-paste-prompt"
                      readOnly
                      rows={5}
                      value={blueprintData.paste_prompt}
                      className="glass-input w-full font-mono text-[11px]"
                    />
                  </div>

                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <label
                        htmlFor="blueprint-export-json"
                        className="text-xs font-semibold text-slate-700 dark:text-slate-200"
                      >
                        Blueprint JSON ({blueprintData.scenes.length} scenes)
                      </label>
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() =>
                            void handleCopyBlueprintText(
                              JSON.stringify(blueprintData, null, 2),
                              "Blueprint JSON copied to clipboard.",
                            )
                          }
                          className="glass-btn inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-semibold"
                        >
                          <ClipboardCopy className="h-3 w-3" />
                          <span>Copy JSON</span>
                        </button>
                        <button
                          type="button"
                          onClick={handleDownloadBlueprintJson}
                          className="primary-gradient-btn inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-semibold"
                        >
                          <Download className="h-3 w-3" />
                          <span>Download JSON</span>
                        </button>
                      </div>
                    </div>
                    <textarea
                      id="blueprint-export-json"
                      readOnly
                      rows={8}
                      value={JSON.stringify(blueprintData, null, 2)}
                      className="glass-input w-full font-mono text-[11px]"
                    />
                  </div>
                </div>
              ) : null
            ) : (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label
                    htmlFor="blueprint-import-json"
                    className="text-xs font-semibold text-slate-700 dark:text-slate-200"
                  >
                    Paste Blueprint JSON
                  </label>
                  <label className="glass-btn inline-flex cursor-pointer items-center gap-1.5 px-2.5 py-1 text-[11px] font-semibold">
                    <Upload className="h-3 w-3" />
                    <span>Load .json file</span>
                    <input
                      type="file"
                      accept=".json,application/json"
                      onChange={handleBlueprintFileChange}
                      className="hidden"
                    />
                  </label>
                </div>

                <textarea
                  id="blueprint-import-json"
                  rows={9}
                  value={blueprintImportText}
                  onChange={(e) => {
                    setBlueprintImportText(e.target.value);
                    setBlueprintError(null);
                  }}
                  placeholder='{"story_theme": "...", "scenes": [{"scene_id": "scene_0001", "primary_query": "..."}]}'
                  className="glass-input w-full font-mono text-[11px]"
                />

                <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-700 dark:text-slate-200">
                  <input
                    type="checkbox"
                    checked={blueprintRerollAfterImport}
                    onChange={(e) =>
                      setBlueprintRerollAfterImport(e.target.checked)
                    }
                    className="h-4 w-4 rounded border-slate-300 text-amber-600 focus:ring-amber-500"
                  />
                  <span>Re-search clips after import</span>
                </label>

                <div className="flex justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => setBlueprintModalMode(null)}
                    className="glass-btn px-4 py-2 text-xs font-semibold"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    disabled={blueprintApplying || !blueprintImportText.trim()}
                    onClick={() => void handleApplyBlueprintImport()}
                    className="primary-gradient-btn px-4 py-2 text-xs font-semibold disabled:opacity-50"
                  >
                    {blueprintApplying ? "Applying..." : "Apply Blueprint"}
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
