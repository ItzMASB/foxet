import { useEffect, useState } from "react";
import {
  buildExportZip,
  cancelExport,
  getExportStatus,
  getJob,
  getTimeline,
  startExport,
} from "../api/client";
import type {
  ExportStatus,
  JobStatus,
  ResolutionPreset,
  StepState,
  Timeline,
} from "../types/contract";

interface ProgressScreenProps {
  initialJob: JobStatus;
  onReset: () => void;
}

function stepBadgeClass(state: StepState): string {
  switch (state) {
    case "completed":
      return "bg-emerald-500/15 text-emerald-300 border-emerald-500/40";
    case "in_progress":
      return "bg-amber-500/15 text-amber-300 border-amber-500/40";
    case "failed":
      return "bg-rose-500/15 text-rose-300 border-rose-500/40";
    default:
      return "bg-slate-800 text-slate-400 border-slate-700";
  }
}

export function ProgressScreen({ initialJob, onReset }: ProgressScreenProps) {
  const [job, setJob] = useState<JobStatus>(initialJob);
  const [timeline, setTimeline] = useState<Timeline | null>(null);
  const [pollError, setPollError] = useState<string | null>(null);
  const [showRawJson, setShowRawJson] = useState(false);

  const [resolutionPreset, setResolutionPreset] =
    useState<ResolutionPreset>("1080p");
  const [exportStatus, setExportStatus] = useState<ExportStatus | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);
  const [startingExport, setStartingExport] = useState(false);
  const [buildingZip, setBuildingZip] = useState(false);

  useEffect(() => {
    setJob(initialJob);
    setTimeline(null);
    setPollError(null);
    setExportStatus(null);
    setExportError(null);
  }, [initialJob]);

  useEffect(() => {
    if (job.status === "completed" || job.status === "failed") {
      return;
    }

    let cancelled = false;
    const poll = async () => {
      try {
        const latest = await getJob(job.job_id);
        if (!cancelled) {
          setJob(latest);
          setPollError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setPollError(
            err instanceof Error ? err.message : "Failed to poll job status"
          );
        }
      }
    };

    const timer = window.setInterval(poll, 750);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [job.job_id, job.status]);

  useEffect(() => {
    if (!job.timeline_ready || timeline !== null) {
      return;
    }
    let cancelled = false;
    getTimeline(job.project_id)
      .then((data) => {
        if (!cancelled) {
          setTimeline(data);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setPollError(
            err instanceof Error ? err.message : "Failed to fetch timeline.json"
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, [job.timeline_ready, job.project_id, timeline]);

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
    const pollExport = async () => {
      try {
        const latest = await getExportStatus(exportStatus.export_id);
        if (!cancelled) {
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

    const timer = window.setInterval(pollExport, 600);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [exportStatus]);

  const handleDownloadJson = () => {
    if (!timeline) {
      return;
    }
    const blob = new Blob([JSON.stringify(timeline, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${timeline.project.name || timeline.project.id}.timeline.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleStartExport = async () => {
    if (!timeline) {
      return;
    }
    setStartingExport(true);
    setExportError(null);
    try {
      const started = await startExport(timeline.project.id, {
        resolution_preset: resolutionPreset,
        fps: 30,
      });
      setExportStatus(started);
    } catch (err) {
      setExportError(
        err instanceof Error ? err.message : "Failed to start export"
      );
    } finally {
      setStartingExport(false);
    }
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
      const zipRes = await buildExportZip(exportStatus.export_id);
      setExportStatus((prev) =>
        prev
          ? { ...prev, zip_ready: zipRes.zip_ready, zip_path: zipRes.zip_path }
          : prev
      );
    } catch (err) {
      setExportError(
        err instanceof Error ? err.message : "Failed to build ZIP archive"
      );
    } finally {
      setBuildingZip(false);
    }
  };

  const isExportActive =
    exportStatus?.status === "queued" || exportStatus?.status === "running";

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-xl">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2.5">
              <h2 className="text-lg font-semibold text-white">
                {job.project_name}
              </h2>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-xs font-medium capitalize ${
                  job.status === "completed"
                    ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                    : job.status === "failed"
                      ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
                      : "border-amber-500/40 bg-amber-500/15 text-amber-300"
                }`}
              >
                {job.status}
              </span>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Job <span className="font-mono">{job.job_id}</span> ·{" "}
              {job.audio_filename} · {job.settings.format} · {job.settings.pace}{" "}
              · {job.settings.hook}
            </p>
          </div>
          <button
            type="button"
            onClick={onReset}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-1.5 text-sm font-medium text-slate-200 hover:bg-slate-700"
          >
            New Timeline
          </button>
        </div>

        <div className="mt-5">
          <div className="mb-1.5 flex items-center justify-between text-xs text-slate-300">
            <span>{job.message}</span>
            <span className="font-mono">{job.progress_percent}%</span>
          </div>
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className={`h-full transition-all duration-300 ${
                job.status === "failed" ? "bg-rose-500" : "bg-amber-400"
              }`}
              style={{ width: `${job.progress_percent}%` }}
            />
          </div>
        </div>

        <div className="mt-5 space-y-2.5">
          {job.steps.map((step) => (
            <div
              key={step.name}
              className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-4 py-2.5"
            >
              <div>
                <p className="text-sm font-medium text-slate-200">
                  {step.label}
                </p>
                {step.message && (
                  <p className="text-xs text-slate-400">{step.message}</p>
                )}
              </div>
              <span
                className={`rounded-md border px-2 py-0.5 text-xs font-medium capitalize ${stepBadgeClass(
                  step.status
                )}`}
              >
                {step.status.replace("_", " ")}
              </span>
            </div>
          ))}
        </div>

        {job.error && (
          <div className="mt-4 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
            {job.error}
          </div>
        )}

        {pollError && (
          <div className="mt-4 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
            {pollError}
          </div>
        )}

        {job.warnings.length > 0 && (
          <div className="mt-4 space-y-1 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200">
            <p className="font-semibold">Pipeline Warnings</p>
            {job.warnings.map((warning, idx) => (
              <p key={idx}>• {warning}</p>
            ))}
          </div>
        )}
      </div>

      {timeline && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-xl">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
            <div>
              <h3 className="text-base font-semibold text-white">
                timeline.json Ready ({timeline.scenes.length} Scenes)
              </h3>
              <p className="mt-0.5 text-xs text-slate-400">
                Schema v{timeline.schema_version} · Duration{" "}
                {timeline.project.audio.duration_sec.toFixed(2)}s · Story
                engine: {timeline.metadata.story_engine}
                {timeline.metadata.gemini_model
                  ? ` (${timeline.metadata.gemini_model})`
                  : ""}{" "}
                · Visual mode: {timeline.metadata.visual_scoring_mode}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Export resolution"
                value={resolutionPreset}
                onChange={(e) =>
                  setResolutionPreset(e.target.value as ResolutionPreset)
                }
                disabled={isExportActive}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-amber-400 focus:outline-none"
              >
                <option value="1080p">1080p</option>
                <option value="720p">720p</option>
                <option value="360p">360p</option>
              </select>
              <button
                type="button"
                onClick={handleStartExport}
                disabled={startingExport || isExportActive}
                className="rounded-lg border border-emerald-500/50 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-50"
              >
                {startingExport
                  ? "Starting Export..."
                  : isExportActive
                    ? "Exporting..."
                    : "Export Editor Folder"}
              </button>
              <button
                type="button"
                onClick={() => setShowRawJson((prev) => !prev)}
                className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
              >
                {showRawJson ? "Scene Cards" : "Inspect JSON"}
              </button>
              <button
                type="button"
                onClick={handleDownloadJson}
                className="rounded-lg bg-amber-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-amber-400"
              >
                Download timeline.json
              </button>
            </div>
          </div>

          {exportError && (
            <div className="mt-4 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
              {exportError}
            </div>
          )}

          {exportStatus && (
            <div className="mt-4 space-y-3 rounded-xl border border-slate-800 bg-slate-950/70 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs text-slate-300">
                  <span className="font-semibold text-white">
                    Export {exportStatus.export_id}
                  </span>{" "}
                  · <span className="capitalize">{exportStatus.status}</span> ·{" "}
                  {exportStatus.completed_clips}/{exportStatus.total_clips}{" "}
                  clips
                  {exportStatus.active_encoder
                    ? ` · Encoder: ${exportStatus.active_encoder}`
                    : ""}
                  {exportStatus.eta_sec !== null && isExportActive
                    ? ` · ETA ${exportStatus.eta_sec.toFixed(1)}s`
                    : ""}
                </div>
                <div className="flex items-center gap-2">
                  {isExportActive && (
                    <button
                      type="button"
                      onClick={handleCancelExport}
                      className="rounded-lg border border-rose-500/50 px-2.5 py-1 text-xs font-medium text-rose-200 hover:bg-rose-500/20"
                    >
                      Cancel Export
                    </button>
                  )}
                  {exportStatus.status === "completed" && (
                    <button
                      type="button"
                      onClick={handleBuildZip}
                      disabled={buildingZip}
                      className="rounded-lg border border-amber-400/50 bg-amber-500/15 px-2.5 py-1 text-xs font-medium text-amber-200 hover:bg-amber-500/25 disabled:opacity-50"
                    >
                      {buildingZip
                        ? "Building ZIP..."
                        : exportStatus.zip_ready
                          ? "Rebuild ZIP"
                          : "Build ZIP"}
                    </button>
                  )}
                </div>
              </div>

              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full transition-all duration-300 ${
                    exportStatus.status === "failed"
                      ? "bg-rose-500"
                      : "bg-emerald-400"
                  }`}
                  style={{ width: `${exportStatus.progress_percent}%` }}
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                <span>Output folder: {exportStatus.output_dir}</span>
                {exportStatus.black_filler_count > 0 && (
                  <span className="text-amber-300">
                    Black filler fallbacks: {exportStatus.black_filler_count}
                  </span>
                )}
              </div>

              {exportStatus.zip_ready && exportStatus.zip_path && (
                <p className="font-mono text-[11px] text-emerald-300">
                  ZIP ready: {exportStatus.zip_path}
                </p>
              )}

              {exportStatus.error && (
                <p className="text-xs text-rose-300">{exportStatus.error}</p>
              )}
            </div>
          )}

          {showRawJson ? (
            <pre className="mt-4 max-h-[480px] overflow-auto rounded-xl border border-slate-800 bg-slate-950 p-4 font-mono text-xs text-slate-300">
              {JSON.stringify(timeline, null, 2)}
            </pre>
          ) : (
            <div className="mt-4 space-y-3">
              {timeline.scenes.map((scene) => (
                <div
                  key={scene.id}
                  className="rounded-xl border border-slate-800 bg-slate-950/70 p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-xs font-semibold text-amber-300">
                        {scene.id}
                      </span>
                      <span className="font-mono text-xs text-slate-400">
                        {scene.start_sec.toFixed(2)}s –{" "}
                        {scene.end_sec.toFixed(2)}s ({scene.duration_sec.toFixed(2)}s)
                      </span>
                      {scene.is_hook && (
                        <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[11px] font-medium text-amber-200">
                          Hook
                        </span>
                      )}
                      {(scene.prefers_real_photo ||
                        scene.selected_clip?.media_type === "image") && (
                        <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-[11px] font-medium text-sky-200">
                          Real Photo
                        </span>
                      )}
                      {scene.needs_review && (
                        <span className="rounded bg-rose-500/20 px-1.5 py-0.5 text-[11px] font-medium text-rose-200">
                          Needs Review
                        </span>
                      )}
                    </div>
                    <span className="text-xs text-slate-400">
                      Query ({scene.visual_query_source}):{" "}
                      <span className="text-slate-200">{scene.visual_query}</span>
                    </span>
                  </div>

                  <p className="mt-2 text-sm text-slate-100">
                    &ldquo;{scene.spoken_line}&rdquo;
                  </p>

                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2.5 text-xs text-slate-400">
                    {scene.selected_clip ? (
                      <span>
                        Selected ({scene.selected_clip.media_type}):{" "}
                        <a
                          href={scene.selected_clip.attribution.source_url}
                          target="_blank"
                          rel="noreferrer"
                          className="text-amber-300 underline hover:text-amber-200"
                        >
                          {scene.selected_clip.id}
                        </a>{" "}
                        · Score{" "}
                        {scene.match_score !== null
                          ? scene.match_score.toFixed(2)
                          : "—"}
                      </span>
                    ) : (
                      <span className="text-rose-300">
                        No clip selected (configure Pexels/Pixabay keys or
                        review manually)
                      </span>
                    )}
                    <span>{scene.alternates.length} alternate clips saved</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
