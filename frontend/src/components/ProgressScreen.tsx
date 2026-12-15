import { useEffect, useState } from "react";
import { getJob, getTimeline } from "../api/client";
import type { JobStatus, StepState, Timeline } from "../types/contract";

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

  useEffect(() => {
    setJob(initialJob);
    setTimeline(null);
    setPollError(null);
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
                  : ""}
              </p>
            </div>
            <div className="flex items-center gap-2">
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
                    <div className="flex items-center gap-2">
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
                        Selected:{" "}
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
