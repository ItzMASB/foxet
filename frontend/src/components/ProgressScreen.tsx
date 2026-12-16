import { useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Circle,
  Loader2,
} from "lucide-react";
import { getJob, getTimeline } from "../api/client";
import { useSmoothEta } from "../hooks/useSmoothEta";
import type {
  JobStatus,
  PipelineStepName,
  Timeline,
} from "../types/contract";
import { formatDurationShort } from "../utils/format";

interface ProgressScreenProps {
  initialJob: JobStatus;
  onComplete: (timeline: Timeline) => void;
  onBackToCreate: () => void;
}

const FRIENDLY_STEP_LABELS: Record<PipelineStepName, string> = {
  transcribing: "Listening to your audio",
  pacing: "Pacing your scenes",
  understanding: "Understanding your script",
  searching: "Finding & checking clips",
  assembling: "Building your timeline",
};

const STEP_ORDER: PipelineStepName[] = [
  "transcribing",
  "pacing",
  "understanding",
  "searching",
  "assembling",
];

export function ProgressScreen({
  initialJob,
  onComplete,
  onBackToCreate,
}: ProgressScreenProps) {
  const [job, setJob] = useState<JobStatus>(initialJob);
  const [pollError, setPollError] = useState<string | null>(null);
  const [showDetails, setShowDetails] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [etaReceivedAt, setEtaReceivedAt] = useState<number | null>(() =>
    initialJob.eta_seconds !== undefined && initialJob.eta_seconds !== null
      ? Date.now()
      : null,
  );

  useEffect(() => {
    setJob(initialJob);
    setPollError(null);
    setElapsedSec(0);
    setEtaReceivedAt(
      initialJob.eta_seconds !== undefined && initialJob.eta_seconds !== null
        ? Date.now()
        : null,
    );
  }, [initialJob]);

  useEffect(() => {
    if (job.status === "completed" || job.status === "failed") {
      return;
    }
    const startMs = Date.parse(job.created_at) || Date.now();
    const tick = () => {
      setElapsedSec(Math.max(0, Math.floor((Date.now() - startMs) / 1000)));
    };
    tick();
    const timer = window.setInterval(tick, 1000);
    return () => window.clearInterval(timer);
  }, [job.created_at, job.status]);

  useEffect(() => {
    if (job.status === "completed" || job.status === "failed") {
      return;
    }

    let cancelled = false;
    const poll = async () => {
      try {
        const latest = await getJob(job.job_id);
        if (!cancelled) {
          setEtaReceivedAt(
            latest.eta_seconds !== undefined && latest.eta_seconds !== null
              ? Date.now()
              : null,
          );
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

    const timer = window.setInterval(poll, 700);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [job.job_id, job.status]);

  useEffect(() => {
    if (!job.timeline_ready) {
      return;
    }
    let cancelled = false;
    getTimeline(job.project_id)
      .then((timeline) => {
        if (!cancelled) {
          onComplete(timeline);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setPollError(
            err instanceof Error ? err.message : "Failed to load timeline.json"
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, [job.timeline_ready, job.project_id, onComplete]);

  const activeIdx = job.current_step
    ? Math.max(0, STEP_ORDER.indexOf(job.current_step))
    : job.status === "completed"
      ? STEP_ORDER.length - 1
      : 0;
  const stepNumber = activeIdx + 1;
  const activeStepTitle = job.current_step
    ? FRIENDLY_STEP_LABELS[job.current_step]
    : job.status === "completed"
      ? "Timeline ready"
      : FRIENDLY_STEP_LABELS.transcribing;

  const isJobActive = job.status === "queued" || job.status === "running";
  const smoothEta = useSmoothEta(
    job.eta_seconds ?? null,
    etaReceivedAt,
    isJobActive,
  );

  return (
    <div className="mx-auto flex max-w-2xl flex-col items-center py-6">
      <div className="glass-card w-full space-y-6 p-7">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1.5">
            <span className="inline-flex rounded-full bg-amber-500/15 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-amber-700 dark:text-amber-300">
              STEP {stepNumber} OF {STEP_ORDER.length}
            </span>
            <h2 className="text-xl font-bold text-slate-900 dark:text-white">
              {activeStepTitle}
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {job.project_name} · {job.audio_filename}
            </p>
          </div>

          <div className="text-right">
            <div className="font-mono text-3xl font-bold text-slate-900 dark:text-white">
              {job.progress_percent}%
            </div>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              Elapsed {formatDurationShort(elapsedSec)}
              {isJobActive
                ? smoothEta === null
                  ? " · Estimating..."
                  : ` · ~${formatDurationShort(smoothEta)} left`
                : ""}
            </p>
          </div>
        </div>

        <div className="space-y-2">
          <div className="h-3 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
            <div
              className={`h-full rounded-full transition-all duration-300 ${
                job.status === "failed"
                  ? "bg-rose-500"
                  : "bg-gradient-to-r from-amber-500 to-rose-500"
              }`}
              style={{ width: `${job.progress_percent}%` }}
            />
          </div>
          <p className="text-xs font-medium text-slate-600 dark:text-slate-300">
            {job.message}
          </p>
        </div>

        <ul className="space-y-2.5">
          {job.steps.map((step) => {
            const friendlyLabel = FRIENDLY_STEP_LABELS[step.name] ?? step.label;
            return (
              <li
                key={step.name}
                className={`glass-panel flex items-center justify-between gap-3 px-4 py-3 ${
                  step.status === "in_progress"
                    ? "ring-1 ring-amber-500/40"
                    : ""
                }`}
              >
                <div className="flex items-center gap-3">
                  {step.status === "completed" ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-500" />
                  ) : step.status === "in_progress" ? (
                    <Loader2 className="h-4 w-4 shrink-0 animate-spin text-amber-500" />
                  ) : step.status === "failed" ? (
                    <AlertCircle className="h-4 w-4 shrink-0 text-rose-500" />
                  ) : (
                    <Circle className="h-4 w-4 shrink-0 text-slate-400 dark:text-slate-600" />
                  )}
                  <div>
                    <p
                      className={`text-sm font-medium ${
                        step.status === "pending"
                          ? "text-slate-500 dark:text-slate-400"
                          : "text-slate-900 dark:text-white"
                      }`}
                    >
                      {friendlyLabel}
                    </p>
                    {step.message && (
                      <p className="text-[11px] text-slate-500 dark:text-slate-400">
                        {step.message}
                      </p>
                    )}
                  </div>
                </div>
                <span className="text-[11px] font-medium capitalize text-slate-500 dark:text-slate-400">
                  {step.status.replace("_", " ")}
                </span>
              </li>
            );
          })}
        </ul>

        {(job.error || pollError) && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5 text-xs text-rose-700 dark:text-rose-200"
          >
            <span>{job.error || pollError}</span>
            <button
              type="button"
              onClick={onBackToCreate}
              className="rounded-lg bg-rose-500 px-3 py-1 font-semibold text-white hover:bg-rose-400"
            >
              Back to Create
            </button>
          </div>
        )}

        <div className="border-t border-slate-200/80 pt-3 dark:border-white/10">
          <button
            type="button"
            onClick={() => setShowDetails((prev) => !prev)}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white"
          >
            {showDetails ? (
              <ChevronUp className="h-3.5 w-3.5" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5" />
            )}
            <span>{showDetails ? "Hide details" : "Show details"}</span>
            {job.warnings.length > 0 && (
              <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold text-amber-700 dark:text-amber-300">
                {job.warnings.length} warning{job.warnings.length > 1 ? "s" : ""}
              </span>
            )}
          </button>

          {showDetails && (
            <div className="glass-panel mt-3 space-y-2 p-3.5 text-xs text-slate-600 dark:text-slate-300">
              <p>
                Job ID: <span className="font-mono">{job.job_id}</span> ·
                Settings: {job.settings.format} / {job.settings.pace} /{" "}
                {job.settings.hook}
              </p>
              {job.warnings.length > 0 ? (
                <div className="space-y-1 text-amber-700 dark:text-amber-300">
                  {job.warnings.map((w, idx) => (
                    <p key={idx}>• {w}</p>
                  ))}
                </div>
              ) : (
                <p className="text-slate-500 dark:text-slate-400">
                  No pipeline warnings reported.
                </p>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
