import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ProgressScreen } from "../components/ProgressScreen";
import type { JobStatus, Timeline } from "../types/contract";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("ProgressScreen polling and Editor transition", () => {
  it("polls job progress, renders STEP X OF 5 and friendly checklist, and transitions to Editor on completion", async () => {
    const baseJob: JobStatus = {
      job_id: "job_prog_1",
      project_id: "proj_prog_1",
      project_name: "Progress Demo",
      status: "running",
      current_step: "pacing",
      progress_percent: 35,
      message: "Grouping words into scenes...",
      steps: [
        {
          name: "transcribing",
          label: "Transcribe",
          status: "completed",
          message: "Transcribed 12 words",
          started_at: "2026-12-15T18:00:00Z",
          completed_at: "2026-12-15T18:00:01Z",
        },
        {
          name: "pacing",
          label: "Pace",
          status: "in_progress",
          message: "Building contiguous cuts",
          started_at: "2026-12-15T18:00:01Z",
          completed_at: null,
        },
        { name: "understanding", label: "Understand", status: "pending", message: null, started_at: null, completed_at: null },
        { name: "searching", label: "Search", status: "pending", message: null, started_at: null, completed_at: null },
        { name: "assembling", label: "Assemble", status: "pending", message: null, started_at: null, completed_at: null },
      ],
      settings: { format: "16:9", pace: "balanced", hook: "punchy_30s" },
      audio_filename: "voice.wav",
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      completed_at: null,
      error: null,
      warnings: ["Gemini key not set; using local keyword extraction."],
      timeline_ready: false,
      timeline_url: null,
    };

    const completedJob: JobStatus = {
      ...baseJob,
      status: "completed",
      current_step: null,
      progress_percent: 100,
      message: "Timeline ready",
      steps: baseJob.steps.map((s) => ({ ...s, status: "completed" as const })),
      timeline_ready: true,
      timeline_url: "/api/projects/proj_prog_1/timeline",
    };

    const completedTimeline: Timeline = {
      schema_version: "1.2.0",
      project: {
        id: "proj_prog_1",
        name: "Progress Demo",
        created_at: "2026-12-15T18:00:00Z",
        updated_at: "2026-12-15T18:00:05Z",
        audio: { filename: "voice.wav", path: "source.wav", duration_sec: 4.0, language: "en" },
        full_transcript: "Hello world.",
      },
      settings: { format: "16:9", pace: "balanced", hook: "punchy_30s" },
      scenes: [],
      metadata: {
        job_id: "job_prog_1",
        whisper_model: "base",
        story_engine: "local_fallback",
        gemini_model: null,
        visual_scoring_mode: "lite",
        providers_queried: [],
        warnings: [],
      },
    };

    let pollCount = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/api/jobs/job_prog_1") {
        pollCount += 1;
        return jsonResponse(pollCount >= 1 ? completedJob : baseJob);
      }
      if (url === "/api/projects/proj_prog_1/timeline") {
        return jsonResponse(completedTimeline);
      }
      throw new Error(`Unexpected fetch ${url}`);
    });

    const onComplete = vi.fn();
    const user = userEvent.setup();
    render(
      <ProgressScreen
        initialJob={baseJob}
        onComplete={onComplete}
        onBackToCreate={vi.fn()}
      />
    );

    expect(screen.getByText("STEP 2 OF 5")).toBeInTheDocument();
    expect(screen.getByText("35%")).toBeInTheDocument();
    expect(screen.getByText("Listening to your audio")).toBeInTheDocument();
    expect(screen.getByText("Finding & checking clips")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Show details/i }));
    expect(screen.getByText(/Gemini key not set/i)).toBeInTheDocument();

    await waitFor(
      () => expect(onComplete).toHaveBeenCalledWith(completedTimeline),
      { timeout: 3000 }
    );
  });
});
