import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import type {
  FFmpegHealthReport,
  JobStatus,
  ProjectSummary,
  SettingsResponse,
  Timeline,
} from "../types/contract";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const DEFAULT_SETTINGS: SettingsResponse = {
  keys: {
    coverr: { configured: true, masked: "••••••••1234" },
    pixabay: { configured: false, masked: null },
    smithsonian: { configured: false, masked: null },
    europeana: { configured: false, masked: null },
    gemini: { configured: false, masked: null },
  },
  gemini_model: "gemini-3.5-flash-lite",
  gemini_model_override: null,
  default_gemini_model: "gemini-3.5-flash-lite",
  available_gemini_models: ["gemini-3.5-flash-lite", "gemini-4-hydrogen"],
  visual_scoring_mode: "lite",
  visual_scoring_mode_override: null,
  default_visual_scoring_mode: "lite",
};

const SAFE_MODE_FFMPEG: FFmpegHealthReport = {
  available: true,
  ffmpeg_path: "/usr/bin/ffmpeg",
  ffprobe_path: "/usr/bin/ffprobe",
  version: "ffmpeg version 6.1.1",
  safe_single_thread: true,
  available_h264_encoders: ["libx264"],
  diagnostics: "Multi-threaded probe failed; running in -threads 1 safe mode.",
  checked_at: "2026-12-15T18:00:00Z",
};

const HEALTHY_FFMPEG: FFmpegHealthReport = {
  ...SAFE_MODE_FFMPEG,
  safe_single_thread: false,
  diagnostics: "FFmpeg probe succeeded (libx264).",
};

const SAMPLE_RECENT: ProjectSummary = {
  id: "proj_recent_1",
  name: "Previous Demo",
  created_at: "2026-12-15T17:00:00Z",
  updated_at: "2026-12-15T17:00:00Z",
  duration_sec: 4.5,
  scene_count: 1,
  real_photo_count: 0,
  needs_review_count: 0,
  format: "16:9",
  latest_export_id: "exp_1",
  latest_export_status: "completed",
  export_count: 1,
  disk_size_bytes: 102400,
};

const SAMPLE_TIMELINE: Timeline = {
  schema_version: "1.2.0",
  project: {
    id: "proj_recent_1",
    name: "Previous Demo",
    created_at: "2026-12-15T17:00:00Z",
    updated_at: "2026-12-15T17:00:00Z",
    audio: {
      filename: "demo.wav",
      path: "source.wav",
      duration_sec: 4.5,
      language: "en",
    },
    full_transcript: "City traffic moves steadily.",
  },
  settings: { format: "16:9", pace: "balanced", hook: "punchy_30s" },
  scenes: [
    {
      id: "scene_001",
      index: 0,
      start_sec: 0,
      end_sec: 4.5,
      duration_sec: 4.5,
      is_hook: true,
      spoken_line: "City traffic moves steadily.",
      words: [],
      visual_query: "city traffic",
      visual_query_source: "fallback",
      visual_keywords: ["city", "traffic"],
      prefers_real_photo: false,
      entity_focus: null,
      selected_clip: null,
      alternates: [],
      match_score: null,
      source_attribution: null,
      needs_review: false,
    },
  ],
  metadata: {
    job_id: "job_1",
    whisper_model: "base",
    story_engine: "local_fallback",
    gemini_model: null,
    visual_scoring_mode: "lite",
    providers_queried: [],
    warnings: [],
  },
};

describe("CreateScreen and Light/Dark theme persistence", () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.classList.add("dark");
    vi.restoreAllMocks();
  });

  it("toggles Light/Dark theme and persists choice in localStorage", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/api/settings") return jsonResponse(DEFAULT_SETTINGS);
      if (url.startsWith("/api/system/ffmpeg")) return jsonResponse(HEALTHY_FFMPEG);
      if (url === "/api/projects") return jsonResponse({ projects: [] });
      throw new Error(`Unexpected fetch ${url}`);
    });

    const user = userEvent.setup();
    render(<App />);

    expect(document.documentElement.classList.contains("dark")).toBe(true);
    await user.click(screen.getByRole("button", { name: "Light" }));

    expect(document.documentElement.classList.contains("dark")).toBe(false);
    expect(window.localStorage.getItem("foxet_theme")).toBe("light");

    await user.click(screen.getByRole("button", { name: "Dark" }));
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(window.localStorage.getItem("foxet_theme")).toBe("dark");
  });

  it("displays FFmpeg banner, rechecks health, submits Create form, and reopens Recent Projects", async () => {
    let rechecked = false;
    let submittedForm: FormData | null = null;

    const queuedJob: JobStatus = {
      job_id: "job_new_99",
      project_id: "proj_new_99",
      project_name: "My Launch Voiceover",
      status: "running",
      current_step: "transcribing",
      progress_percent: 15,
      message: "Transcribing voiceover locally...",
      steps: [
        {
          name: "transcribing",
          label: "Transcribe",
          status: "in_progress",
          message: "Running faster-whisper",
          started_at: "2026-12-15T18:01:00Z",
          completed_at: null,
        },
        { name: "pacing", label: "Pace", status: "pending", message: null, started_at: null, completed_at: null },
        { name: "understanding", label: "Understand", status: "pending", message: null, started_at: null, completed_at: null },
        { name: "searching", label: "Search", status: "pending", message: null, started_at: null, completed_at: null },
        { name: "assembling", label: "Assemble", status: "pending", message: null, started_at: null, completed_at: null },
      ],
      settings: { format: "9:16", pace: "dynamic", hook: "normal" },
      audio_filename: "launch.mp3",
      created_at: "2026-12-15T18:01:00Z",
      updated_at: "2026-12-15T18:01:00Z",
      completed_at: null,
      error: null,
      warnings: [],
      timeline_ready: false,
      timeline_url: null,
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/api/settings") return jsonResponse(DEFAULT_SETTINGS);
      if (url === "/api/system/ffmpeg") return jsonResponse(SAFE_MODE_FFMPEG);
      if (url === "/api/system/ffmpeg?recheck=true") {
        rechecked = true;
        return jsonResponse(HEALTHY_FFMPEG);
      }
      if (url === "/api/projects") return jsonResponse({ projects: [SAMPLE_RECENT] });
      if (url === "/api/projects/proj_recent_1/timeline") return jsonResponse(SAMPLE_TIMELINE);
      if (url === "/api/jobs" && init?.method === "POST") {
        submittedForm = init.body as FormData;
        return jsonResponse({ job: queuedJob }, 202);
      }
      if (url === "/api/jobs/job_new_99") return jsonResponse(queuedJob);
      throw new Error(`Unexpected fetch ${url}`);
    });

    const user = userEvent.setup();
    render(<App />);

    // Conditional FFmpeg safe-mode banner renders and Check again clears it on healthy response.
    expect(await screen.findByText(/FFmpeg running in single-threaded safe mode/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Check again/i }));
    await waitFor(() => expect(rechecked).toBe(true));
    await waitFor(() =>
      expect(screen.queryByText(/FFmpeg running in single-threaded safe mode/i)).not.toBeInTheDocument()
    );

    // Recent projects strip can reopen a past project directly into Editor.
    expect(screen.getByText("Previous Demo")).toBeInTheDocument();
    await user.click(screen.getByText("Previous Demo"));
    expect(await screen.findByText("Your video is ready")).toBeInTheDocument();

    // Navigate back to Create and submit a new job with custom Format/Pace/Hook toggles.
    await user.click(screen.getByRole("button", { name: "Create" }));
    await user.click(screen.getByRole("button", { name: "9:16 (Shorts)" }));
    await user.click(screen.getByRole("button", { name: "Dynamic" }));
    await user.click(screen.getByRole("button", { name: "Normal" }));

    const fileInput = screen.getByLabelText("Audio file input");
    const audioFile = new File(["ID3mp3data"], "launch.mp3", { type: "audio/mpeg" });
    await user.upload(fileInput, audioFile);

    const nameInput = screen.getByLabelText("Project Name");
    await user.clear(nameInput);
    await user.type(nameInput, "My Launch Voiceover");

    await user.click(screen.getByRole("button", { name: "Generate Project" }));

    await waitFor(() => expect(submittedForm).not.toBeNull());
    expect(submittedForm!.get("format")).toBe("9:16");
    expect(submittedForm!.get("pace")).toBe("dynamic");
    expect(submittedForm!.get("hook")).toBe("normal");
    expect(submittedForm!.get("project_name")).toBe("My Launch Voiceover");
    expect(await screen.findByText("STEP 1 OF 5")).toBeInTheDocument();
  });
});
