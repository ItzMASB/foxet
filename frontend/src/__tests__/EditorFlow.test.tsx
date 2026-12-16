import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { EditorScreen } from "../components/EditorScreen";
import type { ExportStatus, MediaClip, Timeline } from "../types/contract";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeClip(
  provider: "coverr" | "pixabay" | "wikimedia",
  id: string,
  score: number,
  mediaType: "video" | "image" = "video"
): MediaClip {
  const isImage = mediaType === "image";
  return {
    id: `${provider}:${id}`,
    provider,
    provider_id: id,
    media_type: mediaType,
    title: `Sample ${id}`,
    video_url: isImage ? null : `https://cdn.example.com/${id}.mp4`,
    image_url: isImage ? `https://cdn.example.com/${id}.jpg` : null,
    preview_url: isImage ? `https://cdn.example.com/${id}.jpg` : `https://cdn.example.com/${id}_sm.mp4`,
    thumbnail_url: `https://cdn.example.com/${id}_thumb.jpg`,
    duration_sec: isImage ? null : 12.0,
    trim_start_sec: 0.0,
    width: 1920,
    height: 1080,
    aspect_ratio: 1.7778,
    match_score: score,
    visual_score: null,
    attribution: {
      provider,
      creator_name: `Creator ${id}`,
      creator_url: null,
      source_url: `https://example.com/item/${id}`,
      license: provider === "coverr" ? "Coverr License" : "CC-BY 4.0",
    },
  };
}

function makeTimeline(): Timeline {
  const primary = makeClip("coverr", "101", 0.72, "video");
  const alt = makeClip("pixabay", "202", 0.91, "video");
  const photo = makeClip("wikimedia", "303", 0.89, "image");
  return {
    schema_version: "1.2.0",
    project: {
      id: "proj_ed_1",
      name: "Editor Demo",
      created_at: "2026-12-15T18:00:00Z",
      updated_at: "2026-12-15T18:00:00Z",
      audio: { filename: "narration.wav", path: "source.wav", duration_sec: 4.0, language: "en" },
      full_transcript: "First scene narration. Second scene Apollo photo.",
    },
    settings: { format: "16:9", pace: "balanced", hook: "punchy_30s" },
    scenes: [
      {
        id: "scene_001",
        index: 0,
        start_sec: 0.0,
        end_sec: 2.0,
        duration_sec: 2.0,
        is_hook: true,
        spoken_line: "First scene narration.",
        words: [],
        visual_query: "first scene",
        visual_query_source: "gemini",
        visual_keywords: ["first", "scene"],
        prefers_real_photo: false,
        entity_focus: null,
        selected_clip: primary,
        alternates: [alt],
        match_score: primary.match_score,
        source_attribution: primary.attribution,
        needs_review: true,
      },
      {
        id: "scene_002",
        index: 1,
        start_sec: 2.0,
        end_sec: 4.0,
        duration_sec: 2.0,
        is_hook: true,
        spoken_line: "Second scene Apollo photo.",
        words: [],
        visual_query: "Apollo 11",
        visual_query_source: "fallback",
        visual_keywords: ["apollo"],
        prefers_real_photo: true,
        entity_focus: "Apollo",
        selected_clip: photo,
        alternates: [],
        match_score: photo.match_score,
        source_attribution: photo.attribution,
        needs_review: false,
      },
    ],
    metadata: {
      job_id: "job_ed_1",
      whisper_model: "base",
      story_theme: "spaceflight history",
      story_engine: "gemini",
      gemini_model: "gemini-3.5-flash-lite",
      visual_scoring_mode: "lite",
      providers_queried: ["coverr", "pixabay", "wikimedia"],
      warnings: [],
    },
  };
}

describe("EditorScreen swap, auto-save before Export, cancel, and Build ZIP", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("swaps alternate, saves edits, auto-saves before Export, copies path, and builds downloadable ZIP", async () => {
    const timeline = makeTimeline();
    let putCalls = 0;
    let exportCalls = 0;

    const runningExport: ExportStatus = {
      export_id: "exp_100",
      project_id: "proj_ed_1",
      project_name: "Editor Demo",
      status: "running",
      resolution_preset: "1080p",
      fps: 30,
      total_clips: 2,
      completed_clips: 1,
      failed_clips: 0,
      black_filler_count: 0,
      progress_percent: 45,
      eta_sec: 1.5,
      current_scene_id: "scene_002",
      active_encoder: "libx264",
      encoder_rankings: ["libx264"],
      encoder_failures: {},
      dropped_encoders: [],
      output_dir: "/tmp/foxet/exports/exp_100/output",
      artifacts: [],
      zip_ready: false,
      zip_path: null,
      warnings: [],
      error: null,
      created_at: "2026-12-15T18:05:00Z",
      updated_at: "2026-12-15T18:05:01Z",
      completed_at: null,
    };

    const completedExport: ExportStatus = {
      ...runningExport,
      status: "completed",
      completed_clips: 2,
      progress_percent: 100,
      eta_sec: 0,
      artifacts: ["001.mp4", "002.mp4", "captions.srt", "timeline.fcpxml", "CREDITS.txt"],
      completed_at: "2026-12-15T18:05:03Z",
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/api/projects/proj_ed_1/timeline" && init?.method === "PUT") {
        putCalls += 1;
        const parsed = JSON.parse(String(init.body)) as Timeline;
        return jsonResponse(parsed);
      }
      if (url === "/api/projects/proj_ed_1/export" && init?.method === "POST") {
        exportCalls += 1;
        return jsonResponse({ export: runningExport }, 202);
      }
      if (url === "/api/exports/exp_100") {
        return jsonResponse(completedExport);
      }
      if (url === "/api/exports/exp_100/zip" && init?.method === "POST") {
        return jsonResponse({
          export_id: "exp_100",
          zip_ready: true,
          zip_path: "/tmp/foxet/exports/exp_100/Editor_Demo_exp_100.zip",
          size_bytes: 2048,
        });
      }
      throw new Error(`Unexpected fetch ${url}`);
    });

    const onTimelineUpdated = vi.fn();
    const onNotify = vi.fn();
    const user = userEvent.setup();
    const writeTextSpy = vi
      .spyOn(navigator.clipboard, "writeText")
      .mockResolvedValue(undefined);

    render(
      <EditorScreen
        timeline={timeline}
        onTimelineUpdated={onTimelineUpdated}
        onNotify={onNotify}
      />
    );

    expect(screen.getByText("Your video is ready")).toBeInTheDocument();
    expect(screen.getByText("MATCH 0.72")).toBeInTheDocument();

    // Swap alternate on scene 1.
    await user.click(screen.getByRole("button", { name: /Swap Alternate \(1\)/i }));
    await user.click(screen.getByRole("button", { name: /Sample 202/i }));
    expect(screen.getByText("MATCH 0.91")).toBeInTheDocument();
    expect(screen.getByText("Unsaved edits")).toBeInTheDocument();

    // Save edits explicitly first.
    await user.click(screen.getByRole("button", { name: /Save edits/i }));
    await waitFor(() => expect(putCalls).toBe(1));

    // Edit trim_start_sec so edits are unsaved again, then click Export -> must auto-save BEFORE starting export.
    const trimInput = screen.getByLabelText("Trim start (sec):");
    await user.clear(trimInput);
    await user.type(trimInput, "1.5");
    expect(screen.getByText("Unsaved edits")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Export" }));
    await waitFor(() => expect(putCalls).toBe(2));
    await waitFor(() => expect(exportCalls).toBe(1));

    // Wait for polled export completion, copy path, and build ZIP.
    await waitFor(
      () => expect(screen.getByRole("button", { name: /Build ZIP/i })).toBeInTheDocument(),
      { timeout: 3000 }
    );

    await user.click(screen.getByRole("button", { name: /Copy path/i }));
    expect(writeTextSpy).toHaveBeenCalledWith(
      "/tmp/foxet/exports/exp_100/output"
    );

    await user.click(screen.getByRole("button", { name: /Build ZIP/i }));
    const downloadLink = await screen.findByRole("link", { name: /Download ZIP/i });
    expect(downloadLink).toHaveAttribute("href", "/api/exports/exp_100/zip");
  });

  it("stops Export with clear error if auto-saving unsaved edits fails, and supports Cancel", async () => {
    const timeline = makeTimeline();
    let exportCalls = 0;

    const runningExport: ExportStatus = {
      export_id: "exp_200",
      project_id: "proj_ed_1",
      project_name: "Editor Demo",
      status: "running",
      resolution_preset: "1080p",
      fps: 30,
      total_clips: 2,
      completed_clips: 0,
      failed_clips: 0,
      black_filler_count: 0,
      progress_percent: 10,
      eta_sec: 5.0,
      current_scene_id: "scene_001",
      active_encoder: "libx264",
      encoder_rankings: ["libx264"],
      encoder_failures: {},
      dropped_encoders: [],
      output_dir: "/tmp/foxet/exports/exp_200/output",
      artifacts: [],
      zip_ready: false,
      zip_path: null,
      warnings: [],
      error: null,
      created_at: "2026-12-15T18:05:00Z",
      updated_at: "2026-12-15T18:05:00Z",
      completed_at: null,
    };

    let shouldFailSave = true;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/api/projects/proj_ed_1/timeline" && init?.method === "PUT") {
        if (shouldFailSave) {
          return jsonResponse({ detail: "Validation failed on server" }, 422);
        }
        return jsonResponse(JSON.parse(String(init.body)));
      }
      if (url === "/api/projects/proj_ed_1/export" && init?.method === "POST") {
        exportCalls += 1;
        return jsonResponse({ export: runningExport }, 202);
      }
      if (url === "/api/exports/exp_200") {
        return jsonResponse(runningExport);
      }
      if (url === "/api/exports/exp_200/cancel" && init?.method === "POST") {
        return jsonResponse({ ...runningExport, status: "cancelled" });
      }
      throw new Error(`Unexpected fetch ${url}`);
    });

    const user = userEvent.setup();
    render(
      <EditorScreen
        timeline={timeline}
        onTimelineUpdated={vi.fn()}
        onNotify={vi.fn()}
      />
    );

    // Clear needs_review to create unsaved edit.
    await user.click(screen.getByRole("button", { name: /^Needs review$/i }));
    await user.click(screen.getByRole("button", { name: "Export" }));

    expect(
      await screen.findByText(/Save failed — fix timeline errors before exporting/i)
    ).toBeInTheDocument();
    expect(exportCalls).toBe(0);

    // Fix save and start export, then cancel mid-export.
    shouldFailSave = false;
    await user.click(screen.getByRole("button", { name: "Export" }));
    await waitFor(() => expect(exportCalls).toBe(1));

    await user.click(await screen.findByRole("button", { name: "Cancel" }));
    expect(await screen.findByText(/cancelled/i)).toBeInTheDocument();
  });

  it("renders scenes with selected_clip=null, needs_review=true, and review_reason cleanly without crashing", () => {
    const emptyClipTimeline = makeTimeline();
    emptyClipTimeline.scenes[0] = {
      ...emptyClipTimeline.scenes[0],
      selected_clip: null,
      match_score: null,
      source_attribution: null,
      needs_review: true,
      review_reason: "All 3 candidate(s) scored below visual relevance threshold (0.45).",
    };

    render(
      <EditorScreen
        timeline={emptyClipTimeline}
        onTimelineUpdated={vi.fn()}
        onNotify={vi.fn()}
      />
    );

    expect(screen.getByText("NO MATCH")).toBeInTheDocument();
    expect(screen.getByText("No matching clip selected for this scene")).toBeInTheDocument();
    expect(
      screen.getByText(/All 3 candidate\(s\) scored below visual relevance threshold/i)
    ).toBeInTheDocument();
  });

  it("displays timeline warnings banner, story_theme pill, scoring badge, and Videos by Coverr attribution", () => {
    const timeline = makeTimeline();
    timeline.metadata.visual_scoring_mode = "gemini_vision";
    timeline.metadata.story_theme = "orbital pioneer missions";
    timeline.metadata.warnings = [
      "AI slot Google Gemini #1 (gemini) cooling down: 429 quota exceeded.",
      "Coverr quota paused after rate limit; using Pixabay and archives.",
    ];
    timeline.scenes[0].review_reason = "Low visual confidence; confirm framing.";

    render(
      <EditorScreen
        timeline={timeline}
        onTimelineUpdated={vi.fn()}
        onNotify={vi.fn()}
      />
    );

    const banner = screen.getByTestId("timeline-warnings-banner");
    expect(banner).toBeInTheDocument();
    expect(banner).toHaveTextContent(/Pipeline warnings \(2\)/i);
    expect(banner).toHaveTextContent(/Google Gemini #1/i);
    expect(banner).toHaveTextContent(/Coverr quota paused/i);

    expect(screen.getByText("Theme: orbital pioneer missions")).toBeInTheDocument();
    expect(screen.getByText("Scoring: Best (AI Vision)")).toBeInTheDocument();
    expect(screen.getByText("Videos by Coverr")).toBeInTheDocument();
    expect(screen.getByText(/Low visual confidence; confirm framing/i)).toBeInTheDocument();
  });

  it("paginates 95-scene timelines by 40 scenes cleanly while preserving total counts", async () => {
    const base = makeTimeline();
    const baseClip = makeClip("pixabay", "500", 0.85, "video");
    const longTimeline: Timeline = {
      ...base,
      scenes: Array.from({ length: 95 }, (_, idx) => ({
        id: `scene_${String(idx + 1).padStart(3, "0")}`,
        index: idx,
        start_sec: idx * 3,
        end_sec: (idx + 1) * 3,
        duration_sec: 3,
        is_hook: idx < 5,
        spoken_line: `Longform line number ${idx + 1}.`,
        words: [],
        visual_query: "deep space galaxy",
        visual_query_source: "gemini",
        visual_keywords: ["deep", "space"],
        prefers_real_photo: false,
        entity_focus: null,
        selected_clip: baseClip,
        alternates: [],
        match_score: 0.85,
        source_attribution: baseClip.attribution,
        needs_review: false,
      })),
    };

    const user = userEvent.setup();
    render(
      <EditorScreen
        timeline={longTimeline}
        onTimelineUpdated={vi.fn()}
        onNotify={vi.fn()}
      />
    );

    // Summary tile still reports all 95 clips globally
    expect(screen.getByText("95")).toBeInTheDocument();
    expect(screen.getByText("Showing 40 of 95 scenes")).toBeInTheDocument();
    expect(screen.getByText(/Longform line number 40\./)).toBeInTheDocument();
    expect(screen.queryByText(/Longform line number 41\./)).not.toBeInTheDocument();

    await user.click(screen.getByText("Show 40 more"));
    expect(screen.getByText("Showing 80 of 95 scenes")).toBeInTheDocument();
    expect(screen.getByText(/Longform line number 80\./)).toBeInTheDocument();
    expect(screen.queryByText(/Longform line number 81\./)).not.toBeInTheDocument();

    await user.click(screen.getByText("Show all (95)"));
    expect(screen.getByText(/Longform line number 95\./)).toBeInTheDocument();
    expect(screen.queryByTestId("scene-pagination-bar")).not.toBeInTheDocument();
  }, 15_000);

  it("shows Estimating... during export warm-up and counts down when backend ETA is available", async () => {
    const timeline = makeTimeline();
    const startingExport: ExportStatus = {
      export_id: "exp_eta",
      project_id: timeline.project.id,
      project_name: timeline.project.name,
      status: "running",
      resolution_preset: "1080p",
      fps: 30,
      total_clips: 2,
      completed_clips: 0,
      failed_clips: 0,
      black_filler_count: 0,
      progress_percent: 2,
      eta_sec: null,
      eta_seconds: null,
      current_scene_id: "scene_001",
      active_encoder: "libx264",
      encoder_rankings: ["libx264"],
      encoder_failures: {},
      dropped_encoders: [],
      output_dir: "/tmp/foxet/exports/exp_eta/output",
      artifacts: [],
      zip_ready: false,
      zip_path: null,
      warnings: [],
      error: null,
      created_at: "2026-12-15T18:05:00Z",
      updated_at: "2026-12-15T18:05:01Z",
      completed_at: null,
    };

    let pollIdx = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === `/api/projects/${timeline.project.id}/export` && init?.method === "POST") {
        return jsonResponse({ export: startingExport }, 202);
      }
      if (url === "/api/exports/exp_eta") {
        pollIdx += 1;
        return jsonResponse({
          ...startingExport,
          completed_clips: 1,
          progress_percent: 50,
          eta_sec: 15.0,
          eta_seconds: 15.0,
          status: pollIdx >= 2 ? "completed" : "running",
        });
      }
      throw new Error(`Unexpected fetch ${url}`);
    });

    const user = userEvent.setup();
    render(
      <EditorScreen
        timeline={timeline}
        onTimelineUpdated={vi.fn()}
        onNotify={vi.fn()}
      />
    );

    await user.click(screen.getByRole("button", { name: "Export" }));
    expect(await screen.findByText("Estimating...")).toBeInTheDocument();
    expect(await screen.findByText("ETA 15s", {}, { timeout: 3000 })).toBeInTheDocument();
  });

  it("filters by All / Needs Review / Real Photos and jumps flagged scenes via J/K shortcuts", async () => {
    const base = makeTimeline();
    const flaggedPhoto = makeClip("wikimedia", "404", 0.42, "image");
    const tl: Timeline = {
      ...base,
      scenes: [
        base.scenes[0], // needs_review: true, video
        base.scenes[1], // needs_review: false, image
        {
          ...base.scenes[1],
          id: "scene_003",
          index: 2,
          start_sec: 4.0,
          end_sec: 6.0,
          spoken_line: "Third scene metaphor auto-fill.",
          selected_clip: flaggedPhoto,
          needs_review: true,
          low_confidence: true,
          review_reason: "Auto-filled metaphor fallback",
        },
      ],
    };

    const user = userEvent.setup();
    const { container } = render(
      <EditorScreen
        timeline={tl}
        onTimelineUpdated={vi.fn()}
        onNotify={vi.fn()}
      />,
    );

    expect(screen.getByText("Auto-filled metaphor")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "All (3)" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );

    // Filter to Needs Review / Low Confidence (scene_001 and scene_003)
    await user.click(
      screen.getByRole("button", { name: "Needs Review / Low Confidence (2)" }),
    );
    expect(screen.getByLabelText("Scene 1")).toBeInTheDocument();
    expect(screen.queryByLabelText("Scene 2")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Scene 3")).toBeInTheDocument();

    // Filter to Real Photos (scene_002 and scene_003)
    await user.click(screen.getByRole("button", { name: "Real Photos (2)" }));
    expect(screen.queryByLabelText("Scene 1")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Scene 2")).toBeInTheDocument();
    expect(screen.getByLabelText("Scene 3")).toBeInTheDocument();

    // Return to All and test J / K jump across flagged scenes
    await user.click(screen.getByRole("button", { name: "All (3)" }));
    await user.keyboard("j");
    expect(container.querySelector('[data-scene-id="scene_001"]')?.className).toContain(
      "ring-2",
    );

    await user.keyboard("j");
    expect(container.querySelector('[data-scene-id="scene_003"]')?.className).toContain(
      "ring-2",
    );

    await user.keyboard("k");
    expect(container.querySelector('[data-scene-id="scene_001"]')?.className).toContain(
      "ring-2",
    );

    // Typing j inside an <input> must NOT shift focus ring away from scene_001
    const searchInput = screen.getByLabelText("Custom search for Scene 1");
    await user.type(searchInput, "jj");
    expect(container.querySelector('[data-scene-id="scene_001"]')?.className).toContain(
      "ring-2",
    );
  });

  it("re-rolls weak scenes and exports/imports Scene Blueprint cleanly", async () => {
    const timeline = makeTimeline();
    const improvedClip = makeClip("pixabay", "909", 0.93, "video");
    const updatedAfterReroll: Timeline = {
      ...timeline,
      scenes: [
        {
          ...timeline.scenes[0],
          selected_clip: improvedClip,
          match_score: 0.93,
          needs_review: false,
          low_confidence: false,
          review_reason: null,
        },
        timeline.scenes[1],
      ],
    };
    const updatedAfterImport: Timeline = {
      ...updatedAfterReroll,
      metadata: {
        ...updatedAfterReroll.metadata,
        story_theme: "deep space exploration",
      },
      scenes: [
        {
          ...updatedAfterReroll.scenes[0],
          visual_query: "rocket launch pad sunset",
          metaphor_query: "lit fuse glowing embers",
        },
        updatedAfterReroll.scenes[1],
      ],
    };

    const importPayloads: Array<{ story_theme?: string; reroll_after_import?: boolean }> = [];
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === `/api/projects/${timeline.project.id}/reroll-weak` && init?.method === "POST") {
        return jsonResponse({
          timeline: updatedAfterReroll,
          rerolled_scene_ids: ["scene_001"],
          improved_count: 1,
          remaining_weak_count: 0,
          warnings: [],
        });
      }
      if (url === `/api/projects/${timeline.project.id}/blueprint` && (!init?.method || init.method === "GET")) {
        return jsonResponse({
          project_id: timeline.project.id,
          project_name: timeline.project.name,
          story_theme: "spaceflight history",
          paste_prompt: "Rewrite these scenes with creative stock metaphors.",
          scenes: [
            {
              scene_id: "scene_001",
              scene_index: 0,
              start_sec: 0,
              end_sec: 2,
              duration_sec: 2,
              spoken_line: "First scene narration.",
              preferred_media_type: "video",
              primary_query: "first scene",
              metaphor_query: "hourglass sand closeup",
              broad_query: "space mission",
              needs_review: true,
              low_confidence: false,
            },
          ],
        });
      }
      if (url === `/api/projects/${timeline.project.id}/blueprint` && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as {
          story_theme?: string;
          reroll_after_import?: boolean;
        };
        importPayloads.push(body);
        return jsonResponse({
          timeline: updatedAfterImport,
          updated_scene_ids: ["scene_001"],
          rerolled_scene_ids: ["scene_001"],
          warnings: [],
        });
      }
      throw new Error(`Unexpected fetch ${url}`);
    });

    const onTimelineUpdated = vi.fn();
    const onNotify = vi.fn();
    const user = userEvent.setup();

    render(
      <EditorScreen
        timeline={timeline}
        onTimelineUpdated={onTimelineUpdated}
        onNotify={onNotify}
      />,
    );

    // Re-roll Weak Scenes
    await user.click(screen.getByRole("button", { name: "Re-roll Weak Scenes" }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        `/api/projects/${timeline.project.id}/reroll-weak`,
        expect.objectContaining({ method: "POST" }),
      );
    });
    expect(onTimelineUpdated).toHaveBeenCalledWith(updatedAfterReroll);
    expect(
      onNotify.mock.calls.some(([msg]) =>
        String(msg).includes("Re-rolled 1 weak scene (1 improved, 0 remaining)"),
      ),
    ).toBe(true);

    // Export Blueprint modal
    await user.click(screen.getByRole("button", { name: "Export Blueprint" }));
    expect(await screen.findByText("Export Scene Blueprint")).toBeInTheDocument();
    expect(
      await screen.findByDisplayValue("Rewrite these scenes with creative stock metaphors."),
    ).toBeInTheDocument();
    await user.click(screen.getByLabelText("Close blueprint modal"));

    // Import Blueprint modal
    await user.click(screen.getByRole("button", { name: "Import Blueprint" }));
    expect(await screen.findByText("Import Scene Blueprint")).toBeInTheDocument();
    const jsonBox = screen.getByLabelText("Paste Blueprint JSON");
    await user.click(jsonBox);
    await user.paste(
      JSON.stringify({
        story_theme: "deep space exploration",
        scenes: [
          {
            scene_id: "scene_001",
            primary_query: "rocket launch pad sunset",
            metaphor_query: "lit fuse glowing embers",
          },
        ],
      }),
    );
    await user.click(screen.getByRole("button", { name: "Apply Blueprint" }));

    await waitFor(() => {
      expect(importPayloads).toHaveLength(1);
    });
    expect(importPayloads[0]).toEqual({
      story_theme: "deep space exploration",
      scenes: [
        {
          scene_id: "scene_001",
          primary_query: "rocket launch pad sunset",
          metaphor_query: "lit fuse glowing embers",
        },
      ],
      reroll_after_import: true,
    });
    expect(onTimelineUpdated).toHaveBeenCalledWith(updatedAfterImport);
  });
});
