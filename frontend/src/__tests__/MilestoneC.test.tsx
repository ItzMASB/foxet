import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { EditorScreen } from "../components/EditorScreen";
import { SettingsScreen } from "../components/SettingsScreen";
import { UpdateBanner } from "../components/UpdateBanner";
import type { DesktopUpdateHandle } from "../lib/desktop";
import type {
  ExportStatus,
  MediaClip,
  ProvidersHealthResponse,
  SettingsResponse,
  Timeline,
} from "../types/contract";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeClip(
  provider: "coverr" | "pixabay" | "wikimedia" | "local",
  id: string,
  score: number,
  mediaType: "video" | "image" = "video",
): MediaClip {
  const isImage = mediaType === "image";
  const mediaPath =
    provider === "local"
      ? `/api/projects/proj_mc_ui/media/${id}`
      : isImage
        ? `https://cdn.example.com/${id}.jpg`
        : `https://cdn.example.com/${id}.mp4`;
  return {
    id: `${provider}:${id}`,
    provider,
    provider_id: id,
    media_type: mediaType,
    title: `Sample ${id}`,
    video_url: isImage ? null : mediaPath,
    image_url: isImage ? mediaPath : null,
    preview_url: mediaPath,
    thumbnail_url: isImage ? mediaPath : `https://cdn.example.com/${id}_thumb.jpg`,
    duration_sec: isImage ? null : 10.0,
    trim_start_sec: 0.0,
    width: 1920,
    height: 1080,
    aspect_ratio: 1.7778,
    match_score: score,
    visual_score: null,
    attribution: {
      provider,
      creator_name: provider === "local" ? "Local upload" : `Creator ${id}`,
      creator_url: null,
      source_url:
        provider === "local" ? mediaPath : `https://example.com/item/${id}`,
      license: provider === "local" ? "User supplied" : "Pixabay License",
    },
  };
}

function makeTimelineWithMissingScene(): Timeline {
  const clip1 = makeClip("coverr", "101", 0.85, "video");
  return {
    schema_version: "1.2.0",
    project: {
      id: "proj_mc_ui",
      name: "Milestone C UI Demo",
      created_at: "2026-12-16T01:00:00Z",
      updated_at: "2026-12-16T01:00:00Z",
      audio: {
        filename: "narration.wav",
        path: "source.wav",
        duration_sec: 4.0,
        language: "en",
      },
      full_transcript: "Scene one video. Scene two missing clip.",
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
        spoken_line: "Scene one video.",
        words: [],
        visual_query: "rocket launch",
        visual_query_source: "gemini",
        visual_keywords: ["rocket", "launch"],
        preferred_media_type: "video",
        prefers_real_photo: false,
        entity_focus: null,
        fallback_query: "space rocket",
        selected_clip: clip1,
        alternates: [],
        match_score: clip1.match_score,
        source_attribution: clip1.attribution,
        needs_review: false,
        review_reason: null,
      },
      {
        id: "scene_002",
        index: 1,
        start_sec: 2.0,
        end_sec: 4.0,
        duration_sec: 2.0,
        is_hook: false,
        spoken_line: "Scene two missing clip.",
        words: [],
        visual_query: "deep space",
        visual_query_source: "fallback",
        visual_keywords: ["deep", "space"],
        preferred_media_type: "video",
        prefers_real_photo: false,
        entity_focus: null,
        fallback_query: "stars galaxy",
        selected_clip: null,
        alternates: [],
        match_score: null,
        source_attribution: null,
        needs_review: true,
        review_reason: "No qualifying HD stock clip found.",
      },
    ],
    metadata: {
      job_id: "job_mc_ui",
      whisper_model: "base",
      story_engine: "gemini",
      gemini_model: "gemini-3.5-flash-lite",
      story_theme: "space travel",
      visual_scoring_mode: "gemini_vision",
      providers_queried: ["coverr"],
      warnings: [],
    },
  };
}

function makeSettings(): SettingsResponse {
  return {
    keys: {
      coverr: { configured: true, masked: "••••5678" },
      pixabay: { configured: true, masked: "••••8901" },
      smithsonian: { configured: false, masked: null },
      europeana: { configured: false, masked: null },
      gemini: { configured: true, masked: "••••4321" },
    },
    pixabay_key_slots: [
      {
        id: "pixabay_1",
        name: "Pixabay #1",
        enabled: true,
        priority: 1,
        configured: true,
        masked_key: "••••8901",
      },
    ],
    ai_providers: [
      {
        id: "gemini_1",
        name: "Google Gemini #1",
        provider: "gemini",
        enabled: true,
        priority: 1,
        configured: true,
        masked_key: "••••4321",
        model: null,
        resolved_model: "gemini-3.5-flash-lite",
        base_url: null,
      },
    ],
    gemini_model: "gemini-3.5-flash-lite",
    gemini_model_override: null,
    default_gemini_model: "gemini-3.5-flash-lite",
    available_gemini_models: ["gemini-3.5-flash-lite", "gemini-4-hydrogen"],
    visual_scoring_mode: "gemini_vision",
    visual_scoring_mode_override: "gemini_vision",
    default_visual_scoring_mode: "lite",
    ai_clip_verification: true,
    enable_real_photos: true,
    pacing_sections: {
      best_until_min: 2,
      better_until_min: 5,
      good_until_min: 10,
    },
  };
}

describe("Milestone C Frontend Features", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders UpdateBanner, shows download progress, and triggers Restart to Update", async () => {
    const user = userEvent.setup();
    const onDismiss = vi.fn();
    const onRestart = vi.fn();
    const updateHandle: DesktopUpdateHandle = {
      version: "1.2.0",
      currentVersion: "1.0.0",
      body: "Faster Ken Burns zoom and local clip uploads.",
      date: "2026-12-16",
      downloadAndInstall: vi.fn(async (onProgress) => {
        onProgress?.({ downloadedBytes: 512, totalBytes: 1024 });
        onProgress?.({ downloadedBytes: 1024, totalBytes: 1024 });
      }),
    };

    render(
      <UpdateBanner
        update={updateHandle}
        onDismiss={onDismiss}
        onRestart={onRestart}
      />,
    );

    expect(screen.getByText("Foxet v1.2.0 is available")).toBeInTheDocument();
    expect(screen.getByText(/Current v1\.0\.0/)).toBeInTheDocument();
    expect(
      screen.getByText(/Faster Ken Burns zoom and local clip uploads/),
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Download & Install/i }));

    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: /Restart to Update/i }),
      ).toBeInTheDocument();
    });
    expect(updateHandle.downloadAndInstall).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: /Restart to Update/i }));
    expect(onRestart).toHaveBeenCalledTimes(1);
  });

  it("tests all providers in SettingsScreen health strip and exports diagnostics ZIP", async () => {
    const user = userEvent.setup();
    const createObjectUrlSpy = vi.fn(() => "blob:foxet-test-diag");
    const revokeObjectUrlSpy = vi.fn();
    vi.stubGlobal(
      "URL",
      Object.assign(URL, {
        createObjectURL: createObjectUrlSpy,
        revokeObjectURL: revokeObjectUrlSpy,
      }),
    );
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/providers/health?live=true") {
        const body: ProvidersHealthResponse = {
          checked_at: "2026-12-16T01:30:00Z",
          live: true,
          providers: [
            {
              id: "gemini",
              name: "Gemini",
              status: "green",
              configured: true,
              enabled: true,
              latency_ms: 95,
              message: "1/1 Gemini slot(s) passed.",
            },
            {
              id: "pixabay",
              name: "Pixabay",
              status: "green",
              configured: true,
              enabled: true,
              latency_ms: 82,
              message: "1/1 Pixabay slot(s) verified.",
            },
            {
              id: "coverr",
              name: "Coverr",
              status: "red",
              configured: true,
              enabled: true,
              latency_ms: 110,
              message: "Coverr returned HTTP 401.",
            },
            {
              id: "wikipedia",
              name: "Wikipedia",
              status: "green",
              configured: true,
              enabled: true,
              latency_ms: 40,
              message: "Wikipedia REST API reachable.",
            },
          ],
        };
        return jsonResponse(body);
      }
      if (url === "/api/diagnostics/export") {
        return new Response(new Uint8Array([80, 75, 5, 6]), {
          status: 200,
          headers: {
            "Content-Type": "application/zip",
            "Content-Disposition": 'attachment; filename="foxet-diagnostics-test.zip"',
          },
        });
      }
      throw new Error(`Unexpected fetch URL: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<SettingsScreen settings={makeSettings()} onSettingsSaved={vi.fn()} />);

    const healthRegion = screen.getByRole("region", {
      name: "Provider Health Strip",
    });
    expect(healthRegion).toHaveTextContent("Gemini");
    expect(healthRegion).toHaveTextContent("Wikipedia");
    expect(fetchMock).not.toHaveBeenCalled();

    await user.click(
      screen.getByRole("button", { name: /Test All Providers/i }),
    );
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith("/api/providers/health?live=true");
    });
    expect(healthRegion).toHaveTextContent("(95ms)");
    expect(healthRegion).toHaveTextContent("· Red");

    await user.click(
      screen.getByRole("button", { name: /Export Diagnostics ZIP/i }),
    );
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith("/api/diagnostics/export");
    });
    expect(
      await screen.findByText(/foxet-diagnostics-test\.zip/),
    ).toBeInTheDocument();
  });

  it("supports custom scene search, local clip upload, and NO MATCH export confirmation guard", async () => {
    const user = userEvent.setup();
    const initialTimeline = makeTimelineWithMissingScene();
    const searchedClip = makeClip("pixabay", "555", 0.94, "video");
    const uploadedLocalClip = makeClip("local", "scene_2_local.png", 1.0, "image");
    const updatedTimelineAfterUpload: Timeline = {
      ...initialTimeline,
      scenes: [
        initialTimeline.scenes[0],
        {
          ...initialTimeline.scenes[1],
          selected_clip: uploadedLocalClip,
          match_score: 1.0,
          source_attribution: uploadedLocalClip.attribution,
          needs_review: false,
          review_reason: null,
        },
      ],
    };

    const exportStatusRunning: ExportStatus = {
      export_id: "exp_mc_guard",
      project_id: "proj_mc_ui",
      project_name: "Milestone C UI Demo",
      status: "completed",
      resolution_preset: "1080p",
      fps: 30,
      total_clips: 2,
      completed_clips: 2,
      failed_clips: 0,
      black_filler_count: 1,
      progress_percent: 100,
      eta_sec: 0,
      current_scene_id: null,
      active_encoder: "libx264",
      encoder_rankings: ["libx264"],
      encoder_failures: {},
      dropped_encoders: [],
      output_dir: "/tmp/exp_mc_guard/output",
      artifacts: ["clips/001.mp4", "clips/002.mp4"],
      zip_ready: false,
      zip_path: null,
      warnings: [],
      error: null,
      created_at: "2026-12-16T01:30:00Z",
      updated_at: "2026-12-16T01:30:05Z",
      completed_at: "2026-12-16T01:30:05Z",
    };

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/projects/proj_mc_ui/scenes/scene_002/search") {
        expect(init?.method).toBe("POST");
        return jsonResponse({
          project_id: "proj_mc_ui",
          scene_id: "scene_002",
          query: "milky way",
          candidates: [searchedClip],
          providers_queried: ["pixabay"],
          warnings: [],
        });
      }
      if (url === "/api/projects/proj_mc_ui/scenes/scene_002/upload-clip") {
        expect(init?.method).toBe("POST");
        expect(init?.body).toBeInstanceOf(FormData);
        return jsonResponse({
          timeline: updatedTimelineAfterUpload,
          scene: updatedTimelineAfterUpload.scenes[1],
          uploaded_clip: uploadedLocalClip,
        });
      }
      if (url === "/api/projects/proj_mc_ui/export") {
        return jsonResponse({ export: exportStatusRunning }, 202);
      }
      throw new Error(`Unexpected fetch URL: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    const onTimelineUpdated = vi.fn();
    const onNotify = vi.fn();

    render(
      <EditorScreen
        timeline={initialTimeline}
        onTimelineUpdated={onTimelineUpdated}
        onNotify={onNotify}
      />,
    );

    // 1. Clicking Export with Scene 2 NO MATCH opens confirmation guard first
    await user.click(screen.getByRole("button", { name: /^Export$/i }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("1 scene has no matched clip");
    expect(dialog).toHaveTextContent("Missing clips: Scene 2");

    // Review Missing Scenes closes modal and filters to Scene 2
    await user.click(
      screen.getByRole("button", { name: /Review Missing Scenes/i }),
    );
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Scene 1")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Scene 2")).toBeInTheDocument();

    // Still Export Anyway works without selecting a clip first
    await user.click(screen.getByRole("button", { name: /^Export$/i }));
    await user.click(
      await screen.findByRole("button", { name: /Export Anyway/i }),
    );
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/projects/proj_mc_ui/export",
        expect.any(Object),
      );
    });

    // 2. Custom Search returns candidate clip & selecting Use Clip updates scene cleanly
    const searchInput = screen.getByLabelText("Custom search for Scene 2");
    await user.type(searchInput, "milky way");
    await user.click(screen.getByRole("button", { name: /^Search$/i }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/projects/proj_mc_ui/scenes/scene_002/search",
        expect.any(Object),
      );
    });
    await user.click(screen.getByRole("button", { name: /Use Clip/i }));
    expect(screen.getByText(/Save edits/i)).toBeInTheDocument();
    expect(screen.getByText(/All scenes have been reviewed!/i)).toBeInTheDocument();

    // Exit Needs Review filter to inspect Scene 2 and upload a local clip
    await user.click(screen.getByRole("button", { name: /Show all scenes/i }));

    // 3. Upload Local Clip calls upload endpoint & notifies parent
    const fileInput = screen.getByLabelText(
      "Upload local clip file for Scene 2",
    ) as HTMLInputElement;
    const pngFile = new File([new Uint8Array([137, 80, 78, 71])], "custom.png", {
      type: "image/png",
    });
    await user.upload(fileInput, pngFile);
    await waitFor(() => {
      expect(onTimelineUpdated).toHaveBeenCalledWith(updatedTimelineAfterUpload);
    });
    expect(screen.getByText("Local Upload")).toBeInTheDocument();
  });
});
