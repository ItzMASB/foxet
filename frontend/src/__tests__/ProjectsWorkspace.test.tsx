import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import type {
  FFmpegHealthReport,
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
    coverr: { configured: true, masked: "••••cvrr" },
    pixabay: { configured: true, masked: "••••pxby" },
    smithsonian: { configured: false, masked: null },
    europeana: { configured: false, masked: null },
    gemini: { configured: true, masked: "••••gmn1" },
  },
  ai_providers: [],
  enable_real_photos: true,
  ai_clip_verification: true,
  pacing_sections: { best_until_min: 2, better_until_min: 5, good_until_min: 10 },
  gemini_model: "gemini-3.5-flash-lite",
  gemini_model_override: null,
  default_gemini_model: "gemini-3.5-flash-lite",
  available_gemini_models: ["gemini-3.5-flash-lite"],
  visual_scoring_mode: "lite",
  visual_scoring_mode_override: null,
  default_visual_scoring_mode: "lite",
};

const HEALTHY_FFMPEG: FFmpegHealthReport = {
  available: true,
  ffmpeg_path: "/usr/bin/ffmpeg",
  ffprobe_path: "/usr/bin/ffprobe",
  version: "ffmpeg version 6.1.1",
  safe_single_thread: false,
  available_h264_encoders: ["libx264"],
  diagnostics: "OK",
  checked_at: "2026-12-15T18:00:00Z",
};

const ALPHA_TIMELINE: Timeline = {
  schema_version: "1.2.0",
  project: {
    id: "proj_alpha",
    name: "Alpha Rocket",
    created_at: "2026-12-01T10:00:00Z",
    updated_at: "2026-12-01T10:00:00Z",
    audio: {
      filename: "alpha.wav",
      path: "source.wav",
      duration_sec: 12.0,
      language: "en",
    },
    full_transcript: "Rockets launch vertically.",
  },
  settings: { format: "16:9", pace: "balanced", hook: "punchy_30s" },
  scenes: [
    {
      id: "scene_001",
      index: 0,
      start_sec: 0,
      end_sec: 4,
      duration_sec: 4,
      is_hook: true,
      spoken_line: "Rockets launch vertically.",
      words: [],
      visual_query: "rocket launch",
      visual_query_source: "gemini",
      visual_keywords: ["rocket", "launch"],
      prefers_real_photo: false,
      entity_focus: null,
      selected_clip: null,
      alternates: [],
      match_score: null,
      source_attribution: null,
      needs_review: true,
      review_reason: "No clip selected",
    },
  ],
  metadata: {
    job_id: "job_alpha",
    whisper_model: "base",
    story_engine: "gemini",
    gemini_model: "gemini-3.5-flash-lite",
    visual_scoring_mode: "lite",
    providers_queried: ["pixabay"],
    warnings: [],
  },
};

function seedProjects(): ProjectSummary[] {
  return [
    {
      id: "proj_beta",
      name: "Beta Ocean",
      created_at: "2026-12-14T10:00:00Z",
      updated_at: "2026-12-14T10:00:00Z",
      duration_sec: 8.0,
      scene_count: 3,
      real_photo_count: 1,
      needs_review_count: 0,
      format: "9:16",
      latest_export_id: null,
      latest_export_status: null,
      export_count: 0,
      disk_size_bytes: 2_621_440, // 2.5 MB
      latest_export_zip_ready: false,
      latest_zip_export_id: null,
    },
    {
      id: "proj_alpha",
      name: "Alpha Rocket",
      created_at: "2026-12-01T10:00:00Z",
      updated_at: "2026-12-01T10:00:00Z",
      duration_sec: 12.0,
      scene_count: 5,
      real_photo_count: 2,
      needs_review_count: 1,
      format: "16:9",
      latest_export_id: "exp_alpha_2",
      latest_export_status: "completed",
      export_count: 2,
      disk_size_bytes: 40_265_318, // 38.4 MB
      latest_export_zip_ready: true,
      latest_zip_export_id: "exp_alpha_1",
    },
  ];
}

describe("Projects workspace: search, sort, rename, ZIP link, and unmount-before-delete", () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
  });

  it("supports search, sort, rename, Download ZIP, and unmounts Editor before permanent Delete", async () => {
    let projects = seedProjects();
    let editorMountedDuringDelete = false;
    let editorDisabledDuringDelete = false;
    let deletedCalled = false;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/api/settings") return jsonResponse(DEFAULT_SETTINGS);
      if (url.startsWith("/api/system/ffmpeg")) return jsonResponse(HEALTHY_FFMPEG);
      if (url === "/api/projects") return jsonResponse({ projects });
      if (url === "/api/projects/proj_alpha/timeline") {
        return jsonResponse(ALPHA_TIMELINE);
      }
      if (url === "/api/projects/proj_beta" && init?.method === "PATCH") {
        const body = JSON.parse(String(init.body)) as { name: string };
        projects = projects.map((p) =>
          p.id === "proj_beta"
            ? { ...p, name: body.name, updated_at: "2026-12-15T12:00:00Z" }
            : p,
        );
        return jsonResponse(projects.find((p) => p.id === "proj_beta"));
      }
      if (url === "/api/projects/proj_alpha" && init?.method === "DELETE") {
        deletedCalled = true;
        editorMountedDuringDelete =
          screen.queryByText("Your video is ready") !== null;
        const editorNav = screen.getByRole("button", { name: /^Editor$/i });
        editorDisabledDuringDelete = editorNav.hasAttribute("disabled");

        projects = projects.filter((p) => p.id !== "proj_alpha");
        return jsonResponse({
          deleted: true,
          project_id: "proj_alpha",
          freed_bytes: 40_265_318,
          deleted_export_count: 2,
        });
      }
      throw new Error(`Unexpected fetch ${url}`);
    });

    const user = userEvent.setup();
    render(<App />);

    // Open Projects tab via Sidebar (count badge shows 2)
    const projectsNav = await screen.findByRole("button", { name: /Projects/i });
    expect(within(projectsNav).getByText("2")).toBeInTheDocument();
    await user.click(projectsNav);

    expect(await screen.findByRole("heading", { name: "Projects" })).toBeInTheDocument();
    expect(screen.getByText("38.4 MB")).toBeInTheDocument();
    expect(screen.getByText("2.5 MB")).toBeInTheDocument();

    // Check Download ZIP href uses latest_zip_export_id
    const zipLink = screen.getByRole("link", { name: /Download ZIP/i });
    expect(zipLink).toHaveAttribute("href", "/api/exports/exp_alpha_1/zip");

    // Verify sort order: Largest size places Alpha Rocket before Beta Ocean
    await user.selectOptions(screen.getByLabelText("Sort projects"), "largest");
    const headingsLargest = screen
      .getAllByRole("heading", { level: 2 })
      .map((h) => h.textContent);
    expect(headingsLargest).toEqual(["Alpha Rocket", "Beta Ocean"]);

    // Verify search filter
    const searchInput = screen.getByLabelText("Search projects");
    await user.type(searchInput, "Alpha");
    expect(screen.getByText("Alpha Rocket")).toBeInTheDocument();
    expect(screen.queryByText("Beta Ocean")).not.toBeInTheDocument();
    await user.clear(searchInput);

    // Inline Rename Beta Ocean -> Beta Reef Cut
    const betaCard = screen.getByText("Beta Ocean").closest("article")!;
    await user.click(within(betaCard).getByRole("button", { name: "Rename" }));
    const renameInput = within(betaCard).getByLabelText("Rename Beta Ocean");
    await user.clear(renameInput);
    await user.type(renameInput, "Beta Reef Cut");
    await user.click(within(betaCard).getByRole("button", { name: "Save project name" }));

    expect(await screen.findByText("Beta Reef Cut")).toBeInTheDocument();
    expect(await screen.findByText(/Renamed project to 'Beta Reef Cut'/i)).toBeInTheDocument();

    // Open Alpha Rocket in Editor first so it's the active open project
    const alphaCard = screen.getByText("Alpha Rocket").closest("article")!;
    await user.click(within(alphaCard).getByRole("button", { name: "Open in Editor" }));
    expect(await screen.findByText("Your video is ready")).toBeInTheDocument();

    // Return to Projects tab and permanently delete the currently-open project
    await user.click(screen.getByRole("button", { name: /Projects/i }));
    const alphaCardAgain = (await screen.findByText("Alpha Rocket")).closest("article")!;
    await user.click(within(alphaCardAgain).getByRole("button", { name: "Delete" }));

    // Confirmation modal details project name, linked exports, and disk size
    const dialog = screen.getByRole("dialog");
    expect(dialog).toHaveTextContent("Alpha Rocket");
    expect(dialog).toHaveTextContent("2 linked exports");
    expect(dialog).toHaveTextContent("38.4 MB");

    await user.click(within(dialog).getByRole("button", { name: "Delete permanently" }));

    await waitFor(() => expect(deletedCalled).toBe(true));
    // Crucial check: Editor preview unmounted BEFORE DELETE fired (releases file handles on Windows)
    expect(editorMountedDuringDelete).toBe(false);
    expect(editorDisabledDuringDelete).toBe(true);

    expect(screen.queryByText("Alpha Rocket")).not.toBeInTheDocument();
    expect(
      await screen.findByText("Deleted 'Alpha Rocket' and freed 38.4 MB"),
    ).toBeInTheDocument();
    expect(within(screen.getByRole("button", { name: /Projects/i })).getByText("1")).toBeInTheDocument();
  });
});
