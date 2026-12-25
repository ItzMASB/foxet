import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { SettingsScreen } from "../components/SettingsScreen";
import type { SettingsResponse, SettingsUpdateRequest } from "../types/contract";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeSettings(): SettingsResponse {
  return {
    keys: {
      pexels: { configured: false, masked: null },
      coverr: { configured: false, masked: null },
      pixabay: { configured: true, masked: "••••••••8901" },
      unsplash: { configured: false, masked: null },
      smithsonian: { configured: false, masked: null },
      europeana: { configured: false, masked: null },
      gemini: { configured: true, masked: "••••••••4321" },
    },
    pixabay_key_slots: [
      {
        id: "pixabay_1",
        name: "Pixabay #1",
        enabled: true,
        priority: 1,
        configured: true,
        masked_key: "••••••••8901",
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
        masked_key: "••••••••4321",
        model: null,
        resolved_model: "gemini-3.5-flash-lite",
        base_url: null,
      },
      {
        id: "gemini_2",
        name: "Google Gemini #2",
        provider: "gemini",
        enabled: true,
        priority: 2,
        configured: false,
        masked_key: null,
        model: null,
        resolved_model: "gemini-3.5-flash-lite",
        base_url: null,
      },
      {
        id: "gemini_3",
        name: "Google Gemini #3",
        provider: "gemini",
        enabled: true,
        priority: 3,
        configured: false,
        masked_key: null,
        model: null,
        resolved_model: "gemini-3.5-flash-lite",
        base_url: null,
      },
      {
        id: "gemini_4",
        name: "Google Gemini #4",
        provider: "gemini",
        enabled: true,
        priority: 4,
        configured: false,
        masked_key: null,
        model: null,
        resolved_model: "gemini-3.5-flash-lite",
        base_url: null,
      },
      {
        id: "openrouter",
        name: "OpenRouter",
        provider: "openrouter",
        enabled: true,
        priority: 5,
        configured: false,
        masked_key: null,
        model: null,
        resolved_model: "openrouter/free",
        base_url: null,
      },
      {
        id: "groq",
        name: "Groq",
        provider: "groq",
        enabled: true,
        priority: 6,
        configured: false,
        masked_key: null,
        model: null,
        resolved_model: "llama-3.3-70b-versatile",
        base_url: null,
      },
      {
        id: "ollama",
        name: "Ollama (Local)",
        provider: "ollama",
        enabled: false,
        priority: 7,
        configured: true,
        masked_key: null,
        model: null,
        resolved_model: "auto",
        base_url: "http://127.0.0.1:11434",
      },
    ],
    enable_real_photos: true,
    reuse_past_project_media: true,
    ai_clip_verification: true,
    pacing_sections: {
      best_until_min: 2,
      better_until_min: 5,
      good_until_min: 10,
    },
    gemini_model: "gemini-3.5-flash-lite",
    gemini_model_override: null,
    default_gemini_model: "gemini-3.5-flash-lite",
    available_gemini_models: ["gemini-3.5-flash-lite", "gemini-4-hydrogen"],
    visual_scoring_mode: "gemini_vision",
    visual_scoring_mode_override: null,
    default_visual_scoring_mode: "gemini_vision",
  };
}

function installSettingsFetchMock(initialState: SettingsResponse) {
  let state = initialState;
  const putPayloads: SettingsUpdateRequest[] = [];
  const testCalls: Array<{ url: string; body: string | null }> = [];

  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input);
    if (url === "/api/settings" && init?.method === "PUT") {
      const body = JSON.parse(String(init.body)) as SettingsUpdateRequest;
      putPayloads.push(body);
      const next = structuredClone(state);
      if (body.pexels_api_key) next.keys.pexels = { configured: true, masked: "••••pxls" };
      if (body.coverr_api_key) next.keys.coverr = { configured: true, masked: "••••cvrr" };
      if (body.unsplash_access_key) next.keys.unsplash = { configured: true, masked: "••••unsp" };
      if (body.smithsonian_api_key) next.keys.smithsonian = { configured: true, masked: "••••smth" };
      if (body.europeana_api_key) next.keys.europeana = { configured: true, masked: "••••euro" };
      if (body.pixabay_key_slots) {
        const list = next.pixabay_key_slots ?? [];
        for (const patch of body.pixabay_key_slots) {
          const existingIdx = list.findIndex((s) => s.id === patch.id);
          if (patch.delete) {
            if (existingIdx >= 0) list.splice(existingIdx, 1);
            continue;
          }
          if (existingIdx < 0) {
            list.push({
              id: patch.id,
              name: patch.name ?? patch.id,
              enabled: patch.enabled ?? true,
              priority: patch.priority ?? list.length + 1,
              configured: Boolean(patch.api_key),
              masked_key: patch.api_key ? `••••••••${patch.api_key.slice(-4)}` : null,
            });
            continue;
          }
          const target = list[existingIdx];
          if (typeof patch.enabled === "boolean") target.enabled = patch.enabled;
          if (typeof patch.priority === "number") target.priority = patch.priority;
          if (patch.api_key === "") {
            target.configured = false;
            target.masked_key = null;
          } else if (patch.api_key) {
            target.configured = true;
            target.masked_key = `••••••••${patch.api_key.slice(-4)}`;
          }
        }
        list.sort((a, b) => a.priority - b.priority);
        list.forEach((slot, idx) => {
          slot.priority = idx + 1;
        });
        next.pixabay_key_slots = list;
      }
      if (body.ai_providers && next.ai_providers) {
        for (const patch of body.ai_providers) {
          const target = next.ai_providers.find((s) => s.id === patch.id);
          if (!target) continue;
          if (typeof patch.enabled === "boolean") target.enabled = patch.enabled;
          if (typeof patch.priority === "number") target.priority = patch.priority;
          if (patch.api_key === "") {
            target.configured = false;
            target.masked_key = null;
          }
        }
        next.ai_providers.sort((a, b) => a.priority - b.priority);
      }
      if (body.visual_scoring_mode) next.visual_scoring_mode = body.visual_scoring_mode;
      if (typeof body.ai_clip_verification === "boolean") {
        next.ai_clip_verification = body.ai_clip_verification;
      }
      if (typeof body.enable_real_photos === "boolean") {
        next.enable_real_photos = body.enable_real_photos;
      }
      if (typeof body.reuse_past_project_media === "boolean") {
        next.reuse_past_project_media = body.reuse_past_project_media;
      }
      if (body.pacing_sections) next.pacing_sections = body.pacing_sections;
      state = next;
      return jsonResponse(next);
    }

    if (url.startsWith("/api/settings/test-ai/")) {
      const bodyStr = init?.body ? String(init.body) : null;
      testCalls.push({ url, body: bodyStr });
      const slotId = url.split("/").pop() ?? "gemini_1";
      return jsonResponse({
        ok: true,
        slot_id: slotId,
        provider: "gemini",
        model: "gemini-3.5-flash-lite",
        latency_ms: 142,
        message: "Connected cleanly.",
      });
    }

    if (url.startsWith("/api/settings/test-pixabay/")) {
      const bodyStr = init?.body ? String(init.body) : null;
      testCalls.push({ url, body: bodyStr });
      const slotId = url.split("/").pop() ?? "pixabay_1";
      return jsonResponse({
        ok: true,
        slot_id: slotId,
        latency_ms: 95,
        message: `Connected to ${slotId} (3 sample video(s) verified).`,
      });
    }

    throw new Error(`Unexpected fetch ${url}`);
  });

  return { getState: () => state, putPayloads, testCalls };
}

describe("SettingsScreen 2-column page", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders stock/archive keys, Pixabay slots, Pexels/Unsplash optional slots, 7 AI slots, and reuse toggle", () => {
    render(<SettingsScreen settings={makeSettings()} onSettingsSaved={vi.fn()} />);

    expect(screen.getByTestId("pixabay-slot-pixabay_1")).toBeInTheDocument();
    expect(screen.getByLabelText("Pixabay #1 API Key")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Add Pixabay Key/i })).toBeInTheDocument();
    expect(screen.getByLabelText(/Pexels API Key/i)).toBeInTheDocument();
    expect(screen.getByLabelText("Coverr API Key")).toBeInTheDocument();
    expect(screen.getByText("Videos by Coverr")).toBeInTheDocument();
    expect(screen.getByLabelText(/Unsplash Access Key/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Smithsonian API Key/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Europeana API Key/i)).toBeInTheDocument();
    expect(screen.getByText(/No-key photo archives active/i)).toBeInTheDocument();
    expect(
      screen.getByLabelText("Reuse verified B-roll from past Foxet projects"),
    ).toBeChecked();

    const healthStrip = screen.getByRole("region", { name: "Provider Health Strip" });
    expect(within(healthStrip).getByText("Pexels")).toBeInTheDocument();
    expect(within(healthStrip).getByText("Unsplash")).toBeInTheDocument();

    expect(screen.getByTestId("ai-slot-gemini_1")).toBeInTheDocument();
    expect(screen.getByTestId("ai-slot-gemini_4")).toBeInTheDocument();
    expect(screen.getByTestId("ai-slot-openrouter")).toBeInTheDocument();
    expect(screen.getByTestId("ai-slot-groq")).toBeInTheDocument();
    expect(screen.getByTestId("ai-slot-ollama")).toBeInTheDocument();
  });

  it("adds, tests (saved vs unsaved), saves, toggles, reorders, and removes multiple Pixabay key slots", async () => {
    const mock = installSettingsFetchMock(makeSettings());
    const onSettingsSaved = vi.fn();
    const user = userEvent.setup();
    const { rerender } = render(
      <SettingsScreen settings={mock.getState()} onSettingsSaved={onSettingsSaved} />,
    );

    // Test saved Pixabay #1 with blank input -> omits body
    await user.click(screen.getByRole("button", { name: "Test Pixabay #1" }));
    await waitFor(() =>
      expect(screen.getByText(/OK · 95ms · Connected to pixabay_1/)).toBeInTheDocument(),
    );
    expect(mock.testCalls[0]).toEqual({
      url: "/api/settings/test-pixabay/pixabay_1",
      body: null,
    });

    // Add Pixabay #2, test unsaved typed key, then save
    await user.click(screen.getByRole("button", { name: /Add Pixabay Key/i }));
    const pixSlot2 = screen.getByTestId("pixabay-slot-pixabay_2");
    await user.type(within(pixSlot2).getByLabelText("Pixabay #2 API Key"), "pix_unsaved_99");
    await user.click(screen.getByRole("button", { name: "Test Pixabay #2" }));
    await waitFor(() => expect(mock.testCalls).toHaveLength(2));
    expect(mock.testCalls[1].url).toBe("/api/settings/test-pixabay/pixabay_2");
    expect(JSON.parse(mock.testCalls[1].body!)).toEqual({ api_key: "pix_unsaved_99" });

    await user.click(screen.getByRole("button", { name: "Save Pixabay #2" }));
    await waitFor(() =>
      expect(
        mock.putPayloads.some(
          (p) =>
            Array.isArray(p.pixabay_key_slots) &&
            p.pixabay_key_slots.some((s) => s.id === "pixabay_2" && s.api_key === "pix_unsaved_99"),
        ),
      ).toBe(true),
    );
    rerender(
      <SettingsScreen settings={mock.getState()} onSettingsSaved={onSettingsSaved} />,
    );

    // Toggle Pixabay #1 Off and Move Pixabay #2 up to Priority 1
    await user.click(screen.getByRole("switch", { name: "Toggle Pixabay #1" }));
    rerender(
      <SettingsScreen settings={mock.getState()} onSettingsSaved={onSettingsSaved} />,
    );
    await user.click(screen.getByRole("button", { name: "Move Pixabay #2 up" }));
    await waitFor(() =>
      expect(
        mock.putPayloads.some(
          (p) =>
            Array.isArray(p.pixabay_key_slots) &&
            p.pixabay_key_slots.some((s) => s.id === "pixabay_2" && s.priority === 1),
        ),
      ).toBe(true),
    );
    rerender(
      <SettingsScreen settings={mock.getState()} onSettingsSaved={onSettingsSaved} />,
    );

    // Remove Pixabay #2 sends delete: true
    await user.click(screen.getByRole("button", { name: "Remove Pixabay #2" }));
    await waitFor(() =>
      expect(
        mock.putPayloads.some(
          (p) =>
            Array.isArray(p.pixabay_key_slots) &&
            p.pixabay_key_slots.some((s) => s.id === "pixabay_2" && s.delete === true),
        ),
      ).toBe(true),
    );
  });

  it("saves Coverr, Smithsonian, and Europeana keys", async () => {
    const mock = installSettingsFetchMock(makeSettings());
    const user = userEvent.setup();
    render(
      <SettingsScreen
        settings={mock.getState()}
        onSettingsSaved={vi.fn()}
      />,
    );

    await user.type(screen.getByLabelText("Coverr API Key"), "coverr_99");
    const coverrCard = screen.getByLabelText("Coverr API Key").closest("div")!.parentElement!;
    await user.click(within(coverrCard).getByRole("button", { name: "Save" }));

    await user.type(screen.getByLabelText(/Smithsonian API Key/i), "smith_11");
    const smithCard = screen.getByLabelText(/Smithsonian API Key/i).closest("div")!.parentElement!;
    await user.click(within(smithCard).getByRole("button", { name: "Save" }));

    await user.type(screen.getByLabelText(/Europeana API Key/i), "euro_22");
    const euroCard = screen.getByLabelText(/Europeana API Key/i).closest("div")!.parentElement!;
    await user.click(within(euroCard).getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(mock.putPayloads.some((p) => p.coverr_api_key === "coverr_99")).toBe(true);
      expect(mock.putPayloads.some((p) => p.smithsonian_api_key === "smith_11")).toBe(true);
      expect(mock.putPayloads.some((p) => p.europeana_api_key === "euro_22")).toBe(true);
    });
  });

  it("tests saved vs unsaved AI keys, toggles/reorders AI slots, and removes all AI keys", async () => {
    const mock = installSettingsFetchMock(makeSettings());
    const onSettingsSaved = vi.fn();
    const user = userEvent.setup();
    const { rerender } = render(
      <SettingsScreen settings={mock.getState()} onSettingsSaved={onSettingsSaved} />,
    );

    // Test saved AI slot without typing a key -> omits api_key from POST payload
    await user.click(screen.getByRole("button", { name: "Test Google Gemini #1" }));
    await waitFor(() =>
      expect(screen.getByText(/OK · gemini-3\.5-flash-lite · 142ms/)).toBeInTheDocument(),
    );
    expect(mock.testCalls[0]).toEqual({
      url: "/api/settings/test-ai/gemini_1",
      body: null,
    });

    // Test unsaved typed key on Gemini #2 -> sends typed api_key before saving
    const slot2 = screen.getByTestId("ai-slot-gemini_2");
    await user.type(within(slot2).getByLabelText("API Key"), "unsaved_42");
    await user.click(screen.getByRole("button", { name: "Test Google Gemini #2" }));
    await waitFor(() => expect(mock.testCalls).toHaveLength(2));
    expect(mock.testCalls[1].url).toBe("/api/settings/test-ai/gemini_2");
    expect(JSON.parse(mock.testCalls[1].body!)).toEqual({ api_key: "unsaved_42" });

    // Toggle Gemini #1 Off and move Gemini #1 down (swaps priority with Gemini #2)
    await user.click(screen.getByRole("switch", { name: "Toggle Google Gemini #1" }));
    rerender(
      <SettingsScreen settings={mock.getState()} onSettingsSaved={onSettingsSaved} />,
    );
    await user.click(screen.getByRole("button", { name: "Move Google Gemini #1 down" }));
    await waitFor(() =>
      expect(
        mock.putPayloads.some(
          (p) =>
            Array.isArray(p.ai_providers) &&
            p.ai_providers.some((s) => s.id === "gemini_1" && s.priority === 2),
        ),
      ).toBe(true),
    );
    rerender(
      <SettingsScreen settings={mock.getState()} onSettingsSaved={onSettingsSaved} />,
    );

    // Remove all AI keys flow sends "" for every non-Ollama slot
    await user.click(screen.getByRole("button", { name: "Remove all AI keys" }));
    await user.click(screen.getByRole("button", { name: "Confirm remove all" }));
    await waitFor(() =>
      expect(
        mock.putPayloads.some(
          (p) =>
            Array.isArray(p.ai_providers) &&
            p.ai_providers.length === 6 &&
            p.ai_providers.every((s) => s.api_key === "" && s.id !== "ollama"),
        ),
      ).toBe(true),
    );
  });

  it("validates Pacing Sections order and saves Visual Check & Pacing preferences", async () => {
    const mock = installSettingsFetchMock(makeSettings());
    const user = userEvent.setup();
    render(
      <SettingsScreen settings={mock.getState()} onSettingsSaved={vi.fn()} />,
    );

    // Save Visual Check & Real Photos toggles
    const visualSelect = screen.getByLabelText("Visual scoring mode") as HTMLSelectElement;
    expect(
      screen.getByRole("option", { name: "Best (AI Vision)" }),
    ).toHaveAttribute("value", "full");
    await user.selectOptions(visualSelect, "full");
    expect(visualSelect.value).toBe("full");
    await user.click(screen.getByLabelText("AI clip verification (accuracy)"));
    await user.click(
      screen.getByLabelText("Reuse verified B-roll from past Foxet projects"),
    );
    await user.click(screen.getByRole("button", { name: "Save visual settings" }));
    await waitFor(() =>
      expect(
        mock.putPayloads.some(
          (p) =>
            p.visual_scoring_mode === "full" &&
            p.ai_clip_verification === false &&
            p.enable_real_photos === true &&
            p.reuse_past_project_media === false,
        ),
      ).toBe(true),
    );

    // Pacing sections UI validation blocks Best > Better and saves valid thresholds
    const bestInput = screen.getByLabelText("Best until (min)");
    const savePacingBtn = screen.getByRole("button", { name: "Save pacing" });
    await user.clear(bestInput);
    await user.type(bestInput, "8");
    expect(
      screen.getByText(/Thresholds must be non-decreasing: Best <= Better <= Good/i),
    ).toBeInTheDocument();
    expect(savePacingBtn).toBeDisabled();

    await user.clear(bestInput);
    await user.type(bestInput, "1.5");
    expect(savePacingBtn).toBeEnabled();
    await user.click(savePacingBtn);

    await waitFor(() =>
      expect(
        mock.putPayloads.some(
          (p) =>
            p.pacing_sections?.best_until_min === 1.5 &&
            p.pacing_sections?.better_until_min === 5 &&
            p.pacing_sections?.good_until_min === 10,
        ),
      ).toBe(true),
    );
  });

  it("saves optional Pexels and Unsplash API keys cleanly", async () => {
    const mock = installSettingsFetchMock(makeSettings());
    const onSettingsSaved = vi.fn();
    const user = userEvent.setup();
    render(
      <SettingsScreen settings={mock.getState()} onSettingsSaved={onSettingsSaved} />,
    );

    const pexelsInput = screen.getByLabelText(/Pexels API Key/i);
    await user.type(pexelsInput, "px_test_key_1234");
    const pexelsCard = pexelsInput.closest("div")?.parentElement as HTMLElement;
    await user.click(within(pexelsCard).getByRole("button", { name: "Save" }));

    await waitFor(() =>
      expect(
        mock.putPayloads.some((p) => p.pexels_api_key === "px_test_key_1234"),
      ).toBe(true),
    );

    const unsplashInput = screen.getByLabelText(/Unsplash Access Key/i);
    await user.type(unsplashInput, "un_test_key_5678");
    const unsplashCard = unsplashInput.closest("div")?.parentElement as HTMLElement;
    await user.click(within(unsplashCard).getByRole("button", { name: "Save" }));

    await waitFor(() =>
      expect(
        mock.putPayloads.some(
          (p) => p.unsplash_access_key === "un_test_key_5678",
        ),
      ).toBe(true),
    );
  });
});
