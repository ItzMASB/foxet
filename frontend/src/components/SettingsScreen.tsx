import {
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  Cpu,
  ExternalLink,
  Image as ImageIcon,
  KeyRound,
  Loader2,
  ShieldCheck,
  Sliders,
  Sparkles,
  Trash2,
  XCircle,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { testAiSlot, updateSettings } from "../api/client";
import type {
  AIProviderSlotUpdate,
  PacingSections,
  PublicAIProviderSlot,
  SettingsResponse,
  SettingsUpdateRequest,
  TestAIProviderRequest,
  TestAIProviderResponse,
  VisualScoringMode,
} from "../types/contract";

interface SettingsScreenProps {
  settings: SettingsResponse | null;
  onSettingsSaved: (updated: SettingsResponse, notice?: string) => void;
}

interface StockKeyState {
  coverr: string;
  pixabay: string;
  smithsonian: string;
  europeana: string;
}

interface SlotDraft {
  apiKey: string;
  model: string;
  baseUrl: string;
}

type StockFieldKey = keyof StockKeyState;

const FALLBACK_AI_SLOTS: PublicAIProviderSlot[] = [
  {
    id: "gemini_1",
    name: "Google Gemini #1",
    provider: "gemini",
    enabled: true,
    priority: 1,
    configured: false,
    masked_key: null,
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
    resolved_model: "openai/gpt-oss-20b",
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
    resolved_model: "auto (first installed)",
    base_url: "http://127.0.0.1:11434",
  },
];

function sortSlots(slots: PublicAIProviderSlot[]): PublicAIProviderSlot[] {
  return [...slots].sort((a, b) => a.priority - b.priority);
}

function validatePacingSections(sections: PacingSections): string | null {
  const { best_until_min, better_until_min, good_until_min } = sections;
  if (
    !Number.isFinite(best_until_min) ||
    !Number.isFinite(better_until_min) ||
    !Number.isFinite(good_until_min)
  ) {
    return "All pacing section thresholds must be valid numbers.";
  }
  if (best_until_min <= 0 || better_until_min <= 0 || good_until_min <= 0) {
    return "All pacing section thresholds must be greater than 0 minutes.";
  }
  if (best_until_min > better_until_min || better_until_min > good_until_min) {
    return "Thresholds must be non-decreasing: Best <= Better <= Good.";
  }
  return null;
}

export function SettingsScreen({
  settings,
  onSettingsSaved,
}: SettingsScreenProps) {
  const [stockDrafts, setStockDrafts] = useState<StockKeyState>({
    coverr: "",
    pixabay: "",
    smithsonian: "",
    europeana: "",
  });
  const [savingStockField, setSavingStockField] =
    useState<StockFieldKey | null>(null);
  const [stockNotice, setStockNotice] = useState<string | null>(null);
  const [stockError, setStockError] = useState<string | null>(null);

  const serverSlots = useMemo(
    () =>
      sortSlots(
        settings?.ai_providers && settings.ai_providers.length > 0
          ? settings.ai_providers
          : FALLBACK_AI_SLOTS,
      ),
    [settings?.ai_providers],
  );

  const [slotDrafts, setSlotDrafts] = useState<Record<string, SlotDraft>>({});
  const [savingSlotId, setSavingSlotId] = useState<string | null>(null);
  const [testingSlotId, setTestingSlotId] = useState<string | null>(null);
  const [testResults, setTestResults] = useState<
    Record<string, TestAIProviderResponse | { error: string }>
  >({});
  const [aiError, setAiError] = useState<string | null>(null);
  const [confirmClearAllAi, setConfirmClearAllAi] = useState(false);
  const [clearingAllAi, setClearingAllAi] = useState(false);

  const [scoringMode, setScoringMode] = useState<VisualScoringMode>(
    settings?.visual_scoring_mode ?? "lite",
  );
  const [aiClipVerification, setAiClipVerification] = useState<boolean>(
    settings?.ai_clip_verification ?? true,
  );
  const [enableRealPhotos, setEnableRealPhotos] = useState<boolean>(
    settings?.enable_real_photos ?? true,
  );
  const [savingVisual, setSavingVisual] = useState(false);
  const [visualError, setVisualError] = useState<string | null>(null);

  const [bestUntilMin, setBestUntilMin] = useState<string>(
    String(settings?.pacing_sections?.best_until_min ?? 2),
  );
  const [betterUntilMin, setBetterUntilMin] = useState<string>(
    String(settings?.pacing_sections?.better_until_min ?? 5),
  );
  const [goodUntilMin, setGoodUntilMin] = useState<string>(
    String(settings?.pacing_sections?.good_until_min ?? 10),
  );
  const [savingPacing, setSavingPacing] = useState(false);
  const [pacingSubmitError, setPacingSubmitError] = useState<string | null>(
    null,
  );

  // Synchronize controlled state cleanly when server settings refresh
  useEffect(() => {
    if (!settings) {
      return;
    }
    setScoringMode(settings.visual_scoring_mode);
    setAiClipVerification(settings.ai_clip_verification ?? true);
    setEnableRealPhotos(settings.enable_real_photos ?? true);
    if (settings.pacing_sections) {
      setBestUntilMin(String(settings.pacing_sections.best_until_min));
      setBetterUntilMin(String(settings.pacing_sections.better_until_min));
      setGoodUntilMin(String(settings.pacing_sections.good_until_min));
    }
    setSlotDrafts((prev) => {
      const next: Record<string, SlotDraft> = {};
      for (const slot of settings.ai_providers ?? FALLBACK_AI_SLOTS) {
        next[slot.id] = {
          apiKey: prev[slot.id]?.apiKey ?? "",
          model: slot.model ?? "",
          baseUrl: slot.base_url ?? (slot.provider === "ollama" ? "http://127.0.0.1:11434" : ""),
        };
      }
      return next;
    });
  }, [settings]);

  const getSlotDraft = (slot: PublicAIProviderSlot): SlotDraft => {
    return (
      slotDrafts[slot.id] ?? {
        apiKey: "",
        model: slot.model ?? "",
        baseUrl:
          slot.base_url ??
          (slot.provider === "ollama" ? "http://127.0.0.1:11434" : ""),
      }
    );
  };

  const updateSlotDraft = (slotId: string, patch: Partial<SlotDraft>) => {
    const slot = serverSlots.find((item) => item.id === slotId);
    setSlotDrafts((prev) => ({
      ...prev,
      [slotId]: {
        apiKey: prev[slotId]?.apiKey ?? "",
        model: prev[slotId]?.model ?? (slot?.model ?? ""),
        baseUrl:
          prev[slotId]?.baseUrl ??
          (slot?.base_url ??
            (slot?.provider === "ollama" ? "http://127.0.0.1:11434" : "")),
        ...patch,
      },
    }));
  };

  const handleSaveStockKey = async (field: StockFieldKey, label: string) => {
    const raw = stockDrafts[field].trim();
    if (!raw) {
      setStockError(`Enter a ${label} API key before saving, or use Clear.`);
      return;
    }
    setSavingStockField(field);
    setStockError(null);
    setStockNotice(null);
    try {
      const payload: SettingsUpdateRequest = {};
      if (field === "pixabay") payload.pixabay_api_key = raw;
      if (field === "coverr") payload.coverr_api_key = raw;
      if (field === "smithsonian") payload.smithsonian_api_key = raw;
      if (field === "europeana") payload.europeana_api_key = raw;
      const updated = await updateSettings(payload);
      setStockDrafts((prev) => ({ ...prev, [field]: "" }));
      setStockNotice(`${label} API key saved.`);
      onSettingsSaved(updated, `${label} API key saved.`);
    } catch (err) {
      setStockError(
        err instanceof Error ? err.message : `Failed to save ${label} key`,
      );
    } finally {
      setSavingStockField(null);
    }
  };

  const handleClearStockKey = async (field: StockFieldKey, label: string) => {
    setSavingStockField(field);
    setStockError(null);
    setStockNotice(null);
    try {
      const payload: SettingsUpdateRequest = {};
      if (field === "pixabay") payload.pixabay_api_key = "";
      if (field === "coverr") payload.coverr_api_key = "";
      if (field === "smithsonian") payload.smithsonian_api_key = "";
      if (field === "europeana") payload.europeana_api_key = "";
      const updated = await updateSettings(payload);
      setStockDrafts((prev) => ({ ...prev, [field]: "" }));
      setStockNotice(`${label} API key cleared.`);
      onSettingsSaved(updated, `${label} API key cleared.`);
    } catch (err) {
      setStockError(
        err instanceof Error ? err.message : `Failed to clear ${label} key`,
      );
    } finally {
      setSavingStockField(null);
    }
  };

  const handleToggleSlot = async (slot: PublicAIProviderSlot) => {
    setSavingSlotId(slot.id);
    setAiError(null);
    try {
      const updated = await updateSettings({
        ai_providers: [{ id: slot.id, enabled: !slot.enabled }],
      });
      onSettingsSaved(
        updated,
        `${slot.name} ${!slot.enabled ? "enabled" : "disabled"}.`,
      );
    } catch (err) {
      setAiError(
        err instanceof Error ? err.message : "Failed to update AI provider",
      );
    } finally {
      setSavingSlotId(null);
    }
  };

  const handleMoveSlot = async (index: number, direction: -1 | 1) => {
    const targetIndex = index + direction;
    if (targetIndex < 0 || targetIndex >= serverSlots.length) {
      return;
    }
    const reordered = [...serverSlots];
    const [moved] = reordered.splice(index, 1);
    reordered.splice(targetIndex, 0, moved);

    const payloadSlots: AIProviderSlotUpdate[] = reordered.map((slot, idx) => ({
      id: slot.id,
      priority: idx + 1,
    }));

    setSavingSlotId(moved.id);
    setAiError(null);
    try {
      const updated = await updateSettings({ ai_providers: payloadSlots });
      onSettingsSaved(updated, `Updated priority order for ${moved.name}.`);
    } catch (err) {
      setAiError(
        err instanceof Error ? err.message : "Failed to reorder AI slots",
      );
    } finally {
      setSavingSlotId(null);
    }
  };

  const handleSaveSlot = async (slot: PublicAIProviderSlot) => {
    const draft = getSlotDraft(slot);
    const updatePayload: AIProviderSlotUpdate = {
      id: slot.id,
      model: draft.model.trim() || "",
    };
    if (draft.apiKey.trim()) {
      updatePayload.api_key = draft.apiKey.trim();
    }
    if (slot.provider === "ollama") {
      updatePayload.base_url =
        draft.baseUrl.trim() || "http://127.0.0.1:11434";
    }

    setSavingSlotId(slot.id);
    setAiError(null);
    try {
      const updated = await updateSettings({ ai_providers: [updatePayload] });
      updateSlotDraft(slot.id, { apiKey: "" });
      onSettingsSaved(updated, `Saved settings for ${slot.name}.`);
    } catch (err) {
      setAiError(
        err instanceof Error ? err.message : `Failed to save ${slot.name}`,
      );
    } finally {
      setSavingSlotId(null);
    }
  };

  const handleClearSlotKey = async (slot: PublicAIProviderSlot) => {
    setSavingSlotId(slot.id);
    setAiError(null);
    try {
      const updated = await updateSettings({
        ai_providers: [{ id: slot.id, api_key: "" }],
      });
      updateSlotDraft(slot.id, { apiKey: "" });
      onSettingsSaved(updated, `Cleared API key for ${slot.name}.`);
    } catch (err) {
      setAiError(
        err instanceof Error ? err.message : `Failed to clear ${slot.name} key`,
      );
    } finally {
      setSavingSlotId(null);
    }
  };

  const handleTestSlot = async (slot: PublicAIProviderSlot) => {
    const draft = getSlotDraft(slot);
    const payload: TestAIProviderRequest = {};
    // Only send api_key if user typed an unsaved key; omit so backend uses saved key.
    if (draft.apiKey.trim()) {
      payload.api_key = draft.apiKey.trim();
    }
    if (draft.model.trim() !== (slot.model ?? "")) {
      payload.model = draft.model.trim() || null;
    }
    if (
      slot.provider === "ollama" &&
      draft.baseUrl.trim() !== (slot.base_url ?? "")
    ) {
      payload.base_url = draft.baseUrl.trim() || null;
    }

    setTestingSlotId(slot.id);
    setAiError(null);
    try {
      const result = await testAiSlot(slot.id, payload);
      setTestResults((prev) => ({ ...prev, [slot.id]: result }));
    } catch (err) {
      setTestResults((prev) => ({
        ...prev,
        [slot.id]: {
          error:
            err instanceof Error ? err.message : "Connectivity check failed",
        },
      }));
    } finally {
      setTestingSlotId(null);
    }
  };

  const handleRemoveAllAiKeys = async () => {
    const updates: AIProviderSlotUpdate[] = serverSlots
      .filter((slot) => slot.provider !== "ollama")
      .map((slot) => ({ id: slot.id, api_key: "" }));

    setClearingAllAi(true);
    setAiError(null);
    try {
      const updated = await updateSettings({ ai_providers: updates });
      setSlotDrafts((prev) => {
        const next: Record<string, SlotDraft> = {};
        for (const [id, value] of Object.entries(prev)) {
          next[id] = { ...value, apiKey: "" };
        }
        return next;
      });
      setConfirmClearAllAi(false);
      onSettingsSaved(updated, "All saved AI provider keys were removed.");
    } catch (err) {
      setAiError(
        err instanceof Error ? err.message : "Failed to remove all AI keys",
      );
    } finally {
      setClearingAllAi(false);
    }
  };

  const handleSaveVisualSettings = async () => {
    setSavingVisual(true);
    setVisualError(null);
    try {
      const updated = await updateSettings({
        visual_scoring_mode: scoringMode,
        ai_clip_verification: aiClipVerification,
        enable_real_photos: enableRealPhotos,
      });
      onSettingsSaved(updated, "Visual check & photo settings saved.");
    } catch (err) {
      setVisualError(
        err instanceof Error
          ? err.message
          : "Failed to save visual verification settings",
      );
    } finally {
      setSavingVisual(false);
    }
  };

  const parsedPacing: PacingSections = {
    best_until_min: Number(bestUntilMin),
    better_until_min: Number(betterUntilMin),
    good_until_min: Number(goodUntilMin),
  };
  const pacingValidationError = validatePacingSections(parsedPacing);

  const handleSavePacing = async () => {
    if (pacingValidationError) {
      setPacingSubmitError(pacingValidationError);
      return;
    }
    setSavingPacing(true);
    setPacingSubmitError(null);
    try {
      const updated = await updateSettings({
        pacing_sections: parsedPacing,
      });
      onSettingsSaved(updated, "Pacing section thresholds saved.");
    } catch (err) {
      setPacingSubmitError(
        err instanceof Error
          ? err.message
          : "Failed to save pacing sections",
      );
    } finally {
      setSavingPacing(false);
    }
  };

  const stockItems: Array<{
    field: StockFieldKey;
    label: string;
    placeholder: string;
    configured: boolean;
    masked: string | null;
    description: string;
    linkUrl: string;
    linkLabel: string;
    attributionText?: string;
    attributionUrl?: string;
    optionalTag?: boolean;
  }> = [
    {
      field: "pixabay",
      label: "Pixabay API Key",
      placeholder: "Enter Pixabay API key",
      configured: Boolean(settings?.keys.pixabay.configured),
      masked: settings?.keys.pixabay.masked ?? null,
      description:
        "Powers HD commercial-safe stock video and fallback photo discovery.",
      linkUrl: "https://pixabay.com/api/docs/",
      linkLabel: "Get a Pixabay key",
    },
    {
      field: "coverr",
      label: "Coverr API Key",
      placeholder: "Enter Coverr API key",
      configured: Boolean(settings?.keys.coverr.configured),
      masked: settings?.keys.coverr.masked ?? null,
      description:
        "Free API keys at coverr.co/developers (50 requests/hour free tier, non-AI curated HD videos).",
      linkUrl: "https://coverr.co/developers",
      linkLabel: "coverr.co/developers",
      attributionText: "Videos by Coverr",
      attributionUrl: "https://coverr.co",
    },
    {
      field: "smithsonian",
      label: "Smithsonian API Key",
      placeholder: "Enter api.data.gov key for Smithsonian",
      configured: Boolean(settings?.keys.smithsonian.configured),
      masked: settings?.keys.smithsonian.masked ?? null,
      description:
        "Free CC0 museum, science, and history archive photos via api.data.gov/signup.",
      linkUrl: "https://api.data.gov/signup/",
      linkLabel: "api.data.gov/signup",
      optionalTag: true,
    },
    {
      field: "europeana",
      label: "Europeana API Key",
      placeholder: "Enter Europeana wskey",
      configured: Boolean(settings?.keys.europeana.configured),
      masked: settings?.keys.europeana.masked ?? null,
      description:
        "Free open-licensed cultural heritage and historical archive photos at europeana.eu.",
      linkUrl: "https://pro.europeana.eu/page/get-api",
      linkLabel: "europeana.eu",
      optionalTag: true,
    },
  ];

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
          Settings
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
          API keys stay stored locally on this machine, masked in responses, and
          never appear in diagnostics.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-2 lg:items-start">
        {/* LEFT COLUMN: Stock Media & Photo Archives */}
        <section className="glass-card space-y-5 p-6">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-amber-500/15 text-amber-600 dark:text-amber-300">
              <KeyRound className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-bold text-slate-900 dark:text-white">
                Stock Media &amp; Photo Archives
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Configure commercial-safe video providers and optional museum
                photo archives.
              </p>
            </div>
          </div>

          {stockNotice && (
            <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-700 dark:text-emerald-200">
              {stockNotice}
            </div>
          )}

          {stockError && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-200">
              {stockError}
            </div>
          )}

          <div className="space-y-4">
            {stockItems.map((item) => {
              const inputId = `stock-key-${item.field}`;
              const isSaving = savingStockField === item.field;
              return (
                <div
                  key={item.field}
                  className="rounded-2xl border border-slate-200/80 bg-white/60 p-4 dark:border-white/10 dark:bg-slate-900/40"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <label
                      htmlFor={inputId}
                      className="text-sm font-semibold text-slate-900 dark:text-white"
                    >
                      {item.label}
                      {item.optionalTag && (
                        <span className="ml-1.5 text-xs font-normal text-slate-500 dark:text-slate-400">
                          (optional)
                        </span>
                      )}
                    </label>

                    <span
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                        item.configured
                          ? "bg-emerald-500/15 text-emerald-700 dark:bg-emerald-400/15 dark:text-emerald-300"
                          : "bg-slate-200/80 text-slate-600 dark:bg-white/10 dark:text-slate-300"
                      }`}
                    >
                      {item.configured ? "Active" : "Not set"}
                    </span>
                  </div>

                  <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                    {item.description}{" "}
                    <a
                      href={item.linkUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-0.5 font-medium text-amber-700 hover:underline dark:text-amber-300"
                    >
                      <span>{item.linkLabel}</span>
                      <ExternalLink className="h-3 w-3" />
                    </a>
                    {item.attributionText && item.attributionUrl && (
                      <>
                        {" · "}
                        <a
                          href={item.attributionUrl}
                          target="_blank"
                          rel="noreferrer"
                          className="font-medium text-slate-700 hover:underline dark:text-slate-200"
                        >
                          {item.attributionText}
                        </a>
                      </>
                    )}
                  </p>

                  {item.configured && item.masked && (
                    <p className="mt-2 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                      Saved: {item.masked}
                    </p>
                  )}

                  <div className="mt-3 flex flex-wrap items-center gap-2">
                    <input
                      id={inputId}
                      type="password"
                      value={stockDrafts[item.field]}
                      onChange={(event) =>
                        setStockDrafts((prev) => ({
                          ...prev,
                          [item.field]: event.target.value,
                        }))
                      }
                      placeholder={
                        item.configured ? "Enter new key to replace" : item.placeholder
                      }
                      className="glass-input min-w-0 flex-1 px-3 py-1.5 text-sm"
                    />
                    <button
                      type="button"
                      onClick={() => void handleSaveStockKey(item.field, item.label)}
                      disabled={isSaving}
                      className="primary-gradient-btn px-3 py-1.5 text-xs font-semibold disabled:opacity-60"
                    >
                      {isSaving ? "Saving..." : "Save"}
                    </button>
                    {item.configured && (
                      <button
                        type="button"
                        onClick={() =>
                          void handleClearStockKey(item.field, item.label)
                        }
                        disabled={isSaving}
                        aria-label={`Clear ${item.label}`}
                        className="glass-btn px-3 py-1.5 text-xs font-semibold text-rose-600 dark:text-rose-300"
                      >
                        Clear
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Built-in no-key archives info card */}
          <div className="rounded-2xl border border-sky-500/30 bg-sky-500/10 p-4 text-xs text-sky-900 dark:border-sky-400/20 dark:bg-sky-500/10 dark:text-sky-100">
            <div className="flex items-start gap-2.5">
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-sky-600 dark:text-sky-300" />
              <div>
                <p className="font-semibold">No-key photo archives active</p>
                <p className="mt-1 leading-relaxed opacity-90">
                  <strong>Openverse</strong>, <strong>Wikimedia Commons</strong>
                  , <strong>Wikipedia</strong>, and{" "}
                  <strong>NASA Image Library</strong> require no API keys and
                  stay active automatically for real people, landmarks, and
                  events.
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* RIGHT COLUMN: AI Providers + Quality/Pacing */}
        <div className="space-y-6">
          {/* AI Providers Multi-Failover */}
          <section className="glass-card space-y-4 p-6">
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-amber-500/15 text-amber-600 dark:text-amber-300">
                <Sparkles className="h-5 w-5" />
              </div>
              <div>
                <h2 className="text-base font-bold text-slate-900 dark:text-white">
                  AI Providers (Multi-Failover)
                </h2>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Evaluated top-to-bottom in priority order with automatic
                  failover on quota, rate-limit (429), or network errors.
                </p>
              </div>
            </div>

            {aiError && (
              <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-200">
                {aiError}
              </div>
            )}

            <div className="space-y-3">
              {serverSlots.map((slot, index) => {
                const draft = getSlotDraft(slot);
                const isOllama = slot.provider === "ollama";
                const isSavingSlot = savingSlotId === slot.id;
                const isTestingSlot = testingSlotId === slot.id;
                const testResult = testResults[slot.id];

                const statusLabel = isOllama
                  ? "No key needed"
                  : slot.configured
                    ? "Key saved"
                    : "Not set";
                const statusClass = isOllama
                  ? "bg-sky-500/15 text-sky-700 dark:bg-sky-400/15 dark:text-sky-300"
                  : slot.configured
                    ? "bg-emerald-500/15 text-emerald-700 dark:bg-emerald-400/15 dark:text-emerald-300"
                    : "bg-slate-200/80 text-slate-600 dark:bg-white/10 dark:text-slate-300";

                return (
                  <div
                    key={slot.id}
                    data-testid={`ai-slot-${slot.id}`}
                    className={`rounded-2xl border p-4 transition ${
                      slot.enabled
                        ? "border-slate-200/90 bg-white/70 dark:border-white/15 dark:bg-slate-900/50"
                        : "border-slate-200/50 bg-white/35 opacity-80 dark:border-white/5 dark:bg-slate-900/25"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] font-bold text-amber-800 dark:bg-amber-400/15 dark:text-amber-300">
                          Priority {index + 1}
                        </span>
                        <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                          {slot.name}
                        </h3>
                        <span
                          className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${statusClass}`}
                        >
                          {statusLabel}
                        </span>
                      </div>

                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          aria-label={`Move ${slot.name} up`}
                          disabled={index === 0 || Boolean(savingSlotId)}
                          onClick={() => void handleMoveSlot(index, -1)}
                          className="glass-btn inline-flex h-7 w-7 items-center justify-center p-0 disabled:opacity-40"
                        >
                          <ArrowUp className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          aria-label={`Move ${slot.name} down`}
                          disabled={
                            index === serverSlots.length - 1 ||
                            Boolean(savingSlotId)
                          }
                          onClick={() => void handleMoveSlot(index, 1)}
                          className="glass-btn inline-flex h-7 w-7 items-center justify-center p-0 disabled:opacity-40"
                        >
                          <ArrowDown className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          role="switch"
                          aria-checked={slot.enabled}
                          aria-label={`Toggle ${slot.name}`}
                          disabled={Boolean(savingSlotId)}
                          onClick={() => void handleToggleSlot(slot)}
                          className={`ml-1 rounded-full px-2.5 py-1 text-[11px] font-semibold transition ${
                            slot.enabled
                              ? "bg-emerald-600 text-white"
                              : "bg-slate-300/80 text-slate-700 dark:bg-white/10 dark:text-slate-300"
                          }`}
                        >
                          {slot.enabled ? "On" : "Off"}
                        </button>
                      </div>
                    </div>

                    {!isOllama && slot.configured && slot.masked_key && (
                      <p className="mt-1.5 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                        Saved key: {slot.masked_key} · Active model:{" "}
                        {slot.resolved_model}
                      </p>
                    )}

                    <div className="mt-3 grid gap-2.5 sm:grid-cols-2">
                      {!isOllama ? (
                        <div>
                          <label
                            htmlFor={`ai-key-${slot.id}`}
                            className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400"
                          >
                            API Key
                          </label>
                          <input
                            id={`ai-key-${slot.id}`}
                            type="password"
                            value={draft.apiKey}
                            onChange={(event) =>
                              updateSlotDraft(slot.id, {
                                apiKey: event.target.value,
                              })
                            }
                            placeholder={
                              slot.configured
                                ? "Enter new key to replace"
                                : `Enter ${slot.name} key`
                            }
                            className="glass-input mt-1 w-full px-3 py-1.5 text-xs"
                          />
                        </div>
                      ) : (
                        <div>
                          <label
                            htmlFor={`ai-url-${slot.id}`}
                            className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400"
                          >
                            Base URL
                          </label>
                          <input
                            id={`ai-url-${slot.id}`}
                            type="text"
                            value={draft.baseUrl}
                            onChange={(event) =>
                              updateSlotDraft(slot.id, {
                                baseUrl: event.target.value,
                              })
                            }
                            placeholder="http://127.0.0.1:11434"
                            className="glass-input mt-1 w-full px-3 py-1.5 text-xs"
                          />
                        </div>
                      )}

                      <div>
                        <label
                          htmlFor={`ai-model-${slot.id}`}
                          className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400"
                        >
                          Model (optional)
                        </label>
                        <input
                          id={`ai-model-${slot.id}`}
                          type="text"
                          value={draft.model}
                          onChange={(event) =>
                            updateSlotDraft(slot.id, {
                              model: event.target.value,
                            })
                          }
                          placeholder={`Auto (${slot.resolved_model})`}
                          className="glass-input mt-1 w-full px-3 py-1.5 text-xs"
                        />
                      </div>
                    </div>

                    <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          onClick={() => void handleTestSlot(slot)}
                          disabled={isTestingSlot}
                          aria-label={`Test ${slot.name}`}
                          className="glass-btn inline-flex items-center gap-1.5 px-3 py-1 text-xs font-semibold"
                        >
                          {isTestingSlot ? (
                            <Loader2 className="h-3 w-3 animate-spin" />
                          ) : (
                            <Cpu className="h-3 w-3" />
                          )}
                          <span>Test</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleSaveSlot(slot)}
                          disabled={isSavingSlot}
                          aria-label={`Save ${slot.name}`}
                          className="primary-gradient-btn px-3 py-1 text-xs font-semibold disabled:opacity-60"
                        >
                          {isSavingSlot ? "Saving..." : "Save"}
                        </button>
                        {!isOllama && slot.configured && (
                          <button
                            type="button"
                            onClick={() => void handleClearSlotKey(slot)}
                            disabled={isSavingSlot}
                            aria-label={`Clear ${slot.name} key`}
                            className="glass-btn px-2.5 py-1 text-xs font-semibold text-rose-600 dark:text-rose-300"
                          >
                            Clear
                          </button>
                        )}
                      </div>

                      {testResult && (
                        <div className="text-xs">
                          {"error" in testResult ? (
                            <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 px-2.5 py-0.5 font-medium text-rose-700 dark:text-rose-300">
                              <XCircle className="h-3 w-3" />
                              {testResult.error}
                            </span>
                          ) : testResult.ok ? (
                            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-medium text-emerald-700 dark:text-emerald-300">
                              <CheckCircle2 className="h-3 w-3" />
                              OK · {testResult.model} · {testResult.latency_ms}
                              ms
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 px-2.5 py-0.5 font-medium text-rose-700 dark:text-rose-300">
                              <XCircle className="h-3 w-3" />
                              {testResult.message}
                            </span>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Remove all AI keys footer action */}
            <div className="border-t border-slate-200/80 pt-4 dark:border-white/10">
              {!confirmClearAllAi ? (
                <button
                  type="button"
                  onClick={() => setConfirmClearAllAi(true)}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-semibold text-rose-700 transition hover:bg-rose-500/20 dark:text-rose-300"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  <span>Remove all AI keys</span>
                </button>
              ) : (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs">
                  <span className="font-medium text-rose-800 dark:text-rose-200">
                    Clear all saved Gemini, OpenRouter, and Groq API keys?
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setConfirmClearAllAi(false)}
                      disabled={clearingAllAi}
                      className="glass-btn px-2.5 py-1 text-xs font-semibold"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleRemoveAllAiKeys()}
                      disabled={clearingAllAi}
                      className="rounded-lg bg-rose-600 px-3 py-1 text-xs font-semibold text-white hover:bg-rose-500 disabled:opacity-60"
                    >
                      {clearingAllAi ? "Removing..." : "Confirm remove all"}
                    </button>
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Visual Check & Real Photos */}
          <section className="glass-card space-y-4 p-6">
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-amber-500/15 text-amber-600 dark:text-amber-300">
                <ImageIcon className="h-5 w-5" />
              </div>
              <div>
                <h2 className="text-base font-bold text-slate-900 dark:text-white">
                  Visual Check &amp; Real Photos
                </h2>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Control how Foxet verifies clip accuracy and prioritizes real
                  archival photography.
                </p>
              </div>
            </div>

            {visualError && (
              <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-200">
                {visualError}
              </div>
            )}

            <div>
              <label
                htmlFor="visual-scoring-mode"
                className="block text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400"
              >
                Visual scoring mode
              </label>
              <select
                id="visual-scoring-mode"
                value={scoringMode}
                onChange={(event) =>
                  setScoringMode(event.target.value as VisualScoringMode)
                }
                className="glass-input mt-1.5 w-full px-3 py-2 text-sm font-medium"
              >
                <option value="gemini_vision">
                  AI Vision Verification (Gemini / Vision)
                </option>
                <option value="full">Local Visual Check (OpenCLIP)</option>
                <option value="lite">Metadata Only (Lite)</option>
              </select>
            </div>

            <div className="space-y-2.5 pt-1">
              <label className="flex cursor-pointer items-center gap-2.5 text-sm text-slate-800 dark:text-slate-200">
                <input
                  type="checkbox"
                  checked={aiClipVerification}
                  onChange={(event) =>
                    setAiClipVerification(event.target.checked)
                  }
                  className="h-4 w-4 rounded border-slate-300 text-amber-600 focus:ring-amber-500"
                />
                <span>AI clip verification (accuracy)</span>
              </label>

              <label className="flex cursor-pointer items-center gap-2.5 text-sm text-slate-800 dark:text-slate-200">
                <input
                  type="checkbox"
                  checked={enableRealPhotos}
                  onChange={(event) =>
                    setEnableRealPhotos(event.target.checked)
                  }
                  className="h-4 w-4 rounded border-slate-300 text-amber-600 focus:ring-amber-500"
                />
                <span>Real photos for key people, places and events</span>
              </label>
            </div>

            <div className="flex justify-end pt-1">
              <button
                type="button"
                onClick={() => void handleSaveVisualSettings()}
                disabled={savingVisual}
                className="primary-gradient-btn px-4 py-2 text-xs font-semibold disabled:opacity-60"
              >
                {savingVisual ? "Saving..." : "Save visual settings"}
              </button>
            </div>
          </section>

          {/* Pacing Sections */}
          <section className="glass-card space-y-4 p-6">
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-amber-500/15 text-amber-600 dark:text-amber-300">
                <Sliders className="h-5 w-5" />
              </div>
              <div>
                <h2 className="text-base font-bold text-slate-900 dark:text-white">
                  Pacing Sections
                </h2>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Opening sections cut tighter for retention while later
                  minutes gradually relax. Values must stay positive and
                  non-decreasing.
                </p>
              </div>
            </div>

            {(pacingValidationError || pacingSubmitError) && (
              <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-200">
                {pacingSubmitError ?? pacingValidationError}
              </div>
            )}

            <div className="grid gap-3 sm:grid-cols-3">
              <div>
                <label
                  htmlFor="pacing-best-until"
                  className="block text-xs font-semibold text-slate-700 dark:text-slate-200"
                >
                  Best until (min)
                </label>
                <input
                  id="pacing-best-until"
                  type="number"
                  step="0.5"
                  min="0.1"
                  value={bestUntilMin}
                  onChange={(event) => {
                    setBestUntilMin(event.target.value);
                    setPacingSubmitError(null);
                  }}
                  className="glass-input mt-1 w-full px-3 py-1.5 text-sm"
                />
              </div>

              <div>
                <label
                  htmlFor="pacing-better-until"
                  className="block text-xs font-semibold text-slate-700 dark:text-slate-200"
                >
                  Better until (min)
                </label>
                <input
                  id="pacing-better-until"
                  type="number"
                  step="0.5"
                  min="0.1"
                  value={betterUntilMin}
                  onChange={(event) => {
                    setBetterUntilMin(event.target.value);
                    setPacingSubmitError(null);
                  }}
                  className="glass-input mt-1 w-full px-3 py-1.5 text-sm"
                />
              </div>

              <div>
                <label
                  htmlFor="pacing-good-until"
                  className="block text-xs font-semibold text-slate-700 dark:text-slate-200"
                >
                  Good until (min)
                </label>
                <input
                  id="pacing-good-until"
                  type="number"
                  step="0.5"
                  min="0.1"
                  value={goodUntilMin}
                  onChange={(event) => {
                    setGoodUntilMin(event.target.value);
                    setPacingSubmitError(null);
                  }}
                  className="glass-input mt-1 w-full px-3 py-1.5 text-sm"
                />
              </div>
            </div>

            <div className="flex justify-end pt-1">
              <button
                type="button"
                onClick={() => void handleSavePacing()}
                disabled={savingPacing || Boolean(pacingValidationError)}
                className="primary-gradient-btn px-4 py-2 text-xs font-semibold disabled:opacity-60"
              >
                {savingPacing ? "Saving..." : "Save pacing"}
              </button>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
