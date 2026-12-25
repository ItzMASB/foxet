import {
  Activity,
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  Cpu,
  ExternalLink,
  FileArchive,
  FolderOpen,
  Image as ImageIcon,
  KeyRound,
  Loader2,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sliders,
  Sparkles,
  Trash2,
  XCircle,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import {
  downloadDiagnosticsZip,
  getDiagnosticsExportUrl,
  getProvidersHealth,
  testAiSlot,
  testPixabaySlot,
  updateSettings,
} from "../api/client";
import { isTauriRuntime, openLogsFolder } from "../lib/desktop";
import type {
  AIProviderSlotUpdate,
  PacingSections,
  PixabayKeySlotUpdate,
  ProviderHealthItem,
  ProviderHealthStatus,
  ProvidersHealthResponse,
  PublicAIProviderSlot,
  PublicPixabayKeySlot,
  SettingsResponse,
  SettingsUpdateRequest,
  TestAIProviderRequest,
  TestAIProviderResponse,
  TestPixabaySlotRequest,
  TestPixabaySlotResponse,
  VisualScoringMode,
} from "../types/contract";

interface SettingsScreenProps {
  settings: SettingsResponse | null;
  onSettingsSaved: (updated: SettingsResponse, notice?: string) => void;
}

interface StockKeyState {
  pexels: string;
  coverr: string;
  unsplash: string;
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
    pexels: "",
    coverr: "",
    unsplash: "",
    smithsonian: "",
    europeana: "",
  });
  const [savingStockField, setSavingStockField] =
    useState<StockFieldKey | null>(null);
  const [stockNotice, setStockNotice] = useState<string | null>(null);
  const [stockError, setStockError] = useState<string | null>(null);

  const serverPixabaySlots = useMemo<PublicPixabayKeySlot[]>(() => {
    if (settings?.pixabay_key_slots && settings.pixabay_key_slots.length > 0) {
      return [...settings.pixabay_key_slots].sort(
        (a, b) => a.priority - b.priority,
      );
    }
    return [
      {
        id: "pixabay_1",
        name: "Pixabay #1",
        enabled: true,
        priority: 1,
        configured: Boolean(settings?.keys.pixabay.configured),
        masked_key: settings?.keys.pixabay.masked ?? null,
      },
    ];
  }, [settings?.pixabay_key_slots, settings?.keys.pixabay]);

  const [extraPixabaySlots, setExtraPixabaySlots] = useState<
    PublicPixabayKeySlot[]
  >([]);
  const [pixabayDrafts, setPixabayDrafts] = useState<Record<string, string>>(
    {},
  );
  const [savingPixabaySlotId, setSavingPixabaySlotId] = useState<string | null>(
    null,
  );
  const [testingPixabaySlotId, setTestingPixabaySlotId] = useState<
    string | null
  >(null);
  const [pixabayTestResults, setPixabayTestResults] = useState<
    Record<string, TestPixabaySlotResponse | { error: string }>
  >({});

  const pixabaySlots = useMemo<PublicPixabayKeySlot[]>(() => {
    const existingIds = new Set(serverPixabaySlots.map((slot) => slot.id));
    return [
      ...serverPixabaySlots,
      ...extraPixabaySlots.filter((slot) => !existingIds.has(slot.id)),
    ].sort((a, b) => a.priority - b.priority);
  }, [serverPixabaySlots, extraPixabaySlots]);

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

  const [liveHealth, setLiveHealth] = useState<ProvidersHealthResponse | null>(
    null,
  );
  const [checkingProviders, setCheckingProviders] = useState(false);
  const [providerHealthError, setProviderHealthError] = useState<string | null>(
    null,
  );
  const [exportingDiagnostics, setExportingDiagnostics] = useState(false);
  const [diagnosticsNotice, setDiagnosticsNotice] = useState<string | null>(
    null,
  );
  const [diagnosticsError, setDiagnosticsError] = useState<string | null>(null);
  const isDesktop = isTauriRuntime();

  const baselineHealthItems = useMemo<ProviderHealthItem[]>(() => {
    const enabledGeminiCount = serverSlots.filter(
      (s) => s.provider === "gemini" && s.enabled && s.configured,
    ).length;
    const anyGemini = serverSlots.some(
      (s) => s.provider === "gemini" && s.configured,
    );
    const enabledPixCount = pixabaySlots.filter(
      (s) => s.enabled && s.configured,
    ).length;
    const anyPix = pixabaySlots.some((s) => s.configured);
    const coverrConfigured = Boolean(settings?.keys.coverr.configured);
    const pexelsConfigured = Boolean(settings?.keys.pexels?.configured);
    const unsplashConfigured = Boolean(settings?.keys.unsplash?.configured);
    const realPhotosEnabled = settings?.enable_real_photos ?? true;

    return [
      {
        id: "gemini",
        name: "Gemini",
        status: enabledGeminiCount > 0 || anyGemini ? "amber" : "not_configured",
        configured: anyGemini,
        enabled: enabledGeminiCount > 0,
        latency_ms: null,
        message:
          enabledGeminiCount > 0
            ? `${enabledGeminiCount} active key slot(s) configured`
            : anyGemini
              ? "Saved key slots disabled"
              : "Not configured",
      },
      {
        id: "pixabay",
        name: "Pixabay",
        status: anyPix ? "amber" : "not_configured",
        configured: anyPix,
        enabled: enabledPixCount > 0,
        latency_ms: null,
        message:
          enabledPixCount > 0
            ? `${enabledPixCount} active key slot(s) configured`
            : anyPix
              ? "Saved key slots disabled"
              : "Not configured",
      },
      {
        id: "coverr",
        name: "Coverr",
        status: coverrConfigured ? "amber" : "not_configured",
        configured: coverrConfigured,
        enabled: coverrConfigured,
        latency_ms: null,
        message: coverrConfigured
          ? "Key saved — click Test All Providers to verify"
          : "Not configured",
      },
      {
        id: "pexels",
        name: "Pexels",
        status: pexelsConfigured ? "amber" : "not_configured",
        configured: pexelsConfigured,
        enabled: pexelsConfigured,
        latency_ms: null,
        message: pexelsConfigured
          ? "Key saved — click Test All Providers to verify"
          : "Optional (not configured)",
      },
      {
        id: "unsplash",
        name: "Unsplash",
        status: unsplashConfigured ? "amber" : "not_configured",
        configured: unsplashConfigured,
        enabled: unsplashConfigured,
        latency_ms: null,
        message: unsplashConfigured
          ? "Key saved — click Test All Providers to verify"
          : "Optional (not configured)",
      },
      {
        id: "wikipedia",
        name: "Wikipedia",
        status: realPhotosEnabled ? "green" : "amber",
        configured: true,
        enabled: realPhotosEnabled,
        latency_ms: null,
        message: realPhotosEnabled
          ? "No key required (active)"
          : "Real photos disabled in settings",
      },
    ];
  }, [serverSlots, pixabaySlots, settings]);

  const displayedProviders = liveHealth?.providers ?? baselineHealthItems;

  const handleTestAllProviders = async () => {
    setCheckingProviders(true);
    setProviderHealthError(null);
    try {
      const report = await getProvidersHealth(true);
      setLiveHealth(report);
    } catch (err) {
      setProviderHealthError(
        err instanceof Error ? err.message : "Failed to test all providers.",
      );
    } finally {
      setCheckingProviders(false);
    }
  };

  const handleExportDiagnosticsZip = async () => {
    setExportingDiagnostics(true);
    setDiagnosticsError(null);
    setDiagnosticsNotice(null);
    try {
      const { blob, filename } = await downloadDiagnosticsZip();
      if (typeof URL.createObjectURL === "function") {
        const objectUrl = URL.createObjectURL(blob);
        const anchor = document.createElement("a");
        anchor.href = objectUrl;
        anchor.download = filename;
        document.body.appendChild(anchor);
        anchor.click();
        anchor.remove();
        window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
      } else {
        window.open(getDiagnosticsExportUrl(), "_blank", "noopener,noreferrer");
      }
      setDiagnosticsNotice(`Exported sanitized bundle ${filename}`);
    } catch (err) {
      setDiagnosticsError(
        err instanceof Error ? err.message : "Failed to export diagnostics ZIP.",
      );
    } finally {
      setExportingDiagnostics(false);
    }
  };

  const handleOpenLogsFolder = async () => {
    setDiagnosticsError(null);
    try {
      await openLogsFolder();
    } catch (err) {
      setDiagnosticsError(
        err instanceof Error ? err.message : "Unable to open logs folder.",
      );
    }
  };

  const [scoringMode, setScoringMode] = useState<VisualScoringMode>(
    settings?.visual_scoring_mode ?? "full",
  );
  const [aiClipVerification, setAiClipVerification] = useState<boolean>(
    settings?.ai_clip_verification ?? true,
  );
  const [enableRealPhotos, setEnableRealPhotos] = useState<boolean>(
    settings?.enable_real_photos ?? true,
  );
  const [reusePastProjectMedia, setReusePastProjectMedia] = useState<boolean>(
    settings?.reuse_past_project_media ?? true,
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
    setReusePastProjectMedia(settings.reuse_past_project_media ?? true);
    if (settings.pacing_sections) {
      setBestUntilMin(String(settings.pacing_sections.best_until_min));
      setBetterUntilMin(String(settings.pacing_sections.better_until_min));
      setGoodUntilMin(String(settings.pacing_sections.good_until_min));
    }
    if (settings.pixabay_key_slots) {
      const savedIds = new Set(settings.pixabay_key_slots.map((s) => s.id));
      setExtraPixabaySlots((prev) => prev.filter((s) => !savedIds.has(s.id)));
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

  const handleAddPixabaySlot = () => {
    setStockError(null);
    setStockNotice(null);
    const usedNums = pixabaySlots.map((slot) => {
      const match = /^pixabay_(\d+)$/.exec(slot.id);
      return match ? Number(match[1]) : 1;
    });
    const nextNum = Math.max(1, ...usedNums) + 1;
    const nextPriority =
      Math.max(0, ...pixabaySlots.map((slot) => slot.priority)) + 1;
    setExtraPixabaySlots((prev) => [
      ...prev,
      {
        id: `pixabay_${nextNum}`,
        name: `Pixabay #${nextNum}`,
        enabled: true,
        priority: nextPriority,
        configured: false,
        masked_key: null,
      },
    ]);
  };

  const handleTestPixabaySlot = async (slot: PublicPixabayKeySlot) => {
    const typed = (pixabayDrafts[slot.id] ?? "").trim();
    const payload: TestPixabaySlotRequest | undefined = typed
      ? { api_key: typed }
      : undefined;

    setTestingPixabaySlotId(slot.id);
    setStockError(null);
    try {
      const result = await testPixabaySlot(slot.id, payload);
      setPixabayTestResults((prev) => ({ ...prev, [slot.id]: result }));
    } catch (err) {
      setPixabayTestResults((prev) => ({
        ...prev,
        [slot.id]: {
          error:
            err instanceof Error
              ? err.message
              : "Pixabay connectivity check failed",
        },
      }));
    } finally {
      setTestingPixabaySlotId(null);
    }
  };

  const handleSavePixabaySlot = async (slot: PublicPixabayKeySlot) => {
    const typed = (pixabayDrafts[slot.id] ?? "").trim();
    const isUnsavedExtra = extraPixabaySlots.some((s) => s.id === slot.id);
    if (!typed && !slot.configured) {
      setStockError(
        `Enter an API key for ${slot.name} before saving, or remove the empty slot.`,
      );
      return;
    }

    const patch: PixabayKeySlotUpdate = {
      id: slot.id,
      name: slot.name,
      enabled: slot.enabled,
      priority: slot.priority,
    };
    if (typed) {
      patch.api_key = typed;
    }

    setSavingPixabaySlotId(slot.id);
    setStockError(null);
    setStockNotice(null);
    try {
      const updated = await updateSettings({ pixabay_key_slots: [patch] });
      if (isUnsavedExtra) {
        setExtraPixabaySlots((prev) => prev.filter((s) => s.id !== slot.id));
      }
      setPixabayDrafts((prev) => ({ ...prev, [slot.id]: "" }));
      setStockNotice(`${slot.name} API key saved.`);
      onSettingsSaved(updated, `${slot.name} API key saved.`);
    } catch (err) {
      setStockError(
        err instanceof Error ? err.message : `Failed to save ${slot.name}`,
      );
    } finally {
      setSavingPixabaySlotId(null);
    }
  };

  const handleClearPixabaySlot = async (slot: PublicPixabayKeySlot) => {
    setSavingPixabaySlotId(slot.id);
    setStockError(null);
    setStockNotice(null);
    try {
      const updated = await updateSettings({
        pixabay_key_slots: [{ id: slot.id, api_key: "" }],
      });
      setPixabayDrafts((prev) => ({ ...prev, [slot.id]: "" }));
      setStockNotice(`Cleared API key for ${slot.name}.`);
      onSettingsSaved(updated, `Cleared API key for ${slot.name}.`);
    } catch (err) {
      setStockError(
        err instanceof Error ? err.message : `Failed to clear ${slot.name} key`,
      );
    } finally {
      setSavingPixabaySlotId(null);
    }
  };

  const handleTogglePixabaySlot = async (slot: PublicPixabayKeySlot) => {
    const isUnsavedExtra = extraPixabaySlots.some((s) => s.id === slot.id);
    if (isUnsavedExtra) {
      setExtraPixabaySlots((prev) =>
        prev.map((s) =>
          s.id === slot.id ? { ...s, enabled: !s.enabled } : s,
        ),
      );
      return;
    }

    setSavingPixabaySlotId(slot.id);
    setStockError(null);
    setStockNotice(null);
    try {
      const updated = await updateSettings({
        pixabay_key_slots: [{ id: slot.id, enabled: !slot.enabled }],
      });
      onSettingsSaved(
        updated,
        `${slot.name} ${!slot.enabled ? "enabled" : "disabled"}.`,
      );
    } catch (err) {
      setStockError(
        err instanceof Error ? err.message : `Failed to update ${slot.name}`,
      );
    } finally {
      setSavingPixabaySlotId(null);
    }
  };

  const handleMovePixabaySlot = async (index: number, direction: -1 | 1) => {
    const targetIndex = index + direction;
    if (targetIndex < 0 || targetIndex >= pixabaySlots.length) {
      return;
    }
    const reordered = [...pixabaySlots];
    const [moved] = reordered.splice(index, 1);
    reordered.splice(targetIndex, 0, moved);

    const extraIds = new Set(extraPixabaySlots.map((s) => s.id));
    if (extraIds.size > 0) {
      setExtraPixabaySlots(
        reordered
          .map((slot, idx) => ({ ...slot, priority: idx + 1 }))
          .filter((slot) => extraIds.has(slot.id)),
      );
    }

    const persistedUpdates: PixabayKeySlotUpdate[] = reordered
      .map((slot, idx) => ({ id: slot.id, priority: idx + 1 }))
      .filter((patch) => !extraIds.has(patch.id));

    if (persistedUpdates.length === 0) {
      return;
    }

    setSavingPixabaySlotId(moved.id);
    setStockError(null);
    setStockNotice(null);
    try {
      const updated = await updateSettings({
        pixabay_key_slots: persistedUpdates,
      });
      onSettingsSaved(updated, `Updated priority order for ${moved.name}.`);
    } catch (err) {
      setStockError(
        err instanceof Error ? err.message : "Failed to reorder Pixabay keys",
      );
    } finally {
      setSavingPixabaySlotId(null);
    }
  };

  const handleRemovePixabaySlot = async (slot: PublicPixabayKeySlot) => {
    const isUnsavedExtra = extraPixabaySlots.some((s) => s.id === slot.id);
    if (isUnsavedExtra) {
      setExtraPixabaySlots((prev) => prev.filter((s) => s.id !== slot.id));
      setPixabayDrafts((prev) => {
        const next = { ...prev };
        delete next[slot.id];
        return next;
      });
      setPixabayTestResults((prev) => {
        const next = { ...prev };
        delete next[slot.id];
        return next;
      });
      return;
    }

    setSavingPixabaySlotId(slot.id);
    setStockError(null);
    setStockNotice(null);
    try {
      const updated = await updateSettings({
        pixabay_key_slots: [{ id: slot.id, delete: true }],
      });
      setPixabayDrafts((prev) => {
        const next = { ...prev };
        delete next[slot.id];
        return next;
      });
      setPixabayTestResults((prev) => {
        const next = { ...prev };
        delete next[slot.id];
        return next;
      });
      setStockNotice(`Removed ${slot.name}.`);
      onSettingsSaved(updated, `Removed ${slot.name}.`);
    } catch (err) {
      setStockError(
        err instanceof Error ? err.message : `Failed to remove ${slot.name}`,
      );
    } finally {
      setSavingPixabaySlotId(null);
    }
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
      if (field === "pexels") payload.pexels_api_key = raw;
      if (field === "coverr") payload.coverr_api_key = raw;
      if (field === "unsplash") payload.unsplash_access_key = raw;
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
      if (field === "pexels") payload.pexels_api_key = "";
      if (field === "coverr") payload.coverr_api_key = "";
      if (field === "unsplash") payload.unsplash_access_key = "";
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
        reuse_past_project_media: reusePastProjectMedia,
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
      field: "pexels",
      label: "Pexels API Key",
      placeholder: "Enter Pexels API key",
      configured: Boolean(settings?.keys.pexels?.configured),
      masked: settings?.keys.pexels?.masked ?? null,
      description:
        "Optional free HD stock videos and photos fallback via api.pexels.com (silently skipped when unset).",
      linkUrl: "https://www.pexels.com/api/",
      linkLabel: "pexels.com/api",
      attributionText: "Photos and Videos by Pexels",
      attributionUrl: "https://www.pexels.com",
      optionalTag: true,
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
      field: "unsplash",
      label: "Unsplash Access Key",
      placeholder: "Enter Unsplash Access Key",
      configured: Boolean(settings?.keys.unsplash?.configured),
      masked: settings?.keys.unsplash?.masked ?? null,
      description:
        "Optional high-res landscape photography fallback via api.unsplash.com.",
      linkUrl: "https://unsplash.com/developers",
      linkLabel: "unsplash.com/developers",
      attributionText: "Photos by Unsplash",
      attributionUrl: "https://unsplash.com",
      optionalTag: true,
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

      {/* Live Provider Health Strip */}
      <section
        aria-label="Provider Health Strip"
        className="glass-card flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:justify-between"
      >
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200">
            <Activity className="h-3.5 w-3.5 text-amber-500" />
            <span>Provider Status:</span>
          </span>
          {displayedProviders.map((item) => {
            const statusStyle: Record<
              ProviderHealthStatus,
              { badge: string; dot: string; label: string }
            > = {
              green: {
                badge:
                  "border-emerald-500/35 bg-emerald-500/15 text-emerald-800 dark:text-emerald-200",
                dot: "bg-emerald-500",
                label: "Green",
              },
              amber: {
                badge:
                  "border-amber-500/35 bg-amber-500/15 text-amber-800 dark:text-amber-200",
                dot: "bg-amber-500",
                label: "Amber",
              },
              red: {
                badge:
                  "border-rose-500/40 bg-rose-500/15 text-rose-800 dark:text-rose-200",
                dot: "bg-rose-500",
                label: "Red",
              },
              not_configured: {
                badge:
                  "border-slate-300/80 bg-slate-200/60 text-slate-600 dark:border-white/10 dark:bg-white/5 dark:text-slate-400",
                dot: "bg-slate-400",
                label: "Not Configured",
              },
            };
            const visual = statusStyle[item.status];
            return (
              <span
                key={item.id}
                title={item.message}
                data-provider-status={item.status}
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold ${visual.badge}`}
              >
                <span className={`h-2 w-2 rounded-full ${visual.dot}`} />
                <span>{item.name}</span>
                <span className="opacity-75">· {visual.label}</span>
                {item.latency_ms !== null && (
                  <span className="font-mono text-[10px] opacity-75">
                    ({item.latency_ms}ms)
                  </span>
                )}
              </span>
            );
          })}
        </div>

        <div className="flex flex-col items-start gap-1 sm:items-end">
          <button
            type="button"
            disabled={checkingProviders}
            onClick={() => void handleTestAllProviders()}
            className="glass-btn inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold disabled:opacity-60"
          >
            {checkingProviders ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" />
            )}
            <span>
              {checkingProviders ? "Testing Providers..." : "Test All Providers"}
            </span>
          </button>
          {providerHealthError && (
            <p className="text-[11px] text-rose-700 dark:text-rose-300">
              {providerHealthError}
            </p>
          )}
        </div>
      </section>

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

          {/* Multi-Account Pixabay Failover Slots */}
          <div className="space-y-3 rounded-2xl border border-slate-200/80 bg-white/55 p-4 dark:border-white/10 dark:bg-slate-900/35">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                  Pixabay API Keys (Multi-Account Failover)
                </h3>
                <p className="mt-0.5 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                  Evaluated in priority order with automatic 429 rate-limit failover and a 24-hour local response cache.{" "}
                  <a
                    href="https://pixabay.com/api/docs/"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-0.5 font-medium text-amber-700 hover:underline dark:text-amber-300"
                  >
                    <span>Get a Pixabay key</span>
                    <ExternalLink className="h-3 w-3" />
                  </a>
                </p>
              </div>
              <button
                type="button"
                onClick={handleAddPixabaySlot}
                className="glass-btn inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold"
              >
                <Plus className="h-3.5 w-3.5" />
                <span>Add Pixabay Key</span>
              </button>
            </div>

            <div className="space-y-3">
              {pixabaySlots.map((slot, index) => {
                const draft = pixabayDrafts[slot.id] ?? "";
                const isSaving = savingPixabaySlotId === slot.id;
                const isTesting = testingPixabaySlotId === slot.id;
                const testResult = pixabayTestResults[slot.id];
                const isUnsavedExtra = extraPixabaySlots.some(
                  (extra) => extra.id === slot.id,
                );
                const canRemove = pixabaySlots.length > 1 || isUnsavedExtra;

                return (
                  <div
                    key={slot.id}
                    data-testid={`pixabay-slot-${slot.id}`}
                    className={`rounded-2xl border p-3.5 transition ${
                      slot.enabled
                        ? "border-slate-200/90 bg-white/75 dark:border-white/15 dark:bg-slate-900/55"
                        : "border-slate-200/50 bg-white/35 opacity-80 dark:border-white/5 dark:bg-slate-900/25"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] font-bold text-amber-800 dark:bg-amber-400/15 dark:text-amber-300">
                          Priority {index + 1}
                        </span>
                        <span className="text-sm font-semibold text-slate-900 dark:text-white">
                          {slot.name}
                        </span>
                        <span
                          className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                            slot.configured
                              ? "bg-emerald-500/15 text-emerald-700 dark:bg-emerald-400/15 dark:text-emerald-300"
                              : "bg-slate-200/80 text-slate-600 dark:bg-white/10 dark:text-slate-300"
                          }`}
                        >
                          {slot.configured ? "Key saved" : "Not set"}
                        </span>
                      </div>

                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          aria-label={`Move ${slot.name} up`}
                          disabled={index === 0 || Boolean(savingPixabaySlotId)}
                          onClick={() => void handleMovePixabaySlot(index, -1)}
                          className="glass-btn inline-flex h-7 w-7 items-center justify-center p-0 disabled:opacity-40"
                        >
                          <ArrowUp className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          aria-label={`Move ${slot.name} down`}
                          disabled={
                            index === pixabaySlots.length - 1 ||
                            Boolean(savingPixabaySlotId)
                          }
                          onClick={() => void handleMovePixabaySlot(index, 1)}
                          className="glass-btn inline-flex h-7 w-7 items-center justify-center p-0 disabled:opacity-40"
                        >
                          <ArrowDown className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          role="switch"
                          aria-checked={slot.enabled}
                          aria-label={`Toggle ${slot.name}`}
                          disabled={Boolean(savingPixabaySlotId)}
                          onClick={() => void handleTogglePixabaySlot(slot)}
                          className={`ml-1 rounded-full px-2.5 py-1 text-[11px] font-semibold transition ${
                            slot.enabled
                              ? "bg-emerald-600 text-white"
                              : "bg-slate-300/80 text-slate-700 dark:bg-white/10 dark:text-slate-300"
                          }`}
                        >
                          {slot.enabled ? "On" : "Off"}
                        </button>
                        {canRemove && (
                          <button
                            type="button"
                            aria-label={`Remove ${slot.name}`}
                            disabled={Boolean(savingPixabaySlotId)}
                            onClick={() => void handleRemovePixabaySlot(slot)}
                            className="glass-btn inline-flex h-7 w-7 items-center justify-center p-0 text-rose-600 hover:bg-rose-500/15 disabled:opacity-40 dark:text-rose-300"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        )}
                      </div>
                    </div>

                    {slot.configured && slot.masked_key && (
                      <p className="mt-1.5 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                        Saved key: {slot.masked_key}
                      </p>
                    )}

                    <div className="mt-2.5">
                      <label
                        htmlFor={`pixabay-key-${slot.id}`}
                        className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400"
                      >
                        {slot.name} API Key
                      </label>
                      <div className="mt-1 flex flex-wrap items-center gap-2">
                        <input
                          id={`pixabay-key-${slot.id}`}
                          type="password"
                          value={draft}
                          onChange={(event) =>
                            setPixabayDrafts((prev) => ({
                              ...prev,
                              [slot.id]: event.target.value,
                            }))
                          }
                          placeholder={
                            slot.configured
                              ? "Enter new key to replace"
                              : `Enter ${slot.name} key`
                          }
                          className="glass-input min-w-0 flex-1 px-3 py-1.5 text-xs"
                        />
                        <button
                          type="button"
                          onClick={() => void handleTestPixabaySlot(slot)}
                          disabled={isTesting}
                          aria-label={`Test ${slot.name}`}
                          className="glass-btn inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold"
                        >
                          {isTesting ? (
                            <Loader2 className="h-3 w-3 animate-spin" />
                          ) : (
                            <KeyRound className="h-3 w-3" />
                          )}
                          <span>Test</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleSavePixabaySlot(slot)}
                          disabled={isSaving}
                          aria-label={`Save ${slot.name}`}
                          className="primary-gradient-btn px-3 py-1.5 text-xs font-semibold disabled:opacity-60"
                        >
                          {isSaving ? "Saving..." : "Save"}
                        </button>
                        {slot.configured && (
                          <button
                            type="button"
                            onClick={() => void handleClearPixabaySlot(slot)}
                            disabled={isSaving}
                            aria-label={`Clear ${slot.name} key`}
                            className="glass-btn px-2.5 py-1.5 text-xs font-semibold text-rose-600 dark:text-rose-300"
                          >
                            Clear
                          </button>
                        )}
                      </div>
                    </div>

                    {testResult && (
                      <div className="mt-2 text-xs">
                        {"error" in testResult ? (
                          <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 px-2.5 py-0.5 font-medium text-rose-700 dark:text-rose-300">
                            <XCircle className="h-3 w-3" />
                            {testResult.error}
                          </span>
                        ) : testResult.ok ? (
                          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-medium text-emerald-700 dark:text-emerald-300">
                            <CheckCircle2 className="h-3 w-3" />
                            OK · {testResult.latency_ms}ms · {testResult.message}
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
                );
              })}
            </div>
          </div>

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

          {/* Logs & Diagnostics card */}
          <div className="space-y-3 rounded-2xl border border-slate-200/80 bg-white/60 p-4 dark:border-white/10 dark:bg-slate-900/45">
            <div className="flex items-start gap-2.5">
              <FileArchive className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-300" />
              <div>
                <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                  Logs &amp; Diagnostics
                </h3>
                <p className="mt-0.5 text-xs text-slate-600 dark:text-slate-300">
                  Download a sanitized troubleshooting ZIP containing rotating
                  logs, FFmpeg hardware status, and failed job summaries with
                  all API keys scrubbed.
                </p>
              </div>
            </div>

            {diagnosticsError && (
              <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-200">
                {diagnosticsError}
              </div>
            )}

            {diagnosticsNotice && (
              <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-700 dark:text-emerald-200">
                {diagnosticsNotice}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={exportingDiagnostics}
                onClick={() => void handleExportDiagnosticsZip()}
                className="primary-gradient-btn inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold disabled:opacity-60"
              >
                {exportingDiagnostics ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <FileArchive className="h-3.5 w-3.5" />
                )}
                <span>
                  {exportingDiagnostics
                    ? "Building ZIP..."
                    : "Export Diagnostics ZIP"}
                </span>
              </button>

              {isDesktop && (
                <button
                  type="button"
                  onClick={() => void handleOpenLogsFolder()}
                  className="glass-btn inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold"
                >
                  <FolderOpen className="h-3.5 w-3.5" />
                  <span>Open Logs Folder</span>
                </button>
              )}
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
                <option value="full">Best (AI Vision)</option>
                <option value="gemini_vision">
                  AI Vision Verification (Gemini / Vision)
                </option>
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

              <label className="flex cursor-pointer items-center gap-2.5 text-sm text-slate-800 dark:text-slate-200">
                <input
                  type="checkbox"
                  checked={reusePastProjectMedia}
                  onChange={(event) =>
                    setReusePastProjectMedia(event.target.checked)
                  }
                  className="h-4 w-4 rounded border-slate-300 text-amber-600 focus:ring-amber-500"
                />
                <span>Reuse verified B-roll from past Foxet projects</span>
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
