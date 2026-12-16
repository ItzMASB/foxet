import { invoke } from "@tauri-apps/api/core";

export interface BackendRuntimeStatus {
  ready: boolean;
  url: string | null;
  error: string | null;
  version: string;
  logs_dir: string | null;
}

export interface DesktopUpdateProgress {
  downloadedBytes: number;
  totalBytes: number | null;
}

export interface DesktopUpdateHandle {
  version: string;
  currentVersion: string;
  body: string;
  date: string | null;
  downloadAndInstall: (
    onProgress?: (progress: DesktopUpdateProgress) => void,
  ) => Promise<void>;
}

const DEFAULT_APP_VERSION = "1.0.2";

let runtimeApiBaseUrl = "";
let cachedLogsDir: string | null = null;
let cachedVersion = DEFAULT_APP_VERSION;

export function isTauriRuntime(): boolean {
  if (typeof window === "undefined") {
    return false;
  }
  const win = window as unknown as Record<string, unknown>;
  return Boolean(win.__TAURI_INTERNALS__ || win.__TAURI__);
}

export function getApiBaseUrl(): string {
  return runtimeApiBaseUrl;
}

export function setApiBaseUrl(baseUrl: string): void {
  runtimeApiBaseUrl = baseUrl.replace(/\/+$/, "");
}

export function getCachedAppVersion(): string {
  return cachedVersion;
}

export function getCachedLogsDir(): string | null {
  return cachedLogsDir;
}

export function resolveApiUrl(path: string): string {
  if (/^https?:\/\//i.test(path)) {
    return path;
  }
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return runtimeApiBaseUrl ? `${runtimeApiBaseUrl}${normalized}` : normalized;
}

export function stripApiBaseUrl(url: string): string {
  if (runtimeApiBaseUrl && url.startsWith(`${runtimeApiBaseUrl}/`)) {
    return url.slice(runtimeApiBaseUrl.length);
  }
  return url;
}

export async function getBackendRuntimeStatus(): Promise<BackendRuntimeStatus> {
  if (!isTauriRuntime()) {
    return {
      ready: true,
      url: "",
      error: null,
      version: DEFAULT_APP_VERSION,
      logs_dir: null,
    };
  }
  const status = await invoke<BackendRuntimeStatus>("get_backend_status");
  if (status.version) {
    cachedVersion = status.version;
  }
  if (status.logs_dir) {
    cachedLogsDir = status.logs_dir;
  }
  if (status.ready && status.url) {
    setApiBaseUrl(status.url);
  }
  return status;
}

export async function waitForDesktopBackend(
  timeoutMs = 45000,
): Promise<BackendRuntimeStatus> {
  if (!isTauriRuntime()) {
    return {
      ready: true,
      url: "",
      error: null,
      version: DEFAULT_APP_VERSION,
      logs_dir: null,
    };
  }

  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const status = await getBackendRuntimeStatus();
    if (status.error) {
      throw new Error(status.error);
    }
    if (status.ready && status.url) {
      return status;
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  throw new Error("Timed out waiting for the local Foxet backend engine to start.");
}

export async function openLogsFolder(): Promise<string | null> {
  if (!isTauriRuntime()) {
    return null;
  }
  return await invoke<string>("open_logs_folder");
}

export async function checkForAppUpdate(): Promise<DesktopUpdateHandle | null> {
  if (!isTauriRuntime()) {
    return null;
  }
  const { check } = await import("@tauri-apps/plugin-updater");
  const update = await check();
  if (!update) {
    return null;
  }
  return {
    version: update.version,
    currentVersion: update.currentVersion,
    body: update.body ?? "",
    date: update.date ?? null,
    downloadAndInstall: async (onProgress) => {
      let downloadedBytes = 0;
      let totalBytes: number | null = null;
      await update.downloadAndInstall((event) => {
        if (event.event === "Started") {
          totalBytes = event.data.contentLength ?? null;
          onProgress?.({ downloadedBytes, totalBytes });
        } else if (event.event === "Progress") {
          downloadedBytes += event.data.chunkLength;
          onProgress?.({ downloadedBytes, totalBytes });
        } else if (event.event === "Finished") {
          if (totalBytes !== null) {
            downloadedBytes = totalBytes;
          }
          onProgress?.({ downloadedBytes, totalBytes });
        }
      });
    },
  };
}

export async function relaunchDesktopApp(): Promise<void> {
  if (!isTauriRuntime()) {
    window.location.reload();
    return;
  }
  const { relaunch } = await import("@tauri-apps/plugin-process");
  await relaunch();
}
