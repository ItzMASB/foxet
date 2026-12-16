import { resolveApiUrl } from "../lib/desktop";
import type {
  ExportCreateResponse,
  ExportRequest,
  ExportStatus,
  ExportZipResponse,
  FFmpegHealthReport,
  GenerationSettings,
  HealthResponse,
  JobCreateResponse,
  JobStatus,
  ProjectDeleteResponse,
  ProjectListResponse,
  ProjectRenameRequest,
  ProjectSummary,
  ProvidersHealthResponse,
  SceneCustomSearchRequest,
  SceneCustomSearchResponse,
  SceneUploadClipResponse,
  SettingsResponse,
  SettingsUpdateRequest,
  TestAIProviderRequest,
  TestAIProviderResponse,
  TestPixabaySlotRequest,
  TestPixabaySlotResponse,
  Timeline,
} from "../types/contract";

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: string };
    if (body && typeof body.detail === "string") {
      return body.detail;
    }
  } catch {
    // Ignore JSON parse errors and fall back to status text.
  }
  return `Request failed with HTTP ${response.status}`;
}

export async function getBackendHealth(): Promise<HealthResponse> {
  const response = await fetch(resolveApiUrl("/api/health"));
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as HealthResponse;
}

export async function getSettings(): Promise<SettingsResponse> {
  const response = await fetch(resolveApiUrl("/api/settings"));
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as SettingsResponse;
}

export async function updateSettings(
  payload: SettingsUpdateRequest
): Promise<SettingsResponse> {
  const response = await fetch(resolveApiUrl("/api/settings"), {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as SettingsResponse;
}

export async function createJob(params: {
  file: File;
  settings: GenerationSettings;
  projectName?: string;
}): Promise<JobStatus> {
  const formData = new FormData();
  formData.append("audio", params.file);
  formData.append("format", params.settings.format);
  formData.append("pace", params.settings.pace);
  formData.append("hook", params.settings.hook);
  if (params.projectName && params.projectName.trim()) {
    formData.append("project_name", params.projectName.trim());
  }

  const response = await fetch(resolveApiUrl("/api/jobs"), {
    method: "POST",
    body: formData,
  });
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const data = (await response.json()) as JobCreateResponse;
  return data.job;
}

export async function getJob(jobId: string): Promise<JobStatus> {
  const response = await fetch(resolveApiUrl(`/api/jobs/${encodeURIComponent(jobId)}`));
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as JobStatus;
}

export async function listProjects(): Promise<ProjectSummary[]> {
  const response = await fetch(resolveApiUrl("/api/projects"));
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const data = (await response.json()) as ProjectListResponse;
  return data.projects;
}

export async function getTimeline(projectId: string): Promise<Timeline> {
  const response = await fetch(
    resolveApiUrl(`/api/projects/${encodeURIComponent(projectId)}/timeline`)
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as Timeline;
}

export async function saveTimeline(
  projectId: string,
  timeline: Timeline
): Promise<Timeline> {
  const response = await fetch(
    resolveApiUrl(`/api/projects/${encodeURIComponent(projectId)}/timeline`),
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(timeline),
    }
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as Timeline;
}

export async function searchSceneMedia(
  projectId: string,
  sceneId: string,
  query: string,
): Promise<SceneCustomSearchResponse> {
  const response = await fetch(
    resolveApiUrl(
      `/api/projects/${encodeURIComponent(projectId)}/scenes/${encodeURIComponent(sceneId)}/search`,
    ),
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query } satisfies SceneCustomSearchRequest),
    },
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, "Failed to search scene clips"));
  }
  return (await response.json()) as SceneCustomSearchResponse;
}

export async function uploadSceneClip(
  projectId: string,
  sceneId: string,
  file: File,
): Promise<SceneUploadClipResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const response = await fetch(
    resolveApiUrl(
      `/api/projects/${encodeURIComponent(projectId)}/scenes/${encodeURIComponent(sceneId)}/upload-clip`,
    ),
    {
      method: "POST",
      body: formData,
    },
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, "Failed to upload local clip"));
  }
  return (await response.json()) as SceneUploadClipResponse;
}

export async function getFfmpegHealth(
  recheck = false
): Promise<FFmpegHealthReport> {
  const query = recheck ? "?recheck=true" : "";
  const response = await fetch(resolveApiUrl(`/api/system/ffmpeg${query}`));
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as FFmpegHealthReport;
}

export async function getProvidersHealth(
  live = false,
): Promise<ProvidersHealthResponse> {
  const query = live ? "?live=true" : "";
  const response = await fetch(resolveApiUrl(`/api/providers/health${query}`));
  if (!response.ok) {
    throw new Error(
      await parseErrorDetail(response, "Failed to check provider health"),
    );
  }
  return (await response.json()) as ProvidersHealthResponse;
}

export async function getDiagnosticsText(): Promise<string> {
  const response = await fetch(resolveApiUrl("/api/system/diagnostics?format=text"));
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return await response.text();
}

export function getDiagnosticsExportUrl(): string {
  return resolveApiUrl("/api/diagnostics/export");
}

export async function downloadDiagnosticsZip(): Promise<{
  blob: Blob;
  filename: string;
}> {
  const response = await fetch(getDiagnosticsExportUrl());
  if (!response.ok) {
    throw new Error(
      await parseErrorDetail(response, "Failed to export diagnostics ZIP"),
    );
  }
  const blob = await response.blob();
  const disposition = response.headers.get("Content-Disposition") ?? "";
  const match = disposition.match(/filename="?([^";]+)"?/i);
  const filename = match?.[1] ?? "foxet-diagnostics.zip";
  return { blob, filename };
}

export async function startExport(
  projectId: string,
  payload: ExportRequest
): Promise<ExportStatus> {
  const response = await fetch(
    resolveApiUrl(`/api/projects/${encodeURIComponent(projectId)}/export`),
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const data = (await response.json()) as ExportCreateResponse;
  return data.export;
}

export async function getExportStatus(exportId: string): Promise<ExportStatus> {
  const response = await fetch(
    resolveApiUrl(`/api/exports/${encodeURIComponent(exportId)}`),
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as ExportStatus;
}

export async function cancelExport(exportId: string): Promise<ExportStatus> {
  const response = await fetch(
    resolveApiUrl(`/api/exports/${encodeURIComponent(exportId)}/cancel`),
    { method: "POST" }
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as ExportStatus;
}

export async function buildExportZip(
  exportId: string
): Promise<ExportZipResponse> {
  const response = await fetch(
    resolveApiUrl(`/api/exports/${encodeURIComponent(exportId)}/zip`),
    { method: "POST" }
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as ExportZipResponse;
}

export function getExportZipDownloadUrl(exportId: string): string {
  return resolveApiUrl(`/api/exports/${encodeURIComponent(exportId)}/zip`);
}

async function parseErrorDetail(response: Response, fallback: string): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown; message?: unknown };
    if (typeof body.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
    if (typeof body.message === "string" && body.message.trim()) {
      return body.message;
    }
  } catch {
    // Non-JSON error body
  }
  return `${fallback} (HTTP ${response.status})`;
}

export async function renameProject(
  projectId: string,
  name: string,
): Promise<ProjectSummary> {
  const response = await fetch(
    resolveApiUrl(`/api/projects/${encodeURIComponent(projectId)}`),
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name } satisfies ProjectRenameRequest),
    },
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, "Failed to rename project"));
  }
  return (await response.json()) as ProjectSummary;
}

export async function deleteProject(
  projectId: string,
): Promise<ProjectDeleteResponse> {
  const response = await fetch(
    resolveApiUrl(`/api/projects/${encodeURIComponent(projectId)}`),
    {
      method: "DELETE",
    },
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, "Failed to delete project"));
  }
  return (await response.json()) as ProjectDeleteResponse;
}

export async function testAiSlot(
  slotId: string,
  payload?: TestAIProviderRequest,
): Promise<TestAIProviderResponse> {
  const hasPayload = payload && Object.keys(payload).length > 0;
  const response = await fetch(
    resolveApiUrl(`/api/settings/test-ai/${encodeURIComponent(slotId)}`),
    {
      method: "POST",
      headers: hasPayload ? { "Content-Type": "application/json" } : undefined,
      body: hasPayload ? JSON.stringify(payload) : undefined,
    },
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, "Failed to test AI provider"));
  }
  return (await response.json()) as TestAIProviderResponse;
}

export async function testPixabaySlot(
  slotId: string,
  payload?: TestPixabaySlotRequest,
): Promise<TestPixabaySlotResponse> {
  const hasPayload = payload && Object.keys(payload).length > 0;
  const response = await fetch(
    resolveApiUrl(`/api/settings/test-pixabay/${encodeURIComponent(slotId)}`),
    {
      method: "POST",
      headers: hasPayload ? { "Content-Type": "application/json" } : undefined,
      body: hasPayload ? JSON.stringify(payload) : undefined,
    },
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, "Failed to test Pixabay key"));
  }
  return (await response.json()) as TestPixabaySlotResponse;
}

export async function rerollWeakScenes(
  projectId: string,
): Promise<import("../types/contract").RerollWeakResponse> {
  const response = await fetch(
    resolveApiUrl(`/api/projects/${encodeURIComponent(projectId)}/reroll-weak`),
    {
      method: "POST",
    },
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, "Failed to re-roll weak scenes"));
  }
  return (await response.json()) as import("../types/contract").RerollWeakResponse;
}

export async function exportSceneBlueprint(
  projectId: string,
): Promise<import("../types/contract").SceneBlueprintExportResponse> {
  const response = await fetch(
    resolveApiUrl(`/api/projects/${encodeURIComponent(projectId)}/blueprint`),
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, "Failed to export scene blueprint"));
  }
  return (await response.json()) as import("../types/contract").SceneBlueprintExportResponse;
}

export async function importSceneBlueprint(
  projectId: string,
  payload: import("../types/contract").SceneBlueprintImportRequest,
): Promise<import("../types/contract").SceneBlueprintImportResponse> {
  const response = await fetch(
    resolveApiUrl(`/api/projects/${encodeURIComponent(projectId)}/blueprint`),
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response, "Failed to import scene blueprint"));
  }
  return (await response.json()) as import("../types/contract").SceneBlueprintImportResponse;
}
