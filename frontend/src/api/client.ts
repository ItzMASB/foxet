import type {
  ExportCreateResponse,
  ExportRequest,
  ExportStatus,
  ExportZipResponse,
  FFmpegHealthReport,
  GenerationSettings,
  JobCreateResponse,
  JobStatus,
  ProjectListResponse,
  ProjectSummary,
  SettingsResponse,
  SettingsUpdateRequest,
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

export async function getSettings(): Promise<SettingsResponse> {
  const response = await fetch("/api/settings");
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as SettingsResponse;
}

export async function updateSettings(
  payload: SettingsUpdateRequest
): Promise<SettingsResponse> {
  const response = await fetch("/api/settings", {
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

  const response = await fetch("/api/jobs", {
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
  const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as JobStatus;
}

export async function listProjects(): Promise<ProjectSummary[]> {
  const response = await fetch("/api/projects");
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const data = (await response.json()) as ProjectListResponse;
  return data.projects;
}

export async function getTimeline(projectId: string): Promise<Timeline> {
  const response = await fetch(
    `/api/projects/${encodeURIComponent(projectId)}/timeline`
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
    `/api/projects/${encodeURIComponent(projectId)}/timeline`,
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

export async function getFfmpegHealth(
  recheck = false
): Promise<FFmpegHealthReport> {
  const query = recheck ? "?recheck=true" : "";
  const response = await fetch(`/api/system/ffmpeg${query}`);
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as FFmpegHealthReport;
}

export async function getDiagnosticsText(): Promise<string> {
  const response = await fetch("/api/system/diagnostics?format=text");
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return await response.text();
}

export async function startExport(
  projectId: string,
  payload: ExportRequest
): Promise<ExportStatus> {
  const response = await fetch(
    `/api/projects/${encodeURIComponent(projectId)}/export`,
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
  const response = await fetch(`/api/exports/${encodeURIComponent(exportId)}`);
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as ExportStatus;
}

export async function cancelExport(exportId: string): Promise<ExportStatus> {
  const response = await fetch(
    `/api/exports/${encodeURIComponent(exportId)}/cancel`,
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
    `/api/exports/${encodeURIComponent(exportId)}/zip`,
    { method: "POST" }
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as ExportZipResponse;
}

export function getExportZipDownloadUrl(exportId: string): string {
  return `/api/exports/${encodeURIComponent(exportId)}/zip`;
}
