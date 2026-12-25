export type VideoFormat = "16:9" | "9:16" | "1:1";
export type PaceMode = "relaxed" | "balanced" | "dynamic";
export type HookMode = "punchy_30s" | "normal";
export type MediaProvider =
  | "coverr"
  | "pixabay"
  | "pexels"
  | "unsplash"
  | "openverse"
  | "wikimedia"
  | "wikipedia"
  | "nasa"
  | "smithsonian"
  | "europeana"
  | "local";
export type MediaType = "video" | "image";
export type PreferredMediaType = "video" | "real_photo";
export type VisualQuerySource = "gemini" | "fallback" | "user_edited";
export type StoryEngine = "gemini" | "local_fallback";
export type VisualScoringMode = "gemini_vision" | "full" | "lite";
export type ResolutionPreset = "1080p" | "720p" | "360p";
export type ExportState = "queued" | "running" | "completed" | "failed" | "cancelled";
export type AIProviderType = "gemini" | "openrouter" | "groq" | "ollama";

export type PipelineStepName =
  | "transcribing"
  | "pacing"
  | "understanding"
  | "searching"
  | "assembling";

export type StepState = "pending" | "in_progress" | "completed" | "failed";
export type JobState = "queued" | "running" | "completed" | "failed";

export interface GenerationSettings {
  format: VideoFormat;
  pace: PaceMode;
  hook: HookMode;
}

export interface TimedWord {
  word: string;
  start_sec: number;
  end_sec: number;
  confidence: number | null;
}

export interface SourceAttribution {
  provider: MediaProvider;
  creator_name: string;
  creator_url: string | null;
  source_url: string;
  license: string;
}

export interface MediaClip {
  id: string;
  provider: MediaProvider;
  provider_id: string;
  media_type: MediaType;
  title: string | null;
  video_url: string | null;
  image_url: string | null;
  preview_url: string | null;
  thumbnail_url: string | null;
  duration_sec: number | null;
  trim_start_sec: number;
  width: number;
  height: number;
  aspect_ratio: number;
  match_score: number;
  visual_score: number | null;
  attribution: SourceAttribution;
}

export interface Scene {
  id: string;
  index: number;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  is_hook: boolean;
  spoken_line: string;
  words: TimedWord[];
  visual_query: string;
  metaphor_query?: string | null;
  broad_query?: string | null;
  fallback_query?: string | null;
  visual_query_source: VisualQuerySource;
  visual_keywords: string[];
  preferred_media_type?: PreferredMediaType;
  prefers_real_photo: boolean;
  entity_focus: string | null;
  selected_clip: MediaClip | null;
  alternates: MediaClip[];
  match_score: number | null;
  source_attribution: SourceAttribution | null;
  needs_review: boolean;
  low_confidence?: boolean;
  review_reason?: string | null;
}

export interface AudioSource {
  filename: string;
  path: string;
  duration_sec: number;
  language: string | null;
}

export interface ProjectInfo {
  id: string;
  name: string;
  created_at: string;
  updated_at: string;
  audio: AudioSource;
  full_transcript: string;
}

export interface TimelineMetadata {
  job_id: string;
  whisper_model: string;
  story_theme?: string | null;
  story_engine: StoryEngine;
  gemini_model: string | null;
  visual_scoring_mode: VisualScoringMode;
  providers_queried: MediaProvider[];
  warnings: string[];
}

export interface Timeline {
  schema_version: "1.2.0";
  project: ProjectInfo;
  settings: GenerationSettings;
  scenes: Scene[];
  metadata: TimelineMetadata;
}

export interface ProjectSummary {
  id: string;
  name: string;
  created_at: string;
  updated_at: string;
  duration_sec: number;
  scene_count: number;
  real_photo_count: number;
  needs_review_count: number;
  format: VideoFormat;
  latest_export_id: string | null;
  latest_export_status: ExportState | null;
  export_count: number;
  disk_size_bytes: number;
  latest_export_zip_ready?: boolean;
  latest_zip_export_id?: string | null;
}

export interface ProjectListResponse {
  projects: ProjectSummary[];
}

export interface ApiKeyStatus {
  configured: boolean;
  masked: string | null;
}

export interface PublicAIProviderSlot {
  id: string;
  name: string;
  provider: AIProviderType;
  enabled: boolean;
  priority: number;
  configured: boolean;
  masked_key: string | null;
  model: string | null;
  resolved_model: string;
  base_url: string | null;
}

export interface PublicPixabayKeySlot {
  id: string;
  name: string;
  enabled: boolean;
  priority: number;
  configured: boolean;
  masked_key: string | null;
}

export interface PixabayKeySlotUpdate {
  id: string;
  name?: string;
  enabled?: boolean;
  priority?: number;
  api_key?: string | null;
  delete?: boolean;
}

export interface TestPixabaySlotRequest {
  api_key?: string | null;
}

export interface TestPixabaySlotResponse {
  ok: boolean;
  slot_id: string;
  latency_ms: number;
  message: string;
}

export interface PacingSections {
  best_until_min: number;
  better_until_min: number;
  good_until_min: number;
}

export interface SettingsResponse {
  keys: {
    coverr: ApiKeyStatus;
    pixabay: ApiKeyStatus;
    pexels?: ApiKeyStatus;
    unsplash?: ApiKeyStatus;
    smithsonian: ApiKeyStatus;
    europeana: ApiKeyStatus;
    gemini: ApiKeyStatus;
  };
  pixabay_key_slots?: PublicPixabayKeySlot[];
  ai_providers?: PublicAIProviderSlot[];
  enable_real_photos?: boolean;
  ai_clip_verification?: boolean;
  reuse_past_project_media?: boolean;
  pacing_sections?: PacingSections;
  gemini_model: string;
  gemini_model_override: string | null;
  default_gemini_model: string;
  available_gemini_models: string[];
  visual_scoring_mode: VisualScoringMode;
  visual_scoring_mode_override: VisualScoringMode | null;
  default_visual_scoring_mode: VisualScoringMode;
}

export interface SettingsUpdateRequest {
  coverr_api_key?: string | null;
  pixabay_api_key?: string | null;
  pixabay_key_slots?: PixabayKeySlotUpdate[];
  pexels_api_key?: string | null;
  unsplash_access_key?: string | null;
  smithsonian_api_key?: string | null;
  europeana_api_key?: string | null;
  ai_providers?: AIProviderSlotUpdate[];
  gemini_api_key?: string | null;
  gemini_model?: string | null;
  visual_scoring_mode?: VisualScoringMode | null;
  enable_real_photos?: boolean;
  ai_clip_verification?: boolean;
  reuse_past_project_media?: boolean;
  pacing_sections?: PacingSections;
}

export interface JobStepProgress {
  name: PipelineStepName;
  label: string;
  status: StepState;
  message: string | null;
  started_at: string | null;
  completed_at: string | null;
}

export interface JobStatus {
  job_id: string;
  project_id: string;
  project_name: string;
  status: JobState;
  current_step: PipelineStepName | null;
  progress_percent: number;
  eta_seconds?: number | null;
  stage_completed?: number | null;
  stage_total?: number | null;
  message: string;
  steps: JobStepProgress[];
  settings: GenerationSettings;
  audio_filename: string;
  created_at: string;
  updated_at: string;
  completed_at: string | null;
  error: string | null;
  warnings: string[];
  timeline_ready: boolean;
  timeline_url: string | null;
}

export interface JobCreateResponse {
  job: JobStatus;
}

export interface FFmpegHealthReport {
  available: boolean;
  ffmpeg_path: string | null;
  ffprobe_path: string | null;
  version: string | null;
  safe_single_thread: boolean;
  available_h264_encoders: string[];
  diagnostics: string;
  checked_at: string;
}

export interface ExportRequest {
  resolution_preset: ResolutionPreset;
  fps: number;
}

export interface ExportStatus {
  export_id: string;
  project_id: string;
  project_name: string;
  status: ExportState;
  resolution_preset: ResolutionPreset;
  fps: number;
  total_clips: number;
  completed_clips: number;
  failed_clips: number;
  black_filler_count: number;
  progress_percent: number;
  eta_sec: number | null;
  eta_seconds?: number | null;
  current_scene_id: string | null;
  active_encoder: string | null;
  encoder_rankings: string[];
  encoder_failures: Record<string, number>;
  dropped_encoders: string[];
  encoder_fallback_reasons?: string[];
  output_dir: string;
  artifacts: string[];
  zip_ready: boolean;
  zip_path: string | null;
  warnings: string[];
  error: string | null;
  created_at: string;
  updated_at: string;
  completed_at: string | null;
}

export interface ExportCreateResponse {
  export: ExportStatus;
}

export interface ExportZipResponse {
  export_id: string;
  zip_ready: boolean;
  zip_path: string;
  size_bytes: number;
}

export interface AIProviderSlotUpdate {
  id: string;
  name?: string;
  enabled?: boolean;
  priority?: number;
  api_key?: string | null;
  model?: string | null;
  base_url?: string | null;
}

export interface TestAIProviderRequest {
  api_key?: string | null;
  model?: string | null;
  base_url?: string | null;
}

export interface TestAIProviderResponse {
  ok: boolean;
  slot_id: string;
  provider: AIProviderType;
  model: string;
  latency_ms: number;
  message: string;
}

export interface ProjectRenameRequest {
  name: string;
}

export interface ProjectDeleteResponse {
  deleted: boolean;
  project_id: string;
  freed_bytes: number;
  deleted_export_count: number;
}

export interface HealthResponse {
  status: string;
  version: string;
  host: string;
  port: number;
  schema_version: string;
  ffmpeg_available: boolean;
}

export type ProviderHealthStatus =
  | "green"
  | "amber"
  | "red"
  | "not_configured";

export interface ProviderHealthItem {
  id: string;
  name: string;
  status: ProviderHealthStatus;
  configured: boolean;
  enabled: boolean;
  latency_ms: number | null;
  message: string;
}

export interface ProvidersHealthResponse {
  checked_at: string;
  live: boolean;
  providers: ProviderHealthItem[];
}

export interface SceneCustomSearchRequest {
  query: string;
}

export interface SceneCustomSearchResponse {
  project_id: string;
  scene_id: string;
  query: string;
  candidates: MediaClip[];
  providers_queried: MediaProvider[];
  warnings: string[];
}

export interface SceneUploadClipResponse {
  timeline: Timeline;
  scene: Scene;
  uploaded_clip: MediaClip;
}

export interface RerollWeakResponse {
  timeline: Timeline;
  rerolled_scene_ids: string[];
  improved_count: number;
  remaining_weak_count: number;
  warnings: string[];
}

export interface SceneBlueprintScene {
  scene_id: string;
  scene_index: number;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  spoken_line: string;
  preferred_media_type: PreferredMediaType;
  primary_query: string;
  metaphor_query?: string | null;
  broad_query?: string | null;
  entity_focus?: string | null;
  needs_review: boolean;
  low_confidence: boolean;
}

export interface SceneBlueprintExportResponse {
  project_id: string;
  project_name: string;
  story_theme?: string | null;
  paste_prompt: string;
  scenes: SceneBlueprintScene[];
}

export interface SceneBlueprintImportScene {
  scene_id?: string | null;
  scene_index?: number | null;
  preferred_media_type?: PreferredMediaType | null;
  primary_query?: string | null;
  visual_query?: string | null;
  metaphor_query?: string | null;
  broad_query?: string | null;
  entity_focus?: string | null;
}

export interface SceneBlueprintImportRequest {
  story_theme?: string | null;
  scenes: SceneBlueprintImportScene[];
  reroll_after_import?: boolean;
}

export interface SceneBlueprintImportResponse {
  timeline: Timeline;
  updated_scene_ids: string[];
  rerolled_scene_ids: string[];
  warnings: string[];
}
