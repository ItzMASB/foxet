export type VideoFormat = "16:9" | "9:16" | "1:1";
export type PaceMode = "relaxed" | "balanced" | "dynamic";
export type HookMode = "punchy_30s" | "normal";
export type MediaProvider = "pexels" | "pixabay";
export type MediaType = "video" | "image";
export type VisualQuerySource = "gemini" | "fallback";
export type StoryEngine = "gemini" | "local_fallback";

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
  video_url: string;
  preview_url: string | null;
  thumbnail_url: string | null;
  duration_sec: number;
  trim_start_sec: number;
  width: number;
  height: number;
  aspect_ratio: number;
  match_score: number;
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
  visual_query_source: VisualQuerySource;
  visual_keywords: string[];
  selected_clip: MediaClip | null;
  alternates: MediaClip[];
  match_score: number | null;
  source_attribution: SourceAttribution | null;
  needs_review: boolean;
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
  story_engine: StoryEngine;
  gemini_model: string | null;
  providers_queried: MediaProvider[];
  warnings: string[];
}

export interface Timeline {
  schema_version: "1.0.0";
  project: ProjectInfo;
  settings: GenerationSettings;
  scenes: Scene[];
  metadata: TimelineMetadata;
}

export interface ApiKeyStatus {
  configured: boolean;
  masked: string | null;
}

export interface SettingsResponse {
  keys: {
    pexels: ApiKeyStatus;
    pixabay: ApiKeyStatus;
    gemini: ApiKeyStatus;
  };
  gemini_model: string;
  gemini_model_override: string | null;
  default_gemini_model: string;
  available_gemini_models: string[];
}

export interface SettingsUpdateRequest {
  pexels_api_key?: string | null;
  pixabay_api_key?: string | null;
  gemini_api_key?: string | null;
  gemini_model?: string | null;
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
