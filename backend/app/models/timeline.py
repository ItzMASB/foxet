"""Single source of truth for timeline.json and schemas/timeline.schema.json."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.config import TIMELINE_SCHEMA_VERSION

VideoFormat = Literal["16:9", "9:16", "1:1"]
PaceMode = Literal["relaxed", "balanced", "dynamic"]
HookMode = Literal["punchy_30s", "normal"]
MediaProvider = Literal[
    "coverr",
    "pixabay",
    "pexels",
    "unsplash",
    "openverse",
    "wikimedia",
    "wikipedia",
    "nasa",
    "smithsonian",
    "europeana",
    "local",
]
MediaType = Literal["video", "image"]
PreferredMediaType = Literal["video", "real_photo"]
VisualQuerySource = Literal["gemini", "fallback", "user_edited"]
StoryEngine = Literal["gemini", "local_fallback"]
VisualScoringMode = Literal["gemini_vision", "full", "lite"]


class TimedWord(BaseModel):
    """Single word with Whisper word-level timestamps."""

    model_config = ConfigDict(extra="forbid")

    word: str = Field(..., min_length=1)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_word_timing(self) -> TimedWord:
        if self.end_sec < self.start_sec:
            raise ValueError(
                f"TimedWord end_sec ({self.end_sec}) must be >= start_sec ({self.start_sec})."
            )
        return self


class SourceAttribution(BaseModel):
    """Attribution metadata required for stock and public-domain media sources."""

    model_config = ConfigDict(extra="forbid")

    provider: MediaProvider
    creator_name: str = Field(..., min_length=1)
    creator_url: Optional[str] = None
    source_url: str = Field(..., min_length=1)
    license: str = Field(..., min_length=1)


class MediaClip(BaseModel):
    """Normalized commercial-safe stock video or real-photo candidate."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    provider: MediaProvider
    provider_id: str = Field(..., min_length=1)
    media_type: MediaType = "video"
    title: Optional[str] = None
    video_url: Optional[str] = None
    image_url: Optional[str] = None
    preview_url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    duration_sec: Optional[float] = Field(default=None, gt=0.0)
    trim_start_sec: float = Field(default=0.0, ge=0.0)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    aspect_ratio: float = Field(..., gt=0.0)
    match_score: float = Field(..., ge=0.0, le=1.0)
    visual_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    attribution: SourceAttribution

    def primary_asset_url(self) -> str:
        """Return the primary downloadable media URL for this candidate."""
        if self.media_type == "image":
            return (self.image_url or self.video_url or "").strip()
        return (self.video_url or "").strip()

    @model_validator(mode="after")
    def validate_clip_invariants(self) -> MediaClip:
        expected_id = f"{self.provider}:{self.provider_id}"
        if self.id != expected_id:
            raise ValueError(f"MediaClip.id must equal '{expected_id}', got '{self.id}'.")
        if self.attribution.provider != self.provider:
            raise ValueError(
                f"MediaClip.attribution.provider ('{self.attribution.provider}') must match provider ('{self.provider}')."
            )
        if self.media_type == "video":
            if not self.video_url or not self.video_url.strip():
                raise ValueError(f"MediaClip {self.id}: video_url is required for video clips.")
            if self.duration_sec is None:
                raise ValueError(f"MediaClip {self.id}: duration_sec is required for video clips.")
            if self.trim_start_sec >= self.duration_sec:
                raise ValueError(
                    f"MediaClip.trim_start_sec ({self.trim_start_sec}) must be < duration_sec ({self.duration_sec}) for video clips."
                )
        else:
            if not (self.image_url and self.image_url.strip()) and not (
                self.video_url and self.video_url.strip()
            ):
                raise ValueError(
                    f"MediaClip {self.id}: image_url (or fallback video_url) is required for image clips."
                )
        return self


class Scene(BaseModel):
    """Contiguous timeline segment with spoken words, visual query, selected clip, and alternates."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    index: int = Field(..., ge=0)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    duration_sec: float = Field(..., gt=0.0)
    is_hook: bool = False
    spoken_line: str
    words: list[TimedWord] = Field(default_factory=list)
    visual_query: str = Field(..., min_length=1)
    visual_query_source: VisualQuerySource
    visual_keywords: list[str] = Field(default_factory=list)
    preferred_media_type: PreferredMediaType = "video"
    prefers_real_photo: bool = False
    entity_focus: Optional[str] = None
    metaphor_query: Optional[str] = None
    broad_query: Optional[str] = None
    fallback_query: Optional[str] = None
    selected_clip: Optional[MediaClip] = None
    alternates: list[MediaClip] = Field(default_factory=list)
    match_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    source_attribution: Optional[SourceAttribution] = None
    needs_review: bool = False
    low_confidence: bool = False
    review_reason: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def sync_preferred_media_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        has_pref_type = "preferred_media_type" in copied and copied["preferred_media_type"] is not None
        has_real_flag = "prefers_real_photo" in copied and copied["prefers_real_photo"] is not None
        if not has_pref_type and has_real_flag:
            copied["preferred_media_type"] = "real_photo" if copied["prefers_real_photo"] else "video"
        elif has_pref_type and not has_real_flag:
            copied["prefers_real_photo"] = copied["preferred_media_type"] == "real_photo"

        broad_val = copied.get("broad_query")
        fallback_val = copied.get("fallback_query")
        if (not fallback_val or (isinstance(fallback_val, str) and not fallback_val.strip())) and isinstance(broad_val, str) and broad_val.strip():
            copied["fallback_query"] = broad_val.strip()
        elif (not broad_val or (isinstance(broad_val, str) and not broad_val.strip())) and isinstance(fallback_val, str) and fallback_val.strip():
            copied["broad_query"] = fallback_val.strip()
        return copied

    @model_validator(mode="after")
    def validate_scene_invariants(self) -> Scene:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"Scene {self.id}: end_sec ({self.end_sec}) must be > start_sec ({self.start_sec})."
            )
        expected_duration = self.end_sec - self.start_sec
        if abs(self.duration_sec - expected_duration) > 0.01:
            raise ValueError(
                f"Scene {self.id}: duration_sec ({self.duration_sec}) does not match end_sec - start_sec ({expected_duration:.4f})."
            )

        alternate_ids = [clip.id for clip in self.alternates]
        if len(set(alternate_ids)) != len(alternate_ids):
            raise ValueError(f"Scene {self.id}: alternate clip IDs must be unique.")

        if self.selected_clip is None:
            if self.match_score is not None:
                raise ValueError(
                    f"Scene {self.id}: match_score must be None when selected_clip is None."
                )
            if self.source_attribution is not None:
                raise ValueError(
                    f"Scene {self.id}: source_attribution must be None when selected_clip is None."
                )
        else:
            if self.match_score is None:
                raise ValueError(
                    f"Scene {self.id}: match_score is required when selected_clip is present."
                )
            if abs(self.match_score - self.selected_clip.match_score) > 1e-6:
                raise ValueError(
                    f"Scene {self.id}: match_score ({self.match_score}) must match selected_clip.match_score ({self.selected_clip.match_score})."
                )
            if self.source_attribution is None:
                raise ValueError(
                    f"Scene {self.id}: source_attribution is required when selected_clip is present."
                )
            if self.source_attribution != self.selected_clip.attribution:
                raise ValueError(
                    f"Scene {self.id}: source_attribution must match selected_clip.attribution."
                )
            if self.selected_clip.id in alternate_ids:
                raise ValueError(
                    f"Scene {self.id}: selected_clip.id '{self.selected_clip.id}' must not appear in alternates."
                )

        return self


class AudioSource(BaseModel):
    """Metadata about the uploaded source voiceover audio."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(..., min_length=1)
    path: str = Field(..., min_length=1)
    duration_sec: float = Field(..., gt=0.0)
    language: Optional[str] = None


class ProjectInfo(BaseModel):
    """Project metadata and full voiceover transcript."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    created_at: datetime
    updated_at: datetime
    audio: AudioSource
    full_transcript: str


class GenerationSettings(BaseModel):
    """User-selected pacing and aspect ratio settings."""

    model_config = ConfigDict(extra="forbid")

    format: VideoFormat = "16:9"
    pace: PaceMode = "balanced"
    hook: HookMode = "punchy_30s"


class TimelineMetadata(BaseModel):
    """Execution provenance and non-fatal warnings."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(..., min_length=1)
    whisper_model: str = Field(..., min_length=1)
    story_engine: StoryEngine
    gemini_model: Optional[str] = None
    story_theme: Optional[str] = None
    visual_scoring_mode: VisualScoringMode = "lite"
    providers_queried: list[MediaProvider] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class Timeline(BaseModel):
    """Versioned root contract persisted to timeline.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.2.0"] = TIMELINE_SCHEMA_VERSION
    project: ProjectInfo
    settings: GenerationSettings
    scenes: list[Scene]
    metadata: TimelineMetadata

    @model_validator(mode="after")
    def validate_timeline_invariants(self) -> Timeline:
        for i, scene in enumerate(self.scenes):
            if scene.index != i:
                raise ValueError(
                    f"Scene index mismatch at position {i}: expected {i}, got {scene.index}."
                )
            if i > 0:
                prev = self.scenes[i - 1]
                if abs(scene.start_sec - prev.end_sec) > 1e-3:
                    raise ValueError(
                        f"Scenes must be contiguous: scene {i - 1} ends at {prev.end_sec} but scene {i} starts at {scene.start_sec}."
                    )

        if self.scenes:
            if self.scenes[0].start_sec > 1e-3:
                raise ValueError(
                    f"First scene must start near 0.0s, got {self.scenes[0].start_sec}."
                )
            if abs(self.scenes[-1].end_sec - self.project.audio.duration_sec) > 0.05:
                raise ValueError(
                    f"Last scene end_sec ({self.scenes[-1].end_sec}) must align with audio duration_sec ({self.project.audio.duration_sec})."
                )

        return self


def export_timeline_json_schema() -> dict[str, Any]:
    """Generate the canonical Draft 2020-12 JSON Schema for timeline.json."""
    schema = Timeline.model_json_schema(mode="serialization")
    ordered_schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"https://foxet.local/schemas/timeline/{TIMELINE_SCHEMA_VERSION}/timeline.schema.json",
        "title": "FoxetTimeline",
    }
    for key, value in schema.items():
        if key not in {"$schema", "$id", "title"}:
            ordered_schema[key] = value
    return ordered_schema
