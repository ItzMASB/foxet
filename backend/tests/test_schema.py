"""Tests for the canonical timeline.json Pydantic models and JSON Schema contract."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import jsonschema
import pytest
from pydantic import ValidationError

from app.config import TIMELINE_SCHEMA_VERSION
from app.models.timeline import (
    AudioSource,
    GenerationSettings,
    MediaClip,
    ProjectInfo,
    Scene,
    SourceAttribution,
    TimedWord,
    Timeline,
    TimelineMetadata,
    export_timeline_json_schema,
)

REPO_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "timeline.schema.json"


def _sample_attribution(provider: str = "pexels") -> SourceAttribution:
    return SourceAttribution(
        provider=provider,
        creator_name="Sample Creator",
        creator_url="https://www.pexels.com/@sample",
        source_url="https://www.pexels.com/video/101/",
        license="Pexels License" if provider == "pexels" else "Pixabay Content License",
    )


def _sample_clip(provider: str = "pexels", pid: str = "101", score: float = 0.88) -> MediaClip:
    return MediaClip(
        id=f"{provider}:{pid}",
        provider=provider,
        provider_id=pid,
        media_type="video",
        title="City street rush",
        video_url=f"https://cdn.example.com/{pid}.mp4",
        preview_url=f"https://cdn.example.com/{pid}_sm.mp4",
        thumbnail_url=f"https://cdn.example.com/{pid}.jpg",
        duration_sec=12.0,
        trim_start_sec=0.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        match_score=score,
        attribution=_sample_attribution(provider),
    )


def test_committed_schema_matches_pydantic_export() -> None:
    assert REPO_SCHEMA_PATH.exists(), "schemas/timeline.schema.json must exist"
    committed = json.loads(REPO_SCHEMA_PATH.read_text(encoding="utf-8"))
    exported = export_timeline_json_schema()
    assert committed == exported
    assert committed["$schema"] == "https://json-schema.org/draft/2020-12/schema"


def test_timeline_validates_against_draft_2020_12_schema() -> None:
    schema = json.loads(REPO_SCHEMA_PATH.read_text(encoding="utf-8"))
    now = datetime.now(timezone.utc)
    selected = _sample_clip("pexels", "101", 0.91)
    alternates = [
        _sample_clip("pixabay", "201", 0.85),
        _sample_clip("pexels", "102", 0.82),
        _sample_clip("pixabay", "202", 0.79),
    ]

    timeline = Timeline(
        schema_version=TIMELINE_SCHEMA_VERSION,
        project=ProjectInfo(
            id="proj_test_01",
            name="Test Project",
            created_at=now,
            updated_at=now,
            audio=AudioSource(
                filename="voice.wav",
                path="source.wav",
                duration_sec=4.0,
                language="en",
            ),
            full_transcript="City commuters walk quickly through downtown.",
        ),
        settings=GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
        scenes=[
            Scene(
                id="scene_001",
                index=0,
                start_sec=0.0,
                end_sec=2.0,
                duration_sec=2.0,
                is_hook=True,
                spoken_line="City commuters walk",
                words=[
                    TimedWord(word="City", start_sec=0.0, end_sec=0.5, confidence=0.98),
                    TimedWord(word="commuters", start_sec=0.55, end_sec=1.2, confidence=0.97),
                    TimedWord(word="walk", start_sec=1.25, end_sec=1.9, confidence=0.96),
                ],
                visual_query="city commuters walking downtown",
                visual_query_source="gemini",
                visual_keywords=["city", "commuters", "walking"],
                selected_clip=selected,
                alternates=alternates,
                match_score=selected.match_score,
                source_attribution=selected.attribution,
                needs_review=False,
            ),
            Scene(
                id="scene_002",
                index=1,
                start_sec=2.0,
                end_sec=4.0,
                duration_sec=2.0,
                is_hook=True,
                spoken_line="quickly through downtown.",
                words=[
                    TimedWord(word="quickly", start_sec=2.1, end_sec=2.7, confidence=0.95),
                    TimedWord(word="through", start_sec=2.75, end_sec=3.2, confidence=0.96),
                    TimedWord(word="downtown.", start_sec=3.25, end_sec=3.95, confidence=0.99),
                ],
                visual_query="downtown street skyline",
                visual_query_source="fallback",
                visual_keywords=["downtown", "street", "skyline"],
                selected_clip=None,
                alternates=[],
                match_score=None,
                source_attribution=None,
                needs_review=True,
            ),
        ],
        metadata=TimelineMetadata(
            job_id="job_test_01",
            whisper_model="base",
            story_engine="gemini",
            gemini_model="gemini-3.5-flash-lite",
            providers_queried=["pexels", "pixabay"],
            warnings=[],
        ),
    )

    payload = timeline.model_dump(mode="json")
    jsonschema.Draft202012Validator(schema).validate(payload)
    assert payload["scenes"][0]["selected_clip"]["media_type"] == "video"
    assert payload["scenes"][0]["selected_clip"]["trim_start_sec"] == 0.0
    assert payload["scenes"][1]["selected_clip"] is None
    assert payload["scenes"][1]["needs_review"] is True


def test_timeline_rejects_non_contiguous_scenes_and_inconsistent_clip_fields() -> None:
    now = datetime.now(timezone.utc)
    selected = _sample_clip("pexels", "101", 0.9)

    with pytest.raises(ValidationError):
        Scene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=2.0,
            duration_sec=2.0,
            spoken_line="Selected clip duplicated in alternates",
            visual_query="city street",
            visual_query_source="fallback",
            selected_clip=selected,
            alternates=[selected],
            match_score=selected.match_score,
            source_attribution=selected.attribution,
        )

    with pytest.raises(ValidationError):
        Scene(
            id="scene_002",
            index=0,
            start_sec=0.0,
            end_sec=2.0,
            duration_sec=2.0,
            spoken_line="Missing clip must not carry attribution",
            visual_query="city street",
            visual_query_source="fallback",
            selected_clip=None,
            alternates=[],
            match_score=0.5,
            source_attribution=None,
            needs_review=True,
        )

    with pytest.raises(ValidationError):
        Timeline(
            schema_version=TIMELINE_SCHEMA_VERSION,
            project=ProjectInfo(
                id="proj_bad",
                name="Bad Gap",
                created_at=now,
                updated_at=now,
                audio=AudioSource(filename="a.wav", path="source.wav", duration_sec=4.0),
                full_transcript="hello world",
            ),
            settings=GenerationSettings(),
            scenes=[
                Scene(
                    id="scene_001",
                    index=0,
                    start_sec=0.0,
                    end_sec=1.5,
                    duration_sec=1.5,
                    spoken_line="hello",
                    visual_query="hello",
                    visual_query_source="fallback",
                    needs_review=True,
                ),
                Scene(
                    id="scene_002",
                    index=1,
                    start_sec=2.0,
                    end_sec=4.0,
                    duration_sec=2.0,
                    spoken_line="world",
                    visual_query="world",
                    visual_query_source="fallback",
                    needs_review=True,
                ),
            ],
            metadata=TimelineMetadata(
                job_id="job_bad",
                whisper_model="base",
                story_engine="local_fallback",
            ),
        )
