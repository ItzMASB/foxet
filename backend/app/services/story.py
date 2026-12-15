"""Gemini story understanding with fail-fast error handling and local keyword fallback."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field

from app.config import AppConfig
from app.models.settings import StoredSettings
from app.models.timeline import GenerationSettings, StoryEngine, VisualQuerySource
from app.services.pacing import PacedScene

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any",
        "are", "aren't", "as", "at", "be", "because", "been", "before", "being", "below",
        "between", "both", "but", "by", "can", "can't", "cannot", "could", "couldn't", "did",
        "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during", "each", "even",
        "every", "few", "for", "from", "further", "get", "gets", "got", "had", "hadn't", "has",
        "hasn't", "have", "haven't", "having", "he", "her", "here", "hers", "herself", "him",
        "himself", "his", "how", "i", "if", "in", "into", "is", "isn't", "it", "it's", "its",
        "itself", "just", "know", "let", "like", "make", "many", "may", "me", "more", "most",
        "much", "must", "my", "myself", "need", "no", "nor", "not", "now", "of", "off", "on",
        "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
        "really", "right", "same", "say", "see", "she", "should", "shouldn't", "so", "some",
        "such", "take", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
        "there", "these", "they", "thing", "things", "this", "those", "through", "time", "to",
        "too", "under", "until", "up", "use", "used", "using", "very", "want", "was", "wasn't",
        "way", "we", "well", "were", "weren't", "what", "when", "where", "which", "while", "who",
        "whom", "why", "will", "with", "won't", "would", "wouldn't", "you", "your", "yours",
        "yourself", "yourselves",
    }
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)?")


_KNOWN_REAL_PHOTO_ENTITIES: tuple[str, ...] = (
    "apollo 11",
    "apollo",
    "berlin wall",
    "big ben",
    "colosseum",
    "eiffel tower",
    "gettysburg",
    "golden gate",
    "great wall",
    "hubble",
    "james webb",
    "kennedy space center",
    "louvre",
    "machu picchu",
    "mars rover",
    "moon landing",
    "mount everest",
    "nasa",
    "pyramids of giza",
    "statue of liberty",
    "taj mahal",
    "titanic",
    "voyager",
    "white house",
    "world war",
    "wright brothers",
)

_PROPER_PHRASE_RE = re.compile(
    r"\b([A-Z][a-zA-Z0-9']+(?:\s+(?:of|the|and|de|la|van|von)\s+[A-Z][a-zA-Z0-9']+|\s+[A-Z0-9][a-zA-Z0-9']+)+)\b"
)
_HISTORICAL_YEAR_RE = re.compile(r"\b(?:1[4-9]\d{2}|20[0-2]\d)\b")


def detect_real_photo_entity(spoken_line: str) -> tuple[bool, Optional[str]]:
    """Detect whether a spoken line references a real public figure, landmark, or historical event."""
    text = spoken_line.strip()
    if not text:
        return False, None

    lowered = text.lower()
    for phrase in _KNOWN_REAL_PHOTO_ENTITIES:
        if re.search(rf"\b{re.escape(phrase)}\b", lowered):
            # Preserve casing from original text if possible.
            match = re.search(rf"\b{re.escape(phrase)}\b", text, flags=re.IGNORECASE)
            return True, (match.group(0) if match else phrase.title())

    for match in _PROPER_PHRASE_RE.finditer(text):
        candidate = " ".join(match.group(1).split())
        parts = candidate.split()
        # Drop sentence-initial stopwords/prepositions like "In Paris" -> single token.
        while parts and parts[0].lower() in STOPWORDS:
            parts.pop(0)
        if len(parts) >= 2:
            return True, " ".join(parts)

    if _HISTORICAL_YEAR_RE.search(text):
        tokens = _tokenize(text)
        if tokens:
            return True, " ".join(tokens[:3])

    return False, None


class StorySceneQuery(BaseModel):
    """Structured Gemini output for a single scene."""

    model_config = ConfigDict(extra="ignore")

    scene_id: str
    visual_query: str = Field(..., min_length=1)
    visual_keywords: list[str] = Field(default_factory=list)
    prefers_real_photo: bool = False
    entity_focus: Optional[str] = None


class StoryQueryBatch(BaseModel):
    """Structured Gemini batch response covering all scenes."""

    model_config = ConfigDict(extra="ignore")

    scenes: list[StorySceneQuery] = Field(default_factory=list)


@dataclass(frozen=True)
class SceneVisualPlan:
    """Resolved visual query, keywords, and real-photo preference for a scene."""

    scene_id: str
    visual_query: str
    visual_keywords: list[str]
    source: VisualQuerySource
    prefers_real_photo: bool = False
    entity_focus: Optional[str] = None


@dataclass(frozen=True)
class StoryUnderstandingResult:
    """Story understanding output across all scenes."""

    plans_by_scene_id: dict[str, SceneVisualPlan]
    story_engine: StoryEngine
    gemini_model: Optional[str]
    warnings: list[str]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        cleaned = match.strip("'")
        if len(cleaned) >= 2 and cleaned not in STOPWORDS and not cleaned.isdigit():
            tokens.append(cleaned)
    return tokens


def extract_local_visual_queries(
    full_transcript: str,
    scenes: list[PacedScene],
) -> dict[str, SceneVisualPlan]:
    """Pure-Python TF-IDF-style keyword extraction fallback across all scenes."""
    global_tokens = _tokenize(full_transcript)
    global_counts = Counter(global_tokens)
    global_top = [tok for tok, _ in global_counts.most_common(5)]

    scene_tokens_list = [_tokenize(scene.spoken_line) for scene in scenes]
    doc_freq: Counter[str] = Counter()
    for tokens in scene_tokens_list:
        doc_freq.update(set(tokens))

    num_docs = max(1, len(scenes))
    plans: dict[str, SceneVisualPlan] = {}

    for scene, tokens in zip(scenes, scene_tokens_list):
        prefers_photo, entity_focus = detect_real_photo_entity(scene.spoken_line)
        tf = Counter(tokens)
        scored = sorted(
            tf.keys(),
            key=lambda tok: (
                tf[tok] * (math.log((num_docs + 1) / (1 + doc_freq[tok])) + 1.0),
                global_counts[tok],
                -tokens.index(tok),
            ),
            reverse=True,
        )
        keywords = scored[:4]
        if len(keywords) < 2:
            for g_tok in global_top:
                if g_tok not in keywords:
                    keywords.append(g_tok)
                if len(keywords) >= 3:
                    break
        if not keywords:
            keywords = ["cinematic", "lifestyle", "motion"]

        query = entity_focus if prefers_photo and entity_focus else " ".join(keywords[:4])
        plans[scene.id] = SceneVisualPlan(
            scene_id=scene.id,
            visual_query=query,
            visual_keywords=keywords[:4],
            source="fallback",
            prefers_real_photo=prefers_photo,
            entity_focus=entity_focus,
        )

    return plans


def _default_gemini_client_factory(api_key: str) -> Any:
    return genai.Client(api_key=api_key)


def _build_gemini_prompt(
    full_transcript: str,
    scenes: list[PacedScene],
    settings: GenerationSettings,
) -> str:
    scene_payload = [
        {
            "scene_id": scene.id,
            "index": scene.index,
            "start_sec": scene.start_sec,
            "end_sec": scene.end_sec,
            "is_hook": scene.is_hook,
            "spoken_line": scene.spoken_line,
        }
        for scene in scenes
    ]
    return (
        "You are a video B-roll director. Given the full voiceover transcript and contiguous scenes, "
        "generate cohesive, concrete, stock-footage-friendly visual search queries for each scene.\n"
        f"Target aspect format: {settings.format}\n"
        f"Pacing profile: {settings.pace}\n"
        f"Hook mode: {settings.hook}\n\n"
        "Guidelines:\n"
        "- Return one entry per scene_id in the exact scene_id format provided.\n"
        "- visual_query must be 3 to 7 descriptive words suited for stock video or photo search (concrete subjects, actions, environments).\n"
        "- visual_keywords must contain 2 to 4 concise search keywords.\n"
        "- Set prefers_real_photo=true and entity_focus to the named subject whenever a scene mentions a real public figure, landmark, monument, space mission, or historical event.\n"
        "- Maintain narrative continuity across adjacent scenes.\n\n"
        f"Full transcript:\n{full_transcript}\n\n"
        f"Scenes JSON:\n{json.dumps(scene_payload, ensure_ascii=False)}"
    )


def _parse_gemini_batch(response: Any) -> StoryQueryBatch:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, StoryQueryBatch):
        return parsed
    if isinstance(parsed, dict):
        return StoryQueryBatch.model_validate(parsed)

    raw_text = (getattr(response, "text", None) or "").strip()
    if not raw_text:
        raise ValueError("Gemini returned an empty response.")
    if raw_text.startswith("```"):
        lines = raw_text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        raw_text = "\n".join(lines).strip()
    return StoryQueryBatch.model_validate_json(raw_text)


class StoryService:
    """Generates scene-by-scene B-roll visual queries using Gemini with fail-fast local fallback."""

    def __init__(
        self,
        config: AppConfig,
        client_factory: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self._config = config
        self._client_factory = client_factory or _default_gemini_client_factory

    def _call_gemini_once(
        self,
        api_key: str,
        model_name: str,
        prompt: str,
    ) -> StoryQueryBatch:
        client = self._client_factory(api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "Return structured JSON matching the requested schema with concrete visual stock-video queries and real-photo flags."
                ),
                temperature=0.3,
                response_mime_type="application/json",
                response_schema=StoryQueryBatch,
            ),
        )
        return _parse_gemini_batch(response)

    async def generate_visual_queries(
        self,
        full_transcript: str,
        scenes: list[PacedScene],
        settings: GenerationSettings,
        stored_settings: StoredSettings,
    ) -> StoryUnderstandingResult:
        """Generate visual queries via Gemini or fail fast to local keyword extraction."""
        fallback_plans = extract_local_visual_queries(full_transcript, scenes)
        model_name = (stored_settings.gemini_model or self._config.gemini_model).strip()
        api_key = (stored_settings.gemini_api_key or "").strip()

        if not api_key:
            return StoryUnderstandingResult(
                plans_by_scene_id=fallback_plans,
                story_engine="local_fallback",
                gemini_model=None,
                warnings=[
                    "Gemini API key is not configured; used local keyword extraction fallback."
                ],
            )

        prompt = _build_gemini_prompt(full_transcript, scenes, settings)
        try:
            batch = await asyncio.to_thread(
                self._call_gemini_once,
                api_key,
                model_name,
                prompt,
            )
        except genai_errors.APIError as exc:
            warning = (
                f"Gemini API error (model={model_name}, code={getattr(exc, 'code', 'unknown')}): "
                f"{exc}. Falling back immediately to local keyword extraction."
            )
            return StoryUnderstandingResult(
                plans_by_scene_id=fallback_plans,
                story_engine="local_fallback",
                gemini_model=model_name,
                warnings=[warning],
            )
        except Exception as exc:
            warning = (
                f"Gemini story understanding failed (model={model_name}): {exc}. "
                "Falling back immediately to local keyword extraction."
            )
            return StoryUnderstandingResult(
                plans_by_scene_id=fallback_plans,
                story_engine="local_fallback",
                gemini_model=model_name,
                warnings=[warning],
            )

        by_id = {item.scene_id: item for item in batch.scenes}
        resolved: dict[str, SceneVisualPlan] = {}
        warnings: list[str] = []
        missing_count = 0

        for scene in scenes:
            item = by_id.get(scene.id)
            fallback_plan = fallback_plans[scene.id]
            if item and item.visual_query.strip():
                clean_query = " ".join(item.visual_query.strip().split())
                clean_keywords = [
                    " ".join(kw.strip().split())
                    for kw in item.visual_keywords
                    if kw and kw.strip()
                ][:5]
                if not clean_keywords:
                    clean_keywords = fallback_plan.visual_keywords
                prefers_photo = bool(item.prefers_real_photo or fallback_plan.prefers_real_photo)
                entity_focus = (
                    " ".join(item.entity_focus.strip().split())
                    if item.entity_focus and item.entity_focus.strip()
                    else fallback_plan.entity_focus
                )
                resolved[scene.id] = SceneVisualPlan(
                    scene_id=scene.id,
                    visual_query=clean_query,
                    visual_keywords=clean_keywords,
                    source="gemini",
                    prefers_real_photo=prefers_photo,
                    entity_focus=entity_focus,
                )
            else:
                missing_count += 1
                resolved[scene.id] = fallback_plan

        if missing_count == len(scenes):
            return StoryUnderstandingResult(
                plans_by_scene_id=fallback_plans,
                story_engine="local_fallback",
                gemini_model=model_name,
                warnings=[
                    f"Gemini response (model={model_name}) did not include any matching scene_ids; used local keyword extraction fallback."
                ],
            )

        if missing_count > 0:
            warnings.append(
                f"Gemini omitted {missing_count} scene(s); local keyword extraction filled those scene(s)."
            )

        return StoryUnderstandingResult(
            plans_by_scene_id=resolved,
            story_engine="gemini",
            gemini_model=model_name,
            warnings=warnings,
        )
