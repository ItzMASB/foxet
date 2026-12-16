"""Theme-locked story understanding via multi-failover LLM router with local keyword fallback."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.config import AppConfig
from app.models.settings import StoredSettings
from app.models.timeline import (
    GenerationSettings,
    PreferredMediaType,
    StoryEngine,
    VisualQuerySource,
)
from app.services.eta import StageEtaTracker
from app.services.llm_router import (
    LLMRouter,
    LLMRouterError,
    LLMRouterSession,
    PayloadTooLargeError,
)
from app.services.pacing import PacedScene

STORY_BATCH_SIZE = 28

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

# Numbers, percentages, magnitudes, ordinals, and conversational filler words never make good B-roll search themes.
NUMERIC_AND_FILLER_STOPWORDS: frozenset[str] = frozenset(
    {
        "percent", "percentage", "percentages",
        "billion", "billions", "million", "millions", "trillion", "trillions",
        "thousand", "thousands", "hundred", "hundreds", "dozen", "dozens",
        "number", "numbers", "unprecedented",
        "first", "second", "third", "fourth", "fifth",
        "really", "actually", "basically", "literally", "simply", "just",
        "people", "person", "things", "thing", "stuff",
        "years", "year", "times", "around", "nearly", "almost", "already", "still",
    }
)

# Generic standalone words that trigger irrelevant stock footage when sent unanchored.
GENERIC_VAGUE_WORDS: frozenset[str] = frozenset(
    {"giant", "back", "home", "tiny", "big", "small", "huge", "large", "great", "little", "new", "old"}
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)?")
_NUMERIC_OR_ORDINAL_RE = re.compile(r"^(?:\d+(?:st|nd|rd|th|%|k|m|b)?)$", re.IGNORECASE)

_KNOWN_REAL_PHOTO_ENTITIES: tuple[str, ...] = (
    "albert einstein",
    "apollo 11",
    "apollo",
    "berlin wall",
    "big ben",
    "carl sagan",
    "colosseum",
    "eiffel tower",
    "galileo",
    "george westinghouse",
    "gettysburg",
    "golden gate",
    "great wall",
    "hubble",
    "isaac newton",
    "james webb",
    "kennedy space center",
    "louvre",
    "machu picchu",
    "marie curie",
    "mars rover",
    "moon landing",
    "mount everest",
    "nasa",
    "niagara falls",
    "nikola tesla",
    "pale blue dot",
    "pyramids of giza",
    "statue of liberty",
    "taj mahal",
    "thomas edison",
    "titanic",
    "voyager 1",
    "voyager 2",
    "voyager",
    "white house",
    "world war",
    "wright brothers",
)

_PROPER_PHRASE_RE = re.compile(
    r"\b([A-Z][a-zA-Z0-9']+(?:\s+(?:of|the|and|de|la|van|von)\s+[A-Z][a-zA-Z0-9']+|\s+[A-Z0-9][a-zA-Z0-9']+)+)\b"
)
_HISTORICAL_YEAR_RE = re.compile(r"\b(?:1[4-9]\d{2}|20[0-2]\d)\b")
_NOISY_ENTITY_SUFFIX_RE = re.compile(
    r"(?:\s+\b(?:museum|museums|building|buildings|portrait|portraits|photo|photos|"
    r"photograph|photographs|picture|pictures|image|images|office|lightbulb|lightbulbs|"
    r"studio|studios|laboratory|laboratories|archive|archives|vintage)\b)+$",
    re.IGNORECASE,
)


def _clean_entity_focus(entity: Optional[str]) -> Optional[str]:
    if not entity or not entity.strip():
        return None
    collapsed = " ".join(entity.strip().split())
    stripped = _NOISY_ENTITY_SUFFIX_RE.sub("", collapsed).strip()
    if stripped and len(stripped.split()) >= 2:
        return stripped
    return collapsed


def detect_real_photo_entity(spoken_line: str) -> tuple[bool, Optional[str]]:
    """Detect whether a spoken line references a real public figure, landmark, or historical event."""
    text = spoken_line.strip()
    if not text:
        return False, None

    lowered = text.lower()
    for phrase in _KNOWN_REAL_PHOTO_ENTITIES:
        if re.search(rf"\b{re.escape(phrase)}\b", lowered):
            match = re.search(rf"\b{re.escape(phrase)}\b", text, flags=re.IGNORECASE)
            return True, _clean_entity_focus(match.group(0) if match else phrase.title())

    for match in _PROPER_PHRASE_RE.finditer(text):
        candidate = " ".join(match.group(1).split())
        parts = candidate.split()
        while parts and (
            parts[0].lower() in (STOPWORDS | NUMERIC_AND_FILLER_STOPWORDS)
            or _NUMERIC_OR_ORDINAL_RE.match(parts[0])
        ):
            parts.pop(0)
        if len(parts) >= 2 and not all(_NUMERIC_OR_ORDINAL_RE.match(p) for p in parts):
            return True, _clean_entity_focus(" ".join(parts))

    if _HISTORICAL_YEAR_RE.search(text):
        tokens = _tokenize(text)
        if tokens:
            return True, _clean_entity_focus(" ".join(tokens[:3]))

    return False, None


class StorySceneQuery(BaseModel):
    """Structured AI output for a single scene."""

    model_config = ConfigDict(extra="ignore")

    scene_id: str
    visual_query: str = Field(..., min_length=1)
    fallback_query: Optional[str] = None
    visual_keywords: list[str] = Field(default_factory=list)
    preferred_media_type: Optional[PreferredMediaType] = None
    prefers_real_photo: Optional[bool] = None
    entity_focus: Optional[str] = None


class StoryQueryBatch(BaseModel):
    """Structured AI batch response covering the whole video theme and all scenes."""

    model_config = ConfigDict(extra="ignore")

    story_theme: Optional[str] = None
    scenes: list[StorySceneQuery] = Field(default_factory=list)


class _StoryThemeResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    story_theme: str = Field(..., min_length=1)


@dataclass(frozen=True)
class SceneVisualPlan:
    """Resolved visual query, thematic fallback query, keywords, and preferred media routing."""

    scene_id: str
    visual_query: str
    visual_keywords: list[str]
    source: VisualQuerySource
    fallback_query: str = ""
    prefers_real_photo: bool = False
    entity_focus: Optional[str] = None
    preferred_media_type: PreferredMediaType = "video"

    def __post_init__(self) -> None:
        if self.preferred_media_type == "real_photo" and not self.prefers_real_photo:
            object.__setattr__(self, "prefers_real_photo", True)
        elif self.prefers_real_photo and self.preferred_media_type != "real_photo":
            object.__setattr__(self, "preferred_media_type", "real_photo")


@dataclass(frozen=True)
class StoryUnderstandingResult:
    """Story understanding output across all scenes."""

    plans_by_scene_id: dict[str, SceneVisualPlan]
    story_engine: StoryEngine
    gemini_model: Optional[str]
    warnings: list[str]
    story_theme: Optional[str] = None


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    excluded = STOPWORDS | NUMERIC_AND_FILLER_STOPWORDS
    for match in _TOKEN_RE.findall(text.lower()):
        cleaned = match.strip("'")
        if (
            len(cleaned) >= 2
            and cleaned not in excluded
            and not _NUMERIC_OR_ORDINAL_RE.match(cleaned)
        ):
            tokens.append(cleaned)
    return tokens


def _normalize_2_to_4_word_query(
    candidate: str,
    *,
    theme_tokens: list[str],
    backup_tokens: list[str],
) -> str:
    """Guarantee a concrete 2-4 word visual search phrase and never return isolated vague words."""
    words = [w for w in candidate.strip().split() if w]
    # Remove single isolated vague word or expand with concrete theme context.
    cleaned_non_stop = [w for w in words if w.lower() not in STOPWORDS]
    if len(cleaned_non_stop) == 1 and cleaned_non_stop[0].lower() in GENERIC_VAGUE_WORDS:
        words = list(cleaned_non_stop)
    elif len(words) >= 2:
        # Keep existing concrete phrase trimmed to max 4 words.
        return " ".join(words[:4])

    seen_lower = {w.lower() for w in words}
    for pool in (backup_tokens, theme_tokens):
        for tok in pool:
            if tok.lower() not in seen_lower and tok.lower() not in GENERIC_VAGUE_WORDS:
                words.append(tok)
                seen_lower.add(tok.lower())
            if len(words) >= 3:
                break
        if len(words) >= 3:
            break

    # If the original 1-word query was purely generic ("giant", "back", "home", "tiny") and had only 1 companion,
    # ensure at least 2 words are returned.
    if len(words) == 1:
        for extra in ("documentary", "footage"):
            if extra not in seen_lower:
                words.append(extra)
                break
    return " ".join(words[:4])


def _infer_local_story_theme(full_transcript: str) -> str:
    tokens = _tokenize(full_transcript)
    counts = Counter(tokens)
    concrete = [tok for tok, _ in counts.most_common(10) if tok not in GENERIC_VAGUE_WORDS]
    if len(concrete) >= 2:
        return " ".join(concrete[:3])
    if tokens:
        fallback = [tok for tok, _ in counts.most_common(3)]
        return " ".join(fallback)
    return "cinematic nature landscape"


_ELECTRICITY_CONTEXT_RE = re.compile(
    r"\b(?:electric|electrical|electricity|alternating\s+current|direct\s+current|"
    r"voltage|circuits?|power\s+grids?|power\s+lines?|transformers?|generators?|"
    r"wiring|nikola\s+tesla|thomas\s+edison|westinghouse)\b",
    re.IGNORECASE,
)
_WATER_EXPLICIT_CONTEXT_RE = re.compile(
    r"\b(?:water|ocean|sea|waves?|rivers?|hydroelectric|hydro|niagara|waterfalls?|tidal)\b",
    re.IGNORECASE,
)
_SPACE_THEME_RE = re.compile(
    r"\b(?:space|cosmos|galaxy|galaxies|universe|planets?|solar\s+system|voyager|"
    r"apollo|nasa|spacecraft|stars?|astronomy|orbit|earth|saturn|jupiter|neptune)\b",
    re.IGNORECASE,
)
_DISTANCE_LINE_RE = re.compile(
    r"\b(?:miles?\s+away|billions?\s+of\s+miles|millions?\s+of\s+miles|light\s+years?|"
    r"across\s+the\s+void|beyond\s+our\s+reach)\b",
    re.IGNORECASE,
)
_SPACE_QUERY_TOKEN_RE = re.compile(
    r"\b(?:space|stars?|galaxy|galaxies|planet|planets|cosmos|spacecraft|voyager|"
    r"earth|orbit|nebula|universe|astronaut|satellite)\b",
    re.IGNORECASE,
)
_SCREEN_LINE_RE = re.compile(r"\b(?:screens?|monitors?|displays?)\b", re.IGNORECASE)
_SPACE_SCREEN_ANCHORED_RE = re.compile(
    r"\b(?:mission\s+control|telemetry|observatory|radar|space|satellite|nasa|control\s+room)\b",
    re.IGNORECASE,
)


def _sanitize_video_query(
    query: str,
    *,
    spoken_line: str,
    story_theme: Optional[str],
    prefers_photo: bool,
) -> str:
    """Fix stock homonyms ('alternating current' -> ocean) and theme-drift distance/screen queries."""
    clean = " ".join(query.strip().split())
    if prefers_photo:
        return clean

    combined_ctx = f"{spoken_line} {story_theme or ''}".lower()
    if (
        _ELECTRICITY_CONTEXT_RE.search(combined_ctx)
        and not _WATER_EXPLICIT_CONTEXT_RE.search(spoken_line.lower())
        and re.search(r"\bcurrent\b", clean, flags=re.IGNORECASE)
    ):
        return (
            "high voltage electricity"
            if re.search(r"\bvoltage|grid|lines?\b", combined_ctx)
            else "electric arc lightning"
        )

    is_space_doc = bool(_SPACE_THEME_RE.search(combined_ctx))
    if is_space_doc:
        if _SCREEN_LINE_RE.search(spoken_line) and not _SPACE_SCREEN_ANCHORED_RE.search(clean):
            return "mission control computer monitors"
        if _DISTANCE_LINE_RE.search(spoken_line) and not _SPACE_QUERY_TOKEN_RE.search(clean):
            return "deep space stars galaxy"

    return clean


def extract_local_visual_queries(
    full_transcript: str,
    scenes: list[PacedScene],
) -> tuple[dict[str, SceneVisualPlan], str]:
    """Pure-Python TF-IDF keyword extraction fallback generating theme-locked 2-4 word queries."""
    story_theme = _infer_local_story_theme(full_transcript)
    theme_tokens = _tokenize(story_theme)
    global_counts = Counter(_tokenize(full_transcript))
    global_top = [tok for tok, _ in global_counts.most_common(6) if tok not in GENERIC_VAGUE_WORDS]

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
                0 if tok in GENERIC_VAGUE_WORDS else 1,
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
            keywords = theme_tokens[:3] or ["cinematic", "lifestyle", "motion"]

        raw_query = (
            entity_focus
            if prefers_photo and entity_focus and len(entity_focus.split()) >= 2
            else " ".join(keywords[:3])
        )
        visual_query = _sanitize_video_query(
            _normalize_2_to_4_word_query(
                raw_query,
                theme_tokens=theme_tokens,
                backup_tokens=keywords,
            ),
            spoken_line=scene.spoken_line,
            story_theme=story_theme,
            prefers_photo=prefers_photo,
        )
        fallback_query = _normalize_2_to_4_word_query(
            story_theme,
            theme_tokens=theme_tokens,
            backup_tokens=keywords,
        )
        plans[scene.id] = SceneVisualPlan(
            scene_id=scene.id,
            visual_query=visual_query,
            visual_keywords=keywords[:4],
            source="fallback",
            fallback_query=fallback_query,
            preferred_media_type="real_photo" if prefers_photo else "video",
            prefers_real_photo=prefers_photo,
            entity_focus=entity_focus,
        )

    return plans, story_theme


def _build_story_prompt(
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
        "You are a documentary & B-roll film director. Analyze the full transcript FIRST to extract a concise "
        "global story_theme (2 to 4 words, e.g. 'deep space exploration' or 'ancient roman history'), then generate "
        "concrete, theme-locked visual stock search queries for every scene.\n"
        f"Target aspect format: {settings.format}\n"
        f"Pacing profile: {settings.pace}\n"
        f"Hook mode: {settings.hook}\n\n"
        "Strict rules:\n"
        "- Return top-level story_theme (2 to 4 words) plus one scenes entry per scene_id.\n"
        "- visual_query MUST be a concrete 2 to 4 word phrase anchored in story_theme and the spoken line "
        "(e.g. 'Saturn rings deep space', 'Mars rover dusty crater').\n"
        "- AVOID homonyms that trigger wrong stock footage: for electricity/power scenes, NEVER emit bare 'current' or "
        "'alternating current' (which returns ocean water currents); use 'electric arc lightning' or 'high voltage electricity'.\n"
        "- NEVER interpret idioms, transitions, distances, or screens literally without story_theme context "
        "(e.g., in a space documentary, 'to turn the camera around' -> 'spacecraft camera space', NOT an office desk or laptop; "
        "'billions of miles away' -> 'deep space stars galaxy', NOT empty desert highways; "
        "'back to our screens' -> 'mission control computer monitors', NOT web checkout pages or TV living rooms; "
        "'In a single beam of sunlight' -> 'sunbeam dark space', NOT a green forest; "
        "'For decades' / 'back home' -> anchor to the subject/setting of story_theme, NEVER generic clocks or living rooms).\n"
        "- NEVER emit isolated ambiguous single words like 'giant', 'back', 'home', or 'tiny'.\n"
        "- fallback_query MUST be a broader 2 to 3 word thematic backup phrase grounded in story_theme.\n"
        "- visual_keywords must contain 2 to 4 concrete search words.\n"
        "- Classify EVERY scene with preferred_media_type ('video' or 'real_photo'), targeting ~70-80% 'video' and ~20-30% 'real_photo':\n"
        "  * Choose 'real_photo' (with prefers_real_photo=true and entity_focus set to the canonical subject) ONLY for specific named people, iconic historical objects/photographs, or unique documentary subjects (e.g., Voyager 1, Carl Sagan, Nikola Tesla, Thomas Edison, Pale Blue Dot, Apollo 11, real satellite maps).\n"
        "  * For 'real_photo' named entities (people and iconic spacecraft), keep BOTH entity_focus and visual_query clean and entity-first "
        "(e.g., 'Carl Sagan', 'Nikola Tesla', 'Thomas Edison', 'Voyager 1 spacecraft')—do NOT append extra words like 'portrait studio', 'museum building', 'laboratory vintage', or 'archive' that cause search engines to return buildings or unrelated stock.\n"
        "  * Choose 'video' (with prefers_real_photo=false) for action, movement, atmosphere, and general concepts (e.g., rocket launching, bustling city traffic, starry night sky, swirling planet, computer screens).\n\n"
        f"Full transcript:\n{full_transcript}\n\n"
        f"Scenes JSON:\n{json.dumps(scene_payload, ensure_ascii=False)}"
    )


def _build_sampled_script_overview(
    full_transcript: str,
    scenes: list[PacedScene],
    *,
    max_samples: int = 18,
    max_chars: int = 3600,
) -> str:
    """Build a compact overview sampling start, middle, and end for global theme detection."""
    if not scenes:
        return " ".join(full_transcript.split())[:max_chars]

    if len(scenes) <= max_samples:
        sampled = scenes
    else:
        indices = sorted(
            {
                min(len(scenes) - 1, round(i * (len(scenes) - 1) / (max_samples - 1)))
                for i in range(max_samples)
            }
        )
        sampled = [scenes[idx] for idx in indices]

    lines: list[str] = []
    used_chars = 0
    for scene in sampled:
        mins, secs = divmod(int(scene.start_sec), 60)
        line = f"[{mins:02d}:{secs:02d}] {' '.join(scene.spoken_line.split())}"
        if used_chars + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used_chars += len(line) + 1

    return "\n".join(lines) if lines else " ".join(full_transcript.split())[:max_chars]


def _build_theme_prompt(script_overview: str, settings: GenerationSettings) -> str:
    return (
        "You are a documentary & B-roll film director. Read these sampled voiceover lines from across the full video "
        "and identify ONE concise global story_theme (2 to 4 concrete visual words summarizing the overall topic and setting, "
        "e.g. 'deep space exploration', 'war of the currents', 'ai robotics breakthrough').\n"
        f"Target aspect format: {settings.format}\n"
        "Strict rules:\n"
        "- NEVER include numbers, percentages, magnitudes, or generic filler words like 'percent', 'billion', 'million', "
        "'unprecedented', 'first', 'people', or 'years' in story_theme.\n"
        "- Return JSON matching _StoryThemeResponse with field story_theme.\n\n"
        f"Sampled script overview:\n{script_overview}"
    )


def _build_story_chunk_prompt(
    story_theme: str,
    chunk: list[PacedScene],
    settings: GenerationSettings,
    *,
    context_before: Optional[str] = None,
    context_after: Optional[str] = None,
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
        for scene in chunk
    ]
    context_lines: list[str] = []
    if context_before:
        context_lines.append(f"Previous line context: {context_before}")
    if context_after:
        context_lines.append(f"Next line context: {context_after}")
    context_block = ("\n" + "\n".join(context_lines) + "\n") if context_lines else "\n"

    return (
        "You are a documentary & B-roll film director generating concrete, theme-locked stock search queries "
        "for ONE batch of contiguous scenes from a longer video.\n"
        f"Global story_theme (keep every scene anchored to this): {story_theme}\n"
        f"Target aspect format: {settings.format}\n"
        f"Pacing profile: {settings.pace}\n"
        f"Hook mode: {settings.hook}"
        f"{context_block}\n"
        "Strict rules:\n"
        "- Return top-level story_theme set to the global story_theme plus one scenes entry for EVERY scene_id in Scenes JSON.\n"
        "- visual_query MUST be a concrete 2 to 4 word phrase anchored in story_theme and the spoken line "
        "(e.g. 'Saturn rings deep space', 'Mars rover dusty crater').\n"
        "- AVOID homonyms that trigger wrong stock footage: for electricity/power scenes, NEVER emit bare 'current' or "
        "'alternating current' (which returns ocean water currents); use 'electric arc lightning' or 'high voltage electricity'.\n"
        "- NEVER interpret idioms, transitions, distances, or screens literally without story_theme context "
        "(e.g., in a space documentary, 'to turn the camera around' -> 'spacecraft camera space', NOT an office desk or laptop; "
        "'billions of miles away' -> 'deep space stars galaxy', NOT empty desert highways; "
        "'back to our screens' -> 'mission control computer monitors', NOT web checkout pages or TV living rooms; "
        "'In a single beam of sunlight' -> 'sunbeam dark space', NOT a green forest; "
        "'For decades' / 'back home' -> anchor to the subject/setting of story_theme, NEVER generic clocks or living rooms).\n"
        "- NEVER emit isolated ambiguous single words like 'giant', 'back', 'home', or 'tiny'.\n"
        "- fallback_query MUST be a broader 2 to 3 word thematic backup phrase grounded in story_theme.\n"
        "- visual_keywords must contain 2 to 4 concrete search words.\n"
        "- Classify EVERY scene with preferred_media_type ('video' or 'real_photo'), targeting ~70-80% 'video' and ~20-30% 'real_photo':\n"
        "  * Choose 'real_photo' (with prefers_real_photo=true and entity_focus set to the canonical subject) ONLY for specific named people, iconic historical objects/photographs, or unique documentary subjects (e.g., Voyager 1, Carl Sagan, Nikola Tesla, Thomas Edison, Pale Blue Dot, Apollo 11, real satellite maps).\n"
        "  * For 'real_photo' named entities (people and iconic spacecraft), keep BOTH entity_focus and visual_query clean and entity-first "
        "(e.g., 'Carl Sagan', 'Nikola Tesla', 'Thomas Edison', 'Voyager 1 spacecraft')—do NOT append extra words like 'portrait studio', 'museum building', 'laboratory vintage', or 'archive' that cause search engines to return buildings or unrelated stock.\n"
        "  * Choose 'video' (with prefers_real_photo=false) for action, movement, atmosphere, and general concepts (e.g., rocket launching, bustling city traffic, starry night sky, swirling planet, computer screens).\n\n"
        f"Scenes JSON ({len(chunk)} scenes):\n{json.dumps(scene_payload, ensure_ascii=False)}"
    )


def _apply_ai_items(
    *,
    items_by_id: dict[str, StorySceneQuery],
    target_scenes: list[PacedScene],
    resolved_theme: str,
    theme_tokens: list[str],
    fallback_plans: dict[str, SceneVisualPlan],
) -> tuple[dict[str, SceneVisualPlan], int, int]:
    resolved: dict[str, SceneVisualPlan] = {}
    matched_count = 0
    missing_count = 0

    for scene in target_scenes:
        item = items_by_id.get(scene.id)
        fallback_plan = fallback_plans[scene.id]
        if item and item.visual_query.strip():
            clean_keywords = [
                " ".join(kw.strip().split())
                for kw in item.visual_keywords
                if kw and kw.strip()
            ][:5]
            if not clean_keywords:
                clean_keywords = fallback_plan.visual_keywords

            raw_clean_query = _normalize_2_to_4_word_query(
                " ".join(item.visual_query.strip().split()),
                theme_tokens=theme_tokens,
                backup_tokens=_tokenize(" ".join(clean_keywords)) or theme_tokens,
            )
            raw_fallback = " ".join((item.fallback_query or "").strip().split()) or resolved_theme
            clean_fallback = _normalize_2_to_4_word_query(
                raw_fallback,
                theme_tokens=theme_tokens,
                backup_tokens=theme_tokens,
            )

            if item.preferred_media_type in ("video", "real_photo"):
                prefers_photo = item.preferred_media_type == "real_photo"
            elif item.prefers_real_photo is not None:
                prefers_photo = bool(item.prefers_real_photo)
            else:
                prefers_photo = fallback_plan.prefers_real_photo
            resolved_media_type: PreferredMediaType = "real_photo" if prefers_photo else "video"

            raw_entity_focus = (
                " ".join(item.entity_focus.strip().split())
                if item.entity_focus and item.entity_focus.strip()
                else (fallback_plan.entity_focus if prefers_photo else None)
            )
            entity_focus = (
                _clean_entity_focus(raw_entity_focus) or raw_entity_focus
                if prefers_photo and raw_entity_focus
                else raw_entity_focus
            )
            clean_query = (
                _clean_entity_focus(raw_clean_query) or raw_clean_query
                if prefers_photo
                else _sanitize_video_query(
                    raw_clean_query,
                    spoken_line=scene.spoken_line,
                    story_theme=resolved_theme,
                    prefers_photo=False,
                )
            )
            resolved[scene.id] = SceneVisualPlan(
                scene_id=scene.id,
                visual_query=clean_query,
                visual_keywords=clean_keywords,
                source="gemini",
                fallback_query=clean_fallback,
                preferred_media_type=resolved_media_type,
                prefers_real_photo=prefers_photo,
                entity_focus=entity_focus,
            )
            matched_count += 1
        else:
            missing_count += 1
            resolved[scene.id] = fallback_plan

    return resolved, matched_count, missing_count


def _rechunk(chunks: deque[list[PacedScene]], max_size: int) -> deque[list[PacedScene]]:
    flat = [scene for chunk in chunks for scene in chunk]
    step = max(1, max_size)
    return deque(flat[i : i + step] for i in range(0, len(flat), step))


class StoryService:
    """Generates theme-locked scene visual queries via multi-failover LLMRouter with local fallback."""

    def __init__(
        self,
        config: AppConfig,
        client_factory: Optional[Callable[[str], Any]] = None,
        llm_router: Optional[LLMRouter] = None,
    ) -> None:
        self._config = config
        self._llm_router = llm_router or LLMRouter(
            config,
            gemini_client_factory=client_factory,
        )

    async def generate_visual_queries(
        self,
        full_transcript: str,
        scenes: list[PacedScene],
        settings: GenerationSettings,
        stored_settings: StoredSettings,
        *,
        router_session: Optional[LLMRouterSession] = None,
        progress_callback: Optional[Callable[[int, int, Optional[float], Optional[str]], None]] = None,
        batch_size: int = STORY_BATCH_SIZE,
    ) -> StoryUnderstandingResult:
        """Generate theme-locked 2-4 word visual queries via prioritized AI failover or local fallback."""
        fallback_plans, local_theme = extract_local_visual_queries(full_transcript, scenes)
        if not scenes:
            return StoryUnderstandingResult(
                plans_by_scene_id=fallback_plans,
                story_theme=local_theme,
                story_engine="local_fallback",
                gemini_model=None,
                warnings=[],
            )

        session = router_session or self._llm_router.new_session(stored_settings)
        if not session.has_usable_text_slots():
            return StoryUnderstandingResult(
                plans_by_scene_id=fallback_plans,
                story_theme=local_theme,
                story_engine="local_fallback",
                gemini_model=None,
                warnings=[
                    "AI provider slot is not configured; used local keyword extraction fallback."
                ],
            )

        active_batch_size = max(1, int(batch_size))
        use_chunked = len(scenes) > active_batch_size
        eta_tracker = StageEtaTracker(
            total_items=len(scenes),
            min_samples=2 if use_chunked else 1,
        )

        prev_on_wait = getattr(session, "_wait_start_cb", None)
        prev_on_resume = getattr(session, "_wait_end_cb", None)

        def _on_wait(_delay: float, message: str) -> None:
            eta_tracker.pause()
            if progress_callback is not None:
                progress_callback(
                    eta_tracker.completed_items,
                    len(scenes),
                    eta_tracker.eta_seconds(),
                    message,
                )

        def _on_resume() -> None:
            eta_tracker.resume()

        session.set_wait_callbacks(_on_wait, _on_resume)
        scene_index_by_id = {scene.id: idx for idx, scene in enumerate(scenes)}
        resolved_theme = local_theme

        try:
            # Fast single-request path for short scripts (preserves single-call behavior unless 413 forces halving).
            if not use_chunked:
                prompt = _build_story_prompt(full_transcript, scenes, settings)
                try:
                    batch, _slot_id, provider_name, used_model = await session.generate_json(
                        prompt=prompt,
                        response_model=StoryQueryBatch,
                        system_instruction=(
                            "Return valid JSON matching StoryQueryBatch with a global story_theme and concrete 2-4 word visual queries per scene."
                        ),
                    )
                except PayloadTooLargeError as exc:
                    if len(scenes) > 1:
                        active_batch_size = max(1, len(scenes) // 2)
                        use_chunked = True
                        eta_tracker.min_samples = 2
                        session.warnings.append(
                            f"Script prompt exceeded single-request limit ({exc}); switching to chunked batches of {active_batch_size}."
                        )
                    else:
                        return StoryUnderstandingResult(
                            plans_by_scene_id=fallback_plans,
                            story_theme=local_theme,
                            story_engine="local_fallback",
                            gemini_model=None,
                            warnings=[
                                *session.warnings,
                                f"AI story prompt exceeded payload limit ({exc}); used local keyword extraction fallback.",
                            ],
                        )
                except LLMRouterError as exc:
                    warning = (
                        f"AI story understanding failed across configured providers ({exc}). "
                        "Falling back immediately to local keyword extraction."
                    )
                    return StoryUnderstandingResult(
                        plans_by_scene_id=fallback_plans,
                        story_theme=local_theme,
                        story_engine="local_fallback",
                        gemini_model=None,
                        warnings=[*session.warnings, warning],
                    )
                except Exception as exc:
                    warning = (
                        f"AI story understanding failed ({exc}). Falling back immediately to local keyword extraction."
                    )
                    return StoryUnderstandingResult(
                        plans_by_scene_id=fallback_plans,
                        story_theme=local_theme,
                        story_engine="local_fallback",
                        gemini_model=None,
                        warnings=[*session.warnings, warning],
                    )
                else:
                    resolved_theme = " ".join((batch.story_theme or "").strip().split()) or local_theme
                    theme_tokens = _tokenize(resolved_theme)
                    resolved, matched_count, missing_count = _apply_ai_items(
                        items_by_id={item.scene_id: item for item in batch.scenes},
                        target_scenes=scenes,
                        resolved_theme=resolved_theme,
                        theme_tokens=theme_tokens,
                        fallback_plans=fallback_plans,
                    )
                    warnings = list(session.warnings)
                    eta_sec = eta_tracker.record_completion(len(scenes))
                    if progress_callback is not None:
                        progress_callback(len(scenes), len(scenes), eta_sec, None)

                    if matched_count == 0:
                        warnings.append(
                            f"{provider_name} ({used_model}) omitted all matching scene_ids; used local keyword extraction fallback."
                        )
                        return StoryUnderstandingResult(
                            plans_by_scene_id=fallback_plans,
                            story_theme=resolved_theme,
                            story_engine="local_fallback",
                            gemini_model=f"{provider_name}:{used_model}" if provider_name != "gemini" else used_model,
                            warnings=list(dict.fromkeys(warnings)),
                        )
                    if missing_count > 0:
                        warnings.append(
                            f"{provider_name} ({used_model}) omitted {missing_count} scene(s); local keyword extraction filled those scene(s)."
                        )
                    model_label = used_model if provider_name == "gemini" else f"{provider_name}:{used_model}"
                    return StoryUnderstandingResult(
                        plans_by_scene_id=resolved,
                        story_theme=resolved_theme,
                        story_engine="gemini",
                        gemini_model=model_label,
                        warnings=list(dict.fromkeys(warnings)),
                    )

            # Long-form chunked path: Step A -> derive global theme from compact sampled overview.
            if resolved_theme == local_theme:
                overview = _build_sampled_script_overview(full_transcript, scenes)
                theme_prompt = _build_theme_prompt(overview, settings)
                try:
                    theme_res, _slot_id, _p, _m = await session.generate_json(
                        prompt=theme_prompt,
                        response_model=_StoryThemeResponse,
                        system_instruction=(
                            "Return valid JSON matching _StoryThemeResponse with a concise 2-4 word global story_theme."
                        ),
                    )
                    candidate_theme = " ".join((theme_res.story_theme or "").strip().split())
                    if candidate_theme and _tokenize(candidate_theme):
                        resolved_theme = candidate_theme
                except PayloadTooLargeError:
                    resolved_theme = local_theme
                except LLMRouterError as exc:
                    warning = (
                        f"AI story understanding failed across configured providers ({exc}). "
                        "Falling back immediately to local keyword extraction."
                    )
                    return StoryUnderstandingResult(
                        plans_by_scene_id=fallback_plans,
                        story_theme=local_theme,
                        story_engine="local_fallback",
                        gemini_model=None,
                        warnings=[*session.warnings, warning],
                    )
                except Exception as exc:
                    warning = (
                        f"AI story understanding failed ({exc}). Falling back immediately to local keyword extraction."
                    )
                    return StoryUnderstandingResult(
                        plans_by_scene_id=fallback_plans,
                        story_theme=local_theme,
                        story_engine="local_fallback",
                        gemini_model=None,
                        warnings=[*session.warnings, warning],
                    )

            # Step B -> process scenes in batches, dynamically halving on HTTP 413 without dropping scenes.
            theme_tokens = _tokenize(resolved_theme)
            pending_chunks: deque[list[PacedScene]] = deque(
                scenes[i : i + active_batch_size] for i in range(0, len(scenes), active_batch_size)
            )
            resolved: dict[str, SceneVisualPlan] = {}
            matched_count = 0
            missing_count = 0
            last_provider_name = "gemini"
            last_used_model: Optional[str] = None
            chunk_warnings: list[str] = []

            while pending_chunks:
                chunk = pending_chunks.popleft()
                first_idx = scene_index_by_id[chunk[0].id]
                last_idx = scene_index_by_id[chunk[-1].id]
                context_before = scenes[first_idx - 1].spoken_line if first_idx > 0 else None
                context_after = scenes[last_idx + 1].spoken_line if last_idx + 1 < len(scenes) else None

                chunk_prompt = _build_story_chunk_prompt(
                    resolved_theme,
                    chunk,
                    settings,
                    context_before=context_before,
                    context_after=context_after,
                )
                try:
                    batch, _slot_id, provider_name, used_model = await session.generate_json(
                        prompt=chunk_prompt,
                        response_model=StoryQueryBatch,
                        system_instruction=(
                            "Return valid JSON matching StoryQueryBatch with concrete 2-4 word visual queries for every scene_id in the batch."
                        ),
                    )
                except PayloadTooLargeError as exc:
                    if len(chunk) > 1:
                        mid = max(1, len(chunk) // 2)
                        left_chunk = chunk[:mid]
                        right_chunk = chunk[mid:]
                        active_batch_size = min(active_batch_size, mid)
                        pending_chunks = _rechunk(pending_chunks, active_batch_size)
                        pending_chunks.appendleft(right_chunk)
                        pending_chunks.appendleft(left_chunk)
                        continue
                    # Even a single scene exceeded payload limits -> fill safely with local fallback.
                    only_scene = chunk[0]
                    resolved[only_scene.id] = fallback_plans[only_scene.id]
                    missing_count += 1
                    chunk_warnings.append(
                        f"Scene {only_scene.id} exceeded AI payload size limit ({exc}); used local keyword fallback."
                    )
                    eta_sec = eta_tracker.record_completion(1)
                    if progress_callback is not None:
                        progress_callback(
                            eta_tracker.completed_items,
                            len(scenes),
                            eta_sec,
                            f"Planned visual queries for {eta_tracker.completed_items}/{len(scenes)} scenes",
                        )
                    continue
                except (LLMRouterError, Exception) as exc:
                    if matched_count == 0:
                        warning = (
                            f"AI story understanding failed across configured providers ({exc}). "
                            "Falling back immediately to local keyword extraction."
                        )
                        return StoryUnderstandingResult(
                            plans_by_scene_id=fallback_plans,
                            story_theme=resolved_theme,
                            story_engine="local_fallback",
                            gemini_model=None,
                            warnings=[*session.warnings, *chunk_warnings, warning],
                        )
                    remaining = [chunk, *pending_chunks]
                    filled_count = 0
                    for rem_chunk in remaining:
                        for sc in rem_chunk:
                            resolved[sc.id] = fallback_plans[sc.id]
                            missing_count += 1
                            filled_count += 1
                    chunk_warnings.append(
                        f"AI story batch failed mid-script ({exc}); local keyword extraction filled remaining {filled_count} scene(s)."
                    )
                    eta_sec = eta_tracker.record_completion(filled_count)
                    if progress_callback is not None:
                        progress_callback(
                            eta_tracker.completed_items,
                            len(scenes),
                            eta_sec,
                            f"Planned visual queries for {eta_tracker.completed_items}/{len(scenes)} scenes",
                        )
                    break

                last_provider_name = provider_name
                last_used_model = used_model
                chunk_resolved, chunk_matched, chunk_missing = _apply_ai_items(
                    items_by_id={item.scene_id: item for item in batch.scenes},
                    target_scenes=chunk,
                    resolved_theme=resolved_theme,
                    theme_tokens=theme_tokens,
                    fallback_plans=fallback_plans,
                )
                resolved.update(chunk_resolved)
                matched_count += chunk_matched
                missing_count += chunk_missing

                eta_sec = eta_tracker.record_completion(len(chunk))
                if progress_callback is not None:
                    progress_callback(
                        eta_tracker.completed_items,
                        len(scenes),
                        eta_sec,
                        f"Planned visual queries for {eta_tracker.completed_items}/{len(scenes)} scenes",
                    )

            for scene in scenes:
                if scene.id not in resolved:
                    resolved[scene.id] = fallback_plans[scene.id]
                    missing_count += 1

            warnings = [*session.warnings, *chunk_warnings]
            if matched_count == 0:
                warnings.append(
                    f"{last_provider_name} ({last_used_model or 'unknown'}) omitted all matching scene_ids; used local keyword extraction fallback."
                )
                return StoryUnderstandingResult(
                    plans_by_scene_id=fallback_plans,
                    story_theme=resolved_theme,
                    story_engine="local_fallback",
                    gemini_model=(
                        f"{last_provider_name}:{last_used_model}"
                        if last_used_model and last_provider_name != "gemini"
                        else last_used_model
                    ),
                    warnings=list(dict.fromkeys(warnings)),
                )

            if missing_count > 0:
                warnings.append(
                    f"{last_provider_name} ({last_used_model or 'unknown'}) omitted {missing_count} scene(s); local keyword extraction filled those scene(s)."
                )

            model_label = (
                last_used_model
                if not last_used_model or last_provider_name == "gemini"
                else f"{last_provider_name}:{last_used_model}"
            )
            return StoryUnderstandingResult(
                plans_by_scene_id=resolved,
                story_theme=resolved_theme,
                story_engine="gemini",
                gemini_model=model_label,
                warnings=list(dict.fromkeys(warnings)),
            )
        finally:
            session.set_wait_callbacks(prev_on_wait, prev_on_resume)

