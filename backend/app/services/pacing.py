"""Contiguous clause-aware word-to-scene pacing engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from app.models.settings import PacingSections
from app.models.timeline import GenerationSettings, PaceMode, TimedWord


@dataclass(frozen=True)
class PaceProfile:
    """Duration boundaries for scene grouping."""

    min_sec: float
    target_sec: float
    max_sec: float


PACE_PROFILES: dict[PaceMode, PaceProfile] = {
    "relaxed": PaceProfile(min_sec=5.5, target_sec=7.5, max_sec=10.0),
    "balanced": PaceProfile(min_sec=3.0, target_sec=4.5, max_sec=6.0),
    "dynamic": PaceProfile(min_sec=1.8, target_sec=2.6, max_sec=3.5),
}

PUNCHY_HOOK_PROFILE = PaceProfile(min_sec=1.2, target_sec=1.9, max_sec=2.6)
PUNCHY_HOOK_WINDOW_SEC = 30.0

SENTENCE_END_PUNCT = (".", "!", "?", "...")
CLAUSE_PUNCT = (",", ";", ":", "—", "-")

# Words that should never end a scene mid-phrase without punctuation or a noticeable pause,
# preventing modifiers like "tiny" / "giant" or articles from splitting away from their nouns.
_NON_BREAKING_TRAILING_WORDS: frozenset[str] = frozenset(
    {
        # Determiners / possessives
        "a", "an", "the", "this", "that", "these", "those", "my", "our", "your",
        "his", "her", "its", "their", "each", "every", "some", "any", "no", "another",
        # Prepositions
        "in", "on", "at", "by", "for", "of", "to", "from", "with", "into", "onto",
        "upon", "under", "over", "above", "below", "between", "through", "during",
        "across", "around", "against", "toward", "towards", "beneath", "beside",
        "behind", "beyond", "within", "without", "near", "inside", "outside",
        # Conjunctions / relatives / auxiliaries
        "and", "or", "but", "yet", "so", "nor", "which", "who", "whom", "whose",
        "where", "when", "while", "if", "as", "than", "because", "although", "though",
        "since", "until", "is", "are", "was", "were", "has", "have", "had", "will",
        "would", "can", "could", "may", "might", "must", "shall", "should", "be",
        "been", "being",
        # Pre-nominal descriptive adjectives common in narration
        "tiny", "giant", "huge", "massive", "small", "large", "enormous", "vast",
        "ancient", "modern", "early", "first", "last", "second", "third", "new",
        "old", "young", "deep", "high", "low", "long", "short", "dark", "bright",
        "red", "blue", "green", "golden", "silver", "cold", "hot", "warm", "icy",
        "rocky", "distant", "nearby", "inner", "outer", "upper", "lower", "single",
        "entire", "whole", "real", "true", "full", "empty", "heavy", "light",
        "quiet", "loud", "silent", "frozen", "burning", "glowing", "shining",
        "spinning", "floating", "hidden", "secret", "unknown", "powerful",
        "fragile", "microscopic", "infinite", "countless", "rapid", "slow", "fast",
        "sudden", "great", "little", "big", "strange", "rare", "wild", "pure",
    }
)


@dataclass(frozen=True)
class PacedScene:
    """Intermediate contiguous scene created before AI story understanding."""

    id: str
    index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    is_hook: bool
    spoken_line: str
    words: list[TimedWord]


def _scale_profile(profile: PaceProfile, factor: float) -> PaceProfile:
    return PaceProfile(
        min_sec=round(max(0.8, profile.min_sec * factor), 3),
        target_sec=round(max(1.2, profile.target_sec * factor), 3),
        max_sec=round(max(1.8, profile.max_sec * factor), 3),
    )


def _profile_for_scene_start(
    start_sec: float,
    settings: GenerationSettings,
    pacing_sections: Optional[PacingSections] = None,
) -> tuple[PaceProfile, bool]:
    if settings.hook == "punchy_30s" and start_sec < PUNCHY_HOOK_WINDOW_SEC:
        return PUNCHY_HOOK_PROFILE, True

    base = PACE_PROFILES[settings.pace]
    if pacing_sections is None:
        return base, False

    minute_mark = start_sec / 60.0
    if minute_mark < pacing_sections.best_until_min:
        return _scale_profile(base, 0.85), False
    if minute_mark < pacing_sections.better_until_min:
        return base, False
    if minute_mark < pacing_sections.good_until_min:
        return _scale_profile(base, 1.2), False
    return _scale_profile(base, 1.45), False


def _clean_word_token(raw_word: str) -> str:
    return raw_word.strip().lower().strip(".,!?;:\"'()[]{}")


def _should_cut_after_word(
    word: TimedWord,
    next_word: TimedWord,
    elapsed_sec: float,
    word_count: int,
    profile: PaceProfile,
) -> bool:
    stripped = word.word.rstrip()
    gap = next_word.start_sec - word.end_sec
    has_sentence_punct = stripped.endswith(SENTENCE_END_PUNCT)
    has_clause_punct = stripped.endswith(CLAUSE_PUNCT)
    is_dangling_modifier = (
        not has_sentence_punct
        and not has_clause_punct
        and gap < 0.45
        and _clean_word_token(stripped) in _NON_BREAKING_TRAILING_WORDS
    )

    if elapsed_sec >= profile.max_sec + 1.5:
        return True
    if has_sentence_punct and elapsed_sec >= profile.min_sec:
        return True
    if (has_clause_punct or gap >= 0.35) and elapsed_sec >= profile.target_sec * 0.78:
        return True
    if is_dangling_modifier:
        return False
    if elapsed_sec >= profile.max_sec:
        return True
    if elapsed_sec >= profile.target_sec and (gap >= 0.12 or word_count >= 3):
        return True
    return False


def pace_words_into_scenes(
    words: list[TimedWord],
    duration_sec: float,
    settings: GenerationSettings,
    *,
    pacing_sections: Optional[PacingSections] = None,
) -> list[PacedScene]:
    """Group word timestamps into contiguous clause-aware scenes covering [0.0, duration_sec]."""
    total_duration = round(max(duration_sec, words[-1].end_sec if words else 0.0, 0.1), 3)

    if not words:
        _, is_hook = _profile_for_scene_start(0.0, settings, pacing_sections)
        return [
            PacedScene(
                id="scene_001",
                index=0,
                start_sec=0.0,
                end_sec=total_duration,
                duration_sec=total_duration,
                is_hook=is_hook,
                spoken_line="",
                words=[],
            )
        ]

    raw_groups: list[tuple[float, float, bool, list[TimedWord]]] = []
    current_words: list[TimedWord] = []
    scene_start = 0.0
    profile, is_hook = _profile_for_scene_start(0.0, settings, pacing_sections)

    for idx, word in enumerate(words):
        current_words.append(word)
        elapsed_sec = word.end_sec - scene_start
        is_last = idx == len(words) - 1

        if is_last:
            raw_groups.append((scene_start, total_duration, is_hook, current_words))
            break

        next_word = words[idx + 1]
        if _should_cut_after_word(word, next_word, elapsed_sec, len(current_words), profile):
            if next_word.start_sec >= word.end_sec:
                midpoint = (word.end_sec + next_word.start_sec) / 2.0
            else:
                midpoint = word.end_sec
            boundary = round(max(scene_start + 0.05, min(midpoint, total_duration - 0.05)), 3)
            if boundary < total_duration - 0.05:
                raw_groups.append((scene_start, boundary, is_hook, current_words))
                current_words = []
                scene_start = boundary
                profile, is_hook = _profile_for_scene_start(
                    scene_start, settings, pacing_sections
                )

    # Merge a tiny trailing fragment (< 0.8s) into the preceding scene when multiple scenes exist.
    if len(raw_groups) >= 2:
        last_start, last_end, _, last_words = raw_groups[-1]
        if (last_end - last_start) < 0.8:
            prev_start, _, prev_hook, prev_words = raw_groups[-2]
            prev_profile, _ = _profile_for_scene_start(prev_start, settings, pacing_sections)
            if (last_end - prev_start) <= prev_profile.max_sec + 1.5:
                raw_groups[-2] = (prev_start, last_end, prev_hook, prev_words + last_words)
                raw_groups.pop()

    # Enforce strict end-to-end contiguity and clean rounding.
    paced_scenes: list[PacedScene] = []
    cursor = 0.0
    for idx, (_, raw_end, group_hook, group_words) in enumerate(raw_groups):
        start_sec = round(cursor, 3)
        if idx == len(raw_groups) - 1:
            end_sec = round(max(total_duration, start_sec + 0.05), 3)
        else:
            end_sec = round(max(raw_end, start_sec + 0.05), 3)
        scene_duration = round(end_sec - start_sec, 3)
        spoken_line = " ".join(w.word.strip() for w in group_words if w.word.strip())
        paced_scenes.append(
            PacedScene(
                id=f"scene_{idx + 1:03d}",
                index=idx,
                start_sec=start_sec,
                end_sec=end_sec,
                duration_sec=scene_duration,
                is_hook=group_hook,
                spoken_line=spoken_line,
                words=list(group_words),
            )
        )
        cursor = end_sec

    return paced_scenes
