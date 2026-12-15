"""Contiguous word-to-scene pacing engine."""

from __future__ import annotations

from dataclasses import dataclass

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
HOOK_WINDOW_SEC = 30.0
SENTENCE_END_PUNCT = (".", "!", "?")
CLAUSE_PUNCT = (",", ";", ":", "—", "-")


@dataclass
class PacedScene:
    """Intermediate contiguous scene prior to story understanding and media search."""

    id: str
    index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    is_hook: bool
    spoken_line: str
    words: list[TimedWord]


def _profile_for_scene_start(start_sec: float, settings: GenerationSettings) -> tuple[PaceProfile, bool]:
    base_profile = PACE_PROFILES[settings.pace]
    if settings.hook == "punchy_30s" and start_sec < HOOK_WINDOW_SEC:
        # Keep punchy hook cuts strictly faster than or equal to the base pace.
        hook_profile = PaceProfile(
            min_sec=min(PUNCHY_HOOK_PROFILE.min_sec, base_profile.min_sec),
            target_sec=min(PUNCHY_HOOK_PROFILE.target_sec, base_profile.target_sec),
            max_sec=min(PUNCHY_HOOK_PROFILE.max_sec, base_profile.max_sec),
        )
        return hook_profile, True
    return base_profile, False


def _should_cut_after_word(
    word: TimedWord,
    next_word: TimedWord,
    elapsed_sec: float,
    word_count: int,
    profile: PaceProfile,
) -> bool:
    stripped = word.word.rstrip()
    gap = next_word.start_sec - word.end_sec

    if elapsed_sec >= profile.max_sec:
        return True
    if stripped.endswith(SENTENCE_END_PUNCT) and elapsed_sec >= profile.min_sec:
        return True
    if (stripped.endswith(CLAUSE_PUNCT) or gap >= 0.35) and elapsed_sec >= profile.target_sec * 0.78:
        return True
    if elapsed_sec >= profile.target_sec and (gap >= 0.12 or word_count >= 3):
        return True
    return False


def pace_words_into_scenes(
    words: list[TimedWord],
    duration_sec: float,
    settings: GenerationSettings,
) -> list[PacedScene]:
    """Group word-level timestamps into contiguous scenes honoring format, pace, and hook settings."""
    if not words:
        raise ValueError("Cannot pace an empty word sequence.")

    ordered_words = sorted(words, key=lambda w: (w.start_sec, w.end_sec))
    total_duration = round(max(float(duration_sec), ordered_words[-1].end_sec, 0.1), 3)

    raw_groups: list[tuple[float, float, bool, list[TimedWord]]] = []
    current_words: list[TimedWord] = []
    scene_start = 0.0
    profile, is_hook = _profile_for_scene_start(scene_start, settings)

    for idx, word in enumerate(ordered_words):
        current_words.append(word)
        is_last_word = idx == len(ordered_words) - 1
        if is_last_word:
            raw_groups.append((scene_start, total_duration, is_hook, current_words))
            break

        next_word = ordered_words[idx + 1]
        elapsed = word.end_sec - scene_start
        if _should_cut_after_word(word, next_word, elapsed, len(current_words), profile):
            if next_word.start_sec >= word.end_sec:
                midpoint = (word.end_sec + next_word.start_sec) / 2.0
            else:
                midpoint = word.end_sec
            boundary = round(max(scene_start + 0.05, min(midpoint, total_duration - 0.05)), 3)
            if boundary < total_duration - 0.05:
                raw_groups.append((scene_start, boundary, is_hook, current_words))
                current_words = []
                scene_start = boundary
                profile, is_hook = _profile_for_scene_start(scene_start, settings)

    # Merge a tiny trailing fragment (< 0.8s) into the preceding scene when multiple scenes exist.
    if len(raw_groups) >= 2:
        last_start, last_end, _, last_words = raw_groups[-1]
        if (last_end - last_start) < 0.8:
            prev_start, _, prev_hook, prev_words = raw_groups[-2]
            prev_profile, _ = _profile_for_scene_start(prev_start, settings)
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
