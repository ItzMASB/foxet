"""Tests for contiguous word-to-scene pacing across format, pace, and hook settings."""

from __future__ import annotations

from app.models.timeline import GenerationSettings, TimedWord
from app.services.pacing import pace_words_into_scenes


def _make_synthetic_words(total_sec: float = 50.0, step_sec: float = 0.5) -> list[TimedWord]:
    words: list[TimedWord] = []
    t = 0.0
    idx = 0
    while t + 0.35 <= total_sec:
        token = f"word{idx}"
        if (idx + 1) % 6 == 0:
            token += "."
        elif (idx + 1) % 3 == 0:
            token += ","
        words.append(
            TimedWord(
                word=token,
                start_sec=round(t, 3),
                end_sec=round(t + 0.35, 3),
                confidence=0.95,
            )
        )
        t += step_sec
        idx += 1
    return words


def test_scenes_are_strictly_contiguous_across_all_paces() -> None:
    words = _make_synthetic_words(total_sec=45.0)
    counts: dict[str, int] = {}

    for pace in ("relaxed", "balanced", "dynamic"):
        scenes = pace_words_into_scenes(
            words,
            45.0,
            GenerationSettings(format="16:9", pace=pace, hook="normal"),
        )
        assert scenes[0].start_sec == 0.0
        assert scenes[-1].end_sec == 45.0
        for i, scene in enumerate(scenes):
            assert scene.index == i
            assert scene.end_sec > scene.start_sec
            assert abs(scene.duration_sec - (scene.end_sec - scene.start_sec)) <= 0.002
            assert scene.is_hook is False
            if i > 0:
                assert scene.start_sec == scenes[i - 1].end_sec
        counts[pace] = len(scenes)

    # Faster pace produces more cuts than slower pace.
    assert counts["dynamic"] > counts["balanced"] > counts["relaxed"]


def test_punchy_30s_creates_faster_cuts_in_first_30s_than_normal() -> None:
    words = _make_synthetic_words(total_sec=50.0)

    punchy = pace_words_into_scenes(
        words,
        50.0,
        GenerationSettings(format="9:16", pace="relaxed", hook="punchy_30s"),
    )
    normal = pace_words_into_scenes(
        words,
        50.0,
        GenerationSettings(format="9:16", pace="relaxed", hook="normal"),
    )

    punchy_hook_scenes = [s for s in punchy if s.start_sec < 30.0]
    normal_first_30 = [s for s in normal if s.start_sec < 30.0]

    assert len(punchy_hook_scenes) > len(normal_first_30)
    assert all(s.is_hook is True for s in punchy_hook_scenes)
    # Scenes starting at or after 30s switch back to normal pace.
    later_scenes = [s for s in punchy if s.start_sec >= 30.0]
    assert later_scenes
    assert all(s.is_hook is False for s in later_scenes)


def test_short_audio_merges_trailing_fragment_cleanly() -> None:
    words = [
        TimedWord(word="Quick", start_sec=0.0, end_sec=0.4),
        TimedWord(word="intro.", start_sec=0.45, end_sec=0.9),
        TimedWord(word="Go!", start_sec=1.0, end_sec=1.3),
    ]
    scenes = pace_words_into_scenes(
        words,
        1.35,
        GenerationSettings(format="1:1", pace="balanced", hook="normal"),
    )
    assert len(scenes) == 1
    assert scenes[0].start_sec == 0.0
    assert scenes[0].end_sec == 1.35
    assert scenes[0].spoken_line == "Quick intro. Go!"
