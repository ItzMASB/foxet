"""Strict sentence-boundary and clause-aware word-to-scene pacing engine."""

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

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "dr.", "mr.", "mrs.", "ms.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.",
        "no.", "vol.", "u.s.", "u.k.", "e.g.", "i.e.", "a.m.", "p.m.",
    }
)

_INTRO_LEAD_WORDS: frozenset[str] = frozenset(
    {
        "in", "on", "at", "for", "by", "from", "since", "after", "before", "during",
        "until", "over", "within", "back", "then", "now", "soon", "later",
        "meanwhile", "however", "suddenly", "finally", "eventually", "today",
        "once", "still", "yet", "just", "even", "here", "there", "as", "when",
        "while", "though", "although", "despite",
        "across", "through", "along", "between", "about", "around", "and", "but",
        "so", "or", "with", "without", "because", "instead", "moreover",
        "furthermore", "besides", "otherwise", "therefore", "thus", "hence",
    }
)

_TIME_UNIT_WORDS: frozenset[str] = frozenset(
    {
        "year", "years", "decade", "decades", "century", "centuries",
        "month", "months", "week", "weeks", "day", "days", "hour", "hours",
        "minute", "minutes",
    }
)

_PROTECTED_COMPOUND_PHRASES: frozenset[str] = frozenset(
    {
        "electric grid",
        "power grid",
        "power lines",
        "power line",
        "power plant",
        "power station",
        "deep space",
        "outer space",
        "pale blue dot",
        "alternating current",
        "direct current",
        "solar system",
        "night sky",
        "niagara falls",
        "carl sagan",
        "nikola tesla",
        "thomas edison",
        "george westinghouse",
        "voyager 1",
        "voyager 2",
        "apollo 11",
        "milky way",
        "black hole",
        "light bulb",
        "light bulbs",
        "human history",
        "world war",
        "eiffel tower",
        "golden gate",
        "statue of liberty",
        "moon landing",
        "space station",
        "launch pad",
        "magnetic field",
        "electric light",
        "street lights",
        "high voltage",
    }
)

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
        # Pre-nominal descriptive adjectives & domain modifiers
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
        "electric", "electrical", "alternating", "solar", "pale", "night", "power",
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


@dataclass(frozen=True)
class _SentenceUnit:
    start_sec: float
    end_sec: float
    words: list[TimedWord]
    is_whole_sentence: bool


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
    return raw_word.strip().lower().strip(".,!?;:\"'”’()[]{}")


def _is_sentence_end_word(raw_word: str) -> bool:
    stripped = raw_word.strip().rstrip("\"'”’)]")
    if not stripped:
        return False
    if stripped.lower() in _ABBREVIATIONS:
        return False
    return stripped.endswith(SENTENCE_END_PUNCT)


def _midpoint(word: TimedWord, next_word: TimedWord) -> float:
    if next_word.start_sec >= word.end_sec:
        return round((word.end_sec + next_word.start_sec) / 2.0, 3)
    return round(word.end_sec, 3)


def _cuts_inside_compound_phrase(sent_words: list[TimedWord], cut_idx: int) -> bool:
    if cut_idx < 0 or cut_idx >= len(sent_words) - 1:
        return False
    raw_left = sent_words[cut_idx].word.strip().rstrip("\"'”’)]")
    if raw_left.endswith(CLAUSE_PUNCT) or raw_left.endswith(SENTENCE_END_PUNCT):
        return False

    clean = [_clean_word_token(w.word) for w in sent_words]
    if f"{clean[cut_idx]} {clean[cut_idx + 1]}" in _PROTECTED_COMPOUND_PHRASES:
        return True
    if cut_idx >= 1 and cut_idx + 1 < len(clean):
        if f"{clean[cut_idx - 1]} {clean[cut_idx]} {clean[cut_idx + 1]}" in _PROTECTED_COMPOUND_PHRASES:
            return True
    if cut_idx + 2 < len(clean):
        if f"{clean[cut_idx]} {clean[cut_idx + 1]} {clean[cut_idx + 2]}" in _PROTECTED_COMPOUND_PHRASES:
            return True

    # Protect consecutive capitalized proper nouns (e.g. "Niagara Falls", "Nikola Tesla").
    w_left_clean = sent_words[cut_idx].word.strip().lstrip("\"'“‘([")
    w_right_clean = sent_words[cut_idx + 1].word.strip().lstrip("\"'“‘([")
    if (
        cut_idx > 0
        and w_left_clean[:1].isupper()
        and w_right_clean[:1].isupper()
        and clean[cut_idx]
        and clean[cut_idx + 1]
    ):
        return True
    return False


def _is_tiny_intro_fragment(words_slice: list[TimedWord], dur_sec: float) -> bool:
    """Detect short intro or connector fragments (<2.3s) that should stay attached to an adjacent clause."""
    if not words_slice:
        return True
    if dur_sec < 1.3 or len(words_slice) <= 2:
        return True
    clean = [_clean_word_token(w.word) for w in words_slice if _clean_word_token(w.word)]
    if dur_sec < 2.3 and len(words_slice) <= 5 and clean:
        if clean[0] in _INTRO_LEAD_WORDS:
            return True
        if any((tok.isdigit() and len(tok) == 4) or tok in _TIME_UNIT_WORDS for tok in clean):
            return True
        meaningful = [tok for tok in clean if tok not in _INTRO_LEAD_WORDS and not tok.isdigit()]
        if len(meaningful) <= 1:
            return True
    if len(words_slice) <= 3 and clean:
        if clean[0] in _INTRO_LEAD_WORDS:
            return True
        if any((tok.isdigit() and len(tok) == 4) or tok in _TIME_UNIT_WORDS for tok in clean):
            return True
    return False


def _split_into_sentences(
    words: list[TimedWord],
    total_duration: float,
) -> list[tuple[float, float, list[TimedWord]]]:
    """Segment word stream strictly at sentence-ending punctuation (., !, ?)."""
    sentences: list[tuple[float, float, list[TimedWord]]] = []
    curr_words: list[TimedWord] = []
    sent_start = 0.0

    for idx, word in enumerate(words):
        curr_words.append(word)
        is_last = idx == len(words) - 1
        if is_last:
            sentences.append((sent_start, total_duration, curr_words))
            break

        next_word = words[idx + 1]
        if _is_sentence_end_word(word.word):
            boundary = max(sent_start + 0.05, min(_midpoint(word, next_word), total_duration - 0.05))
            boundary = round(boundary, 3)
            sentences.append((sent_start, boundary, curr_words))
            curr_words = []
            sent_start = boundary

    return sentences


def _score_internal_split(
    sent_words: list[TimedWord],
    idx: int,
    seg_start: float,
    seg_end: float,
    ideal_dur: float,
    min_piece_dur: float,
    *,
    is_sentence_start: bool = False,
) -> float:
    """Lower cost = cleaner internal clause split without leaving tiny connector fragments or split compounds."""
    word = sent_words[idx]
    next_word = sent_words[idx + 1]
    boundary = _midpoint(word, next_word)
    left_dur = boundary - seg_start
    right_dur = seg_end - boundary

    if left_dur < min_piece_dur or right_dur < min_piece_dur:
        return float("inf")
    if _cuts_inside_compound_phrase(sent_words, idx):
        return float("inf")
    if _is_tiny_intro_fragment(sent_words[: idx + 1], left_dur):
        if is_sentence_start or left_dur < 2.3:
            return float("inf")
    if _is_tiny_intro_fragment(sent_words[idx + 1 :], right_dur) and right_dur < 2.3:
        return float("inf")

    stripped = word.word.strip().rstrip("\"'”’)]")
    gap = max(0.0, next_word.start_sec - word.end_sec)
    has_clause_punct = stripped.endswith(CLAUSE_PUNCT)
    is_dangling = (
        not has_clause_punct
        and gap < 0.45
        and _clean_word_token(stripped) in _NON_BREAKING_TRAILING_WORDS
    )

    cost = abs(left_dur - ideal_dur) * 1.4
    if has_clause_punct:
        cost -= 2.2
    elif gap >= 0.35:
        cost -= 1.4
    elif gap >= 0.15:
        cost -= 0.5

    if is_dangling:
        cost += 6.0

    return cost


def _split_sentence_words(
    sent_words: list[TimedWord],
    sent_start: float,
    sent_end: float,
    profile: PaceProfile,
) -> list[_SentenceUnit]:
    """Split a long single sentence cleanly along internal clauses without crossing sentence boundaries."""
    sent_dur = sent_end - sent_start
    has_internal_clause_break = any(
        w.word.strip().rstrip("\"'”’)]").endswith(CLAUSE_PUNCT)
        or (sent_words[i + 1].start_sec - w.end_sec) >= 0.30
        for i, w in enumerate(sent_words[:-1])
    )

    if len(sent_words) <= 2:
        return [_SentenceUnit(sent_start, sent_end, sent_words, is_whole_sentence=True)]

    needs_split = sent_dur > profile.max_sec or (
        has_internal_clause_break and sent_dur > profile.target_sec * 1.05
    )
    if not needs_split:
        return [_SentenceUnit(sent_start, sent_end, sent_words, is_whole_sentence=True)]

    min_piece_dur = max(0.85, profile.min_sec * 0.65)
    pieces: list[tuple[float, float, list[TimedWord]]] = []
    cursor_idx = 0
    seg_start = sent_start

    while cursor_idx < len(sent_words):
        rem_words = sent_words[cursor_idx:]
        rem_dur = sent_end - seg_start
        still_needs_split = rem_dur > profile.max_sec or (
            rem_dur > profile.target_sec * 1.05
            and any(
                w.word.strip().rstrip("\"'”’)]").endswith(CLAUSE_PUNCT)
                or (rem_words[i + 1].start_sec - w.end_sec) >= 0.30
                for i, w in enumerate(rem_words[:-1])
            )
        )
        if not still_needs_split or len(rem_words) <= 2:
            pieces.append((seg_start, sent_end, rem_words))
            break

        target_splits = max(2, round(rem_dur / max(profile.target_sec, 0.8)))
        ideal_dur = min(profile.max_sec * 0.9, rem_dur / target_splits)

        best_local_idx: Optional[int] = None
        best_cost = float("inf")
        for local_idx in range(len(rem_words) - 1):
            cost = _score_internal_split(
                rem_words,
                local_idx,
                seg_start,
                sent_end,
                ideal_dur,
                min_piece_dur,
                is_sentence_start=(cursor_idx == 0),
            )
            if cost < best_cost:
                best_cost = cost
                best_local_idx = local_idx

        if best_local_idx is None or best_cost == float("inf"):
            pieces.append((seg_start, sent_end, rem_words))
            break

        split_word = rem_words[best_local_idx]
        next_word = rem_words[best_local_idx + 1]
        boundary = round(max(seg_start + 0.05, min(_midpoint(split_word, next_word), sent_end - 0.05)), 3)
        pieces.append((seg_start, boundary, rem_words[: best_local_idx + 1]))
        cursor_idx += best_local_idx + 1
        seg_start = boundary

    # Safeguard: merge any short connector fragment (<2.3s) inside this sentence into its adjacent clause.
    idx_merge = 0
    while len(pieces) >= 2 and idx_merge < len(pieces):
        cur_s, cur_e, cur_w = pieces[idx_merge]
        cur_dur = cur_e - cur_s
        if not _is_tiny_intro_fragment(cur_w, cur_dur):
            idx_merge += 1
            continue
        merged_done = False
        if idx_merge + 1 < len(pieces):
            nxt_s, nxt_e, nxt_w = pieces[idx_merge + 1]
            if (nxt_e - cur_s) <= profile.max_sec + 1.5:
                pieces[idx_merge : idx_merge + 2] = [(cur_s, nxt_e, cur_w + nxt_w)]
                merged_done = True
        if not merged_done and idx_merge > 0:
            prv_s, prv_e, prv_w = pieces[idx_merge - 1]
            if (cur_e - prv_s) <= profile.max_sec + 1.5:
                pieces[idx_merge - 1 : idx_merge + 1] = [(prv_s, cur_e, prv_w + cur_w)]
                idx_merge = max(0, idx_merge - 1)
                merged_done = True
        if not merged_done:
            idx_merge += 1

    is_whole = len(pieces) == 1
    return [
        _SentenceUnit(start_sec=s, end_sec=e, words=w, is_whole_sentence=is_whole)
        for s, e, w in pieces
    ]


def pace_words_into_scenes(
    words: list[TimedWord],
    duration_sec: float,
    settings: GenerationSettings,
    *,
    pacing_sections: Optional[PacingSections] = None,
) -> list[PacedScene]:
    """Group word timestamps into contiguous sentence-aligned scenes covering [0.0, duration_sec]."""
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

    # Step 1: Segment strictly by sentence boundaries (., !, ?).
    sentence_spans = _split_into_sentences(words, total_duration)

    # Step 2: Internally split any long sentences along clause boundaries without crossing sentence ends or compounds.
    units: list[_SentenceUnit] = []
    for sent_start, sent_end, sent_words in sentence_spans:
        profile, _ = _profile_for_scene_start(sent_start, settings, pacing_sections)
        units.extend(_split_sentence_words(sent_words, sent_start, sent_end, profile))

    # Step 3: Merge micro-connector fragments (<2.3s) or consecutive short sentences within max scene duration.
    merged_groups: list[tuple[float, float, bool, list[TimedWord], bool]] = []
    for unit in units:
        profile, is_hook = _profile_for_scene_start(unit.start_sec, settings, pacing_sections)
        unit_dur = unit.end_sec - unit.start_sec

        if not merged_groups:
            merged_groups.append(
                (unit.start_sec, unit.end_sec, is_hook, list(unit.words), unit.is_whole_sentence)
            )
            continue

        prev_start, prev_end, prev_hook, prev_words, prev_whole = merged_groups[-1]
        prev_dur = prev_end - prev_start
        prev_profile, _ = _profile_for_scene_start(prev_start, settings, pacing_sections)
        combined_dur = unit.end_sec - prev_start
        pause_between = max(0.0, unit.words[0].start_sec - prev_words[-1].end_sec)

        prev_ends_sentence = bool(prev_words and _is_sentence_end_word(prev_words[-1].word))
        both_whole = prev_whole and unit.is_whole_sentence
        is_tiny_fragment = unit_dur < 0.8 or prev_dur < 0.85
        prev_is_micro_connector = (
            prev_dur < 2.3
            and len(prev_words) <= 5
            and _is_tiny_intro_fragment(prev_words, prev_dur)
            and (not prev_hook or prev_dur < 1.3 or not prev_ends_sentence)
        )
        unit_is_non_sentence_micro = (
            not prev_ends_sentence
            and unit_dur < 2.3
            and _is_tiny_intro_fragment(unit.words, unit_dur)
        )
        relaxed_merge = (
            prev_profile.min_sec >= 5.0
            and prev_dur < 3.05
            and unit_dur < 3.05
            and len(prev_words) <= 7
            and len(unit.words) <= 7
            and combined_dur <= prev_profile.max_sec
            and pause_between < 0.5
        )

        if (
            (prev_is_micro_connector or unit_is_non_sentence_micro)
            and combined_dur <= max(prev_profile.max_sec + 1.5, profile.max_sec + 1.0)
        ) or (
            both_whole
            and (
                (is_tiny_fragment and combined_dur <= prev_profile.max_sec + 1.5)
                or relaxed_merge
            )
        ):
            merged_groups[-1] = (
                prev_start,
                unit.end_sec,
                prev_hook,
                prev_words + unit.words,
                prev_whole and unit.is_whole_sentence,
            )
        else:
            merged_groups.append(
                (unit.start_sec, unit.end_sec, is_hook, list(unit.words), unit.is_whole_sentence)
            )

    # Enforce strict end-to-end contiguity and clean rounding.
    paced_scenes: list[PacedScene] = []
    cursor = 0.0
    for idx, (_, raw_end, group_hook, group_words, _whole) in enumerate(merged_groups):
        start_sec = round(cursor, 3)
        if idx == len(merged_groups) - 1:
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
