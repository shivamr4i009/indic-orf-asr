from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from indic_orf.alignment.ctc_aligner import WordAlignment, normalize_target_words


MiscueType = Literal[
    "CORRECT",
    "SUBSTITUTION",
    "OMISSION",
    "INSERTION",
    "REPETITION",
    "PARTIAL_WORD",
    "SELF_CORRECTION",
    "HESITATION",
]

ReadingLevel = Literal["EMERGENT", "DEVELOPING", "FLUENT", "PROFICIENT"]


@dataclass
class MiscueEvent:
    """Single word-level or fluency event detected during reading assessment."""
    event_type: MiscueType
    target_index: int | None
    target_word: str | None
    spoken_word: str | None
    start_sec: float | None = None
    end_sec: float | None = None
    pause_before_sec: float | None = None
    gop_confidence: float | None = None


@dataclass
class ReadingAssessmentReport:
    """Complete Oral Reading Fluency (ORF) summary for a passage attempt."""
    target_text: str
    hypothesis_text: str
    total_target_words: int
    words_correct: int
    reading_accuracy: float
    audio_duration_sec: float
    wcpm: float
    reading_level: ReadingLevel
    miscue_counts: dict[str, int] = field(default_factory=dict)
    events: list[MiscueEvent] = field(default_factory=list)


def char_edit_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance at the character level."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,
            )
        prev = curr
    return prev[-1]


def char_similarity(a: str, b: str) -> float:
    """Normalized character similarity in [0.0, 1.0]."""
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    return 1.0 - (char_edit_distance(a, b) / float(max_len))


def is_partial_attempt(spoken: str, target: str) -> bool:
    """
    Detect whether `spoken` is an incomplete/truncated attempt of `target`
    (e.g., 'किता' for 'किताब' or 'ele' for 'elephant').
    """
    if not spoken or not target or spoken == target:
        return False
    if len(spoken) >= len(target):
        return False
    if target.startswith(spoken):
        return True
    # Allow minor acoustic distortion in the attempted prefix
    prefix_slice = target[: len(spoken)]
    return len(spoken) >= 2 and char_similarity(spoken, prefix_slice) >= 0.65


def _align_word_sequences(
    ref_words: list[str],
    hyp_words: list[str],
) -> list[tuple[str, int | None, str | None, str | None]]:
    """
    Align reference and hypothesis words via similarity-weighted DP.
    Returns list of (op, ref_idx, ref_word, hyp_word) where op in
    {'MATCH', 'SUB', 'DEL', 'INS'}.
    """
    m, n = len(ref_words), len(hyp_words)
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    back: list[list[str]] = [[""] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = float(i)
        back[i][0] = "DEL"
    for j in range(1, n + 1):
        dp[0][j] = float(j)
        back[0][j] = "INS"

    for i in range(1, m + 1):
        r = ref_words[i - 1]
        for j in range(1, n + 1):
            h = hyp_words[j - 1]
            if r == h:
                match_cost = dp[i - 1][j - 1]
                best_op = "MATCH"
                best_cost = match_cost
            else:
                # Similarity-weighted substitution (1.0..1.5) stays below DEL+INS (2.0)
                sub_penalty = 1.0 + 0.5 * (1.0 - char_similarity(r, h))
                best_cost = dp[i - 1][j - 1] + sub_penalty
                best_op = "SUB"

            del_cost = dp[i - 1][j] + 1.0
            if del_cost < best_cost:
                best_cost = del_cost
                best_op = "DEL"

            ins_cost = dp[i][j - 1] + 1.0
            if ins_cost < best_cost:
                best_cost = ins_cost
                best_op = "INS"

            dp[i][j] = best_cost
            back[i][j] = best_op

    ops: list[tuple[str, int | None, str | None, str | None]] = []
    i, j = m, n
    while i > 0 or j > 0:
        op = back[i][j]
        if op in ("MATCH", "SUB"):
            ops.append((op, i - 1, ref_words[i - 1], hyp_words[j - 1]))
            i -= 1
            j -= 1
        elif op == "DEL":
            ops.append(("DEL", i - 1, ref_words[i - 1], None))
            i -= 1
        else:
            ops.append(("INS", None, None, hyp_words[j - 1]))
            j -= 1

    ops.reverse()
    return ops


def _classify_reading_level(accuracy: float, wcpm: float) -> ReadingLevel:
    """
    Map accuracy and WCPM to a foundational literacy band.
    Thresholds are configurable per grade/language during field calibration.
    """
    if accuracy >= 0.95 and wcpm >= 60.0:
        return "PROFICIENT"
    if accuracy >= 0.85 and wcpm >= 35.0:
        return "FLUENT"
    if accuracy >= 0.60 and wcpm >= 15.0:
        return "DEVELOPING"
    return "EMERGENT"


def assess_reading(
    target_text: str,
    hypothesis_text: str,
    audio_duration_sec: float,
    word_alignments: list[WordAlignment] | None = None,
    hesitation_threshold_sec: float = 1.5,
    self_correction_sim_threshold: float = 0.45,
    count_self_corrections_as_correct: bool = True,
) -> ReadingAssessmentReport:
    """
    Classify reading miscues and compute WCPM, reading accuracy, and fluency level.
    """
    ref_words = normalize_target_words(target_text)
    hyp_words = normalize_target_words(hypothesis_text)

    # Index optional forced alignments by target word position
    align_by_idx: dict[int, WordAlignment] = {}
    if word_alignments:
        align_ptr = 0
        for idx, r_word in enumerate(ref_words):
            if align_ptr < len(word_alignments) and word_alignments[align_ptr].word == r_word:
                align_by_idx[idx] = word_alignments[align_ptr]
                align_ptr += 1

    raw_ops = _align_word_sequences(ref_words, hyp_words)
    events: list[MiscueEvent] = []

    def _timing(idx: int | None) -> tuple[float | None, float | None, float | None, float | None]:
        if idx is None or idx not in align_by_idx:
            return None, None, None, None
        wa = align_by_idx[idx]
        return wa.start_sec, wa.end_sec, wa.pause_before_sec, wa.confidence

    k = 0
    last_matched_word: str | None = None
    last_matched_idx: int | None = None

    while k < len(raw_ops):
        op, ref_idx, ref_word, hyp_word = raw_ops[k]

        if op == "INS" and hyp_word is not None:
            next_op = raw_ops[k + 1] if k + 1 < len(raw_ops) else None

            # Case 1: Repetition immediately before matching the same target word
            if next_op and next_op[0] == "MATCH" and next_op[2] == hyp_word:
                start_s, end_s, pause_s, conf = _timing(next_op[1])
                events.append(
                    MiscueEvent("REPETITION", next_op[1], next_op[2], hyp_word, start_s, end_s, pause_s, conf)
                )
                k += 1
                continue

            # Case 2: Repetition immediately after matching the same target word
            if last_matched_word is not None and hyp_word == last_matched_word:
                start_s, end_s, pause_s, conf = _timing(last_matched_idx)
                events.append(
                    MiscueEvent("REPETITION", last_matched_idx, last_matched_word, hyp_word, start_s, end_s, pause_s, conf)
                )
                k += 1
                continue

            # Case 3: Self-correction (partial or similar false start right before reading the word correctly)
            if (
                next_op
                and next_op[0] == "MATCH"
                and next_op[2] is not None
                and (
                    is_partial_attempt(hyp_word, next_op[2])
                    or char_similarity(hyp_word, next_op[2]) >= self_correction_sim_threshold
                )
            ):
                start_s, end_s, pause_s, conf = _timing(next_op[1])
                events.append(
                    MiscueEvent(
                        event_type="SELF_CORRECTION",
                        target_index=next_op[1],
                        target_word=next_op[2],
                        spoken_word=f"{hyp_word} -> {next_op[3]}",
                        start_sec=start_s,
                        end_sec=end_s,
                        pause_before_sec=pause_s,
                        gop_confidence=conf,
                    )
                )
                last_matched_word = next_op[2]
                last_matched_idx = next_op[1]
                k += 2  # Consumed both the false start and the corrected match
                continue

            # Otherwise: true insertion
            events.append(MiscueEvent("INSERTION", None, None, hyp_word))
            k += 1
            continue

        start_s, end_s, pause_s, conf = _timing(ref_idx)

        if op == "MATCH":
            events.append(MiscueEvent("CORRECT", ref_idx, ref_word, hyp_word, start_s, end_s, pause_s, conf))
            last_matched_word = ref_word
            last_matched_idx = ref_idx
        elif op == "SUB":
            assert ref_word is not None and hyp_word is not None
            event_type: MiscueType = (
                "PARTIAL_WORD" if is_partial_attempt(hyp_word, ref_word) else "SUBSTITUTION"
            )
            events.append(MiscueEvent(event_type, ref_idx, ref_word, hyp_word, start_s, end_s, pause_s, conf))
            last_matched_word = None
        elif op == "DEL":
            events.append(MiscueEvent("OMISSION", ref_idx, ref_word, None, start_s, end_s, pause_s, conf))
            last_matched_word = None

        k += 1

    # Add hesitation events wherever forced alignment detects a long pre-word pause
    for idx, wa in sorted(align_by_idx.items()):
        if wa.pause_before_sec >= hesitation_threshold_sec:
            events.append(
                MiscueEvent(
                    event_type="HESITATION",
                    target_index=idx,
                    target_word=wa.word,
                    spoken_word=None,
                    start_sec=wa.start_sec,
                    end_sec=wa.end_sec,
                    pause_before_sec=wa.pause_before_sec,
                    gop_confidence=wa.confidence,
                )
            )

    # Tally all miscue categories
    all_miscue_keys = [
        "SUBSTITUTION",
        "OMISSION",
        "INSERTION",
        "REPETITION",
        "PARTIAL_WORD",
        "SELF_CORRECTION",
        "HESITATION",
    ]
    miscue_counts = {key: 0 for key in all_miscue_keys}
    words_correct = 0

    for ev in events:
        if ev.event_type == "CORRECT":
            words_correct += 1
        elif ev.event_type == "SELF_CORRECTION":
            miscue_counts["SELF_CORRECTION"] += 1
            if count_self_corrections_as_correct:
                words_correct += 1
        elif ev.event_type in miscue_counts:
            miscue_counts[ev.event_type] += 1

    total_words = len(ref_words)
    accuracy = (words_correct / float(total_words)) if total_words > 0 else 0.0
    wcpm = (words_correct / (audio_duration_sec / 60.0)) if audio_duration_sec > 0 else 0.0
    level = _classify_reading_level(accuracy, wcpm)

    return ReadingAssessmentReport(
        target_text=target_text,
        hypothesis_text=hypothesis_text,
        total_target_words=total_words,
        words_correct=words_correct,
        reading_accuracy=round(accuracy, 4),
        audio_duration_sec=round(audio_duration_sec, 3),
        wcpm=round(wcpm, 2),
        reading_level=level,
        miscue_counts=miscue_counts,
        events=events,
    )
