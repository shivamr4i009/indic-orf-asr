from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np


_BLOCK_TAG_PATTERN = re.compile(r"\[(BG_SPEECH|TEACHER_PROMPT)\](.*?)\[/\1\]", re.DOTALL)
_INLINE_TAG_PATTERN = re.compile(r"\[(HESITATION|PARTIAL|SELF_CORR|REPETITION|UNINTELLIGIBLE)\]")


@dataclass
class ParsedAnnotation:
    """Cleaned child transcript and extracted event counts from an annotated recording."""
    raw_text: str
    clean_child_text: str
    tag_counts: dict[str, int]
    has_contamination: bool


def parse_annotation_tags(annotated_text: str) -> ParsedAnnotation:
    """
    Parse field-annotated reading transcripts into clean child speech and tag counts.
    Strips non-child speech inside [BG_SPEECH]...[/BG_SPEECH] and
    [TEACHER_PROMPT]...[/TEACHER_PROMPT] blocks while preserving counts for QC.
    """
    counts: Counter[str] = Counter()

    def _strip_block(match: re.Match[str]) -> str:
        counts[match.group(1)] += 1
        return " "

    without_blocks = _BLOCK_TAG_PATTERN.sub(_strip_block, annotated_text)

    def _strip_inline(match: re.Match[str]) -> str:
        counts[match.group(1)] += 1
        return " "

    cleaned = _INLINE_TAG_PATTERN.sub(_strip_inline, without_blocks)
    cleaned = " ".join(cleaned.split())

    has_contamination = (counts["BG_SPEECH"] > 0) or (counts["TEACHER_PROMPT"] > 0)
    return ParsedAnnotation(
        raw_text=annotated_text,
        clean_child_text=cleaned,
        tag_counts=dict(counts),
        has_contamination=has_contamination,
    )


def cohens_kappa(rater_a: list[str], rater_b: list[str]) -> float:
    """
    Compute Cohen's Kappa for categorical inter-annotator agreement (e.g., word-level
    miscue tags across two human annotators).
    """
    if len(rater_a) != len(rater_b) or len(rater_a) == 0:
        raise ValueError("rater_a and rater_b must be non-empty lists of equal length.")

    n = len(rater_a)
    observed_agree = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / float(n)

    counts_a = Counter(rater_a)
    counts_b = Counter(rater_b)
    labels = set(counts_a.keys()) | set(counts_b.keys())

    expected_agree = sum((counts_a[lbl] / float(n)) * (counts_b[lbl] / float(n)) for lbl in labels)
    if np.isclose(expected_agree, 1.0):
        return 1.0 if np.isclose(observed_agree, 1.0) else 0.0

    kappa = (observed_agree - expected_agree) / (1.0 - expected_agree)
    return round(float(kappa), 4)


def intraclass_correlation_icc2_1(ratings_matrix: np.ndarray) -> float:
    """
    Compute two-way random effects, absolute agreement, single-rater ICC(2,1)
    (McGraw & Wong ICC(A,1)) for continuous scores such as WCPM.
    """
    x = np.asarray(ratings_matrix, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("ratings_matrix must have shape (n >= 2, k >= 2).")

    n, k = x.shape
    grand_mean = float(np.mean(x))
    row_means = np.mean(x, axis=1)
    col_means = np.mean(x, axis=0)

    ss_total = float(np.sum((x - grand_mean) ** 2))
    ss_rows = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_cols = float(n * np.sum((col_means - grand_mean) ** 2))
    ss_err = max(0.0, ss_total - ss_rows - ss_cols)

    ms_rows = ss_rows / float(n - 1)
    ms_cols = ss_cols / float(k - 1)
    ms_err = ss_err / float((n - 1) * (k - 1))

    denom = ms_rows + (k - 1) * ms_err + (k / float(n)) * (ms_cols - ms_err)
    if abs(denom) < 1e-12:
        return 1.0 if ss_total < 1e-12 else 0.0

    icc = (ms_rows - ms_err) / denom
    return round(float(icc), 4)
