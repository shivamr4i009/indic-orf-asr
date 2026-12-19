from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np


_PUNCT_PATTERN = re.compile(r"[।.,?!\"'“”‘’\-:;()\[\]{}/\\]+")


@dataclass
class TokenAlignment:
    """Frame-level alignment and GOP confidence for a single target token."""
    token: str
    token_id: int
    start_frame: int
    end_frame: int  # Inclusive frame index
    start_sec: float
    end_sec: float
    gop_score: float       # Mean log-posterior ratio <= 0.0 (0.0 is ideal)
    confidence: float      # exp(gop_score) in (0, 1]


@dataclass
class WordAlignment:
    """Word-level timestamps, hesitation pause, and pronunciation confidence."""
    word: str
    start_sec: float
    end_sec: float
    pause_before_sec: float
    gop_score: float       # Frame-weighted mean GOP across tokens in the word
    min_token_gop: float   # Lowest token GOP (flags partial-word drops)
    confidence: float      # exp(gop_score) in (0, 1]
    tokens: list[TokenAlignment]


def normalize_target_words(text: str) -> list[str]:
    """Normalize Unicode (NFC), strip punctuation, and split into target words."""
    normalized = unicodedata.normalize("NFC", text).strip().lower()
    cleaned = _PUNCT_PATTERN.sub(" ", normalized)
    return [w for w in cleaned.split() if w]


def _tokenize_words_to_ids(
    words: list[str],
    vocab: dict[str, int],
) -> tuple[list[int], list[str], list[tuple[str, int, int]]]:
    """
    Map target words to character token IDs present in the CTC vocab.
    Returns (token_ids, token_strs, word_ranges) where each word_range is
    (word_text, start_token_idx, end_token_idx_exclusive).
    """
    token_ids: list[int] = []
    token_strs: list[str] = []
    word_ranges: list[tuple[str, int, int]] = []

    for word in words:
        start_idx = len(token_ids)
        for ch in word:
            if ch in vocab:
                token_ids.append(vocab[ch])
                token_strs.append(ch)
        end_idx = len(token_ids)
        if end_idx > start_idx:
            word_ranges.append((word, start_idx, end_idx))

    return token_ids, token_strs, word_ranges


def _viterbi_ctc_path(
    log_probs: np.ndarray,
    token_ids: list[int],
    blank_id: int,
) -> list[int]:
    """
    Run Viterbi forced alignment over CTC frame log-probabilities.

    Builds a blank-interleaved state sequence S of length (2*L + 1):
      even indices -> blank_id
      odd indices  -> token_ids[i]
    """
    num_frames, vocab_size = log_probs.shape
    num_tokens = len(token_ids)
    if num_tokens == 0:
        raise ValueError("Target text produced zero alignable tokens in the model vocab.")

    # Consecutive identical tokens require at least one blank frame between them
    consecutive_repeats = sum(
        1 for i in range(1, num_tokens) if token_ids[i] == token_ids[i - 1]
    )
    min_required_frames = num_tokens + consecutive_repeats
    if num_frames < min_required_frames:
        raise ValueError(
            f"Audio too short for forced alignment: got {num_frames} frames, "
            f"need at least {min_required_frames} for {num_tokens} tokens."
        )

    num_states = 2 * num_tokens + 1
    states = np.full(num_states, blank_id, dtype=np.int64)
    states[1::2] = token_ids

    if np.any(states < 0) or np.any(states >= vocab_size):
        raise ValueError("One or more token IDs fall outside log_probs vocabulary bounds.")

    neg_inf = -1e30
    dp = np.full((num_frames, num_states), neg_inf, dtype=np.float64)
    backptr = np.zeros((num_frames, num_states), dtype=np.int32)

    # At t=0, only state 0 (leading blank) and state 1 (first token) are valid
    dp[0, 0] = log_probs[0, states[0]]
    dp[0, 1] = log_probs[0, states[1]]

    # Precompute which states allow skipping a blank (s-2 -> s)
    can_skip = np.zeros(num_states, dtype=bool)
    for s in range(3, num_states, 2):
        if states[s] != states[s - 2]:
            can_skip[s] = True

    for t in range(1, num_frames):
        emissions = log_probs[t, states]  # Shape: (num_states,)
        prev = dp[t - 1]

        # Candidate 1: stay in state s
        best_prev = prev.copy()
        best_src = np.arange(num_states, dtype=np.int32)

        # Candidate 2: advance from s-1 -> s
        from_prev1 = prev[:-1]
        better1 = from_prev1 > best_prev[1:]
        best_prev[1:] = np.where(better1, from_prev1, best_prev[1:])
        best_src[1:] = np.where(better1, np.arange(num_states - 1, dtype=np.int32), best_src[1:])

        # Candidate 3: skip blank (s-2 -> s) for distinct consecutive tokens
        from_prev2 = prev[:-2]
        skip_mask = can_skip[2:] & (from_prev2 > best_prev[2:])
        best_prev[2:] = np.where(skip_mask, from_prev2, best_prev[2:])
        best_src[2:] = np.where(skip_mask, np.arange(num_states - 2, dtype=np.int32), best_src[2:])

        dp[t] = best_prev + emissions
        backptr[t] = best_src

    # Valid terminating states: final blank (num_states - 1) or final token (num_states - 2)
    last_state = num_states - 1 if dp[-1, num_states - 1] >= dp[-1, num_states - 2] else num_states - 2

    path = [0] * num_frames
    curr = int(last_state)
    for t in range(num_frames - 1, -1, -1):
        path[t] = curr
        curr = int(backptr[t, curr])

    return path


def force_align_ctc(
    log_probs: np.ndarray,
    target_text: str,
    vocab: dict[str, int],
    blank_id: int,
    frame_duration_sec: float = 0.02,
) -> list[WordAlignment]:
    """
    Force-align target passage text to CTC frame log-probabilities and compute
    word-level timestamps, inter-word pause durations, and GOP confidence scores.
    """
    words = normalize_target_words(target_text)
    if not words:
        return []

    token_ids, token_strs, word_ranges = _tokenize_words_to_ids(words, vocab)
    path = _viterbi_ctc_path(log_probs, token_ids, blank_id)

    # Best unconstrained token log-prob at each frame (used for GOP denominator)
    max_frame_log_prob = np.max(log_probs, axis=-1)

    # Group frame indices assigned to each odd token state (state = 2*i + 1)
    token_frames: list[list[int]] = [[] for _ in range(len(token_ids))]
    for t, state in enumerate(path):
        if state % 2 == 1:
            token_frames[state // 2].append(t)

    token_alignments: list[TokenAlignment] = []
    for idx, (tok_str, tok_id) in enumerate(zip(token_strs, token_ids)):
        frames = token_frames[idx]
        start_f = frames[0]
        end_f = frames[-1]

        frame_gop = log_probs[frames, tok_id] - max_frame_log_prob[frames]
        mean_gop = float(np.mean(frame_gop))
        conf = float(np.exp(np.clip(mean_gop, -20.0, 0.0)))

        token_alignments.append(
            TokenAlignment(
                token=tok_str,
                token_id=tok_id,
                start_frame=start_f,
                end_frame=end_f,
                start_sec=round(start_f * frame_duration_sec, 4),
                end_sec=round((end_f + 1) * frame_duration_sec, 4),
                gop_score=round(mean_gop, 4),
                confidence=round(conf, 4),
            )
        )

    word_alignments: list[WordAlignment] = []
    prev_end_sec: float | None = None

    for word_text, start_tok, end_tok in word_ranges:
        w_tokens = token_alignments[start_tok:end_tok]
        w_start = w_tokens[0].start_sec
        w_end = w_tokens[-1].end_sec
        pause_before = max(0.0, round(w_start - prev_end_sec, 4)) if prev_end_sec is not None else 0.0

        # Frame-weighted GOP across all aligned frames belonging to this word
        total_frames = sum((t.end_frame - t.start_frame + 1) for t in w_tokens)
        weighted_gop = sum(
            t.gop_score * (t.end_frame - t.start_frame + 1) for t in w_tokens
        ) / float(total_frames)
        min_tok_gop = min(t.gop_score for t in w_tokens)
        word_conf = float(np.exp(np.clip(weighted_gop, -20.0, 0.0)))

        word_alignments.append(
            WordAlignment(
                word=word_text,
                start_sec=w_start,
                end_sec=w_end,
                pause_before_sec=pause_before,
                gop_score=round(weighted_gop, 4),
                min_token_gop=round(min_tok_gop, 4),
                confidence=round(word_conf, 4),
                tokens=w_tokens,
            )
        )
        prev_end_sec = w_end

    return word_alignments
