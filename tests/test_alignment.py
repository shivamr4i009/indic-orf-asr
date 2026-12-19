import numpy as np
import pytest

from indic_orf.alignment.ctc_aligner import force_align_ctc


def _make_log_probs(frame_tokens: list[int], vocab_size: int, peak_logit: float = 6.0) -> np.ndarray:
    """Build valid log-probability matrix with a dominant token at each frame."""
    logits = np.zeros((len(frame_tokens), vocab_size), dtype=np.float64)
    for t, tok_id in enumerate(frame_tokens):
        logits[t, tok_id] = peak_logit
    # Numerically stable log_softmax
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return log_probs.astype(np.float32)


def test_viterbi_exact_timestamps_pause_and_high_gop():
    vocab = {"<pad>": 0, "c": 1, "a": 2, "t": 3, "s": 4}
    # 30 frames at 20 ms/frame (0.60s total) with a 10-frame (0.20s) pause between words
    frames = (
        [0, 0]
        + [1, 1, 2, 2, 3, 3]          # "cat": frames 2..7 -> 0.04s..0.16s
        + [0] * 10                    # pause: frames 8..17 -> 0.20s
        + [4, 4, 2, 2, 3, 3]          # "sat": frames 18..23 -> 0.36s..0.48s
        + [0] * 6
    )
    log_probs = _make_log_probs(frames, vocab_size=len(vocab))

    aligned = force_align_ctc(
        log_probs=log_probs,
        target_text="Cat sat.",
        vocab=vocab,
        blank_id=0,
        frame_duration_sec=0.02,
    )

    assert len(aligned) == 2
    assert aligned[0].word == "cat"
    assert aligned[0].start_sec == pytest.approx(0.04)
    assert aligned[0].end_sec == pytest.approx(0.16)
    assert aligned[0].pause_before_sec == pytest.approx(0.0)
    assert aligned[0].confidence > 0.90

    assert aligned[1].word == "sat"
    assert aligned[1].start_sec == pytest.approx(0.36)
    assert aligned[1].end_sec == pytest.approx(0.48)
    assert aligned[1].pause_before_sec == pytest.approx(0.20)
    assert aligned[1].confidence > 0.90


def test_repeated_characters_require_intervening_blank():
    vocab = {"<pad>": 0, "a": 1, "l": 2}
    # "all": first 'l' at frames 2-3, blank at 4, second 'l' at 5-6
    frames = [0, 1, 2, 2, 0, 2, 2, 0]
    log_probs = _make_log_probs(frames, vocab_size=len(vocab))

    aligned = force_align_ctc(log_probs, target_text="all", vocab=vocab, blank_id=0)
    toks = aligned[0].tokens
    assert [t.token for t in toks] == ["a", "l", "l"]
    # Second 'l' must start strictly after a blank frame following first 'l'
    assert toks[2].start_frame >= toks[1].end_frame + 2


def test_hindi_substitution_triggers_low_gop_confidence():
    vocab = {"<pad>": 0, "र": 1, "ा": 2, "म": 3, "घ": 4, "फ": 5, "ल": 6}
    # Target is "राम घर", but speaker actually read "राम फल" (substitution on 2nd word)
    frames = [0, 1, 1, 2, 2, 3, 3, 0, 0, 5, 5, 6, 6, 0]
    log_probs = _make_log_probs(frames, vocab_size=len(vocab), peak_logit=6.0)

    aligned = force_align_ctc(log_probs, target_text="राम घर।", vocab=vocab, blank_id=0)
    assert [w.word for w in aligned] == ["राम", "घर"]
    assert aligned[0].confidence > 0.85   # "राम" read accurately
    assert aligned[1].confidence < 0.15   # "घर" substituted with "फल" -> low GOP confidence


def test_too_short_audio_raises_value_error():
    vocab = {"<pad>": 0, "a": 1, "b": 2, "c": 3}
    log_probs = _make_log_probs([0, 1], vocab_size=len(vocab))

    with pytest.raises(ValueError, match="Audio too short"):
        force_align_ctc(log_probs, target_text="abc", vocab=vocab, blank_id=0)
