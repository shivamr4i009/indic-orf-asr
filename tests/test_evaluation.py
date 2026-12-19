import numpy as np
import pytest

from indic_orf.audio.augment import (
    apply_vtlp_warp,
    bandlimit_degrade,
    generate_classroom_noise,
    mix_at_snr,
)
from indic_orf.evaluation.error_analysis import (
    EvalSample,
    compute_miscue_prf,
    compute_wcpm_agreement,
    compute_wer_cer,
    evaluate_by_slice,
    format_sliced_markdown_report,
)


def test_snr_mixing_hits_target_db():
    sr = 16_000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    clean = (0.15 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    noise = generate_classroom_noise(sr, seed=7)

    mixed = mix_at_snr(clean, noise, target_snr_db=10.0)
    added_noise = mixed - clean
    measured_snr = 10.0 * np.log10(np.mean(clean**2) / (np.mean(added_noise**2) + 1e-12))

    assert measured_snr == pytest.approx(10.0, abs=0.2)


def test_vtlp_and_bandlimit_preserve_shape():
    sr = 16_000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    speech = (0.2 * np.sin(2 * np.pi * 600 * t)).astype(np.float32)

    warped = apply_vtlp_warp(speech, sample_rate=sr, warp_factor=1.15)
    degraded = bandlimit_degrade(speech, sample_rate=sr)

    assert warped.shape == speech.shape
    assert degraded.shape == speech.shape
    assert np.all(np.isfinite(warped))
    assert np.all(np.isfinite(degraded))


def test_hindi_wer_cer_edit_counts():
    # Ref: 4 words; Hyp: 1 substitution ("फल"), 1 deletion ("है") -> WER = 2/4 = 0.50
    wc, cc = compute_wer_cer("राम घर जाता है।", "राम फल जाता")
    assert wc.ref_len == 4
    assert wc.hits == 2
    assert wc.substitutions == 1
    assert wc.deletions == 1
    assert wc.insertions == 0
    assert wc.error_rate == pytest.approx(0.5)
    assert 0.0 < cc.error_rate < 1.0


def test_miscue_precision_recall_f1():
    gold = [(1, "SUBSTITUTION"), (3, "OMISSION"), (4, "HESITATION")]
    pred = [(1, "SUBSTITUTION"), (3, "OMISSION"), (2, "INSERTION")]
    prf = compute_miscue_prf(gold, pred)

    assert prf["tp"] == 2.0
    assert prf["fp"] == 1.0
    assert prf["fn"] == 1.0
    assert prf["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert prf["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert prf["f1"] == pytest.approx(2 / 3, abs=1e-4)


def test_wcpm_agreement_and_sliced_markdown_report():
    agr = compute_wcpm_agreement([40.0, 60.0, 80.0], [42.0, 58.0, 82.0])
    assert agr["mae"] == pytest.approx(2.0)
    assert agr["pearson_r"] > 0.99

    samples = [
        EvalSample(
            sample_id="u1",
            reference="राम घर जाता है",
            hypothesis="राम घर जाता है",
            human_wcpm=70.0,
            model_wcpm=71.0,
            gold_miscues=[],
            pred_miscues=[],
            metadata={"snr_bucket": "clean_>=15dB", "language": "hi"},
        ),
        EvalSample(
            sample_id="u2",
            reference="राम घर जाता है",
            hypothesis="राम फल जाता",
            human_wcpm=35.0,
            model_wcpm=38.0,
            gold_miscues=[(1, "SUBSTITUTION"), (3, "OMISSION")],
            pred_miscues=[(1, "SUBSTITUTION"), (3, "OMISSION")],
            metadata={"snr_bucket": "noisy_<10dB", "language": "hi"},
        ),
    ]

    by_snr = evaluate_by_slice(samples, "snr_bucket")
    assert by_snr["clean_>=15dB"].wer == pytest.approx(0.0)
    assert by_snr["noisy_<10dB"].wer == pytest.approx(0.5)
    assert by_snr["noisy_<10dB"].miscue_f1 == pytest.approx(1.0)

    md = format_sliced_markdown_report(samples, slice_keys=["snr_bucket", "language"])
    assert "snr_bucket=clean_>=15dB" in md
    assert "snr_bucket=noisy_<10dB" in md
    assert "Breakdown by `language`" in md
