import numpy as np
import soundfile as sf

from indic_orf.audio.preprocess import TARGET_SR, evaluate_audio_qc


def test_clean_sine_passes_qc(tmp_path):
    sr = 44_100
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    # 0.5s quiet noise floor + 1.5s active tone
    signal = np.random.normal(0, 0.005, size=t.shape).astype(np.float32)
    signal[sr // 2 :] += 0.3 * np.sin(2 * np.pi * 440 * t[sr // 2 :])

    wav_path = tmp_path / "clean.wav"
    sf.write(wav_path, signal, sr)

    waveform, report = evaluate_audio_qc(wav_path)
    assert waveform.shape[0] == TARGET_SR * 2
    assert report.passed is True
    assert report.estimated_snr_db > 15.0


def test_clipped_audio_is_flagged(tmp_path):
    sr = 16_000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    clipped = np.clip(5.0 * np.sin(2 * np.pi * 300 * t), -1.0, 1.0).astype(np.float32)

    wav_path = tmp_path / "clipped.wav"
    sf.write(wav_path, clipped, sr)

    _, report = evaluate_audio_qc(wav_path)
    assert report.passed is False
    assert any(flag.startswith("CLIPPED") for flag in report.flags)
