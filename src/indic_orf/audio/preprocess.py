from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


TARGET_SR = 16_000


@dataclass
class AudioQCReport:
    """Quality-control diagnostics for a single field recording."""
    file_path: str
    original_sr: int
    duration_sec: float
    rms_dbfs: float
    clipping_ratio: float
    estimated_snr_db: float
    speech_activity_ratio: float
    passed: bool = True
    flags: list[str] = field(default_factory=list)


def load_and_standardize(
    audio_path: str | Path,
    target_sr: int = TARGET_SR,
    target_dbfs: float = -20.0,
) -> tuple[np.ndarray, int]:
    """Load audio, convert to mono float32, resample to 16 kHz, and RMS-normalize."""
    waveform, orig_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)

    # Mix down multi-channel to mono by averaging channels
    mono = waveform.mean(axis=1)

    # Remove DC offset (common on cheap Android microphones)
    mono = mono - np.mean(mono)

    # Polyphase resampling avoids aliasing artifacts better than naive interpolation
    if orig_sr != target_sr:
        divisor = gcd(orig_sr, target_sr)
        up = target_sr // divisor
        down = orig_sr // divisor
        mono = resample_poly(mono, up, down).astype(np.float32)

    # RMS normalization to target dBFS (safe against near-silent clips)
    rms = float(np.sqrt(np.mean(mono**2)) + 1e-9)
    current_dbfs = 20.0 * np.log10(rms)
    gain_db = np.clip(target_dbfs - current_dbfs, -20.0, 20.0)
    normalized = mono * (10.0 ** (gain_db / 20.0))

    # Soft peak guard so normalization never introduces new clipping
    peak = float(np.max(np.abs(normalized)) + 1e-9)
    if peak > 0.99:
        normalized = normalized * (0.99 / peak)

    return normalized.astype(np.float32), orig_sr


def compute_clipping_ratio(waveform: np.ndarray, threshold: float = 0.99) -> float:
    """Fraction of samples pinned at digital full scale."""
    if waveform.size == 0:
        return 0.0
    return float(np.mean(np.abs(waveform) >= threshold))


def estimate_frame_snr_db(
    waveform: np.ndarray,
    sr: int = TARGET_SR,
    frame_ms: int = 25,
    hop_ms: int = 10,
) -> tuple[float, float]:
    """
    Estimate SNR (dB) and rough speech-activity ratio via frame-energy percentiles.
    Uses 90th percentile frame power as speech proxy and 15th percentile as noise floor.
    """
    frame_len = int(sr * frame_ms / 1000)
    hop_len = int(sr * hop_ms / 1000)
    if waveform.size < frame_len:
        return 0.0, 0.0

    num_frames = 1 + (waveform.size - frame_len) // hop_len
    indices = np.arange(frame_len)[None, :] + np.arange(num_frames)[:, None] * hop_len
    frames = waveform[indices]
    frame_power = np.mean(frames**2, axis=1) + 1e-12

    speech_power = float(np.percentile(frame_power, 90))
    noise_power = float(np.percentile(frame_power, 15))
    snr_db = float(10.0 * np.log10(speech_power / noise_power))

    # Frames sitting at least 6 dB above the estimated noise floor count as active
    active_ratio = float(np.mean(frame_power > (noise_power * 4.0)))
    return snr_db, active_ratio


def evaluate_audio_qc(
    audio_path: str | Path,
    min_duration_sec: float = 0.5,
    max_clipping_ratio: float = 0.01,
    min_snr_db: float = 6.0,
    min_speech_ratio: float = 0.15,
) -> tuple[np.ndarray, AudioQCReport]:
    """Run standardization and field quality checks prior to ASR or annotation."""
    # Measure clipping on raw signal BEFORE normalization hides it
    raw, orig_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    raw_mono = raw.mean(axis=1)
    clip_ratio = compute_clipping_ratio(raw_mono)

    waveform, _ = load_and_standardize(audio_path)
    duration_sec = waveform.size / TARGET_SR
    rms_dbfs = float(20.0 * np.log10(np.sqrt(np.mean(waveform**2)) + 1e-9))
    snr_db, speech_ratio = estimate_frame_snr_db(waveform)

    flags: list[str] = []
    if orig_sr < 16_000:
        flags.append(f"LOW_SAMPLE_RATE ({orig_sr} Hz)")
    if duration_sec < min_duration_sec:
        flags.append(f"TOO_SHORT ({duration_sec:.2f}s)")
    if clip_ratio > max_clipping_ratio:
        flags.append(f"CLIPPED ({clip_ratio:.2%})")
    if snr_db < min_snr_db:
        flags.append(f"LOW_SNR ({snr_db:.1f} dB)")
    if speech_ratio < min_speech_ratio:
        flags.append(f"MOSTLY_SILENT ({speech_ratio:.1%})")

    report = AudioQCReport(
        file_path=str(audio_path),
        original_sr=orig_sr,
        duration_sec=round(duration_sec, 3),
        rms_dbfs=round(rms_dbfs, 2),
        clipping_ratio=round(clip_ratio, 5),
        estimated_snr_db=round(snr_db, 2),
        speech_activity_ratio=round(speech_ratio, 3),
        passed=(len(flags) == 0),
        flags=flags,
    )
    return waveform, report
