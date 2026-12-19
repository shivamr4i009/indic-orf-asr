from __future__ import annotations

import numpy as np
from scipy.signal import butter, istft, sosfiltfilt, stft


def mix_at_snr(
    clean: np.ndarray,
    noise: np.ndarray,
    target_snr_db: float,
) -> np.ndarray:
    """
    Mix a noise signal into `clean` speech at an exact target SNR (in dB).
    Tiles or trims `noise` to match `clean` length.
    """
    if clean.size == 0:
        return clean.copy()

    if noise.size < clean.size:
        repeats = int(np.ceil(clean.size / float(noise.size)))
        noise_matched = np.tile(noise, repeats)[: clean.size]
    else:
        noise_matched = noise[: clean.size]

    clean_f = clean.astype(np.float64)
    noise_f = noise_matched.astype(np.float64)

    clean_power = float(np.mean(clean_f**2) + 1e-12)
    noise_power = float(np.mean(noise_f**2) + 1e-12)

    desired_noise_power = clean_power / (10.0 ** (target_snr_db / 10.0))
    scale = np.sqrt(desired_noise_power / noise_power)
    mixed = clean_f + scale * noise_f

    return np.clip(mixed, -1.0, 1.0).astype(np.float32)


def generate_classroom_noise(
    num_samples: int,
    seed: int = 42,
) -> np.ndarray:
    """
    Synthesize pink-like low-frequency ambient noise (approximating ceiling fans
    and distant room murmur) for deterministic offline SNR stress testing.
    """
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(num_samples)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(num_samples)
    # 1 / sqrt(f) amplitude shaping gives pink noise (-3 dB/octave)
    shaping = np.ones_like(freqs)
    shaping[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spectrum * shaping, n=num_samples)
    pink = pink / (np.max(np.abs(pink)) + 1e-9)
    return pink.astype(np.float32)


def apply_vtlp_warp(
    waveform: np.ndarray,
    sample_rate: int = 16_000,
    warp_factor: float = 1.15,
    f_hi_hz: float = 4800.0,
) -> np.ndarray:
    """
    Apply piecewise-linear Vocal Tract Length Perturbation (VTLP) in the STFT domain.
    warp_factor > 1.0 shifts formants upward (approximating shorter pediatric vocal tracts)
    without altering utterance duration.
    """
    if waveform.size == 0 or np.isclose(warp_factor, 1.0):
        return waveform.astype(np.float32, copy=True)

    nperseg = 512
    noverlap = 384
    freqs, _, zxx = stft(waveform, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(zxx)
    phase = np.angle(zxx)

    nyquist = sample_rate / 2.0
    # Compute source frequencies mapped to each output frequency bin
    f_boundary = f_hi_hz * min(warp_factor, 1.0)
    src_freqs = np.empty_like(freqs)
    low_mask = freqs <= f_boundary
    src_freqs[low_mask] = freqs[low_mask] / warp_factor

    denom = max(nyquist - f_boundary, 1e-6)
    src_freqs[~low_mask] = nyquist - (nyquist - freqs[~low_mask]) * (
        (nyquist - f_boundary / warp_factor) / denom
    )
    src_freqs = np.clip(src_freqs, 0.0, nyquist)

    warped_mag = np.empty_like(mag)
    for t in range(mag.shape[1]):
        warped_mag[:, t] = np.interp(src_freqs, freqs, mag[:, t])

    _, reconstructed = istft(
        warped_mag * np.exp(1j * phase),
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
    )

    # Match exact input length
    if reconstructed.size >= waveform.size:
        out = reconstructed[: waveform.size]
    else:
        out = np.pad(reconstructed, (0, waveform.size - reconstructed.size))

    return np.clip(out, -1.0, 1.0).astype(np.float32)


def bandlimit_degrade(
    waveform: np.ndarray,
    sample_rate: int = 16_000,
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
    order: int = 4,
) -> np.ndarray:
    """
    Simulate budget microphone / narrowband telephony roll-off via zero-phase
    Butterworth bandpass filtering.
    """
    if waveform.size < 32:
        return waveform.astype(np.float32, copy=True)

    nyquist = sample_rate / 2.0
    low = max(low_hz / nyquist, 1e-4)
    high = min(high_hz / nyquist, 0.999)
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, waveform.astype(np.float64))
    return np.clip(filtered, -1.0, 1.0).astype(np.float32)
