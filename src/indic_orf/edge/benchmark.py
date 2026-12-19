from __future__ import annotations

import io
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class BandwidthEstimate:
    """Per-assessment upload size comparison for rural store-and-forward pipelines."""
    audio_duration_sec: float
    speech_activity_ratio: float
    raw_wav_kb: float
    opus_full_kb: float
    vad_opus_kb: float
    reduction_factor: float


@dataclass
class QuantizationBenchmarkRow:
    """Measured latency, footprint, and numerical drift for one precision variant."""
    variant: str
    size_mb: float
    mean_latency_ms: float
    speedup_vs_fp32: float
    max_abs_diff: float
    cosine_similarity: float


def estimate_store_and_forward_bandwidth(
    duration_sec: float,
    speech_activity_ratio: float = 0.65,
    raw_sr: int = 16_000,
    raw_bit_depth: int = 16,
    opus_kbps: float = 16.0,
) -> BandwidthEstimate:
    """
    Estimate network payload sizes for 16 kHz mono PCM WAV vs. Opus compression
    vs. on-device VAD silence trimming + Opus (for rural 2G/3G store-and-forward).
    """
    if duration_sec <= 0:
        raise ValueError("duration_sec must be positive.")

    clamped_speech = float(np.clip(speech_activity_ratio, 0.05, 1.0))

    raw_bytes_per_sec = raw_sr * (raw_bit_depth / 8.0)
    raw_kb = (raw_bytes_per_sec * duration_sec) / 1024.0

    opus_bytes_per_sec = (opus_kbps * 1000.0) / 8.0
    opus_full_kb = (opus_bytes_per_sec * duration_sec) / 1024.0
    vad_opus_kb = opus_full_kb * clamped_speech

    reduction = raw_kb / max(vad_opus_kb, 1e-9)
    return BandwidthEstimate(
        audio_duration_sec=round(duration_sec, 2),
        speech_activity_ratio=round(clamped_speech, 3),
        raw_wav_kb=round(raw_kb, 2),
        opus_full_kb=round(opus_full_kb, 2),
        vad_opus_kb=round(vad_opus_kb, 2),
        reduction_factor=round(reduction, 2),
    )


def _serialized_model_size_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024.0 * 1024.0)


@torch.inference_mode()
def benchmark_dynamic_int8(
    model: nn.Module,
    sample_input: torch.Tensor,
    warmup_runs: int = 3,
    timed_runs: int = 15,
) -> list[QuantizationBenchmarkRow]:
    """
    Benchmark FP32 vs. Dynamic INT8 quantized PyTorch model on CPU for
    latency, serialized footprint (MB), and output numerical drift.
    """
    fp32_model = model.cpu().eval()
    x = sample_input.cpu()

    for _ in range(warmup_runs):
        ref_out = fp32_model(x)

    t0 = time.perf_counter()
    for _ in range(timed_runs):
        ref_out = fp32_model(x)
    fp32_ms = ((time.perf_counter() - t0) / timed_runs) * 1000.0
    fp32_mb = _serialized_model_size_mb(fp32_model)

    rows = [
        QuantizationBenchmarkRow(
            variant="FP32",
            size_mb=round(fp32_mb, 3),
            mean_latency_ms=round(fp32_ms, 3),
            speedup_vs_fp32=1.0,
            max_abs_diff=0.0,
            cosine_similarity=1.0,
        )
    ]

    int8_model = torch.ao.quantization.quantize_dynamic(
        fp32_model,
        {nn.Linear},
        dtype=torch.qint8,
    )

    for _ in range(warmup_runs):
        q_out = int8_model(x)

    t1 = time.perf_counter()
    for _ in range(timed_runs):
        q_out = int8_model(x)
    int8_ms = ((time.perf_counter() - t1) / timed_runs) * 1000.0
    int8_mb = _serialized_model_size_mb(int8_model)

    ref_flat = ref_out.detach().float().flatten()
    q_flat = q_out.detach().float().flatten()
    max_diff = float(torch.max(torch.abs(ref_flat - q_flat)).item())
    cos_sim = float(
        torch.nn.functional.cosine_similarity(ref_flat.unsqueeze(0), q_flat.unsqueeze(0)).item()
    )

    rows.append(
        QuantizationBenchmarkRow(
            variant="Dynamic-INT8",
            size_mb=round(int8_mb, 3),
            mean_latency_ms=round(int8_ms, 3),
            speedup_vs_fp32=round(fp32_ms / max(int8_ms, 1e-6), 2),
            max_abs_diff=round(max_diff, 5),
            cosine_similarity=round(cos_sim, 5),
        )
    )
    return rows


def format_edge_pareto_table(rows: list[QuantizationBenchmarkRow]) -> str:
    """Format edge quantization results into a clean Markdown Pareto table."""
    lines = [
        "| Precision Variant | Size (MB) | Mean Latency (ms) | Speedup vs FP32 | Max Output Diff | Cosine Sim |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r.variant} | {r.size_mb:.3f} | {r.mean_latency_ms:.3f} | "
            f"{r.speedup_vs_fp32:.2f}x | {r.max_abs_diff:.5f} | {r.cosine_similarity:.5f} |"
        )
    return "\n".join(lines) + "\n"
