from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import numpy as np


ArchitectureType = Literal["ctc", "rnnt", "encoder-decoder"]


@dataclass
class ASRResult:
    """Standardized output returned by every ASR backbone in indic-orf-asr."""
    model_name: str
    architecture: ArchitectureType
    language: str
    text: str
    audio_duration_sec: float
    inference_time_sec: float
    # Populated by CTC models exposing frame-level emissions: shape (T, V)
    log_probs: np.ndarray | None = None
    vocab: dict[str, int] | None = None
    blank_id: int | None = None
    frame_duration_sec: float | None = None

    @property
    def rtf(self) -> float:
        """Real-Time Factor: values under 1.0 run faster than real time."""
        if self.audio_duration_sec <= 0:
            return 0.0
        return self.inference_time_sec / self.audio_duration_sec


class BaseASRModel(ABC):
    """Common interface for all ASR backbones."""

    @abstractmethod
    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16_000,
        language: str = "hi",
    ) -> ASRResult:
        """Run inference on a standardized 16 kHz mono float32 waveform."""
        raise NotImplementedError
