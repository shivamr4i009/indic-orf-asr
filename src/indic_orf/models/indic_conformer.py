from __future__ import annotations

import time
from typing import Literal
import numpy as np
import torch
from transformers import AutoModel

from indic_orf.models.base import ASRResult, BaseASRModel


class IndicConformerModel(BaseASRModel):
    """
    AI4Bharat IndicConformer-600M-Multilingual wrapper supporting both
    CTC and RNN-T decoding on the same Conformer acoustic encoder.
    Requires accepting HF gated access and running `huggingface-cli login`.
    """

    def __init__(
        self,
        model_id: str = "ai4bharat/indic-conformer-600m-multilingual",
        decoding_mode: Literal["ctc", "rnnt"] = "ctc",
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.decoding_mode = decoding_mode
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = AutoModel.from_pretrained(
            model_id,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16_000,
        language: str = "hi",
    ) -> ASRResult:
        if sample_rate != 16_000:
            raise ValueError("IndicConformer requires 16 kHz mono audio.")

        duration_sec = waveform.shape[0] / float(sample_rate)
        wav_tensor = torch.from_numpy(waveform).float().unsqueeze(0).to(self.device)

        start = time.perf_counter()
        text = self.model(wav_tensor, language, self.decoding_mode)
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        return ASRResult(
            model_name=f"{self.model_id}:{self.decoding_mode}",
            architecture=self.decoding_mode,
            language=language,
            text=str(text).strip(),
            audio_duration_sec=round(duration_sec, 3),
            inference_time_sec=round(elapsed, 4),
        )
