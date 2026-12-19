from __future__ import annotations

import time
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from indic_orf.models.base import ASRResult, BaseASRModel


ISO1_TO_WHISPER = {
    "hi": "hindi",
    "en": "english",
    "mr": "marathi",
    "ta": "tamil",
    "te": "telugu",
    "bn": "bengali",
    "gu": "gujarati",
    "kn": "kannada",
    "ml": "malayalam",
    "pa": "punjabi",
}


class WhisperASRModel(BaseASRModel):
    """
    OpenAI Whisper encoder-decoder baseline used to contrast LM-heavy
    transcription against error-preserving CTC decoding.
    """

    def __init__(
        self,
        model_id: str = "openai/whisper-small",
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16_000,
        language: str = "hi",
    ) -> ASRResult:
        duration_sec = waveform.shape[0] / float(sample_rate)
        whisper_lang = ISO1_TO_WHISPER.get(language, language)

        input_features = self.processor(
            waveform,
            sampling_rate=sample_rate,
            return_tensors="pt",
        ).input_features.to(self.device)

        start = time.perf_counter()
        predicted_ids = self.model.generate(
            input_features,
            language=whisper_lang,
            task="transcribe",
        )
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        text = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()

        return ASRResult(
            model_name=self.model_id,
            architecture="encoder-decoder",
            language=language,
            text=text,
            audio_duration_sec=round(duration_sec, 3),
            inference_time_sec=round(elapsed, 4),
        )
