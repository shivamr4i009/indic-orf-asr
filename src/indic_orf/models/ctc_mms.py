from __future__ import annotations

import time
import numpy as np
import torch
from transformers import AutoModelForCTC, AutoProcessor

from indic_orf.models.base import ASRResult, BaseASRModel


ISO1_TO_MMS = {
    "hi": "hin",
    "en": "eng",
    "mr": "mar",
    "ta": "tam",
    "te": "tel",
    "bn": "ben",
    "gu": "guj",
    "kn": "kan",
    "ml": "mal",
    "pa": "pan",
    "or": "ory",
}


class MMSCTCModel(BaseASRModel):
    """
    Meta MMS-1B-All CTC wrapper exposing both greedy transcripts and
    frame-level log-probabilities for forced alignment and GOP scoring.
    """

    def __init__(
        self,
        model_id: str = "facebook/mms-1b-all",
        default_lang: str = "hi",
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForCTC.from_pretrained(model_id)
        self._active_lang: str | None = None

        self._set_language(default_lang)
        self.model.to(self.device)
        self.model.eval()

    def _set_language(self, language: str) -> str:
        mms_lang = ISO1_TO_MMS.get(language, language)
        if mms_lang != self._active_lang:
            self.processor.tokenizer.set_target_lang(mms_lang)
            self.model.load_adapter(mms_lang)
            self.model.to(self.device)
            self._active_lang = mms_lang
        return mms_lang

    @torch.inference_mode()
    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16_000,
        language: str = "hi",
    ) -> ASRResult:
        self._set_language(language)
        duration_sec = waveform.shape[0] / float(sample_rate)

        inputs = self.processor(
            waveform,
            sampling_rate=sample_rate,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        start = time.perf_counter()
        logits = self.model(**inputs).logits  # Shape: (1, T, V)
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        log_probs_t = torch.log_softmax(logits, dim=-1)[0]  # (T, V)
        pred_ids = torch.argmax(log_probs_t, dim=-1)
        text = self.processor.decode(pred_ids).strip()

        num_frames = int(log_probs_t.shape[0])
        frame_dur = duration_sec / num_frames if num_frames > 0 else 0.02

        return ASRResult(
            model_name=self.model_id,
            architecture="ctc",
            language=language,
            text=text,
            audio_duration_sec=round(duration_sec, 3),
            inference_time_sec=round(elapsed, 4),
            log_probs=log_probs_t.cpu().numpy(),
            vocab=self.processor.tokenizer.get_vocab(),
            blank_id=self.processor.tokenizer.pad_token_id,
            frame_duration_sec=frame_dur,
        )
