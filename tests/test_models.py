import numpy as np

from indic_orf.models.base import ASRResult, BaseASRModel
from indic_orf.models.ctc_mms import ISO1_TO_MMS
from indic_orf.models.whisper_asr import ISO1_TO_WHISPER


class DummyCTCModel(BaseASRModel):
    def transcribe(self, waveform: np.ndarray, sample_rate: int = 16_000, language: str = "hi") -> ASRResult:
        dur = waveform.shape[0] / float(sample_rate)
        return ASRResult(
            model_name="dummy-ctc",
            architecture="ctc",
            language=language,
            text="राम स्कूल",
            audio_duration_sec=dur,
            inference_time_sec=0.25,
            log_probs=np.zeros((100, 50), dtype=np.float32),
            blank_id=0,
            frame_duration_sec=0.02,
        )


def test_asr_result_rtf_computation():
    model = DummyCTCModel()
    wav = np.zeros(32_000, dtype=np.float32)  # 2.0 seconds at 16 kHz
    res = model.transcribe(wav, language="hi")

    assert res.audio_duration_sec == 2.0
    assert res.rtf == 0.125
    assert res.log_probs is not None
    assert res.log_probs.shape == (100, 50)


def test_asr_result_zero_duration_guard():
    res = ASRResult(
        model_name="dummy",
        architecture="ctc",
        language="hi",
        text="",
        audio_duration_sec=0.0,
        inference_time_sec=0.1,
    )
    assert res.rtf == 0.0


def test_core_indic_language_mappings():
    for lang in ("hi", "en", "mr", "ta", "bn"):
        assert lang in ISO1_TO_MMS
        assert lang in ISO1_TO_WHISPER
