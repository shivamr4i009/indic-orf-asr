from __future__ import annotations

import argparse
from pathlib import Path

from indic_orf.audio.preprocess import evaluate_audio_qc
from indic_orf.models.ctc_mms import MMSCTCModel
from indic_orf.models.whisper_asr import WhisperASRModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-backbone ASR comparison.")
    parser.add_argument("audio", type=Path, help="Path to audio file (.wav/.flac)")
    parser.add_argument("--lang", default="hi", help="ISO 639-1 language code (e.g., hi, en, mr)")
    parser.add_argument(
        "--include-indic-conformer",
        action="store_true",
        help="Also run AI4Bharat IndicConformer CTC and RNN-T (requires HF login)",
    )
    args = parser.parse_args()

    waveform, qc = evaluate_audio_qc(args.audio)
    print(f"\n[Audio QC] passed={qc.passed} | dur={qc.duration_sec}s | SNR={qc.estimated_snr_db} dB | flags={qc.flags}")

    models = [
        MMSCTCModel(default_lang=args.lang),
        WhisperASRModel(model_id="openai/whisper-small"),
    ]

    if args.include_indic_conformer:
        from indic_orf.models.indic_conformer import IndicConformerModel

        models.append(IndicConformerModel(decoding_mode="ctc"))
        models.append(IndicConformerModel(decoding_mode="rnnt"))

    print("\n--- ASR Comparison ---")
    for model in models:
        res = model.transcribe(waveform, language=args.lang)
        emissions_info = f" | log_probs={res.log_probs.shape}" if res.log_probs is not None else ""
        print(
            f"\nModel: {res.model_name} ({res.architecture})\n"
            f"  Transcript : {res.text}\n"
            f"  Latency    : {res.inference_time_sec:.3f}s (RTF={res.rtf:.3f}){emissions_info}"
        )


if __name__ == "__main__":
    main()
