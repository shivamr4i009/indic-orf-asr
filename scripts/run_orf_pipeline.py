from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from indic_orf.alignment.ctc_aligner import force_align_ctc
from indic_orf.assessment.miscue import assess_reading
from indic_orf.audio.preprocess import evaluate_audio_qc
from indic_orf.models.ctc_mms import MMSCTCModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Oral Reading Fluency (ORF) pipeline.")
    parser.add_argument("audio", type=Path, help="Path to audio recording (.wav/.flac)")
    parser.add_argument("--target", required=True, help="Expected reading passage text")
    parser.add_argument("--lang", default="hi", help="ISO 639-1 language code (e.g., hi, en, mr)")
    parser.add_argument("--hesitation-sec", type=float, default=1.5, help="Pause threshold for hesitation")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save full JSON report")
    args = parser.parse_args()

    # Step 1: Field Audio Standardization & QC
    waveform, qc = evaluate_audio_qc(args.audio)
    print(f"[1/4 Audio QC] passed={qc.passed} | dur={qc.duration_sec}s | SNR={qc.estimated_snr_db} dB | flags={qc.flags}")

    # Step 2: Error-Preserving CTC Transcription + Frame Log-Probs
    asr = MMSCTCModel(default_lang=args.lang)
    asr_res = asr.transcribe(waveform, language=args.lang)
    print(f"[2/4 CTC ASR]  text='{asr_res.text}' | RTF={asr_res.rtf:.3f}")

    # Step 3: CTC Viterbi Forced Alignment & GOP Confidence
    assert asr_res.log_probs is not None and asr_res.vocab is not None and asr_res.blank_id is not None
    alignments = force_align_ctc(
        log_probs=asr_res.log_probs,
        target_text=args.target,
        vocab=asr_res.vocab,
        blank_id=asr_res.blank_id,
        frame_duration_sec=asr_res.frame_duration_sec or 0.02,
    )
    print(f"[3/4 Align]    aligned {len(alignments)} target words with GOP confidence")

    # Step 4: Reading Miscue Detection & WCPM Scoring
    report = assess_reading(
        target_text=args.target,
        hypothesis_text=asr_res.text,
        audio_duration_sec=qc.duration_sec,
        word_alignments=alignments,
        hesitation_threshold_sec=args.hesitation_sec,
    )

    print("\n=== Oral Reading Fluency Report ===")
    print(f"Reading Accuracy : {report.reading_accuracy:.1%} ({report.words_correct}/{report.total_target_words})")
    print(f"WCPM             : {report.wcpm:.1f}")
    print(f"Reading Level    : {report.reading_level}")
    print(f"Miscue Breakdown : {report.miscue_counts}")

    if args.output_json:
        args.output_json.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
