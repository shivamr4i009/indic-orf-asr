from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from indic_orf.alignment.ctc_aligner import force_align_ctc
from indic_orf.assessment.miscue import assess_reading
from indic_orf.audio.preprocess import evaluate_audio_qc
from indic_orf.models.ctc_mms import MMSCTCModel


_MODEL_CACHE: dict[str, MMSCTCModel] = {}


def _get_model(lang: str) -> MMSCTCModel:
    if lang not in _MODEL_CACHE:
        _MODEL_CACHE[lang] = MMSCTCModel(default_lang=lang)
    return _MODEL_CACHE[lang]


def run_assessment_ui(audio_path: str, target_text: str, language: str, hesitation_sec: float):
    if not audio_path or not target_text.strip():
        return "Please upload/record audio and provide a target passage.", "", "{}"

    waveform, qc = evaluate_audio_qc(Path(audio_path))
    model = _get_model(language)
    asr_res = model.transcribe(waveform, language=language)

    assert asr_res.log_probs is not None and asr_res.vocab is not None and asr_res.blank_id is not None
    alignments = force_align_ctc(
        log_probs=asr_res.log_probs,
        target_text=target_text,
        vocab=asr_res.vocab,
        blank_id=asr_res.blank_id,
        frame_duration_sec=asr_res.frame_duration_sec or 0.02,
    )
    report = assess_reading(
        target_text=target_text,
        hypothesis_text=asr_res.text,
        audio_duration_sec=qc.duration_sec,
        word_alignments=alignments,
        hesitation_threshold_sec=hesitation_sec,
    )

    summary = (
        f"**Audio QC:** passed={qc.passed} | SNR={qc.estimated_snr_db} dB | flags={qc.flags}\n\n"
        f"**ASR Hypothesis (CTC):** `{asr_res.text}` *(RTF={asr_res.rtf:.3f})*\n\n"
        f"**Reading Accuracy:** {report.reading_accuracy:.1%} ({report.words_correct}/{report.total_target_words}) | "
        f"**WCPM:** {report.wcpm:.1f} | **Level:** `{report.reading_level}`\n\n"
        f"**Miscue Counts:** `{report.miscue_counts}`"
    )
    return summary, asr_res.text, json.dumps(asdict(report), ensure_ascii=False, indent=2)


def main() -> None:
    import gradio as gr

    with gr.Blocks(title="Indic ORF ASR — Oral Reading Fluency Engine") as demo:
        gr.Markdown("# Indic ORF ASR: Multilingual Oral Reading Fluency & Miscue Detector")
        with gr.Row():
            audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Child Reading Audio")
            with gr.Column():
                target_in = gr.Textbox(
                    label="Target Reading Passage",
                    value="राम किताब पढ़ता है",
                )
                lang_in = gr.Dropdown(["hi", "en", "mr", "ta", "bn", "gu"], value="hi", label="Language")
                hes_in = gr.Slider(0.5, 3.0, value=1.5, step=0.1, label="Hesitation Threshold (sec)")
                run_btn = gr.Button("Assess Reading", variant="primary")

        summary_out = gr.Markdown(label="Assessment Summary")
        hyp_out = gr.Textbox(label="Raw CTC Transcript")
        json_out = gr.Code(language="json", label="Detailed Word/Miscue JSON")

        run_btn.click(
            fn=run_assessment_ui,
            inputs=[audio_in, target_in, lang_in, hes_in],
            outputs=[summary_out, hyp_out, json_out],
        )

    demo.launch()


if __name__ == "__main__":
    main()
