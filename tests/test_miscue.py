import pytest

from indic_orf.alignment.ctc_aligner import WordAlignment
from indic_orf.assessment.miscue import assess_reading


def test_clean_fluent_hindi_reading():
    report = assess_reading(
        target_text="राम स्कूल जाता है।",
        hypothesis_text="राम स्कूल जाता है",
        audio_duration_sec=3.0,  # 4 words in 3s = 80 WCPM
    )
    assert report.words_correct == 4
    assert report.reading_accuracy == pytest.approx(1.0)
    assert report.wcpm == pytest.approx(80.0)
    assert report.reading_level == "PROFICIENT"
    assert all(v == 0 for v in report.miscue_counts.values())


def test_self_correction_and_partial_word_hindi():
    # "किता किताब" -> self-correction on word 2; "पढ़" -> partial word without recovery on word 3
    report = assess_reading(
        target_text="राम किताब पढ़ता है",
        hypothesis_text="राम किता किताब पढ़ है",
        audio_duration_sec=6.0,
    )
    assert report.miscue_counts["SELF_CORRECTION"] == 1
    assert report.miscue_counts["PARTIAL_WORD"] == 1
    assert report.miscue_counts["SUBSTITUTION"] == 0
    # 3 of 4 target words correct ("राम", self-corrected "किताब", "है")
    assert report.words_correct == 3
    assert report.reading_accuracy == pytest.approx(0.75)


def test_repetition_omission_substitution_and_insertion():
    # "राम राम" -> repetition; "आज" -> insertion; "फल" vs "घर" -> substitution; "है" -> omission
    report = assess_reading(
        target_text="राम घर जाता है",
        hypothesis_text="राम राम आज फल जाता",
        audio_duration_sec=10.0,
    )
    assert report.miscue_counts["REPETITION"] == 1
    assert report.miscue_counts["INSERTION"] == 1
    assert report.miscue_counts["SUBSTITUTION"] == 1
    assert report.miscue_counts["OMISSION"] == 1
    assert report.words_correct == 2
    assert report.reading_accuracy == pytest.approx(0.50)


def test_hesitation_detected_from_forced_alignment_pauses():
    mock_alignments = [
        WordAlignment("the", 0.1, 0.3, pause_before_sec=0.0, gop_score=-0.1, min_token_gop=-0.2, confidence=0.90, tokens=[]),
        WordAlignment("little", 2.1, 2.5, pause_before_sec=1.8, gop_score=-0.2, min_token_gop=-0.3, confidence=0.82, tokens=[]),
        WordAlignment("cat", 2.7, 3.0, pause_before_sec=0.2, gop_score=-0.1, min_token_gop=-0.1, confidence=0.90, tokens=[]),
    ]
    report = assess_reading(
        target_text="The little cat",
        hypothesis_text="the little cat",
        audio_duration_sec=3.5,
        word_alignments=mock_alignments,
        hesitation_threshold_sec=1.5,
    )
    assert report.miscue_counts["HESITATION"] == 1
    hes_events = [e for e in report.events if e.event_type == "HESITATION"]
    assert hes_events[0].target_word == "little"
    assert hes_events[0].pause_before_sec == pytest.approx(1.8)
