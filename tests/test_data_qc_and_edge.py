import numpy as np
import pytest
import torch
import torch.nn as nn

from indic_orf.data_qc.iaa import (
    cohens_kappa,
    intraclass_correlation_icc2_1,
    parse_annotation_tags,
)
from indic_orf.edge.benchmark import (
    benchmark_dynamic_int8,
    estimate_store_and_forward_bandwidth,
    format_edge_pareto_table,
)


def test_annotation_tag_parser_strips_contamination_and_counts_tags():
    raw = (
        "राम [HESITATION] [PARTIAL] किता [SELF_CORR] किताब "
        "[BG_SPEECH]चुप रहो[/BG_SPEECH] पढ़ता है"
    )
    parsed = parse_annotation_tags(raw)
    assert parsed.clean_child_text == "राम किता किताब पढ़ता है"
    assert parsed.tag_counts["HESITATION"] == 1
    assert parsed.tag_counts["PARTIAL"] == 1
    assert parsed.tag_counts["SELF_CORR"] == 1
    assert parsed.tag_counts["BG_SPEECH"] == 1
    assert parsed.has_contamination is True


def test_cohens_kappa_perfect_and_partial_agreement():
    a = ["CORRECT", "SUBSTITUTION", "OMISSION", "CORRECT", "HESITATION"]
    assert cohens_kappa(a, a) == pytest.approx(1.0)

    b = ["CORRECT", "SUBSTITUTION", "CORRECT", "CORRECT", "HESITATION"]
    kappa = cohens_kappa(a, b)
    assert 0.5 < kappa < 1.0


def test_icc2_1_penalizes_systematic_wcpm_bias():
    human = np.array([20.0, 40.0, 60.0, 80.0])
    exact = np.column_stack([human, human])
    assert intraclass_correlation_icc2_1(exact) == pytest.approx(1.0)

    # Constant +15 WCPM bias has Pearson r = 1.0, but ICC(2,1) catches the bias
    biased = np.column_stack([human, human + 15.0])
    icc_biased = intraclass_correlation_icc2_1(biased)
    assert 0.70 < icc_biased < 0.90


def test_store_and_forward_bandwidth_savings():
    est = estimate_store_and_forward_bandwidth(duration_sec=60.0, speech_activity_ratio=0.5)
    # 60s of 16kHz 16-bit mono PCM = 1875 KB; VAD(50%) + 16kbps Opus = ~58.6 KB (~32x smaller)
    assert est.raw_wav_kb == pytest.approx(1875.0)
    assert est.vad_opus_kb < 70.0
    assert est.reduction_factor > 25.0


def test_dynamic_int8_quantization_shrinks_model_with_high_fidelity():
    torch.manual_seed(0)
    toy_encoder_block = nn.Sequential(
        nn.Linear(256, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
    )
    sample = torch.randn(4, 50, 256)

    rows = benchmark_dynamic_int8(toy_encoder_block, sample, warmup_runs=1, timed_runs=5)
    assert len(rows) == 2
    fp32, int8 = rows[0], rows[1]

    assert int8.size_mb < fp32.size_mb * 0.6
    assert int8.cosine_similarity > 0.98

    table = format_edge_pareto_table(rows)
    assert "| FP32 |" in table
    assert "| Dynamic-INT8 |" in table
