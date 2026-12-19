from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from indic_orf.alignment.ctc_aligner import normalize_target_words


@dataclass
class EditCounts:
    """Word- or character-level edit breakdown."""
    ref_len: int
    hits: int
    substitutions: int
    deletions: int
    insertions: int

    @property
    def error_rate(self) -> float:
        errors = self.substitutions + self.deletions + self.insertions
        if self.ref_len == 0:
            return 0.0 if errors == 0 else 1.0
        return errors / float(self.ref_len)


@dataclass
class EvalSample:
    """Single evaluated utterance with optional ground-truth miscues, WCPM, and slice metadata."""
    sample_id: str
    reference: str
    hypothesis: str
    human_wcpm: float | None = None
    model_wcpm: float | None = None
    # Non-CORRECT miscue events represented as (target_word_index, miscue_type)
    gold_miscues: list[tuple[int | None, str]] = field(default_factory=list)
    pred_miscues: list[tuple[int | None, str]] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class SliceMetrics:
    """Aggregated ASR and reading-assessment metrics for one data slice."""
    slice_name: str
    num_samples: int
    wer: float
    cer: float
    sub_rate: float
    del_rate: float
    ins_rate: float
    miscue_precision: float | None = None
    miscue_recall: float | None = None
    miscue_f1: float | None = None
    wcpm_mae: float | None = None
    wcpm_rmse: float | None = None
    wcpm_pearson_r: float | None = None


def compute_edit_counts(ref_seq: list[str], hyp_seq: list[str]) -> EditCounts:
    """Compute exact (hits, substitutions, deletions, insertions) via Levenshtein DP."""
    m, n = len(ref_seq), len(hyp_seq)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    back = [[""] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = i
        back[i][0] = "D"
    for j in range(1, n + 1):
        dp[0][j] = j
        back[0][j] = "I"

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_seq[i - 1] == hyp_seq[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                back[i][j] = "H"
            else:
                sub = dp[i - 1][j - 1] + 1
                dele = dp[i - 1][j] + 1
                ins = dp[i][j - 1] + 1
                best = min(sub, dele, ins)
                dp[i][j] = best
                if best == sub:
                    back[i][j] = "S"
                elif best == dele:
                    back[i][j] = "D"
                else:
                    back[i][j] = "I"

    hits = subs = dels = ins = 0
    i, j = m, n
    while i > 0 or j > 0:
        op = back[i][j]
        if op == "H":
            hits += 1
            i -= 1
            j -= 1
        elif op == "S":
            subs += 1
            i -= 1
            j -= 1
        elif op == "D":
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1

    return EditCounts(ref_len=m, hits=hits, substitutions=subs, deletions=dels, insertions=ins)


def compute_wer_cer(reference: str, hypothesis: str) -> tuple[EditCounts, EditCounts]:
    """Compute word-level and character-level edit counts after Indic NFC normalization."""
    ref_words = normalize_target_words(reference)
    hyp_words = normalize_target_words(hypothesis)
    word_counts = compute_edit_counts(ref_words, hyp_words)

    # Character-level comparison preserves single inter-word spaces
    ref_chars = list(" ".join(ref_words))
    hyp_chars = list(" ".join(hyp_words))
    char_counts = compute_edit_counts(ref_chars, hyp_chars)
    return word_counts, char_counts


def compute_miscue_prf(
    gold_events: list[tuple[int | None, str]],
    pred_events: list[tuple[int | None, str]],
) -> dict[str, float]:
    """
    Compute micro Precision, Recall, and F1 over reading miscue events using
    multiset matching on (target_index, miscue_type).
    """
    gold_c = Counter(gold_events)
    pred_c = Counter(pred_events)

    tp = sum((gold_c & pred_c).values())
    fp = sum((pred_c - gold_c).values())
    fn = sum((gold_c - pred_c).values())

    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_wcpm_agreement(
    human_wcpm: list[float],
    model_wcpm: list[float],
) -> dict[str, float]:
    """Compute human-vs-model WCPM agreement: MAE, RMSE, Bias, and Pearson r."""
    if len(human_wcpm) != len(model_wcpm) or len(human_wcpm) == 0:
        raise ValueError("human_wcpm and model_wcpm must be non-empty lists of equal length.")

    h = np.asarray(human_wcpm, dtype=np.float64)
    m = np.asarray(model_wcpm, dtype=np.float64)
    diff = m - h

    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    bias = float(np.mean(diff))

    if len(h) < 2 or np.std(h) < 1e-12 or np.std(m) < 1e-12:
        pearson_r = 0.0
    else:
        pearson_r = float(np.corrcoef(h, m)[0, 1])

    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "bias": round(bias, 3),
        "pearson_r": round(pearson_r, 4),
    }


def evaluate_slice(samples: list[EvalSample], slice_name: str = "ALL") -> SliceMetrics:
    """Aggregate corpus-level WER, CER, I/D/S rates, miscue F1, and WCPM agreement."""
    total_w_ref = total_w_sub = total_w_del = total_w_ins = 0
    total_c_ref = total_c_err = 0

    all_gold_miscues: list[tuple[int | None, str]] = []
    all_pred_miscues: list[tuple[int | None, str]] = []
    has_miscue_labels = False

    human_wcpms: list[float] = []
    model_wcpms: list[float] = []

    for s in samples:
        wc, cc = compute_wer_cer(s.reference, s.hypothesis)
        total_w_ref += wc.ref_len
        total_w_sub += wc.substitutions
        total_w_del += wc.deletions
        total_w_ins += wc.insertions

        total_c_ref += cc.ref_len
        total_c_err += cc.substitutions + cc.deletions + cc.insertions

        if s.gold_miscues or s.pred_miscues:
            has_miscue_labels = True
            # Prefix with sample_id so events from distinct utterances never collide
            all_gold_miscues.extend((f"{s.sample_id}:{idx}", tag) for idx, tag in s.gold_miscues)
            all_pred_miscues.extend((f"{s.sample_id}:{idx}", tag) for idx, tag in s.pred_miscues)

        if s.human_wcpm is not None and s.model_wcpm is not None:
            human_wcpms.append(s.human_wcpm)
            model_wcpms.append(s.model_wcpm)

    w_denom = float(max(total_w_ref, 1))
    c_denom = float(max(total_c_ref, 1))

    wer = (total_w_sub + total_w_del + total_w_ins) / w_denom if total_w_ref > 0 else 0.0
    cer = total_c_err / c_denom if total_c_ref > 0 else 0.0

    m_prec = m_rec = m_f1 = None
    if has_miscue_labels:
        prf = compute_miscue_prf(all_gold_miscues, all_pred_miscues)
        m_prec, m_rec, m_f1 = prf["precision"], prf["recall"], prf["f1"]

    w_mae = w_rmse = w_r = None
    if human_wcpms:
        agr = compute_wcpm_agreement(human_wcpms, model_wcpms)
        w_mae, w_rmse, w_r = agr["mae"], agr["rmse"], agr["pearson_r"]

    return SliceMetrics(
        slice_name=slice_name,
        num_samples=len(samples),
        wer=round(wer, 4),
        cer=round(cer, 4),
        sub_rate=round(total_w_sub / w_denom, 4) if total_w_ref > 0 else 0.0,
        del_rate=round(total_w_del / w_denom, 4) if total_w_ref > 0 else 0.0,
        ins_rate=round(total_w_ins / w_denom, 4) if total_w_ref > 0 else 0.0,
        miscue_precision=m_prec,
        miscue_recall=m_rec,
        miscue_f1=m_f1,
        wcpm_mae=w_mae,
        wcpm_rmse=w_rmse,
        wcpm_pearson_r=w_r,
    )


def evaluate_by_slice(
    samples: list[EvalSample],
    slice_key: str,
) -> dict[str, SliceMetrics]:
    """Group samples by `metadata[slice_key]` and compute metrics per slice."""
    buckets: dict[str, list[EvalSample]] = defaultdict(list)
    for s in samples:
        bucket_val = s.metadata.get(slice_key, "UNKNOWN")
        buckets[bucket_val].append(s)

    return {
        val: evaluate_slice(bucket_samples, slice_name=f"{slice_key}={val}")
        for val, bucket_samples in sorted(buckets.items())
    }


def format_sliced_markdown_report(
    samples: list[EvalSample],
    slice_keys: list[str],
) -> str:
    """Render a clean Markdown error-analysis report across overall and sliced metrics."""
    overall = evaluate_slice(samples, slice_name="OVERALL")

    def _fmt(val: float | None, pct: bool = False) -> str:
        if val is None:
            return "—"
        return f"{val:.1%}" if pct else f"{val:.3f}"

    lines = [
        "# Sliced ASR & Reading Assessment Error Analysis",
        "",
        "## Overall Summary",
        "| Slice | N | WER | CER | Sub | Del | Ins | Miscue F1 | WCPM MAE | WCPM r |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| **{overall.slice_name}** | {overall.num_samples} | "
            f"{_fmt(overall.wer, True)} | {_fmt(overall.cer, True)} | "
            f"{_fmt(overall.sub_rate, True)} | {_fmt(overall.del_rate, True)} | "
            f"{_fmt(overall.ins_rate, True)} | {_fmt(overall.miscue_f1, True)} | "
            f"{_fmt(overall.wcpm_mae)} | {_fmt(overall.wcpm_pearson_r)} |"
        ),
    ]

    for key in slice_keys:
        sliced = evaluate_by_slice(samples, key)
        lines.extend(
            [
                "",
                f"## Breakdown by `{key}`",
                "| Slice | N | WER | CER | Sub | Del | Ins | Miscue F1 | WCPM MAE | WCPM r |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for m in sliced.values():
            lines.append(
                f"| {m.slice_name} | {m.num_samples} | "
                f"{_fmt(m.wer, True)} | {_fmt(m.cer, True)} | "
                f"{_fmt(m.sub_rate, True)} | {_fmt(m.del_rate, True)} | "
                f"{_fmt(m.ins_rate, True)} | {_fmt(m.miscue_f1, True)} | "
                f"{_fmt(m.wcpm_mae)} | {_fmt(m.wcpm_pearson_r)} |"
            )

    return "\n".join(lines) + "\n"
