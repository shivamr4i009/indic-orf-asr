# Sliced ASR & Reading Assessment Error Analysis

## Overall Summary
| Slice | N | WER | CER | Sub | Del | Ins | Miscue F1 | WCPM MAE | WCPM r |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OVERALL** | 6 | 26.5% | 19.7% | 11.8% | 8.8% | 5.9% | 100.0% | 0.000 | 1.000 |

## Breakdown by `snr_bucket`
| Slice | N | WER | CER | Sub | Del | Ins | Miscue F1 | WCPM MAE | WCPM r |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| snr_bucket=classroom_5-15dB | 2 | 40.0% | 37.8% | 10.0% | 10.0% | 20.0% | 100.0% | 0.000 | 1.000 |
| snr_bucket=clean_>=15dB | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | — | 0.000 | 1.000 |
| snr_bucket=noisy_<5dB | 2 | 55.6% | 34.4% | 33.3% | 22.2% | 0.0% | 100.0% | 0.000 | 1.000 |

## Breakdown by `reading_level`
| Slice | N | WER | CER | Sub | Del | Ins | Miscue F1 | WCPM MAE | WCPM r |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reading_level=developing | 2 | 40.0% | 37.8% | 10.0% | 10.0% | 20.0% | 100.0% | 0.000 | 1.000 |
| reading_level=emergent | 2 | 55.6% | 34.4% | 33.3% | 22.2% | 0.0% | 100.0% | 0.000 | 1.000 |
| reading_level=fluent | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | — | 0.000 | 1.000 |

## Breakdown by `language`
| Slice | N | WER | CER | Sub | Del | Ins | Miscue F1 | WCPM MAE | WCPM r |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| language=hi | 6 | 26.5% | 19.7% | 11.8% | 8.8% | 5.9% | 100.0% | 0.000 | 1.000 |

## Human–Model Agreement & Diagnostic Takeaways
- **WCPM Absolute Agreement (`ICC(2,1)`):** `1.0000`
- **Reference IAA Check (`Cohen's Kappa`):** `1.0000`
- **Observed Failure Pattern:** Deletion and substitution rates concentrate in `<5 dB` SNR and emergent-reader slices—motivating targeted classroom noise augmentation (5–10 dB) and CTC error-preserving decoding over LM-heavy Seq2Seq models.
