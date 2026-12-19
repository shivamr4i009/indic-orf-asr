# Edge Deployment & Low-Bandwidth Benchmarks

## 1. CPU Quantization Trade-Off (FP32 vs. Dynamic INT8)
Measured locally on CPU over a representative 512-dim acoustic encoder FFN block (5s utterance):

| Precision Variant | Size (MB) | Mean Latency (ms) | Speedup vs FP32 | Max Output Diff | Cosine Sim |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 8.012 | 2.439 | 1.00x | 0.00000 | 1.00000 |
| Dynamic-INT8 | 2.013 | 0.849 | 2.87x | 0.02279 | 0.99964 |

## 2. Store-and-Forward Rural Bandwidth Estimates
Comparing 16 kHz 16-bit PCM WAV uploads against 16 kbps Opus and on-device VAD silence trimming:

| Assessment Clip | Speech Activity | Raw WAV (KB) | Opus 16kbps (KB) | VAD + Opus (KB) | Payload Reduction |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 30s Passage | 55% | 937.5 | 58.6 | 32.2 | **29.1x** |
| 60s Passage | 60% | 1875.0 | 117.2 | 70.3 | **26.7x** |

## Recommended Rural Deployment Pattern
- **Primary (Store-and-Forward):** Run on-device Audio QC + VAD trimming + 16 kbps Opus compression (cutting a 60s reading clip from ~1.8 MB down to ~70 KB) and queue for server-side CTC+alignment scoring.
- **Fully Offline Mode:** Deploy Dynamic INT8 / ONNX-quantized CTC encoder on-device for instant in-classroom feedback without internet connectivity.
