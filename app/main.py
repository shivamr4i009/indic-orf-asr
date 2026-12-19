from __future__ import annotations

import os
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from indic_orf.assessment.miscue import assess_reading
from indic_orf.audio.preprocess import evaluate_audio_qc

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_ASR_MODEL = "whisper-large-v3-turbo"

app = FastAPI(
    title="Indic ORF ASR — Hybrid Web App",
    description="Vercel FastAPI Oral Reading Fluency & Miscue Engine with Groq ASR",
    version="0.2.0",
)


class AssessRequest(BaseModel):
    target_text: str = Field(..., min_length=1)
    hypothesis_text: str = Field(..., min_length=0)
    audio_duration_sec: float = Field(..., gt=0.0)


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "groq_configured": str(bool(os.getenv("GROQ_API_KEY", "").strip())),
    }


@app.post("/api/assess")
def api_assess(payload: AssessRequest) -> dict:
    report = assess_reading(
        target_text=payload.target_text,
        hypothesis_text=payload.hypothesis_text,
        audio_duration_sec=payload.audio_duration_sec,
    )
    return asdict(report)


@app.post("/api/full-orf")
async def api_full_orf(
    file: UploadFile = File(...),
    target_text: str = Form(...),
    language: str = Form("hi"),
) -> dict:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY environment variable is not set.",
        )

    suffix = Path(file.filename or "clip.wav").suffix.lower()
    if suffix not in {".wav", ".flac", ".ogg"}:
        raise HTTPException(
            status_code=400,
            detail="Please upload a .wav, .flac, or .ogg audio file.",
        )

    content = await file.read()
    if len(content) > 4 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Audio exceeds Vercel's 4 MB upload limit.",
        )

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        # 1. Run local Field Audio QC (sample rate, clipping, SNR, speech ratio)
        _, qc = evaluate_audio_qc(tmp_path)

        # 2. Run remote ASR via Groq free API
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                GROQ_STT_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                data={
                    "model": GROQ_ASR_MODEL,
                    "language": language,
                    "response_format": "json",
                },
                files={"file": (file.filename or f"clip{suffix}", content)},
            )
        elapsed = round(time.perf_counter() - t0, 3)

        if resp.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"Groq ASR returned {resp.status_code}: {resp.text}",
            )

        hyp_text = resp.json().get("text", "").strip()

        # 3. Run local Reading Miscue Classifier & WCPM Scorer
        report = assess_reading(
            target_text=target_text,
            hypothesis_text=hyp_text,
            audio_duration_sec=qc.duration_sec,
        )

        return {
            "qc": asdict(qc),
            "asr": {
                "provider": "groq",
                "model_name": GROQ_ASR_MODEL,
                "language": language,
                "text": hyp_text,
                "inference_time_sec": elapsed,
                "rtf": round(elapsed / max(qc.duration_sec, 1e-6), 4),
            },
            "report": asdict(report),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"ORF pipeline failed: {exc}") from exc
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Indic ORF ASR — Multilingual Reading Assessment</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 880px; margin: 2rem auto; padding: 0 1rem; color: #111827; background: #f9fafb; }
    .card { background: #fff; border: 1px solid #e5e7eb; border-radius: 12px; padding: 1.25rem; margin-bottom: 1.25rem; }
    label { display: block; font-weight: 600; margin: 0.75rem 0 0.25rem; }
    textarea, input, select { width: 100%; box-sizing: border-box; padding: 0.6rem; border: 1px solid #d1d5db; border-radius: 8px; font-size: 1rem; }
    button { margin-top: 0.9rem; padding: 0.65rem 1.2rem; border: none; border-radius: 8px; background: #2563eb; color: #fff; font-weight: 600; cursor: pointer; }
    button:disabled { background: #93c5fd; cursor: wait; }
    pre { background: #111827; color: #f3f4f6; padding: 1rem; border-radius: 8px; overflow-x: auto; font-size: 0.85rem; }
    .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.75rem; margin-top: 1rem; }
    .metric { background: #eff6ff; padding: 0.75rem; border-radius: 8px; }
    .metric strong { display: block; font-size: 1.2rem; color: #1d4ed8; }
    .note { font-size: 0.9rem; color: #4b5563; }
  </style>
</head>
<body>
  <h1>Indic ORF ASR — Multilingual Reading Assessment</h1>
  <p class="note">
    Live hybrid demo: Field Audio QC &amp; 7-Category Miscue/WCPM Engine on Vercel + Whisper-v3-Turbo ASR via Groq.
    For local/GPU error-preserving CTC forced alignment &amp; GOP scoring, see the
    <a href="https://github.com/shivamr4i009/indic-orf-asr">GitHub repo</a> · <a href="/docs">API Docs</a>
  </p>

  <div class="card">
    <h2>1. Audio Upload — End-to-End ORF Assessment</h2>
    <label>Target Reading Passage</label>
    <textarea id="target" rows="2">राम किताब पढ़ता है</textarea>

    <label>Language</label>
    <select id="lang">
      <option value="hi">Hindi (hi)</option>
      <option value="en">English (en)</option>
      <option value="mr">Marathi (mr)</option>
      <option value="ta">Tamil (ta)</option>
      <option value="bn">Bengali (bn)</option>
      <option value="gu">Gujarati (gu)</option>
    </select>

    <label>Upload Audio Clip (.wav / .flac / .ogg, under 4 MB)</label>
    <input id="audioFile" type="file" accept=".wav,.flac,.ogg" />

    <button id="runBtn" onclick="runFullORF()">Run Audio QC + ASR + Miscue Assessment</button>

    <div id="metrics" class="metrics"></div>
    <pre id="result">Upload a .wav/.flac clip and click the button above.</pre>
  </div>

  <div class="card">
    <h2>2. Instant Text Miscue Sandbox (No Audio Needed)</h2>
    <label>Spoken / ASR Transcript</label>
    <textarea id="hyp" rows="2">राम किता किताब पढ़ है</textarea>
    <label>Duration (seconds)</label>
    <input id="dur" type="number" step="0.5" value="6.0" min="0.5" />
    <button onclick="runTextAssess()">Score Miscues &amp; WCPM</button>
    <pre id="text-result">Click "Score Miscues &amp; WCPM" to test self-corrections, partial words, repetitions, and omissions.</pre>
  </div>

  <script>
    async function runFullORF() {
      const fileInput = document.getElementById("audioFile");
      if (!fileInput.files.length) { alert("Select a .wav, .flac, or .ogg file first."); return; }

      const btn = document.getElementById("runBtn");
      const out = document.getElementById("result");
      btn.disabled = true;
      btn.textContent = "Running Audio QC + ASR...";

      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      fd.append("target_text", document.getElementById("target").value);
      fd.append("language", document.getElementById("lang").value);

      try {
        const res = await fetch("/api/full-orf", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) { out.textContent = JSON.stringify(data, null, 2); return; }
        const rep = data.report;
        document.getElementById("metrics").innerHTML = `
          <div class="metric">Transcript<strong>${data.asr.text || "(empty)"}</strong></div>
          <div class="metric">Accuracy<strong>${(rep.reading_accuracy * 100).toFixed(1)}%</strong></div>
          <div class="metric">WCPM<strong>${rep.wcpm}</strong></div>
          <div class="metric">Audio QC<strong>${data.qc.passed ? "PASS" : "FLAGGED"} (${data.qc.estimated_snr_db} dB)</strong></div>
        `;
        out.textContent = JSON.stringify(data, null, 2);
      } catch (err) {
        out.textContent = "Error: " + err;
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Audio QC + ASR + Miscue Assessment";
      }
    }

    async function runTextAssess() {
      const res = await fetch("/api/assess", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_text: document.getElementById("target").value,
          hypothesis_text: document.getElementById("hyp").value,
          audio_duration_sec: parseFloat(document.getElementById("dur").value)
        })
      });
      document.getElementById("text-result").textContent = JSON.stringify(await res.json(), null, 2);
    }
  </script>
</body>
</html>"""
