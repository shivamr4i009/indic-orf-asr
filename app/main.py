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

from indic_orf.alignment.ctc_aligner import WordAlignment, normalize_target_words
from indic_orf.assessment.miscue import assess_reading
from indic_orf.audio.preprocess import evaluate_audio_qc

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_ASR_MODEL = "whisper-large-v3-turbo"

app = FastAPI(
    title="Indic ORF ASR — Live Reading Assessment",
    description="Live microphone Oral Reading Fluency (ORF) & Miscue Detection Engine",
    version="0.3.0",
)


class AssessRequest(BaseModel):
    target_text: str = Field(..., min_length=1)
    hypothesis_text: str = Field(..., min_length=0)
    audio_duration_sec: float = Field(..., gt=0.0)


def _build_alignments_from_word_timestamps(
    target_text: str,
    spoken_words: list[dict],
) -> list[WordAlignment]:
    """
    Map Groq word-level timestamps onto target passage words so assess_reading()
    can detect real inter-word HESITATION pauses during live reading.
    """
    ref_words = normalize_target_words(target_text)
    if not ref_words or not spoken_words:
        return []

    alignments: list[WordAlignment] = []
    spoken_ptr = 0
    prev_end: float | None = None

    for ref_w in ref_words:
        # Look ahead up to 3 spoken words to tolerate repetitions or false starts
        found_idx: int | None = None
        for probe in range(spoken_ptr, min(spoken_ptr + 4, len(spoken_words))):
            raw_w = str(spoken_words[probe].get("word", ""))
            norm_list = normalize_target_words(raw_w)
            norm_w = norm_list[0] if norm_list else ""
            if norm_w == ref_w:
                found_idx = probe
                break

        if found_idx is None:
            continue

        item = spoken_words[found_idx]
        start_s = float(item.get("start", 0.0))
        end_s = float(item.get("end", start_s))
        pause_before = max(0.0, round(start_s - prev_end, 3)) if prev_end is not None else 0.0

        alignments.append(
            WordAlignment(
                word=ref_w,
                start_sec=round(start_s, 3),
                end_sec=round(end_s, 3),
                pause_before_sec=pause_before,
                gop_score=0.0,
                min_token_gop=0.0,
                confidence=1.0,
                tokens=[],
            )
        )
        prev_end = end_s
        spoken_ptr = found_idx + 1

    return alignments


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "groq_configured": str(bool(os.getenv("GROQ_API_KEY", "").strip())),
        "mode": "live-mic",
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
    hesitation_sec: float = Form(1.5),
) -> dict:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY environment variable is not set on Vercel.",
        )

    suffix = Path(file.filename or "live.wav").suffix.lower() or ".wav"
    if suffix not in {".wav", ".flac", ".ogg"}:
        raise HTTPException(
            status_code=400,
            detail="Audio must be .wav, .flac, or .ogg.",
        )

    content = await file.read()
    if len(content) > 4 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Audio exceeds Vercel's 4 MB payload limit (keep live clips under ~2 min).",
        )

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        # 1. Field Audio QC (sample rate, clipping, SNR, speech activity)
        _, qc = evaluate_audio_qc(tmp_path)

        # 2. Remote ASR via Groq with word-level timestamps for hesitation detection
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                GROQ_STT_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                data=[
                    ("model", GROQ_ASR_MODEL),
                    ("language", language),
                    ("temperature", "0"),
                    ("response_format", "verbose_json"),
                    ("timestamp_granularities[]", "word"),
                ],
                files={"file": (file.filename or f"live{suffix}", content)},
            )
        elapsed = round(time.perf_counter() - t0, 3)

        if resp.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"Groq ASR returned {resp.status_code}: {resp.text}",
            )

        groq_data = resp.json()
        hyp_text = str(groq_data.get("text", "")).strip()
        spoken_words = groq_data.get("words") or []
        word_alignments = _build_alignments_from_word_timestamps(target_text, spoken_words)

        # 3. Reading Miscue Classifier & WCPM Scorer
        report = assess_reading(
            target_text=target_text,
            hypothesis_text=hyp_text,
            audio_duration_sec=qc.duration_sec,
            word_alignments=word_alignments,
            hesitation_threshold_sec=float(hesitation_sec),
        )

        return {
            "qc": asdict(qc),
            "asr": {
                "provider": "groq",
                "model_name": GROQ_ASR_MODEL,
                "language": language,
                "text": hyp_text,
                "word_timestamps": spoken_words,
                "inference_time_sec": elapsed,
                "rtf": round(elapsed / max(qc.duration_sec, 1e-6), 4),
            },
            "report": asdict(report),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Live ORF pipeline failed: {exc}") from exc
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
  <title>Indic ORF ASR — Live Reading Assessment</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 900px; margin: 1.5rem auto; padding: 0 1rem; color: #111827; background: #f8fafc; }
    .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 1.25rem 1.5rem; margin-bottom: 1.25rem; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }
    h1 { margin: 0 0 0.35rem; font-size: 1.65rem; }
    .subtitle { color: #475569; margin: 0 0 1.25rem; font-size: 0.95rem; }
    .row { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 0.75rem; margin-bottom: 0.75rem; }
    label { display: block; font-weight: 600; font-size: 0.85rem; color: #334155; margin-bottom: 0.3rem; }
    textarea, select, input[type="number"] { width: 100%; padding: 0.6rem 0.75rem; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 1rem; background: #fff; }
    .passage-box { font-size: 1.45rem; line-height: 2.1; padding: 1rem; background: #f1f5f9; border-radius: 10px; margin: 0.75rem 0; }
    .word-chip { display: inline-block; padding: 0.12rem 0.45rem; margin: 0.15rem; border-radius: 6px; transition: background 0.15s; }
    .word-chip.spoken-live { background: #dbeafe; color: #1e40af; }
    .word-chip.CORRECT { background: #dcfce7; color: #166534; }
    .word-chip.SELF_CORRECTION, .word-chip.HESITATION { background: #fef9c3; color: #854d0e; }
    .word-chip.SUBSTITUTION, .word-chip.OMISSION, .word-chip.PARTIAL_WORD { background: #fee2e2; color: #991b1b; }
    .word-chip.REPETITION, .word-chip.INSERTION { background: #f3e8ff; color: #6b21a8; }
    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.75rem; margin-top: 0.9rem; }
    button { padding: 0.75rem 1.35rem; border: none; border-radius: 10px; font-size: 1rem; font-weight: 600; cursor: pointer; }
    #startBtn { background: #dc2626; color: #fff; }
    #stopBtn { background: #0f172a; color: #fff; display: none; }
    button:disabled { opacity: 0.55; cursor: wait; }
    .pill { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.35rem 0.75rem; border-radius: 999px; font-size: 0.85rem; font-weight: 600; background: #e2e8f0; color: #334155; }
    .pill.live { background: #fee2e2; color: #b91c1c; }
    .dot { width: 9px; height: 9px; border-radius: 50%; background: currentColor; }
    canvas { width: 100%; height: 64px; background: #0f172a; border-radius: 10px; margin-top: 0.75rem; display: block; }
    .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 0.75rem; margin: 1rem 0; }
    .metric { background: #eff6ff; padding: 0.75rem; border-radius: 10px; }
    .metric span { font-size: 0.78rem; color: #475569; text-transform: uppercase; letter-spacing: 0.03em; }
    .metric strong { display: block; font-size: 1.3rem; color: #1d4ed8; margin-top: 0.15rem; }
    .legend { display: flex; flex-wrap: wrap; gap: 0.5rem; font-size: 0.8rem; margin-top: 0.5rem; }
    pre { background: #0f172a; color: #e2e8f0; padding: 1rem; border-radius: 10px; overflow-x: auto; font-size: 0.82rem; max-height: 360px; }
    .checkbox-label { display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.9rem; font-weight: 500; cursor: pointer; }
    audio { width: 100%; margin-top: 0.75rem; display: none; }
  </style>
</head>
<body>
  <h1>Indic ORF ASR — Live Reading Assessment</h1>
  <p class="subtitle">
    Read aloud directly into your microphone. Captures lossless 16 kHz audio in-browser, detects reading miscues &amp; hesitation pauses, and runs Field Audio QC.
    · <a href="https://github.com/shivamr4i009/indic-orf-asr">GitHub</a> · <a href="/docs">API Docs</a>
  </p>

  <div class="card">
    <div class="row">
      <div>
        <label>Preset Reading Passage</label>
        <select id="preset" onchange="applyPreset()">
          <option value="hi1">Hindi — Grade 1 (Short)</option>
          <option value="hi2">Hindi — Grade 2 (ASER Paragraph)</option>
          <option value="en1">English — Grade 2</option>
          <option value="mr1">Marathi — Grade 1</option>
        </select>
      </div>
      <div>
        <label>Language</label>
        <select id="lang">
          <option value="hi">Hindi (hi)</option>
          <option value="en">English (en)</option>
          <option value="mr">Marathi (mr)</option>
          <option value="ta">Tamil (ta)</option>
          <option value="bn">Bengali (bn)</option><option value="gu">Gujarati (gu)</option>
        </select>
      </div>
      <div>
        <label>Hesitation Threshold (sec)</label>
        <input id="hes" type="number" step="0.1" value="1.5" min="0.5" />
      </div>
    </div>

    <label>Target Passage (editable)</label>
    <textarea id="target" rows="2" oninput="renderTargetPassage()">राम स्कूल जाता है और रोज़ किताब पढ़ता है।</textarea>

    <div id="passageDisplay" class="passage-box"></div>

    <div class="controls">
      <button id="startBtn" onclick="startLiveReading()">Start Live Reading</button>
      <button id="stopBtn" onclick="stopAndScore()">Stop &amp; Score</button>
      <span id="statusPill" class="pill"><span class="dot"></span><span id="statusText">Ready</span></span>
      <span id="timer" class="pill">0.0 s</span>
      <label class="checkbox-label">
        <input type="checkbox" id="autoStop" checked /> Auto-stop after 2.5s silence
      </label>
    </div>

    <canvas id="waveCanvas" width="820" height="64"></canvas>
    <p id="livePreview" style="font-size:0.9rem; color:#475569; margin:0.5rem 0 0;"></p>
    <audio id="playback" controls></audio>
  </div>

  <div class="card" id="resultsCard" style="display:none;">
    <h2 style="margin-top:0;">Assessment Report</h2>
    <div id="metrics" class="metrics"></div>

    <label>Word-by-Word Miscue Breakdown</label>
    <div id="miscueChips" class="passage-box" style="font-size:1.2rem;"></div>
    <div class="legend">
      <span class="word-chip CORRECT">Correct</span>
      <span class="word-chip SELF_CORRECTION">Self-Correction / Hesitation</span>
      <span class="word-chip SUBSTITUTION">Substitution / Omission / Partial</span>
      <span class="word-chip REPETITION">Repetition / Insertion</span>
    </div>

    <label style="margin-top:1rem;">Full Pipeline JSON (Audio QC + Word Timestamps + Miscue Events)</label>
    <pre id="rawJson"></pre>
  </div>

  <script>
    const PRESETS = {
      hi1: { lang: "hi", text: "राम स्कूल जाता है और रोज़ किताब पढ़ता है।" },
      hi2: { lang: "hi", text: "सुबह सूरज निकलता है। चिड़िया पेड़ पर गाती है। बच्चे मैदान में खेलते हैं।" },
      en1: { lang: "en", text: "The little brown dog ran across the green park to catch the red ball." },
      mr1: { lang: "mr", text: "राम शाळेत जातो आणि रोज पुस्तक वाचतो." }
    };

    const LANG_TO_BCP47 = { hi: "hi-IN", en: "en-IN", mr: "mr-IN", ta: "ta-IN", bn: "bn-IN", gu: "gu-IN" };

    let audioCtx = null;
    let mediaStream = null;
    let processor = null;
    let analyser = null;
    let pcmChunks = [];
    let isRecording = false;
    let startTime = 0;
    let timerHandle = null;
    let rafHandle = null;
    let speechSeen = false;
    let lastSpeechTime = 0;
    let liveRec = null;

    function applyPreset() {
      const p = PRESETS[document.getElementById("preset").value];
      document.getElementById("target").value = p.text;
      document.getElementById("lang").value = p.lang;
      renderTargetPassage();
    }

    function renderTargetPassage(liveSpokenText = "") {
      const words = document.getElementById("target").value.trim().split(/\\s+/).filter(Boolean);
      const spokenSet = new Set(liveSpokenText.toLowerCase().replace(/[।.,?!]/g, "").split(/\\s+/).filter(Boolean));
      document.getElementById("passageDisplay").innerHTML = words
        .map(w => {
          const clean = w.toLowerCase().replace(/[।.,?!]/g, "");
          const cls = spokenSet.has(clean) ? "word-chip spoken-live" : "word-chip";
          return `<span class="${cls}">${w}</span>`;
        })
        .join(" ");
    }

    function setStatus(text, isLive = false) {
      document.getElementById("statusText").textContent = text;
      const pill = document.getElementById("statusPill");
      pill.classList.toggle("live", isLive);
    }

    function downsampleTo16k(chunks, inputSampleRate) {
      const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
      const merged = new Float32Array(totalLen);
      let offset = 0;
      for (const c of chunks) { merged.set(c, offset); offset += c.length; }

      const targetRate = 16000;
      if (inputSampleRate === targetRate) return merged;
      const ratio = inputSampleRate / targetRate;
      const outLen = Math.max(1, Math.floor(merged.length / ratio));
      const out = new Float32Array(outLen);
      for (let i = 0; i < outLen; i++) {
        const srcIdx = i * ratio;
        const i0 = Math.floor(srcIdx);
        const i1 = Math.min(i0 + 1, merged.length - 1);
        const frac = srcIdx - i0;
        out[i] = merged[i0] * (1 - frac) + merged[i1] * frac;
      }
      return out;
    }

    function encodeWav16k(samples) {
      const buffer = new ArrayBuffer(44 + samples.length * 2);
      const view = new DataView(buffer);
      const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
      writeStr(0, "RIFF");
      view.setUint32(4, 36 + samples.length * 2, true);
      writeStr(8, "WAVE");
      writeStr(12, "fmt ");
      view.setUint32(16, 16, true);
      view.setUint16(20, 1, true);          // PCM
      view.setUint16(22, 1, true);          // Mono
      view.setUint32(24, 16000, true);      // 16 kHz
      view.setUint32(28, 16000 * 2, true);  // Byte rate
      view.setUint16(32, 2, true);          // Block align
      view.setUint16(34, 16, true);         // 16-bit
      writeStr(36, "data");
      view.setUint32(40, samples.length * 2, true);
      let pos = 44;
      for (let i = 0; i < samples.length; i++, pos += 2) {
        const s = Math.max(-1, Math.min(1, samples[i]));
        view.setInt16(pos, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
      }
      return new Blob([buffer], { type: "audio/wav" });
    }

    function drawWaveform() {
      if (!isRecording || !analyser) return;
      const canvas = document.getElementById("waveCanvas");
      const ctx = canvas.getContext("2d");
      const data = new Uint8Array(analyser.fftSize);
      analyser.getByteTimeDomainData(data);

      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#38bdf8";
      ctx.beginPath();
      const slice = canvas.width / data.length;
      let rmsSum = 0;
      for (let i = 0; i < data.length; i++) {
        const v = (data[i] - 128) / 128.0;
        rmsSum += v * v;
        const y = (v * 0.45 + 0.5) * canvas.height;
        if (i === 0) ctx.moveTo(0, y);
        else ctx.lineTo(i * slice, y);
      }
      ctx.stroke();

      // Client-side energy VAD for optional auto-stop after end of passage
      const rms = Math.sqrt(rmsSum / data.length);
      const now = Date.now();
      if (rms > 0.025) {
        speechSeen = true;
        lastSpeechTime = now;
      } else if (
        document.getElementById("autoStop").checked &&
        speechSeen &&
        (now - lastSpeechTime) > 2500 &&
        (now - startTime) > 1500
      ) {
        stopAndScore();
        return;
      }

      rafHandle = requestAnimationFrame(drawWaveform);
    }

    async function startLiveReading() {
      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false }
        });
      } catch (err) {
        alert("Microphone permission is required for live reading: " + err.message);
        return;
      }

      pcmChunks = [];
      speechSeen = false;
      lastSpeechTime = Date.now();
      startTime = Date.now();
      isRecording = true;

      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const source = audioCtx.createMediaStreamSource(mediaStream);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 1024;

      processor = audioCtx.createScriptProcessor(4096, 1, 1);
      processor.onaudioprocess = (e) => {
        if (!isRecording) return;
        pcmChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      };

      source.connect(analyser);
      analyser.connect(processor);
      processor.connect(audioCtx.destination);

      // Optional live interim tracker on Chrome/Edge (visual only; scoring uses real 16kHz WAV)
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      document.getElementById("livePreview").textContent = "";
      if (SR) {
        liveRec = new SR();
        liveRec.lang = LANG_TO_BCP47[document.getElementById("lang").value] || "hi-IN";
        liveRec.continuous = true;
        liveRec.interimResults = true;
        liveRec.onresult = (e) => {
          let txt = "";
          for (let i = 0; i < e.results.length; i++) txt += e.results[i][0].transcript + " ";
          document.getElementById("livePreview").textContent = "Live hearing: " + txt.trim();
          renderTargetPassage(txt);
        };
        try { liveRec.start(); } catch (_) {}
      }

      document.getElementById("startBtn").style.display = "none";
      document.getElementById("stopBtn").style.display = "inline-block";
      setStatus("Listening — read aloud now", true);
      timerHandle = setInterval(() => {
        document.getElementById("timer").textContent = ((Date.now() - startTime) / 1000).toFixed(1) + " s";
      }, 100);
      drawWaveform();
    }

    async function stopAndScore() {
      if (!isRecording) return;
      isRecording = false;
      clearInterval(timerHandle);
      cancelAnimationFrame(rafHandle);
      if (liveRec) { try { liveRec.stop(); } catch (_) {} liveRec = null; }

      const sampleRate = audioCtx ? audioCtx.sampleRate : 48000;
      if (processor) processor.disconnect();
      if (mediaStream) mediaStream.getTracks().forEach(t => t.stop());
      if (audioCtx) await audioCtx.close();

      document.getElementById("stopBtn").style.display = "none";
      document.getElementById("startBtn").style.display = "inline-block";
      document.getElementById("startBtn").disabled = true;
      setStatus("Scoring live reading...", false);

      const pcm16k = downsampleTo16k(pcmChunks, sampleRate);
      const wavBlob = encodeWav16k(pcm16k);

      const playback = document.getElementById("playback");
      playback.src = URL.createObjectURL(wavBlob);
      playback.style.display = "block";

      const fd = new FormData();
      fd.append("file", wavBlob, "live_reading.wav");
      fd.append("target_text", document.getElementById("target").value);
      fd.append("language", document.getElementById("lang").value);
      fd.append("hesitation_sec", document.getElementById("hes").value);

      try {
        const res = await fetch("/api/full-orf", { method: "POST", body: fd });
        const data = await res.json();
        document.getElementById("resultsCard").style.display = "block";
        document.getElementById("rawJson").textContent = JSON.stringify(data, null, 2);

        if (!res.ok) {
          setStatus("Error — see JSON", false);
          return;
        }

        const rep = data.report;
        document.getElementById("metrics").innerHTML = `
          <div class="metric"><span>Accuracy</span><strong>${(rep.reading_accuracy * 100).toFixed(1)}%</strong></div>
          <div class="metric"><span>WCPM</span><strong>${rep.wcpm}</strong></div>
          <div class="metric"><span>Reading Level</span><strong>${rep.reading_level}</strong></div>
          <div class="metric"><span>Audio QC</span><strong>${data.qc.passed ? "PASS" : "FLAGGED"} (${data.qc.estimated_snr_db} dB)</strong></div>
          <div class="metric"><span>ASR Latency</span><strong>${data.asr.inference_time_sec}s</strong></div>
        `;

        document.getElementById("miscueChips").innerHTML = rep.events.map(ev => {
          let label = ev.target_word || ev.spoken_word || "";
          if (ev.event_type === "SUBSTITUTION" || ev.event_type === "PARTIAL_WORD") {
            label = `${ev.target_word} → ${ev.spoken_word}`;
          } else if (ev.event_type === "SELF_CORRECTION") {
            label = `${ev.spoken_word} (self-corr)`;
          } else if (ev.event_type === "OMISSION") {
            label = `${ev.target_word} (skipped)`;
          } else if (ev.event_type === "HESITATION") {
            label = `⏸ ${ev.pause_before_sec}s before ${ev.target_word}`;
          } else if (ev.event_type === "REPETITION" || ev.event_type === "INSERTION") {
            label = `+${ev.spoken_word} (${ev.event_type.toLowerCase()})`;
          }
          return `<span class="word-chip ${ev.event_type}" title="${ev.event_type}">${label}</span>`;
        }).join(" ");

        setStatus("Assessment complete", false);
      } catch (err) {
        setStatus("Network error", false);
        alert("Failed to score live reading: " + err);
      } finally {
        document.getElementById("startBtn").disabled = false;
      }
    }

    renderTargetPassage();
  </script>
</body>
</html>"""
