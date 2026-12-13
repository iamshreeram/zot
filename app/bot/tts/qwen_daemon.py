#!/usr/bin/env python3
"""
qwen_daemon.py — Persistent Qwen3-TTS inference server for ZBot.

Loads the model ONCE at startup and keeps it warm in memory.
All synthesis requests are serialised through an asyncio.Lock so MPS
doesn't get called from concurrent coroutines.

Usage (started automatically by tts.py):
    python3 qwen_daemon.py \
        --model_path /path/to/Qwen3-TTS-12Hz-1.7B-Base \
        --device mps \
        --ref_audio /path/to/sample.wav \
        --ref_text  "exact words spoken in the clip" \
        --port 8766

Endpoints:
    GET  /health      → {"status": "ready"|"loading", "device": "mps", ...}
    POST /synthesize  → {"text": "..."} → {"audio_b64": "...", "duration": 1.7}
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import logging
import os
import sys
import time

# ── silence noisy SSL / HF warnings before any imports ────────────────────────
os.environ.setdefault("HF_HUB_DISABLE_SSL_VERIFICATION", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "")
os.environ.setdefault("PYTHONHTTPSVERIFY", "0")

import ssl
ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore[attr-defined]

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [qwen-daemon] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("qwen-daemon")

# ── Global state ───────────────────────────────────────────────────────────────
_model      = None          # Qwen3TTSModel instance, set after load
_lock       = asyncio.Lock()  # one inference at a time — MPS isn't concurrent-safe
_args       = None          # parsed CLI args, set in main()
_ready      = False         # True once model is loaded and JIT-warmed


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title="ZBot Qwen3-TTS Daemon", version="1.0")


class SynthRequest(BaseModel):
    text: str


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({
        "status":   "ready" if _ready else "loading",
        "device":   _args.device if _args else "unknown",
        "model":    _args.model_path if _args else "unknown",
        "ref_audio": _args.ref_audio if _args else "",
    })


@app.post("/synthesize")
async def synthesize(req: SynthRequest) -> JSONResponse:
    if not _ready:
        raise HTTPException(status_code=503, detail="Model still loading — try again shortly")

    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text must not be empty")
    # Ensure terminal punctuation for natural cadence
    if text[-1] not in ".!?":
        text += "."

    t0 = time.perf_counter()
    async with _lock:
        try:
            audio_b64 = await asyncio.get_event_loop().run_in_executor(
                None, _infer_sync, text
            )
        except Exception as exc:
            log.error("Inference failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc))

    elapsed = time.perf_counter() - t0
    log.info("✅ synthesized %.1fs audio in %.2fs — \"%s\"",
             _wav_duration(audio_b64), elapsed, text[:60])
    return JSONResponse({"audio_b64": audio_b64, "elapsed": round(elapsed, 2)})


# ── Sync inference (runs in executor to avoid blocking the event loop) ─────────

def _infer_sync(text: str) -> str:
    """Generate audio for `text`, return base64-encoded WAV."""
    wavs, sr = _model.generate_voice_clone(
        text=text,
        language=_args.language,
        ref_audio=_args.ref_audio,
        ref_text=_args.ref_text or None,
    )
    audio = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
    audio = np.array(audio, dtype=np.float32)

    # 300ms silence tail — prevents WebRTC from clipping last syllable
    silence = np.zeros(int(sr * 0.3), dtype=np.float32)
    padded  = np.concatenate([audio, silence])

    buf = io.BytesIO()
    sf.write(buf, padded, sr, format="WAV")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _wav_duration(b64: str) -> float:
    raw = base64.b64decode(b64)
    data, sr = sf.read(io.BytesIO(raw))
    return len(data) / sr


# ── Model loading + JIT warmup ─────────────────────────────────────────────────

def _load_and_warm() -> None:
    """Load model + run one silent inference to warm MPS JIT kernels."""
    global _model, _ready

    log.info("Loading Qwen3-TTS from %s on device=%s …", _args.model_path, _args.device)
    t0 = time.perf_counter()

    from qwen_tts import Qwen3TTSModel

    dtype_kw = {"dtype": torch.bfloat16} if _args.device in ("mps",) or _args.device.startswith("cuda") else {}
    _model = Qwen3TTSModel.from_pretrained(
        _args.model_path,
        device_map=_args.device,
        **dtype_kw,
    )
    load_time = time.perf_counter() - t0
    log.info("Model loaded in %.1fs — warming MPS JIT kernels …", load_time)

    # Warm run — JIT compiles MPS kernels, subsequent calls skip this
    t1 = time.perf_counter()
    _infer_sync("Warming up.")
    warm_time = time.perf_counter() - t1
    log.info("JIT warm-up done in %.1fs — daemon ready ✅", warm_time)

    _ready = True


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    global _args

    parser = argparse.ArgumentParser(description="Persistent Qwen3-TTS daemon for ZBot")
    parser.add_argument("--model_path", required=True, help="Local model directory")
    parser.add_argument("--device",     default="mps", help="cpu | mps | cuda:0")
    parser.add_argument("--port",       type=int, default=8766, help="HTTP port to listen on")
    parser.add_argument("--ref_audio",  default="", help="Reference WAV for voice cloning")
    parser.add_argument("--ref_text",   default="", help="Transcript of reference audio")
    parser.add_argument("--language",   default="English", help="Synthesis language")
    _args = parser.parse_args()

    # Load model synchronously before uvicorn starts accepting connections
    _load_and_warm()

    log.info("Starting HTTP server on port %d …", _args.port)
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=_args.port,
        log_level="warning",   # suppress uvicorn's own access logs
        access_log=False,
    )


if __name__ == "__main__":
    main()
