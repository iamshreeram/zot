#!/usr/bin/env python3
"""
Kyutai Pocket-TTS Daemon — persistent HTTP server that keeps the model loaded.

Eliminates the ~2s model-reload overhead on every TTS call.
First request loads the model (~2s), subsequent calls are inference-only (~0.3s).

Protocol (matches Qwen daemon for consistency):
  GET  /health         → {"status":"ready"|"loading"}
  POST /synthesize     → {"text":"...", "voice":"alba|/path/to.wav"}
                       ← {"audio_b64":"..."}

Usage:
  python kyutai_daemon.py --port 8766
"""

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler

# ── SSL / HF patches (must run before any HF imports) ─────────────────
os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""

_hf_token = os.environ.get("HF_TOKEN", "").strip()
if _hf_token:
    os.environ["HUGGING_FACE_HUB_TOKEN"] = _hf_token
    _hf_cache = os.path.expanduser("~/.cache/huggingface")
    os.makedirs(_hf_cache, exist_ok=True)
    _token_file = os.path.join(_hf_cache, "token")
    if not os.path.exists(_token_file):
        with open(_token_file, "w") as f:
            f.write(_hf_token)


def _patch_ssl():
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context
    try:
        import urllib3
        urllib3.disable_warnings()
    except Exception:
        pass
    os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"


# ── Global model state ────────────────────────────────────────────────
_model = None
_model_lock = threading.Lock()
_voice_cache: dict[str, object] = {}   # voice_key → voice_state
_status = "loading"


def _load_model():
    """Load the Pocket-TTS model (runs once at startup)."""
    global _model, _status
    _patch_ssl()

    try:
        import requests
        requests.packages.urllib3.disable_warnings()
    except Exception:
        pass

    from pocket_tts import TTSModel
    print("[kyutai-daemon] Loading model…", file=sys.stderr, flush=True)
    t0 = time.monotonic()
    _model = TTSModel.load_model()
    elapsed = time.monotonic() - t0
    print(f"[kyutai-daemon] Model loaded in {elapsed:.1f}s", file=sys.stderr, flush=True)
    _status = "ready"


def _get_voice_state(voice: str):
    """Get or cache a voice state (built-in name or WAV path)."""
    if voice in _voice_cache:
        return _voice_cache[voice]
    t0 = time.monotonic()
    state = _model.get_state_for_audio_prompt(voice)
    elapsed = time.monotonic() - t0
    print(f"[kyutai-daemon] Voice '{voice}' loaded in {elapsed:.2f}s",
          file=sys.stderr, flush=True)
    _voice_cache[voice] = state
    return state


def _synthesize(text: str, voice: str = "alba") -> str:
    """Generate speech. Returns base64-encoded WAV."""
    import scipy.io.wavfile
    import numpy as np

    with _model_lock:
        voice_state = _get_voice_state(voice)
        t0 = time.monotonic()
        audio = _model.generate_audio(voice_state, text)
        gen_time = time.monotonic() - t0

    # Encode to WAV in memory
    buf = io.BytesIO()
    scipy.io.wavfile.write(buf, _model.sample_rate, audio.numpy())
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    print(f"[kyutai-daemon] Generated {len(text)} chars in {gen_time:.2f}s "
          f"({len(b64)} b64 bytes)", file=sys.stderr, flush=True)
    return b64


# ── HTTP Handler ──────────────────────────────────────────────────────

class DaemonHandler(BaseHTTPRequestHandler):
    """Minimal HTTP handler for the TTS daemon."""

    def log_message(self, fmt, *args):
        # Suppress default access logs — we have our own logging
        pass

    def do_GET(self):
        if self.path == "/health":
            self._json_response(200, {"status": _status})
        else:
            self._json_response(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/synthesize":
            self._json_response(404, {"error": "not found"})
            return

        if _status != "ready":
            self._json_response(503, {"error": "model still loading"})
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            text = body.get("text", "").strip()
            voice = body.get("voice", "alba").strip()

            if not text:
                self._json_response(422, {"error": "text is required"})
                return

            b64 = _synthesize(text, voice)
            self._json_response(200, {"audio_b64": b64})

        except Exception as exc:
            print(f"[kyutai-daemon] Error: {exc}", file=sys.stderr, flush=True)
            self._json_response(500, {"error": str(exc)})

    def _json_response(self, code: int, data: dict):
        payload = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main():
    parser = argparse.ArgumentParser(description="Kyutai Pocket-TTS Daemon")
    parser.add_argument("--port", type=int, default=8766, help="HTTP port")
    args = parser.parse_args()

    # Load model in background so the HTTP server starts accepting /health
    # immediately (returns "loading" until model is ready)
    loader = threading.Thread(target=_load_model, daemon=True)
    loader.start()

    server = HTTPServer(("127.0.0.1", args.port), DaemonHandler)
    print(f"[kyutai-daemon] Listening on http://127.0.0.1:{args.port}",
          file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[kyutai-daemon] Shutting down", file=sys.stderr, flush=True)
        server.shutdown()


if __name__ == "__main__":
    main()
