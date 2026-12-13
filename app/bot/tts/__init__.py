"""
tts.py — Text-to-Speech module for ZBot.

Supports two providers, switchable via TTS_PROVIDER in .env:

  TTS_PROVIDER=kyutai   → pocket-tts (Kyutai), toggle with KYUTAI_ENABLED
  TTS_PROVIDER=qwen     → Qwen3-TTS (Alibaba),  toggle with QWEN_ENABLED

Qwen can run in two modes:
  Daemon mode  (QWEN_DAEMON_PORT > 0, default) — persistent inference server
               that loads the model once and keeps MPS JIT warm.
               Warm latency: 1.6–7s vs 11–48s for cold subprocess.
  Subprocess   (QWEN_DAEMON_PORT=0) — spawns a new process per call (slow).

Both modes generate a WAV file, base64-encode it, and return the encoded
string for WebRTC injection into Zoom.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import io
import shutil
import sys
import tempfile
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from app.bot.tts.voices import resolve_voice
from app.config import settings

log = logging.getLogger(__name__)

# Paths to the TTS helper scripts (same directory as this file)
KYUTAI_SCRIPT     = Path(__file__).parent / "kyutai.py"
KYUTAI_DAEMON_PY  = Path(__file__).parent / "kyutai_daemon.py"
QWEN_SCRIPT       = Path(__file__).parent / "qwen.py"
QWEN_DAEMON_PY    = Path(__file__).parent / "qwen_daemon.py"

# Module-level handles to daemon subprocesses (started lazily on first call)
_daemon_proc: asyncio.subprocess.Process | None = None
_kyutai_daemon_proc: asyncio.subprocess.Process | None = None

# Lock preventing concurrent daemon spawns (ack-cache warm + greeting race)
_kyutai_daemon_lock: asyncio.Lock | None = None


def _get_kyutai_lock() -> asyncio.Lock:
    """Return (or lazily create) the kyutai daemon start lock.

    Cannot initialise at module level because asyncio.Lock() requires a
    running event loop; creating it lazily avoids import-time errors.
    """
    global _kyutai_daemon_lock
    if _kyutai_daemon_lock is None:
        _kyutai_daemon_lock = asyncio.Lock()
    return _kyutai_daemon_lock

# Pre-generated ack audio cache — phrases generated once at bot startup.
# Cache lookup happens before any TTS call so acks are ~0ms.
_ACK_CACHE: dict[str, str] = {}

# Hybrid routing threshold — phrases ≤ this many words go to Qwen daemon,
# longer text goes to Kyutai (which is flat ~2.4s regardless of length).
_HYBRID_SHORT_WORDS = 5


# ── Qwen daemon helpers ────────────────────────────────────────────────────────

def _daemon_url(path: str = "") -> str:
    return f"http://127.0.0.1:{settings.qwen_daemon_port}{path}"


async def _daemon_healthy() -> bool:
    """Return True if the daemon is running and ready."""
    try:
        async with httpx.AsyncClient(timeout=2.0, verify=False) as client:
            r = await client.get(_daemon_url("/health"))
            return r.status_code == 200 and r.json().get("status") == "ready"
    except Exception:
        return False


async def _ensure_daemon() -> bool:
    """
    Start the Qwen daemon subprocess if it isn't already alive.
    Returns True when the daemon is ready, False on timeout/error.
    """
    global _daemon_proc

    if settings.qwen_daemon_port <= 0:
        return False  # daemon mode disabled

    # Already alive?
    if await _daemon_healthy():
        return True

    log.info("[tts] [qwen-daemon] Starting daemon on port %d …", settings.qwen_daemon_port)

    env = os.environ.copy()
    env.update({
        "HF_HUB_DISABLE_SSL_VERIFICATION": "1",
        "TRANSFORMERS_OFFLINE":            "1",
        "HF_DATASETS_OFFLINE":             "1",
        "CURL_CA_BUNDLE":                  "",
        "REQUESTS_CA_BUNDLE":              "",
        "PYTHONHTTPSVERIFY":               "0",
    })
    if settings.hf_token:
        env["HF_TOKEN"] = settings.hf_token

    cmd = [
        settings.qwen_cli,
        str(QWEN_DAEMON_PY),
        "--model_path", settings.qwen_model_path or "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "--device",     settings.qwen_device,
        "--port",       str(settings.qwen_daemon_port),
        "--language",   settings.qwen_language,
        "--ref_audio",  settings.qwen_ref_audio,
        "--ref_text",   settings.qwen_ref_text,
    ]

    _daemon_proc = await asyncio.create_subprocess_exec(
        *cmd,
        env=env,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )

    # Drain stderr in background so the pipe doesn't fill up
    asyncio.create_task(_drain_daemon_stderr(_daemon_proc))

    # Wait up to 60s for daemon to load model + warm JIT
    log.info("[tts] [qwen-daemon] Waiting for model to load (up to 60s) …")
    for _ in range(60):
        await asyncio.sleep(1)
        if await _daemon_healthy():
            log.info("[tts] [qwen-daemon] ✅ Ready")
            return True
        if _daemon_proc.returncode is not None:
            log.error("[tts] [qwen-daemon] Process exited early (code %d)", _daemon_proc.returncode)
            return False

    log.error("[tts] [qwen-daemon] Timed out waiting for daemon to be ready")
    return False


async def _drain_daemon_stderr(proc: asyncio.subprocess.Process) -> None:
    """Relay daemon stderr to our log so we can see model load progress."""
    assert proc.stderr is not None
    async for line_b in proc.stderr:
        line = line_b.decode(errors="replace").rstrip()
        if line:
            log.info("[qwen-daemon] %s", line)


async def _call_daemon(text: str) -> str | None:
    """POST to the daemon and return base64-encoded WAV, or None on failure."""
    try:
        async with httpx.AsyncClient(timeout=120.0, verify=False) as client:
            r = await client.post(_daemon_url("/synthesize"), json={"text": text})
        if r.status_code == 200:
            return r.json()["audio_b64"]
        log.warning("[tts] [qwen-daemon] HTTP %d: %s", r.status_code, r.text[:200])
        return None
    except Exception as exc:
        log.warning("[tts] [qwen-daemon] Request failed: %s", exc)
        return None


# ── Kyutai daemon helpers ──────────────────────────────────────────────────────

def _kyutai_daemon_url(path: str = "") -> str:
    return f"http://127.0.0.1:{settings.kyutai_daemon_port}{path}"


async def _kyutai_daemon_healthy() -> bool:
    """Return True if the Kyutai daemon is running and ready."""
    try:
        async with httpx.AsyncClient(timeout=2.0, verify=False) as client:
            r = await client.get(_kyutai_daemon_url("/health"))
            return r.status_code == 200 and r.json().get("status") == "ready"
    except Exception:
        return False


async def _ensure_kyutai_daemon() -> bool:
    """Start the Kyutai daemon if it isn't already alive.

    Returns True when the daemon is ready, False on timeout/error.
    A module-level asyncio.Lock prevents concurrent spawns (e.g. ack-cache
    warming and the bot greeting both calling this within milliseconds).
    """
    global _kyutai_daemon_proc

    if settings.kyutai_daemon_port <= 0:
        return False  # daemon mode disabled

    # Fast path: daemon already up — no lock needed
    if await _kyutai_daemon_healthy():
        return True

    # Serialise concurrent start attempts so only one subprocess is spawned
    async with _get_kyutai_lock():
        # Re-check inside the lock — another coroutine may have started it
        if await _kyutai_daemon_healthy():
            return True

        log.info("[tts] [kyutai-daemon] Starting daemon on port %d …",
                 settings.kyutai_daemon_port)

        env = os.environ.copy()
        env.update({
            "HF_HUB_DISABLE_SSL_VERIFICATION": "1",
            "HF_HUB_OFFLINE":                  "1",
            "TRANSFORMERS_OFFLINE":             "1",
            "HF_DATASETS_OFFLINE":             "1",
            "CURL_CA_BUNDLE":                  "",
            "REQUESTS_CA_BUNDLE":              "",
            "PYTHONHTTPSVERIFY":               "0",
        })
        if settings.hf_token:
            env["HF_TOKEN"] = settings.hf_token

        cli = settings.kyutai_cli
        if not os.path.isfile(cli) and not shutil.which(cli):
            cli = sys.executable

        _kyutai_daemon_proc = await asyncio.create_subprocess_exec(
            cli,
            str(KYUTAI_DAEMON_PY),
            "--port", str(settings.kyutai_daemon_port),
            env=env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )

        # Drain stderr in background
        asyncio.create_task(_drain_kyutai_daemon_stderr(_kyutai_daemon_proc))

        log.info("[tts] [kyutai-daemon] Waiting for model to load (up to 60s) …")
        for _ in range(60):
            await asyncio.sleep(1)
            if await _kyutai_daemon_healthy():
                log.info("[tts] [kyutai-daemon] ✅ Ready")
                return True
            if _kyutai_daemon_proc.returncode is not None:
                log.error("[tts] [kyutai-daemon] Process exited (code %d)",
                          _kyutai_daemon_proc.returncode)
                return False

        log.error("[tts] [kyutai-daemon] Timed out waiting for daemon")
        return False


async def _drain_kyutai_daemon_stderr(proc: asyncio.subprocess.Process) -> None:
    assert proc.stderr is not None
    async for line_b in proc.stderr:
        line = line_b.decode(errors="replace").rstrip()
        if line:
            log.info("[kyutai-daemon] %s", line)


async def _call_kyutai_daemon(text: str, voice: str) -> str | None:
    """POST to the Kyutai daemon. Returns base64-encoded WAV."""
    try:
        async with httpx.AsyncClient(timeout=30.0, verify=False) as client:
            r = await client.post(
                _kyutai_daemon_url("/synthesize"),
                json={"text": text, "voice": voice},
            )
        if r.status_code == 200:
            return r.json()["audio_b64"]
        log.warning("[tts] [kyutai-daemon] HTTP %d: %s", r.status_code, r.text[:200])
        return None
    except Exception as exc:
        log.warning("[tts] [kyutai-daemon] Request failed: %s", exc)
        return None


async def shutdown_daemons() -> None:
    """Gracefully terminate all TTS daemons (call on bot shutdown)."""
    global _daemon_proc, _kyutai_daemon_proc
    for name, proc_ref in [("qwen", _daemon_proc), ("kyutai", _kyutai_daemon_proc)]:
        if proc_ref and proc_ref.returncode is None:
            log.info("[tts] [%s-daemon] Shutting down …", name)
            proc_ref.terminate()
            try:
                await asyncio.wait_for(proc_ref.wait(), timeout=5)
            except asyncio.TimeoutError:
                log.warning("[tts] [%s-daemon] Did not exit after SIGTERM — sending SIGKILL", name)
                proc_ref.kill()
                try:
                    await asyncio.wait_for(proc_ref.wait(), timeout=2)
                except asyncio.TimeoutError:
                    log.error("[tts] [%s-daemon] Still alive after SIGKILL — leaking process", name)
    _daemon_proc = None
    _kyutai_daemon_proc = None


# ── Ack audio cache ────────────────────────────────────────────────────────────

def get_cached_ack(phrase: str) -> str | None:
    """Look up a phrase in the pre-generated ack audio cache."""
    return _ACK_CACHE.get(phrase) or _ACK_CACHE.get(phrase.rstrip(".!?"))


async def _wait_for_moshi_ready(max_wait_s: float = 90.0, poll_interval_s: float = 3.0) -> bool:
    """
    Poll Moshi's HTTP endpoint until it responds or max_wait_s expires.

    Returns True if Moshi is ready, False on timeout.
    Converts ws://host:port/... → http://host:port/ for the health ping.
    """
    ws_url: str = settings.moshi_ws_url          # e.g. ws://127.0.0.1:8998/api/chat
    http_base = ws_url.replace("ws://", "http://").replace("wss://", "https://")
    # Strip path — just ping the root
    from urllib.parse import urlparse
    parsed = urlparse(http_base)
    ping_url = f"{parsed.scheme}://{parsed.netloc}/"

    deadline = asyncio.get_event_loop().time() + max_wait_s
    log.info("[tts] [moshi] Waiting for Moshi server at %s (up to %.0fs)…", ping_url, max_wait_s)

    async with httpx.AsyncClient(timeout=3.0, verify=False) as client:
        while asyncio.get_event_loop().time() < deadline:
            try:
                await client.get(ping_url)
                log.info("[tts] [moshi] ✅ Moshi server is ready")
                return True
            except Exception:
                remaining = deadline - asyncio.get_event_loop().time()
                if remaining > 0:
                    log.debug("[tts] [moshi] not ready yet, retrying in %.0fs…", poll_interval_s)
                    await asyncio.sleep(poll_interval_s)

    log.warning("[tts] [moshi] ⚠️  Moshi server not ready after %.0fs — ack cache will use fallback TTS", max_wait_s)
    return False


async def warm_ack_cache(phrases: list[str]) -> None:
    """
    Pre-generate TTS audio for every ack phrase at bot startup.

    Runs SERIALLY (not concurrently) to avoid spawning N simultaneous
    subprocesses that all try to load the pocket-tts model at once — that
    causes resource contention and guarantees timeouts.  After the first
    call the OS page-cache holds the model weights so subsequent calls are
    much faster.

    When moshi_enabled=True, waits for Moshi to be ready first so the cache
    is built with Moshi voice rather than falling back to the kyutai daemon.
    """
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for p in phrases:
        if p not in seen:
            seen.add(p)
            unique.append(p)

    # If Moshi is the configured voice, wait for it to finish loading before
    # building the cache — Moshi loads a 15GB model which can take ~30s.
    if settings.moshi_enabled:
        await _wait_for_moshi_ready(max_wait_s=90.0)

    log.info("[tts] 🔥 Warming ack cache for %d phrases (serial) …", len(unique))

    for phrase in unique:
        b64 = await generate_audio_b64(phrase)
        if b64:
            _ACK_CACHE[phrase] = b64
            _ACK_CACHE[phrase.rstrip(".!?")] = b64
            log.info("[tts] [cache] ✅ '%s'", phrase)
        else:
            log.warning("[tts] [cache] ❌ failed to warm '%s'", phrase)

    log.info("[tts] ✅ Ack cache ready: %d/%d phrases cached",
             len(set(_ACK_CACHE.values())), len(unique))


async def _generate_moshi(text: str) -> str | None:
    """Generate speech via Moshi's WebSocket inject channel."""
    from app.bot.tts.moshi_client import generate_moshi_audio
    return await generate_moshi_audio(text, settings.moshi_ws_url, settings.moshi_timeout_s)


async def generate_audio_b64(text: str) -> str | None:
    """
    Generate speech for `text` using the configured TTS provider.
    Returns base64-encoded WAV string, or None on failure / TTS disabled.

    Provider selection:
      MOSHI_ENABLED=true   → Moshi full-duplex LLM (inject mode), falls back on failure
      TTS_PROVIDER=kyutai  → Kyutai (pocket-tts), ~2.4s flat regardless of length
      TTS_PROVIDER=qwen    → Qwen3-TTS daemon, 1.2–10s depending on text length
      TTS_PROVIDER=hybrid  → Best of both: Qwen for ≤5 words, Kyutai for longer text
                             Plus pre-cached acks for ~0ms on ack phrases
    """
    if not settings.tts_enabled:
        return None

    # Normalise text — terminal punctuation ensures natural cadence
    text = text.strip()
    if text and text[-1] not in ".!?":
        text += "."

    # ── Cache hit (~0ms) ─────────────────────────────────────────────
    # warm_ack_cache() pre-generates all ack phrases at bot startup.
    cached = get_cached_ack(text)
    if cached:
        log.info("[tts] ✅ [cache] Hit: \"%s\"", text[:40])
        return cached

    # ── Moshi inject path ─────────────────────────────────────────────
    # When enabled, try Moshi first. On any failure (WS down, timeout,
    # no audio returned), falls through transparently to tts_provider.
    if settings.moshi_enabled:
        b64 = await _generate_moshi(text)
        if b64:
            return b64
        if not settings.moshi_fallback_enabled:
            log.warning("[tts] [moshi] Failed and moshi_fallback_enabled=false — staying silent")
            return None
        log.warning("[tts] [moshi] Falling back to tts_provider '%s'", settings.tts_provider)

    provider = settings.tts_provider.lower().strip()

    if provider == "kyutai":
        b64 = await _generate_kyutai(text)
    elif provider == "qwen":
        b64 = await _generate_qwen(text)
    elif provider == "hybrid":
        b64 = await _generate_hybrid(text)
    elif provider == "edge":
        b64 = await _generate_edge(text)
    else:
        log.warning("[tts] Unknown TTS_PROVIDER '%s' — must be 'kyutai', 'qwen', 'hybrid', or 'edge'", provider)
        return None

    if not b64:
        return None

    # ── Post-processing: apply tempo from voice profile ─────────────────
    try:
        from app.bot.tts.voice_profile import get_profile
        profile = get_profile(settings.kyutai_voice)
        if profile.tempo and abs(profile.tempo - 1.0) > 0.05:
            adjusted = await _apply_tempo(b64, profile.tempo)
            if adjusted:
                b64 = adjusted
    except Exception as exc:
        log.debug("[tts] Tempo adjustment skipped: %s", exc)

    return b64


# ── Kyutai ────────────────────────────────────────────────────────────────────

async def _generate_kyutai(text: str) -> str | None:
    """Generate speech via Kyutai pocket-tts.

    Priority: daemon (fast, model stays loaded) → subprocess (fallback).
    If a custom (cloned) voice fails, retries with built-in 'alba'.
    """
    if not settings.kyutai_enabled:
        log.warning("[tts] Kyutai is disabled (KYUTAI_ENABLED=false) — skipping")
        return None

    log.info("[tts] 🎤  [kyutai] Generating voice: \"%s\"", text[:80])
    # Resolve custom: prefixed voices to their WAV path.
    try:
        voice_value = resolve_voice(settings.kyutai_voice)
    except (ValueError, FileNotFoundError) as exc:
        log.warning("[tts] [kyutai] Voice resolution failed (%s) — falling back to 'alba'", exc)
        voice_value = "alba"

    # Try daemon first (fast path — model already loaded)
    if settings.kyutai_daemon_port > 0:
        if await _ensure_kyutai_daemon():
            result = await _call_kyutai_daemon(text, voice_value)
            if result:
                return result
            # Daemon call failed for this voice — try alba
            if voice_value != "alba":
                log.warning("[tts] [kyutai-daemon] Custom voice failed — trying alba")
                result = await _call_kyutai_daemon(text, "alba")
                if result:
                    return result
        log.warning("[tts] [kyutai-daemon] Daemon unavailable — falling back to subprocess")

    # Subprocess fallback
    result = await _run_kyutai_subprocess(text, voice_value)

    if result is None and voice_value != "alba":
        log.warning("[tts] [kyutai] Custom voice failed — retrying with built-in 'alba'")
        result = await _run_kyutai_subprocess(text, "alba")

    return result


async def _run_kyutai_subprocess(text: str, voice: str) -> str | None:
    """Run the kyutai_tts.py subprocess with a specific voice.

    Tries offline-first (cached model); if that fails, retries with
    online mode so the model gets downloaded on a fresh machine.
    """
    result = await _run_kyutai_subprocess_inner(text, voice, offline=True)
    if result is not None:
        return result
    # Offline failed — maybe model not cached. Retry with online mode.
    log.info("[tts] [kyutai] Offline attempt failed — retrying with online download")
    return await _run_kyutai_subprocess_inner(text, voice, offline=False)


async def _run_kyutai_subprocess_inner(
    text: str, voice: str, *, offline: bool = True,
) -> str | None:
    """Inner subprocess runner (offline or online mode)."""
    log.info("[tts] [kyutai] Using voice: %s (offline=%s)", voice, offline)
    tmp_path = tempfile.mktemp(suffix=".wav", prefix="zbot-kyutai-")
    try:
        env = os.environ.copy()
        if settings.hf_token:
            env["HF_TOKEN"] = settings.hf_token

        # Force HuggingFace and Transformers into offline mode so the subprocess
        # never tries to reach hf.co / xethub.hf.co — those hosts hang on the
        # corporate proxy and are the primary cause of 60s timeouts.
        # When offline=False, allow downloads (for first-time model setup).
        if offline:
            env.update({
                "HF_HUB_OFFLINE":             "1",
                "TRANSFORMERS_OFFLINE":       "1",
                "HF_DATASETS_OFFLINE":        "1",
            })
        else:
            env.update({
                "HF_HUB_OFFLINE":             "0",
                "TRANSFORMERS_OFFLINE":       "0",
                "HF_DATASETS_OFFLINE":        "0",
            })
        env.update({
            "HF_HUB_DISABLE_XET":         "1",
            "HF_HUB_DISABLE_SSL_VERIFICATION": "1",
            "CURL_CA_BUNDLE":             "",
            "REQUESTS_CA_BUNDLE":         "",
            "PYTHONHTTPSVERIFY":          "0",
        })

        # Resolve Python interpreter: config setting → sys.executable fallback
        cli = settings.kyutai_cli
        if not os.path.isfile(cli) and not shutil.which(cli):
            cli = sys.executable
            log.debug("[tts] kyutai_cli not found — using sys.executable: %s", cli)

        proc = await asyncio.create_subprocess_exec(
            cli,
            str(KYUTAI_SCRIPT),
            "--text",   text,
            "--voice",  voice,
            "--output", tmp_path,
            env=env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )

        # Stream stderr live — shows model-load progress, import errors, etc.
        stderr_lines: list[str] = []

        async def _drain_stderr() -> None:
            assert proc.stderr is not None
            while True:
                line_b = await proc.stderr.readline()
                if not line_b:
                    break
                line = line_b.decode(errors="replace").rstrip()
                if line:
                    stderr_lines.append(line)
                    log.info("[tts] [kyutai] %s", line)

        drain_task = asyncio.create_task(_drain_stderr())

        try:
            # 300s — allows for first cold model load from disk (~30-90s on Apple Silicon/CPU)
            await asyncio.wait_for(proc.wait(), timeout=300)
        except asyncio.TimeoutError:
            proc.kill()
            drain_task.cancel()
            log.warning("[tts] [kyutai] timed out after 300s. Last output: %s",
                        stderr_lines[-1] if stderr_lines else "<no output — check KYUTAI_CLI path and pocket-tts install>")
            return None

        await drain_task  # flush any remaining lines

        if proc.returncode != 0:
            log.warning("[tts] ❌ [kyutai] failed (code %d). Last line: %s",
                        proc.returncode,
                        stderr_lines[-1] if stderr_lines else "<no output>")
            return None

        return _read_and_encode(tmp_path, "kyutai")

    except asyncio.TimeoutError:
        log.warning("[tts] [kyutai] timed out after 300s")
        return None
    except Exception as exc:
        log.warning("[tts] [kyutai] unexpected error: %s", exc)
        return None
    finally:
        _cleanup(tmp_path)


# ── Qwen3-TTS ─────────────────────────────────────────────────────────────────

async def _generate_qwen(text: str) -> str | None:
    """
    Generate speech via Qwen3-TTS.

    Prefers the persistent daemon (warm model, 1.6–7s latency).
    Falls back to per-call subprocess if daemon is disabled or unreachable.
    """
    if not settings.qwen_enabled:
        log.warning("[tts] Qwen is disabled (QWEN_ENABLED=false) — skipping")
        return None

    log.info("[tts] 🎙️  [qwen] Generating voice: \"%s\"", text[:80])

    # ── Daemon path (default) ──────────────────────────────────────────────────
    if settings.qwen_daemon_port > 0:
        ready = await _ensure_daemon()
        if ready:
            b64 = await _call_daemon(text)
            if b64:
                log.info("[tts] ✅ [qwen-daemon] Audio ready (%d bytes b64)", len(b64))
                return b64
            log.warning("[tts] [qwen-daemon] Call failed — falling back to subprocess")
        else:
            log.warning("[tts] [qwen-daemon] Daemon not ready — falling back to subprocess")
    tmp_path = tempfile.mktemp(suffix=".wav", prefix="zbot-qwen-")
    try:
        env = os.environ.copy()
        if settings.hf_token:
            env["HF_TOKEN"] = settings.hf_token
        # Bypass corporate proxy SSL cert for HuggingFace model downloads
        env["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"
        env["CURL_CA_BUNDLE"]     = ""
        env["REQUESTS_CA_BUNDLE"] = ""
        env["SSL_CERT_FILE"]      = ""
        env["PYTHONHTTPSVERIFY"]  = "0"

        cmd = [
            settings.qwen_cli,
            str(QWEN_SCRIPT),
            "--text",     text,
            "--output",   tmp_path,
            "--language", settings.qwen_language,
            "--device",   settings.qwen_device,
        ]
        # Use local model directory if configured — avoids HF network calls
        if settings.qwen_model_path:
            cmd += ["--model_path", settings.qwen_model_path]

        # Resolve reference audio:
        #   1. Explicit QWEN_REF_AUDIO takes priority
        #   2. Fall back to KYUTAI_VOICE if it's a .wav path (reuse same sample)
        ref_audio = settings.qwen_ref_audio
        if not ref_audio and settings.kyutai_voice.lower().endswith(".wav"):
            ref_audio = settings.kyutai_voice
            log.debug("[tts] [qwen] reusing Kyutai voice sample: %s", ref_audio)

        # Mode B: voice cloning — ref_audio required, ref_text is optional
        if ref_audio:
            log.debug("[tts] [qwen] mode: voice cloning from %s", ref_audio)
            cmd += ["--ref_audio", ref_audio]
            if settings.qwen_ref_text:
                cmd += ["--ref_text", settings.qwen_ref_text]
        # Mode C: voice design — natural language description
        elif settings.qwen_voice_instruct:
            log.debug("[tts] [qwen] mode: voice design")
            cmd += ["--voice_instruct", settings.qwen_voice_instruct]
        # Mode A: built-in speaker (default)
        else:
            log.debug("[tts] [qwen] mode: built-in speaker '%s'", settings.qwen_speaker)
            cmd += ["--speaker", settings.qwen_speaker]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        # Stream stderr live so we can see model download / inference progress.
        # Qwen on CPU can take 3-10 min on first run (model load + voice cloning).
        stderr_lines: list[str] = []

        async def _drain_stderr() -> None:
            assert proc.stderr is not None
            while True:
                line_b = await proc.stderr.readline()
                if not line_b:
                    break
                line = line_b.decode(errors="replace").rstrip()
                stderr_lines.append(line)
                log.info("[tts] [qwen] %s", line)  # live progress to server logs

        drain_task = asyncio.create_task(_drain_stderr())

        try:
            # 600s (10 min) — allows for first-run model download (~3 GB) + CPU inference
            await asyncio.wait_for(proc.wait(), timeout=600)
        except asyncio.TimeoutError:
            proc.kill()
            drain_task.cancel()
            log.warning("[tts] [qwen] timed out after 600s — killed subprocess")
            return None

        await drain_task  # flush any remaining stderr lines

        if proc.returncode != 0:
            log.warning("[tts] ❌ [qwen] failed (code %d): last stderr line: %s",
                        proc.returncode,
                        stderr_lines[-1] if stderr_lines else "<no output>")
            return None

        return _read_and_encode(tmp_path, "qwen")

    except asyncio.TimeoutError:
        log.warning("[tts] [qwen] timed out after 600s")
        return None
    except Exception as exc:
        log.warning("[tts] [qwen] unexpected error: %s", exc)
        return None
    finally:
        _cleanup(tmp_path)


# ── Hybrid ────────────────────────────────────────────────────────────────────

async def _generate_hybrid(text: str) -> str | None:
    """
    Route to the fastest provider based on text length:
      ≤ _HYBRID_SHORT_WORDS words → Qwen daemon  (~1.2–1.7s, faster for short phrases)
      >  _HYBRID_SHORT_WORDS words → Kyutai       (~2.4s flat, faster for longer text)

    Falls back to Kyutai if Qwen daemon is unavailable.
    """
    word_count = len(text.split())
    if word_count <= _HYBRID_SHORT_WORDS:
        log.info("[tts] [hybrid] %d words → Qwen daemon", word_count)
        result = await _generate_qwen(text)
        if result:
            return result
        log.warning("[tts] [hybrid] Qwen failed — falling back to Kyutai")
    else:
        log.info("[tts] [hybrid] %d words → Kyutai", word_count)
    return await _generate_kyutai(text)


# ── Edge TTS (Microsoft) ─────────────────────────────────────────────────────────

# Edge TTS voice mapping — natural-sounding Microsoft voices
EDGE_VOICES = {
    "guy":     "en-US-GuyNeural",       # friendly male
    "jenny":   "en-US-JennyNeural",     # friendly female
    "aria":    "en-US-AriaNeural",      # professional female
    "davis":   "en-US-DavisNeural",     # calm male
    "tony":    "en-US-TonyNeural",      # casual male
    "sara":    "en-US-SaraNeural",      # young female
    "default": "en-US-GuyNeural",
}

async def _generate_edge(text: str) -> str | None:
    """Generate speech via Microsoft Edge TTS (edge-tts library).

    Fast, free, high-quality — no HuggingFace download required.
    Works through corporate network.

    Returns base64-encoded MP3 audio (browsers' AudioContext supports MP3 natively).
    """
    try:
        import edge_tts
    except ImportError:
        log.error("[tts] [edge] edge-tts not installed. Run: pip install edge-tts")
        return None

    # Map kyutai_voice setting to an edge voice, or use default
    voice_key = settings.kyutai_voice.lower().strip()
    voice = EDGE_VOICES.get(voice_key, EDGE_VOICES["default"])

    log.info("[tts] [edge] Generating voice '%s': \"%s\"", voice, text[:80])

    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            mp3_path = tmp.name

        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(mp3_path)

        # Base64-encode the MP3 directly — AudioContext supports MP3
        with open(mp3_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()

        log.info("[tts] [edge] Generated %d bytes of audio", len(b64))

        # Cleanup
        try:
            os.unlink(mp3_path)
        except OSError:
            pass

        return b64

    except Exception as exc:
        log.warning("[tts] [edge] Failed: %s", exc)
        return None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _read_and_encode(path: str, provider: str) -> str | None:
    """Read a WAV file, append 300ms silence, and return as a base64 string.

    Uses soundfile (libsndfile) instead of the stdlib wave module so that
    IEEE float PCM (format 3) output from Kyutai is handled correctly —
    wave.open() raises "unknown format: 3" on those files.

    The silence tail prevents WebRTC from clipping the last syllable before
    the AudioContext buffer drains — the tail is inaudible but gives the
    RTCRtpSender enough time to flush the final audio packet.
    """
    try:
        data, rate = sf.read(path, always_2d=False)

        # 300ms of silence — same dtype / channel layout as the source audio
        silence_shape = (int(rate * 0.3),) if data.ndim == 1 else (int(rate * 0.3), data.shape[1])
        silence = np.zeros(silence_shape, dtype=data.dtype)
        padded  = np.concatenate([data, silence])

        # Write padded audio back to an in-memory WAV buffer
        buf = io.BytesIO()
        sf.write(buf, padded, rate, format="WAV")
        wav_bytes = buf.getvalue()

        log.info("[tts] ✅ [%s] Audio generated (%d bytes + 300ms tail) — ready to inject",
                 provider, len(wav_bytes))
        return base64.b64encode(wav_bytes).decode("ascii")
    except Exception as exc:
        log.warning("[tts] Could not read output file: %s", exc)
        return None


async def _apply_tempo(b64_wav: str, tempo: float) -> str | None:
    """Adjust audio playback speed using ffmpeg's atempo filter.

    tempo > 1.0 = faster (e.g. 1.3 = 30% faster)
    tempo < 1.0 = slower (e.g. 0.8 = 20% slower)
    Returns new base64-encoded WAV, or None on failure.
    """
    import shutil
    if not shutil.which("ffmpeg"):
        log.debug("[tts] ffmpeg not found — skipping tempo adjustment")
        return None

    # Clamp to safe range
    tempo = max(0.5, min(2.0, tempo))
    if abs(tempo - 1.0) < 0.05:
        return None  # no meaningful change

    in_path = tempfile.mktemp(suffix=".wav", prefix="zbot-tempo-in-")
    out_path = tempfile.mktemp(suffix=".wav", prefix="zbot-tempo-out-")
    try:
        raw = base64.b64decode(b64_wav)
        with open(in_path, "wb") as f:
            f.write(raw)

        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-i", in_path,
            "-af", f"atempo={tempo}",
            "-ar", "24000", "-ac", "1",
            out_path,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(proc.wait(), timeout=10)

        if proc.returncode != 0:
            return None

        with open(out_path, "rb") as f:
            return base64.b64encode(f.read()).decode("ascii")
    except Exception as exc:
        log.debug("[tts] Tempo adjustment failed: %s", exc)
        return None
    finally:
        _cleanup(in_path)
        _cleanup(out_path)


def _cleanup(path: str) -> None:
    """Silently delete a temp file."""
    try:
        os.unlink(path)
    except Exception:
        pass
