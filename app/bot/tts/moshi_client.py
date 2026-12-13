"""
moshi_client.py — Moshi WebSocket TTS client for ZBot.

Connects to a running Moshi server's /api/chat WebSocket endpoint,
sends text via the 0x08 inject channel, collects 0x01 Ogg/Opus frames,
decodes them to PCM with PyAV, trims silence, and returns a base64 WAV.

NOTE: sphn.OpusStreamWriter (used by the Moshi server) produces
Ogg-framed Opus (standard OggS pages), NOT raw Opus codec packets.
This is why av.open(format='ogg') is used here instead of
av.CodecContext.create('opus', 'r').  The Ogg container parser
correctly handles the stream and decodes to float32 PCM at 48 kHz
(Opus native output rate).

Moshi must be started separately in inject mode, e.g.:
    python scripts/run_server.py --voice-mode inject --voice <voice.wav> --port 8998

Wire protocol (single-byte prefix):
    0x00  server→client  handshake (sent once on connect)
    0x01  bidirectional  Ogg/Opus frame  ← what we collect
    0x02  server→client  text token (inner monologue — ignored here)
    0x08  client→server  text inject — triggers synthesis
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import wave
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

# Wire protocol constants
_MSG_AUDIO     = 0x01
_MSG_TEXT      = 0x02
_MSG_INJECT    = 0x08
_MSG_HANDSHAKE = 0x00

# PyAV decodes Ogg/Opus at the Opus native rate regardless of encode rate.
_DECODE_SAMPLE_RATE = 48_000   # Hz
_CHANNELS           = 1        # output is mixed to mono after decode

# RMS below this threshold → frame is silence (float32 range is [-1, 1])
_SILENCE_RMS_THRESHOLD = 1e-4

# How long to wait for the first Ogg frame.  Moshi synthesis of longer
# phrases takes up to ~2 s before the first frame arrives.
_FIRST_FRAME_TIMEOUT_S = 5.0

# After the first frame arrives, collect for at most this many seconds.
# Moshi sends continuous silence frames every 80 ms to keep the connection
# alive, so frame-absence never signals end-of-speech; we collect a fixed
# window then trim silence from the decoded PCM.
_POST_SPEECH_WINDOW_S = 3.0

# Periodic mid-stream silence check: decode accumulated bytes every N frames.
# Each Moshi frame ≈ 80 ms → 6 frames ≈ 480 ms per check (faster detection).
_CHECK_EVERY_FRAMES = 6

# Stop early after this many consecutive silent check windows after speech.
# 1 window × 6 frames × 80 ms ≈ 480 ms of post-speech silence → exit.
# Keeps short acks snappy (~1–1.5 s total) while still capturing full replies.
_SILENT_CHECK_WINDOWS = 1


# ── Helpers ────────────────────────────────────────────────────────────────────

def _pcm_to_wav_b64(pcm: np.ndarray, sample_rate: int = _DECODE_SAMPLE_RATE) -> str:
    """Convert float32 mono PCM to a base64-encoded 16-bit WAV.

    Appends 300 ms of silence at the end to prevent WebRTC clipping on
    playback — matches the same pattern used by _read_and_encode() in
    tts/__init__.py.
    """
    pcm_clipped = np.clip(pcm, -1.0, 1.0)
    pcm_int16 = (pcm_clipped * 32767).astype(np.int16)

    silence = np.zeros(int(sample_rate * 0.3), dtype=np.int16)
    pcm_int16 = np.concatenate([pcm_int16, silence])

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())

    return base64.b64encode(buf.getvalue()).decode("ascii")


def _trim_silence(pcm: np.ndarray, sample_rate: int = _DECODE_SAMPLE_RATE) -> np.ndarray:
    """Trim leading and trailing silence from float32 mono PCM.

    Returns an empty array if the entire signal is silent.
    """
    chunk = int(sample_rate * 0.1)   # 100 ms analysis windows
    if len(pcm) < chunk:
        return pcm

    # Find first non-silent window
    start = 0
    for i in range(0, len(pcm) - chunk, chunk):
        if float(np.sqrt(np.mean(pcm[i:i + chunk] ** 2))) > _SILENCE_RMS_THRESHOLD:
            start = max(0, i - chunk)   # keep 100 ms lead-in
            break
    else:
        return np.array([], dtype=np.float32)   # fully silent

    # Find last non-silent window
    end = len(pcm)
    for i in range(len(pcm) - chunk, start, -chunk):
        if float(np.sqrt(np.mean(pcm[i:i + chunk] ** 2))) > _SILENCE_RMS_THRESHOLD:
            end = min(i + chunk * 2, len(pcm))   # keep 200 ms trail
            break

    return pcm[start:end]


def _decode_ogg(ogg_bytes: bytes) -> Optional[np.ndarray]:
    """Decode accumulated Ogg/Opus bytes to float32 mono PCM using PyAV.

    sphn.OpusStreamWriter produces standard Ogg-framed Opus (OggS pages).
    av.open(format='ogg') handles the container correctly and decodes to
    float32 planar (fltp) at 48 kHz, possibly stereo.  We mix down to mono
    by taking the first channel.

    Returns None on any error.
    """
    try:
        import av as _av
    except ImportError:
        log.error("[moshi] PyAV not installed — run: uv pip install av")
        return None

    pcm_chunks: list[np.ndarray] = []
    try:
        with _av.open(io.BytesIO(ogg_bytes), format="ogg") as container:
            for frame in container.decode(audio=0):
                arr = frame.to_ndarray()   # shape: (channels, samples), dtype float32
                # Take channel 0 (channels are identical for mono-sourced Ogg)
                mono = arr[0].astype(np.float32) if arr.ndim == 2 else arr.astype(np.float32)
                pcm_chunks.append(mono)
    except Exception as exc:
        log.warning("[moshi] Ogg decode error: %s", exc)
        return None

    return np.concatenate(pcm_chunks) if pcm_chunks else None


# ── Main entry point ──────────────────────────────────────────────────────────

async def generate_moshi_audio(text: str, ws_url: str, timeout_s: float = 12.0) -> Optional[str]:
    """
    Send *text* to Moshi's inject channel and return a base64 WAV string.

    Returns None on any error so the caller can fall back to kyutai/qwen.

    Collection strategy:
      1. Open WebSocket, consume 0x00 handshake, send 0x08 inject.
      2. Wait up to _FIRST_FRAME_TIMEOUT_S for the first 0x01 Ogg frame.
      3. Accumulate all Ogg bytes for up to _POST_SPEECH_WINDOW_S seconds
         after the first frame arrives (hard window).
      4. Every _CHECK_EVERY_FRAMES received frames, decode the accumulated
         bytes and inspect the last ~1 s of PCM for silence.  Stop early
         after _SILENT_CHECK_WINDOWS consecutive silent windows (post-speech).
      5. Decode ALL collected bytes with av.open(format='ogg'), trim silence,
         and return a base64 WAV at 48 kHz.
    """
    try:
        import websockets
    except ImportError:
        log.error("[moshi] websockets not installed — run: uv pip install websockets")
        return None

    log.info("[moshi] 🎤 Synthesising via Moshi inject: \"%s\"", text[:80])

    ogg_buf = io.BytesIO()
    got_first_frame = False
    had_speech       = False
    silent_windows   = 0
    frames_since_check = 0
    collection_deadline = 0.0

    try:
        async with websockets.connect(ws_url, ping_interval=None) as ws:
            # ── Consume handshake ──────────────────────────────────────────
            handshake = await asyncio.wait_for(ws.recv(), timeout=5.0)
            if isinstance(handshake, bytes) and len(handshake) >= 1:
                if handshake[0] != _MSG_HANDSHAKE:
                    log.warning("[moshi] Expected 0x00 handshake, got 0x%02x", handshake[0])

            # ── Send inject message ────────────────────────────────────────
            inject_msg = bytes([_MSG_INJECT]) + text.encode("utf-8")
            await ws.send(inject_msg)
            log.debug("[moshi] Inject sent (%d bytes)", len(inject_msg))

            # ── Collect Ogg/Opus frames ────────────────────────────────────
            abs_deadline = asyncio.get_event_loop().time() + timeout_s

            while True:
                now = asyncio.get_event_loop().time()

                if now >= abs_deadline:
                    log.warning("[moshi] Total timeout %.1f s reached", timeout_s)
                    break

                if got_first_frame and now >= collection_deadline:
                    log.debug("[moshi] Collection window elapsed")
                    break

                frame_timeout = (
                    _FIRST_FRAME_TIMEOUT_S
                    if not got_first_frame
                    else min(0.2, collection_deadline - now)
                )

                try:
                    msg = await asyncio.wait_for(
                        ws.recv(), timeout=min(abs_deadline - now, frame_timeout)
                    )
                except asyncio.TimeoutError:
                    if not got_first_frame:
                        log.warning(
                            "[moshi] No audio frame within %.1f s — synthesis may have failed",
                            _FIRST_FRAME_TIMEOUT_S,
                        )
                    break
                except Exception as exc:
                    log.debug("[moshi] WebSocket recv ended: %s", exc)
                    break

                if not isinstance(msg, bytes) or len(msg) < 2:
                    continue

                if msg[0] == _MSG_AUDIO:
                    ogg_buf.write(msg[1:])

                    if not got_first_frame:
                        got_first_frame = True
                        collection_deadline = asyncio.get_event_loop().time() + _POST_SPEECH_WINDOW_S

                    frames_since_check += 1

                    # ── Periodic silence check for early exit ──────────────
                    if frames_since_check >= _CHECK_EVERY_FRAMES:
                        frames_since_check = 0
                        snapshot = ogg_buf.getvalue()
                        pcm_so_far = _decode_ogg(snapshot)
                        if pcm_so_far is not None and len(pcm_so_far) > 0:
                            tail_len = int(_DECODE_SAMPLE_RATE * 0.96)   # ~1 s
                            tail = pcm_so_far[-tail_len:]
                            rms = float(np.sqrt(np.mean(tail ** 2)))
                            if rms > _SILENCE_RMS_THRESHOLD:
                                had_speech = True
                                silent_windows = 0
                            elif had_speech:
                                silent_windows += 1
                                if silent_windows >= _SILENT_CHECK_WINDOWS:
                                    log.debug(
                                        "[moshi] %d silent windows after speech — stopping early",
                                        silent_windows,
                                    )
                                    break

                elif msg[0] == _MSG_TEXT:
                    log.debug(
                        "[moshi] text token: %s",
                        msg[1:].decode("utf-8", errors="replace"),
                    )

    except ConnectionRefusedError:
        log.warning("[moshi] Connection refused — is Moshi running at %s?", ws_url)
        return None
    except asyncio.TimeoutError:
        log.warning("[moshi] WebSocket handshake timed out")
        return None
    except Exception as exc:
        log.warning("[moshi] Unexpected error: %s", exc)
        return None

    if not got_first_frame:
        log.warning("[moshi] No audio received from Moshi")
        return None

    # ── Decode all accumulated Ogg/Opus bytes ──────────────────────────────
    ogg_bytes = ogg_buf.getvalue()
    log.info("[moshi] Decoding %d Ogg bytes...", len(ogg_bytes))

    pcm_full = _decode_ogg(ogg_bytes)
    if pcm_full is None or len(pcm_full) == 0:
        log.warning("[moshi] Decoded 0 PCM samples from Ogg stream")
        return None

    # ── Trim leading and trailing silence ─────────────────────────────────
    pcm_trimmed = _trim_silence(pcm_full, _DECODE_SAMPLE_RATE)
    if len(pcm_trimmed) == 0:
        log.warning("[moshi] All decoded audio is silence")
        return None

    duration_s = len(pcm_trimmed) / _DECODE_SAMPLE_RATE
    log.info(
        "[moshi] ✅ Audio collected: %.2f s (%d samples @ %d Hz)",
        duration_s, len(pcm_trimmed), _DECODE_SAMPLE_RATE,
    )
    return _pcm_to_wav_b64(pcm_trimmed, sample_rate=_DECODE_SAMPLE_RATE)
