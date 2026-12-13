"""
webrtc_audio.py — In-browser WebRTC audio capture → server-side Whisper.

Strategy: inject a JS AudioWorklet into the Zoom page BEFORE navigation
(via context.add_init_script) so it patches RTCPeerConnection before Zoom
creates any peer connections.  The worklet collects raw Float32 PCM at
16 kHz and POSTs ~5-second chunks to /api/meetings/{id}/audio-chunk as
application/octet-stream.  The server feeds them straight to faster-whisper
— no ffmpeg, no virtual audio devices, works headless on Linux/K8s.
"""

from __future__ import annotations

import asyncio
import logging
import threading

import numpy as np

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# JS injected via context.add_init_script() BEFORE page navigation
# ---------------------------------------------------------------------------
# Patches RTCPeerConnection so every incoming audio track is routed through
# an AudioContext → ScriptProcessorNode → raw Float32 PCM chunks POSTed
# to the server every CHUNK_SEC seconds.

_WEBRTC_RECORDER_JS = r"""
(function(meetingDbId) {
    if (window.__zbotAudioRecorder) return 'already-running';
    window.__zbotAudioRecorder = true;

    const SERVER       = 'http://127.0.0.1:__APP_PORT__';
    const CHUNK_SEC    = __CHUNK_SEC__;
    const SAMPLE_RATE  = __SAMPLE_RATE__;
    const CHUNK_FRAMES = SAMPLE_RATE * CHUNK_SEC;  // 80000 frames per POST

    let audioCtx = null;
    let buffers  = [];
    let frameCount = 0;

    function getCtx() {
        if (!audioCtx || audioCtx.state === 'closed') {
            audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE });
        }
        return audioCtx;
    }

    function postChunk(buf) {
        const f32 = new Float32Array(buf);
        fetch(`${SERVER}/api/meetings/${meetingDbId}/audio-chunk`, {
            method:  'POST',
            headers: { 'Content-Type': 'application/octet-stream',
                       'X-Sample-Rate': String(SAMPLE_RATE) },
            body:    f32.buffer,
        }).catch(() => {});
    }

    function attachStream(stream) {
        try {
            const ctx  = getCtx();
            const src  = ctx.createMediaStreamSource(stream);
            // ScriptProcessorNode: deprecated but reliable across all Chromium versions
            const proc = ctx.createScriptProcessor(4096, 1, 1);
            proc.onaudioprocess = (e) => {
                const input = e.inputBuffer.getChannelData(0);
                buffers.push(new Float32Array(input));
                frameCount += input.length;
                if (frameCount >= CHUNK_FRAMES) {
                    // Merge and ship
                    const merged = new Float32Array(frameCount);
                    let offset = 0;
                    for (const b of buffers) { merged.set(b, offset); offset += b.length; }
                    postChunk(merged.buffer);
                    buffers    = [];
                    frameCount = 0;
                }
            };
            src.connect(proc);
            proc.connect(ctx.destination);  // must connect to destination or Chrome silences it
            console.log('[zbot-audio] PCM recorder attached for meeting', meetingDbId);
        } catch (err) {
            console.warn('[zbot-audio] Attach error:', err);
        }
    }

    // Patch RTCPeerConnection to intercept incoming audio tracks
    const OrigRTC = window.RTCPeerConnection;
    function ZbotRTC(...args) {
        const pc = new OrigRTC(...args);
        pc.addEventListener('track', (e) => {
            if (e.track.kind === 'audio') {
                const ms = new MediaStream([e.track]);
                attachStream(ms);
            }
        });
        return pc;
    }
    ZbotRTC.prototype = OrigRTC.prototype;
    Object.defineProperty(ZbotRTC, 'name', { value: 'RTCPeerConnection' });
    Object.keys(OrigRTC).forEach(k => { try { ZbotRTC[k] = OrigRTC[k]; } catch(_){} });
    window.RTCPeerConnection = ZbotRTC;

    // Also grab any audio/video elements already in the DOM
    document.querySelectorAll('audio,video').forEach(el => {
        if (el.srcObject) attachStream(el.srcObject);
    });

    return 'started';
})(MEETING_DB_ID);
"""


def get_recorder_js(meeting_db_id: int) -> str:
    """Return the WebRTC recorder JS with all placeholders filled from config."""
    from app.config import settings
    return (
        _WEBRTC_RECORDER_JS
        .replace("MEETING_DB_ID", str(meeting_db_id))
        .replace("__APP_PORT__", str(settings.app_port))
        .replace("__CHUNK_SEC__", str(settings.audio_chunk_seconds))
        .replace("__SAMPLE_RATE__", str(settings.whisper_sample_rate))
    )


# ---------------------------------------------------------------------------
# Server-side: Float32 PCM → Whisper  (no ffmpeg needed)
# ---------------------------------------------------------------------------

_model_lock = threading.Lock()
_whisper_model = None


def _get_whisper_model():
    global _whisper_model
    with _model_lock:
        if _whisper_model is None:
            # Import lazily — audio.py already owns the shared model singleton.
            # Re-use it if available, otherwise create our own.
            try:
                from app.bot.audio import get_whisper_model
                _whisper_model = get_whisper_model()
                log.info("[webrtc-audio] Re-using shared Whisper model")
            except Exception:
                from faster_whisper import WhisperModel
                from app.config import settings
                device, compute = _pick_device()
                model_name = settings.whisper_model or "base"
                log.info("[webrtc-audio] Loading Whisper '%s' (%s / %s)...", model_name, device, compute)
                _whisper_model = WhisperModel(model_name, device=device, compute_type=compute,
                                              cpu_threads=(settings.whisper_cpu_threads or 0))
                log.info("[webrtc-audio] Whisper model ready")
    return _whisper_model


def _pick_device() -> tuple[str, str]:
    """Return (device, compute_type) preferring CUDA over CPU."""
    from app.config import settings
    override = (settings.whisper_compute_type or "").strip()
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", (override or "float16")
    except ImportError:
        pass
    return "cpu", (override or "int8")


def transcribe_audio_chunk(raw_bytes: bytes, sample_rate: int = 16_000) -> str:
    """
    Transcribe raw Float32 PCM bytes sent by the browser JS recorder.
    Returns empty string on silence or error.
    """
    if len(raw_bytes) < 4:
        return ""
    try:
        pcm = np.frombuffer(raw_bytes, dtype=np.float32).copy()
        if pcm.size == 0:
            return ""
        from app.bot.asr_filters import rms_too_quiet, is_hallucination
        # Silence gate: skip (near-)silent chunks so Whisper can't hallucinate
        # stock phrases when nobody is speaking.
        if rms_too_quiet(pcm):
            return ""
        model = _get_whisper_model()
        from app.config import settings
        segments, _ = model.transcribe(
            pcm,
            language="en",
            beam_size=settings.whisper_beam_size,
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=settings.whisper_vad_min_silence_ms,
                speech_pad_ms=settings.whisper_vad_speech_pad_ms,
            ),
            # Chunked audio has no cross-chunk history, so conditioning on prior
            # text causes repetition/hallucination loops. Disable it.
            condition_on_previous_text=False,
            # Drop low-confidence / silent segments instead of hallucinating.
            no_speech_threshold=settings.whisper_no_speech_threshold,
            log_prob_threshold=settings.whisper_log_prob_threshold,
            temperature=0.0,                        # deterministic, no random drift
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        if is_hallucination(text):
            return ""
        return text
    except Exception as exc:
        log.warning("[webrtc-audio] Transcription error: %s", exc)
        return ""
