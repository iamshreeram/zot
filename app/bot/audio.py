"""
audio.py - WASAPI loopback capture via soundcard + Whisper transcription.

Key design:
  - ONE thread owns the recorder and fills a raw audio queue (never blocks on Whisper).
  - A SEPARATE ThreadPoolExecutor (1 worker) drains that queue and runs Whisper.
  - This means recording is continuous and latency = chunk_seconds + inference_time,
    rather than chunk_seconds * 2 when they were sequential.
"""

import asyncio
import concurrent.futures
import io
import logging
import os
import threading
import warnings
from typing import Callable

import numpy as np
import soundcard as sc
from faster_whisper import WhisperModel
from scipy.io import wavfile

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from app.config import settings

log = logging.getLogger(__name__)
SAMPLE_RATE = 16_000  # Whisper wants 16 kHz mono


# ── Model singleton ──────────────────────────────────────────────────────────
# One model instance is shared across the whole process (AudioTranscriber AND
# the browser-mode WebSocket handler).  Lock guards lazy initialisation.

_model_lock = threading.Lock()
_shared_model: WhisperModel | None = None


def get_whisper_model() -> WhisperModel:
    """Return the process-wide Whisper model, loading it on first call."""
    global _shared_model
    with _model_lock:
        if _shared_model is None:
            _shared_model = _load_whisper_model()
        return _shared_model


def transcribe_pcm(audio_np: np.ndarray) -> str:
    """Transcribe a float32 mono 16 kHz numpy array.

    Thread-safe: uses the process-wide model singleton.
    Returns the transcribed text (may be empty if no speech detected).
    """
    model = get_whisper_model()
    return _transcribe(model, audio_np)


def _pick_device() -> tuple[str, str]:
    """Return (device, compute_type) for best accuracy on available hardware.

    CUDA  -> float16   (fast + accurate on GPU)
    CPU   -> int8      (only sane option for big models on CPU)
    Override with WHISPER_COMPUTE_TYPE (e.g. int8_float32, float32 for more
    accuracy at the cost of speed).
    """
    override = (settings.whisper_compute_type or "").strip()
    try:
        import torch
        if torch.cuda.is_available():
            log.info("Whisper: CUDA GPU detected")
            return "cuda", (override or "float16")
    except ImportError:
        pass
    return "cpu", (override or "int8")


def _load_whisper_model() -> WhisperModel:
    """Load the Whisper model named by settings.whisper_model.

    faster-whisper resolves the name (e.g. 'base', 'large-v3', 'distil-large-v3')
    from the HF cache if present, else downloads it. We pass the name directly so
    the WHISPER_MODEL setting is actually honored (no hardcoded snapshot).
    """
    model_name = settings.whisper_model or "base"
    device, compute_type = _pick_device()
    log.info("Whisper: loading '%s' (device=%s compute=%s)", model_name, device, compute_type)
    model = WhisperModel(model_name, device=device, compute_type=compute_type,
                         cpu_threads=(settings.whisper_cpu_threads or 0))
    log.info("Whisper model ready: %s (device=%s compute=%s)", model_name, device, compute_type)
    return model


# ── Transcription ────────────────────────────────────────────────────────────

def _transcribe(model: WhisperModel, audio_np: np.ndarray) -> str:
    """Run Whisper on a float32 mono 16 kHz array. Returns text or empty str."""
    from app.bot.asr_filters import rms_too_quiet, is_hallucination
    # Silence gate: never feed (near-)silent audio to Whisper - it hallucinates
    # stock phrases ("Thank you", "Hello") when nobody is actually speaking.
    if rms_too_quiet(audio_np):
        return ""
    buf = io.BytesIO()
    pcm = (np.clip(audio_np, -1.0, 1.0) * 32767).astype(np.int16)
    wavfile.write(buf, SAMPLE_RATE, pcm)
    buf.seek(0)
    segs, _ = model.transcribe(
        buf,
        language="en",
        beam_size=1,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
        # Anti-hallucination (mirror the WebRTC path): no cross-chunk history,
        # drop low-confidence/silent segments, deterministic decoding.
        condition_on_previous_text=False,
        no_speech_threshold=settings.whisper_no_speech_threshold,
        log_prob_threshold=settings.whisper_log_prob_threshold,
        temperature=0.0,
    )
    text = " ".join(s.text.strip() for s in segs).strip()
    if is_hallucination(text):
        return ""
    return text


# ── AudioTranscriber ─────────────────────────────────────────────────────────

class AudioTranscriber:
    """
    Captures system audio via WASAPI loopback and transcribes it with Whisper.

    Architecture:
      recorder_thread  →  _raw_q (numpy chunks)
      transcribe_executor  →  drains _raw_q, runs Whisper, pushes to transcript_queue

    get_speaker_fn: callable() -> str | None  — injected by the manager so
    each transcript segment is tagged with whoever was speaking at that moment.
    """

    def __init__(
        self,
        transcript_queue: asyncio.Queue,
        loop: asyncio.AbstractEventLoop,
        get_speaker_fn: Callable[[], str | None] | None = None,
    ):
        self._queue = transcript_queue
        self._loop = loop
        self._get_speaker = get_speaker_fn or (lambda: None)
        self._stop_event = threading.Event()
        # Set while the bot is injecting TTS audio so the loopback Whisper pass
        # skips those chunks — prevents the bot's own speech from being
        # re-transcribed as a duplicate (garbled) transcript entry.
        self._tts_active = threading.Event()
        self._recorder_thread: threading.Thread | None = None
        self._transcribe_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="Whisper"
        )
        self._chunk_frames = SAMPLE_RATE * settings.audio_chunk_seconds

    def set_tts_active(self, active: bool) -> None:
        """Signal that the bot is injecting TTS audio into the WebRTC stream.

        While active, loopback Whisper chunks are suppressed so the bot's own
        synthesised speech is never re-transcribed as a second transcript row.
        Call set_tts_active(True) before inject_audio and set_tts_active(False)
        after the audio has finished playing (include tail-off buffer).
        """
        if active:
            self._tts_active.set()
            log.debug("[audio] TTS suppression ON")
        else:
            self._tts_active.clear()
            log.debug("[audio] TTS suppression OFF")

    def start(self) -> None:
        self._stop_event.clear()
        self._recorder_thread = threading.Thread(
            target=self._record_loop, daemon=True, name="Recorder"
        )
        self._recorder_thread.start()
        log.info("AudioTranscriber started (chunk=%ds)", settings.audio_chunk_seconds)

    def stop(self) -> None:
        self._stop_event.set()
        if self._recorder_thread:
            self._recorder_thread.join(timeout=6)
        self._transcribe_executor.shutdown(wait=False, cancel_futures=True)
        log.info("AudioTranscriber stopped")

    # ── Recording loop (dedicated thread, never touches Whisper) ──────────────

    def _record_loop(self) -> None:
        model = get_whisper_model()  # shared singleton
        warnings.filterwarnings("ignore", category=UserWarning, module="soundcard")

        mics = sc.all_microphones(include_loopback=True)
        loopback = next((m for m in mics if getattr(m, "isloopback", False)), None)
        if not loopback:
            loopback = mics[0] if mics else None
        if not loopback:
            log.error("No loopback audio device found — transcription disabled")
            return

        log.info("Loopback recorder: %s", loopback.name)
        try:
            with loopback.recorder(
                samplerate=SAMPLE_RATE, channels=1, blocksize=512
            ) as recorder:
                log.info("Recording... (Whisper runs in parallel thread)")
                buf: list[np.ndarray] = []
                buf_frames = 0

                while not self._stop_event.is_set():
                    chunk = recorder.record(numframes=512)  # ~32 ms, non-blocking
                    buf.append(chunk)
                    buf_frames += len(chunk)

                    if buf_frames >= self._chunk_frames:
                        audio = np.concatenate(buf).flatten()
                        buf, buf_frames = [], 0
                        # Snapshot speaker and TTS-suppression flag NOW (before
                        # inference delay) so they reflect the moment of capture.
                        speaker = self._get_speaker()
                        suppress = self._tts_active.is_set()
                        # Submit to Whisper thread — recording continues immediately
                        self._transcribe_executor.submit(
                            self._transcribe_and_emit, model, audio, speaker, suppress
                        )
        except Exception as exc:
            log.error("Recorder failed: %s", exc)

    # ── Transcription (runs in executor, never blocks recording) ─────────────

    def _transcribe_and_emit(self, model, audio_np, speaker, suppress: bool = False):
        try:
            if suppress:
                # Bot TTS was active when this chunk was captured — skip it to
                # prevent the bot's own synthesised audio from appearing as a
                # duplicate (garbled) transcript entry.
                log.debug("[audio] Skipping Whisper chunk — TTS was active during capture")
                return
            text = _transcribe(model, audio_np)
            if text:
                log.info("[%s] %s", speaker or "?", text)
                asyncio.run_coroutine_threadsafe(
                    self._queue.put((speaker, text)), self._loop
                )
        except Exception as exc:
            log.error("Transcription error: %s", exc)
