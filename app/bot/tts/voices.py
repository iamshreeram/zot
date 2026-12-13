"""voices.py — Custom voice registry for TTS voice cloning.

Stores uploaded WAV files in the ``voices/`` directory and tracks them
in a ``voices/registry.json`` file.  Voices persist across restarts.

Kyutai’s pocket-tts can clone any voice from a WAV sample — just pass
the file path as ``--voice`` instead of a built-in name.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

log = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────

VOICES_DIR = Path(__file__).resolve().parent.parent.parent.parent / "voices"
REGISTRY_FILE = VOICES_DIR / "registry.json"

# Kyutai built-in voices (always available, not stored as files)
BUILTIN_VOICES = [
    "alba", "marius", "javert", "jean",
    "fantine", "cosette", "eponine", "azelma",
]


# ── Registry I/O ──────────────────────────────────────────────────

def _ensure_dir() -> None:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)


def _load_registry() -> dict[str, str]:
    """Load {name: filename} mapping from disk.

    Handles both legacy format ({name: filename}) and new format
    ({name: {filename: ..., profile: ...}}).
    """
    if not REGISTRY_FILE.exists():
        return {}
    try:
        raw = json.loads(REGISTRY_FILE.read_text())
        result = {}
        for name, value in raw.items():
            if isinstance(value, str):
                result[name] = value  # legacy format
            elif isinstance(value, dict):
                result[name] = value.get("filename", f"{name}.wav")
            else:
                log.warning("[voices] Skipping invalid entry '%s'", name)
        return result
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("[voices] Failed to load registry: %s", exc)
        return {}


def _save_registry(registry: dict[str, str]) -> None:
    """Save registry in the new {name: {filename: ...}} format."""
    _ensure_dir()
    # Read existing to preserve profile data
    existing = {}
    if REGISTRY_FILE.exists():
        try:
            existing = json.loads(REGISTRY_FILE.read_text())
        except (json.JSONDecodeError, OSError):
            pass

    output = {}
    for name, filename in registry.items():
        if name in existing and isinstance(existing[name], dict):
            output[name] = {**existing[name], "filename": filename}
        else:
            output[name] = {"filename": filename, "profile": {}}

    REGISTRY_FILE.write_text(json.dumps(output, indent=2))


# ── Public API ────────────────────────────────────────────────────

def list_custom_voices() -> list[dict[str, str]]:
    """Return list of custom voices whose WAV file actually exists on disk.

    Registry entries whose .wav is missing (e.g. after a pod restart wiped the
    ephemeral voices dir, or a stale baked registry) are skipped so the UI never
    shows a phantom voice that can't actually speak.
    """
    registry = _load_registry()
    return [
        {"name": name, "filename": filename}
        for name, filename in sorted(registry.items())
        if (VOICES_DIR / filename).exists()
    ]


def get_all_voice_names() -> list[str]:
    """Return all available voice names (built-in + custom-with-file)."""
    custom_names = [
        f"custom:{name}"
        for name, filename in _load_registry().items()
        if (VOICES_DIR / filename).exists()
    ]
    return BUILTIN_VOICES + custom_names


def resolve_voice(voice_key: str) -> str:
    """Resolve a voice key to the value Kyutai expects.

    Built-in voice:  "alba"           → "alba"
    Custom voice:    "custom:my-voice" → "/abs/path/to/voices/my-voice.wav"
    """
    if not voice_key.startswith("custom:"):
        return voice_key  # built-in name, pass through

    name = voice_key.removeprefix("custom:")
    registry = _load_registry()
    filename = registry.get(name)
    if not filename:
        raise ValueError(f"Custom voice '{name}' not found in registry")

    path = VOICES_DIR / filename
    if not path.exists():
        raise ValueError(f"Voice file missing: {path}")

    return str(path)


def _convert_pcm16_python(source_path: Path, dest: Path) -> None:
    """Convert any WAV/audio to mono 24kHz PCM-16 using soundfile (no ffmpeg).

    pocket-tts's voice loader only reads PCM-16 WAVs; float/IEEE WAVs fail
    cloning with 'unknown format: 3'. Trims to the loudest ~10s if long.
    """
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(source_path), dtype="float32", always_2d=False)
    if getattr(data, "ndim", 1) == 2:
        data = data.mean(axis=1)
    # Trim to loudest ~10s window if clip is long
    if sr and len(data) / sr > 12:
        win = int(sr * 0.5)
        best_i, best_rms = 0, 0.0
        for i in range(0, len(data) - win, win):
            rms = float(np.sqrt(np.mean(data[i:i + win] ** 2)))
            if rms > best_rms:
                best_i, best_rms = i, rms
        start = max(0, best_i - int(sr * 5))
        data = data[start:start + int(sr * 10)]
    # Resample to 24kHz (linear)
    target = 24000
    if sr and sr != target:
        n = int(len(data) * target / sr)
        if n > 0:
            data = np.interp(np.linspace(0, len(data), n, endpoint=False),
                             np.arange(len(data)), data).astype("float32")
    # float32 [-1,1] -> int16 PCM
    peak = float(np.max(np.abs(data))) if len(data) else 0.0
    if peak > 0:
        data = data / peak * 0.95
    pcm16 = (np.clip(data, -1.0, 1.0) * 32767.0).astype("int16")
    sf.write(str(dest), pcm16, target, subtype="PCM_16")
    log.info("[voices] Converted to mono 24kHz PCM-16 -> %s (%d samples)", dest.name, len(pcm16))


def _preprocess_voice(source_path: Path, dest: Path) -> None:
    """Denoise, trim to best ~10s segment, convert mono 24kHz PCM-16.

    Uses ffmpeg when available (adds denoising). When ffmpeg is absent, falls
    back to a pure-Python conversion to mono 24kHz PCM-16 (soundfile) — this is
    REQUIRED because pocket-tts's voice loader only accepts PCM-16 WAVs; a raw
    copy of a float/IEEE WAV fails cloning with 'unknown format: 3'.
    """
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        log.warning("[voices] ffmpeg not found — converting to mono 24kHz PCM-16 via soundfile")
        _convert_pcm16_python(source_path, dest)
        return

    # Step 1: find best 10s segment by loudness (RMS energy)
    try:
        import scipy.io.wavfile as wavfile
        import numpy as np

        rate, data = wavfile.read(str(source_path))
        if data.ndim == 2:
            data = data.mean(axis=1).astype(np.int16)

        duration = len(data) / rate
        if duration > 12:
            # Scan 0.5s windows, pick loudest region center
            window = rate // 2
            best_i, best_rms = 0, 0.0
            for i in range(0, len(data) - window, window):
                rms = float(np.sqrt(np.mean(data[i : i + window].astype(float) ** 2)))
                if rms > best_rms:
                    best_i, best_rms = i, rms
            start_s = max(0.0, best_i / rate - 5.0)
            trim_args = ["-ss", str(start_s), "-t", "10"]
            log.info("[voices] Trimming to %.1fs-%.1fs (loudest segment)", start_s, start_s + 10)
        else:
            trim_args = []
    except Exception as exc:
        log.warning("[voices] Could not analyse WAV for trimming: %s", exc)
        trim_args = []

    # Step 2: ffmpeg — denoise + highpass + lowpass + normalise + resample
    cmd = [
        ffmpeg, "-y",
        *trim_args,
        "-i", str(source_path),
        "-af", "afftdn=nf=-25:nr=20:nt=w,highpass=f=80,lowpass=f=8000,dynaudnorm=p=0.9",
        "-ar", "24000", "-ac", "1", "-sample_fmt", "s16",
        str(dest),
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=30)
    if result.returncode != 0:
        log.warning("[voices] ffmpeg failed (%s) — converting via soundfile", result.stderr[:200])
        _convert_pcm16_python(source_path, dest)
    else:
        log.info("[voices] Preprocessed voice: denoised + mono 24kHz → %s", dest.name)


def _normalize_words(text: str) -> list[str]:
    """Lowercase + strip punctuation -> word list for fuzzy comparison."""
    import re
    return re.findall(r"[a-z0-9']+", (text or "").lower())


def verify_voice_sample(wav_path: Path, expected_text: str) -> tuple[bool, str, float]:
    """Transcribe a saved WAV (STT) and fuzzy-compare it to the read script.

    Returns ``(passed, heard_text, similarity)`` where similarity is 0-1.
    On any STT failure (model not ready, etc.) returns ``(True, "", 1.0)`` so a
    transcription hiccup never blocks a legitimate save.
    """
    from difflib import SequenceMatcher
    from app.config import settings

    exp_words = _normalize_words(expected_text)
    if not exp_words:
        return True, "", 1.0
    try:
        import numpy as np
        import soundfile as sf
        from app.bot.webrtc_audio import transcribe_audio_chunk

        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if getattr(data, "ndim", 1) == 2:
            data = data.mean(axis=1)
        if sr and sr != 16000:  # whisper wants 16kHz
            n = int(len(data) * 16000 / sr)
            if n > 0:
                data = np.interp(np.linspace(0, len(data), n, endpoint=False),
                                 np.arange(len(data)), data).astype("float32")
        heard = (transcribe_audio_chunk(data.astype("float32").tobytes(), 16000) or "").strip()
    except Exception as exc:
        log.warning("[voices] STT verify skipped (%s)", exc)
        return True, "", 1.0

    heard_words = _normalize_words(heard)
    ratio = SequenceMatcher(None, exp_words, heard_words).ratio()
    log.info("[voices] verify similarity=%.2f (threshold=%.2f) heard=%r",
             ratio, settings.voice_verify_threshold, heard[:120])
    return (ratio >= settings.voice_verify_threshold), heard, ratio


def save_voice(name: str, source_path: Path) -> str:
    """Preprocess a WAV file (denoise, trim, resample) and register it.

    Returns the voice key ("custom:<name>") for use in the dropdown.
    """
    _ensure_dir()

    # Sanitise name: lowercase, alphanumeric + hyphens only
    safe_name = "-".join(name.lower().split())
    safe_name = "".join(c for c in safe_name if c.isalnum() or c == "-")
    if not safe_name:
        raise ValueError("Voice name must contain at least one alphanumeric character")

    if safe_name in BUILTIN_VOICES:
        raise ValueError(f"'{safe_name}' conflicts with a built-in voice name")

    filename = f"{safe_name}.wav"
    dest = VOICES_DIR / filename
    # Preprocess: denoise, trim to best 10s, mono 24kHz
    _preprocess_voice(source_path, dest)

    registry = _load_registry()
    registry[safe_name] = filename
    _save_registry(registry)

    log.info("[voices] Saved custom voice '%s' → %s", safe_name, dest)
    return f"custom:{safe_name}"


def delete_voice(name: str) -> bool:
    """Remove a custom voice from registry and delete its WAV file."""
    registry = _load_registry()
    filename = registry.pop(name, None)
    if not filename:
        return False

    wav_path = VOICES_DIR / filename
    if wav_path.exists():
        wav_path.unlink()

    _save_registry(registry)
    log.info("[voices] Deleted custom voice '%s'", name)
    return True
