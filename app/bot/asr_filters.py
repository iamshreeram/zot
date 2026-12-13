"""asr_filters.py - silence gate + decode-loop guard for Whisper output.

Whisper invents text when fed silent or near-silent audio. The PRIMARY defense
is the RMS energy gate: if a chunk has no real audio energy, we never run
Whisper on it, so silence-hallucinations can't happen in the first place.

We deliberately do NOT blocklist real words. Fillers like "yeah", "okay",
"thank you", "hello", "so", "bye" are genuine meeting speech - censoring them
would make the transcript robotic. The only text-level filter is a conservative
guard against degenerate DECODE LOOPS (e.g. "two three two three two three",
"you you you you") that Whisper emits as artifacts and humans never actually say.
"""
from __future__ import annotations

import os
import re
from collections import Counter

import numpy as np

# RMS below this = treat as silence and skip Whisper entirely.
# Audio is float32 PCM in [-1, 1]. ~0.006 is just above digital-silence noise.
RMS_SILENCE_THRESHOLD = float(os.getenv("WHISPER_RMS_GATE", "0.006"))


def rms_too_quiet(audio_np: np.ndarray, threshold: float = RMS_SILENCE_THRESHOLD) -> bool:
    """True if the chunk is (near-)silent and should skip transcription."""
    if audio_np is None or getattr(audio_np, "size", 0) == 0:
        return True
    rms = float(np.sqrt(np.mean(np.square(audio_np.astype(np.float64)))))
    return rms < threshold


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def is_hallucination(text: str) -> bool:
    """True only for degenerate Whisper decode loops - never for real speech.

    Conservative by design: natural filler and short words pass through. Real
    silence is handled upstream by rms_too_quiet(), so this only needs to catch
    obvious repeat-loop artifacts
    """
    norm = _normalize(text)
    if not norm:
        return True
    toks = norm.split()
    # Same single token repeated >= 4x: "you you you you".
    # (3 repeats like "no no no" or "hello hello hello" are KEPT - that's human.)
    if len(toks) >= 4 and len(set(toks)) == 1:
        return True
    # Repeated bigram loop: "two three two three two three" (a Whisper artifact).
    # Natural speech almost never repeats the same 2-word pair 3+ times.
    if len(toks) >= 6:
        bigrams = [(toks[i], toks[i + 1]) for i in range(len(toks) - 1)]
        _, top_count = Counter(bigrams).most_common(1)[0]
        if top_count >= 3:
            return True
    return False
