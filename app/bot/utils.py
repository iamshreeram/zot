"""
utils.py — Shared utility functions for the bot subsystem.

Keeps manager.py focused on orchestration by extracting
pure-function helpers used by the transcript pipeline.
"""

import base64
import struct


def find_new_text(last: str, new: str) -> str:
    """
    Extract only the genuinely new portion of a caption update.

    Mirrors recallai/zoom-meeting-bot's findNewText() algorithm.
    Zoom captions grow incrementally and slide a rolling window — this
    function returns only the delta so each DB row contains unique speech.

    Cases:
      1. Simple append  : "Hello"       + "Hello world"    → "world"
      2. Sliding window : "Hello world" + "world, how are" → "how are"
      3. New utterance  : "Hello"       + "Okay, moving"   → "Okay, moving"
    """
    if not new:
        return ""
    if not last:
        return new

    # Case 1 — new text is a direct extension of last
    if new.startswith(last):
        return new[len(last):].strip()

    # Case 2 — find longest suffix of `last` that is a prefix of `new`
    best_overlap = 0
    for i in range(1, len(last) + 1):
        suffix = last[len(last) - i:]
        if new.startswith(suffix) and i > best_overlap:
            best_overlap = i

    if best_overlap > 0:
        return new[best_overlap:].strip()

    # Case 3 — no overlap: completely new utterance
    return new


def merge_growing(prev: str, new: str) -> str:
    """Merge a cumulative/growing caption into the running utterance text.

    Zoom captions are cumulative (each update repeats the whole utterance so
    far) and occasionally slide a window (dropping leading words on long turns).
    Unlike ``find_new_text`` (which returns only the delta and, appended with a
    space, garbles mid-word growth like "guar"+"anteed" -> "guar anteed"), this
    reconstructs the FULL text directly from the caption, so the stored row is
    always a clean, complete copy of what was said.

    Cases:
      * clean growth  : "the guar"      + "the guaranteed"     -> "the guaranteed"
      * no change     : "hello world"   + "hello"              -> "hello world"
      * sliding window: "a b c d"       + "c d e f"            -> "a b c d e f"
      * disjoint      : "hello"         + "okay then"          -> "hello okay then"
    """
    if not prev:
        return new
    if not new:
        return prev
    # Clean growth (the common case) — new contains everything prev had.
    if new.startswith(prev):
        return new
    # new is fully contained in prev (a shorter/stale repeat) — keep prev.
    if prev.endswith(new) or new in prev:
        return prev
    # Sliding window — longest suffix of prev that is a prefix of new.
    # Require a real overlap (>=3 chars) that either spans a word boundary
    # (contains a space) or is long (>=8 chars), so a coincidental short match
    # ("hello"+"okay" on the 'o') can't stitch words together incorrectly.
    for i in range(min(len(prev), len(new)), 2, -1):
        ov = prev[-i:]
        if ov == new[:i] and (" " in ov or i >= 8):
            return prev + new[i:]
    # Disjoint — treat as a continuation and append with a single space.
    return prev + ("" if prev.endswith(" ") else " ") + new


def wav_playback_seconds(b64_wav: str, tail_buffer: float = 0.6) -> float:
    """Parse a base64-encoded WAV and return its playback duration in seconds.

    Adds `tail_buffer` seconds so the suppression window covers audio tail-off.
    Falls back to 3.0 s on any parse error.
    """
    try:
        raw = base64.b64decode(b64_wav)
        # Standard RIFF/WAVE header offsets (works for PCM int16 and float32)
        channels    = struct.unpack_from("<H", raw, 22)[0]
        sample_rate = struct.unpack_from("<I", raw, 24)[0]
        bits        = struct.unpack_from("<H", raw, 34)[0]
        data_size   = struct.unpack_from("<I", raw, 40)[0]
        bytes_per_sample = (bits // 8) * channels
        return (data_size / (sample_rate * bytes_per_sample)) + tail_buffer
    except Exception:
        return 3.0  # safe default if header can’t be parsed
