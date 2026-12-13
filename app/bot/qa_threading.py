"""
qa_threading.py — helpers for accurate Q&A threading (issue #82, accurate pass).

The bot's spoken reply is captured back by Whisper as `'Bot'` transcript rows,
but that text is approximate and arrives in fragments. For accurate threading we
instead persist an *authoritative* reply row (exact text + correlation_id) at
reply-time, and then suppress the Whisper echo so the flat transcript doesn't
show the reply twice.

These are pure functions so the matching logic is trivially unit-testable and
safe to call from the transcript hot-path.
"""
from __future__ import annotations

import re

_WORD_RE = re.compile(r"[a-z0-9']+")


def normalize(text: str) -> str:
    """Lowercase, keep word tokens only, collapse whitespace."""
    return " ".join(_WORD_RE.findall((text or "").lower()))


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def is_echo_of(fragment: str, reply_norm: str, *, min_words: int = 3) -> bool:
    """True if ``fragment`` looks like a piece of the authoritative ``reply_norm``.

    Whisper captures the bot's TTS in fragments, so a fragment is an echo when
    its tokens appear as a contiguous run inside the reply. Very short fragments
    (< ``min_words``) are ignored to avoid nuking real short human utterances
    that happen to share a word or two with the reply.
    """
    frag_tokens = _tokens(fragment)
    if len(frag_tokens) < min_words:
        return False
    if not reply_norm:
        return False
    # contiguous-subsequence check via substring on the normalized strings
    frag = " ".join(frag_tokens)
    return frag in reply_norm


def is_echo_of_any(fragment: str, recent_norms, *, min_words: int = 3) -> bool:
    """True if the fragment echoes ANY of the recent authoritative replies."""
    return any(is_echo_of(fragment, r, min_words=min_words) for r in recent_norms)


def is_bot_speaker(speaker: str | None, bot_name: str) -> bool:
    """Robust bot-speaker detection.

    Whisper often labels the bot literally as ``'Bot'`` even when the configured
    bot_name is e.g. ``'ZBot'`` — so match the configured name AND the bare
    word 'bot'. This is why the naive ``speaker.lower() == bot_name.lower()``
    check missed every real reply row.
    """
    s = (speaker or "").strip().lower()
    return s in {bot_name.strip().lower(), "bot"} if s else False
