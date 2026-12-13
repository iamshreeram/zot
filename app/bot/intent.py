"""
intent.py — Classifies a spoken/chat mention into an intent.

  "repeat"   → "say that again" — handled by ZBot itself (re-speak last reply)
  "action_items" → action-item request — local summarizer
  "summarize"→ meeting recap request — route to local summarizer
  "chat"     → conversational reply — route to the LLM brain (Kafka/Ollama/OpenAI-compatible)

Classification is regex-only (~0ms) so it never delays the ack phrase.
"""
from __future__ import annotations

import re
from typing import Literal

# ── Summarize patterns (already in chat.py — replicated here for single import)
_SUMMARIZE_RE = re.compile(
    r"summar(?:ize|ise|y)|recap|key\s+points?|"
    r"what\s+(?:did|was)\s+(?:we|the\s+(?:meeting|call)|discussed)|"
    r"give\s+(?:me\s+)?(?:a\s+)?(?:summary|overview|recap)|"
    r"meeting\s+(?:summary|notes|recap|overview)",
    re.IGNORECASE,
)

# ── Action items patterns ─────────────────────────────────────────────────────
_ACTION_ITEMS_RE = re.compile(
    r"action\s+items?|"
    r"what\s+(?:are\s+)?(?:the\s+)?(?:action|todo|to-do|tasks?)\s*(?:items?|list)?|"
    r"(?:list|show|tell\s+me|give\s+me)\s+(?:the\s+)?(?:action|todo|to-do)\s+items?|"
    r"tasks?\s+(?:from\s+(?:this|the)\s+meeting|identified|so\s+far)|"
    r"what\s+(?:needs?|do\s+we\s+need)\s+to\s+(?:be\s+)?done",
    re.IGNORECASE,
)

# ── Repeat patterns ───────────────────────────────────────────────────
# "can you repeat that", "say that again", "what did you say", "come again",
# "I didn't catch that", "one more time", "sorry, what?" — handled by ZBot
# itself (re-speak the last reply), never sent to the brain.
_REPEAT_RE = re.compile(
    r"\b(?:"
    r"repeat\s+(?:that|it|again|please)|(?:can|could|would)\s+you\s+repeat|"
    r"say\s+(?:that|it)\s+again|come\s+again|one\s+more\s+time|"
    r"what\s+did\s+you\s+(?:say|just\s+say)|"
    r"(?:i\s+)?(?:didn'?t|couldn'?t|can'?t)\s+(?:catch|hear|get)\s+(?:that|you|what)|"
    r"pardon(?:\s+me)?|sorry,?\s+what"
    r")\b",
    re.IGNORECASE,
)

Intent = Literal["repeat", "summarize", "action_items", "chat"]


def classify(text: str) -> Intent:
    """Return the intent for a bot mention. O(1) — pure regex, no I/O."""
    if _REPEAT_RE.search(text):
        return "repeat"
    if _ACTION_ITEMS_RE.search(text):
        return "action_items"
    if _SUMMARIZE_RE.search(text):
        return "summarize"
    return "chat"
