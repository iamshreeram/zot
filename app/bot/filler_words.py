"""
filler_words.py — detect characteristic filler words / verbal tics in a
transcript (issue #85).

Pure, dependency-free text analysis so it is trivially unit-testable and safe to
call on the enrollment transcript (the STT of the read-aloud sample). Surfacing a
speaker's fillers helps them improve their recording and can seed the persona's
verbal-tic feature.

No PII: only generic filler tokens from a fixed lexicon are ever returned — never
arbitrary words from the transcript.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Curated English filler / discourse-marker lexicon. Multi-word entries are
# matched as phrases. Kept conservative to avoid flagging ordinary speech.
_SINGLE_WORD_FILLERS: tuple[str, ...] = (
    "um", "uh", "erm", "er", "ah", "hmm", "mhm", "uhh", "umm",
    "like", "basically", "actually", "literally", "honestly",
    "obviously", "essentially", "seriously", "anyway", "anyways",
    "well", "so", "right", "okay", "ok", "yeah", "hey",
)
_MULTI_WORD_FILLERS: tuple[str, ...] = (
    "you know", "i mean", "sort of", "kind of", "kinda", "gonna",
    "i guess", "or something", "and stuff", "at the end of the day",
    "to be honest", "as such",
)

_WORD_RE = re.compile(r"[a-z']+")


@dataclass
class FillerReport:
    """Result of analyzing a transcript for fillers."""
    fillers: list[dict] = field(default_factory=list)  # [{"phrase","count"}], desc by count
    total_words: int = 0
    filler_count: int = 0
    filler_rate: float = 0.0  # filler_count / total_words, rounded to 4dp

    def as_dict(self) -> dict:
        return {
            "fillers": self.fillers,
            "total_words": self.total_words,
            "filler_count": self.filler_count,
            "filler_rate": self.filler_rate,
        }


def detect_fillers(text: str | None) -> FillerReport:
    """Analyze ``text`` and return the fillers present, sorted by frequency.

    Case-insensitive. Multi-word phrases are counted first and their spans are
    removed so their component words aren't double-counted (e.g. "you know"
    won't also bump a standalone "know"). Returns an empty report for empty
    input.
    """
    if not text or not text.strip():
        return FillerReport()

    lowered = text.lower()
    counts: dict[str, int] = {}

    # Multi-word phrases first; blank out matched spans to avoid double counting.
    for phrase in _MULTI_WORD_FILLERS:
        pat = re.compile(r"\b" + re.escape(phrase) + r"\b")
        n = len(pat.findall(lowered))
        if n:
            counts[phrase] = counts.get(phrase, 0) + n
            lowered = pat.sub(" ", lowered)

    # Total words counted on the ORIGINAL text (before blanking) for an honest rate.
    total_words = len(_WORD_RE.findall(text.lower()))

    # Single-word fillers on the (phrase-stripped) remainder.
    tokens = _WORD_RE.findall(lowered)
    single = set(_SINGLE_WORD_FILLERS)
    for tok in tokens:
        if tok in single:
            counts[tok] = counts.get(tok, 0) + 1

    fillers = sorted(
        ({"phrase": p, "count": c} for p, c in counts.items()),
        key=lambda d: (-d["count"], d["phrase"]),
    )
    filler_count = sum(counts.values())
    rate = round(filler_count / total_words, 4) if total_words else 0.0
    return FillerReport(
        fillers=fillers,
        total_words=total_words,
        filler_count=filler_count,
        filler_rate=rate,
    )
