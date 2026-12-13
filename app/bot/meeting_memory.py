"""
meeting_memory.py — rolling, bounded per-meeting summary memory (issue #83).

Long meetings overflow the raw transcript context window. This keeps an evolving
summary of everything *older* than the recent raw window, so replies stay
context-aware for the whole meeting without unbounded prompt growth.

Design:
- The most recent lines are always shown raw (handled by the caller).
- Older lines are periodically "folded" into a single bounded summary.
- Folding calls an injectable ``summarize_fn`` (defaults to the LLM summarizer),
  so this module is fully unit-testable with a deterministic fake.
- Degrades gracefully: if summarization is unavailable/fails, the prior summary
  is kept and pending lines are capped so memory never grows without bound.
"""
from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

log = logging.getLogger(__name__)

SummarizeFn = Callable[[str], Awaitable[str]]

# Sentinels the LLM summarizer returns when it can't actually summarize.
# Treat these as failures so we never poison the rolling summary with them.
_ERROR_MARKERS = (
    "No LLM configured",
    "Summary generation failed",
    "No transcript content",
)


def _looks_like_error(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    return any(m.lower() in t.lower() for m in _ERROR_MARKERS)


class MeetingMemory:
    """Maintains a bounded, rolling summary for a single meeting."""

    def __init__(
        self,
        summarize_fn: SummarizeFn | None = None,
        *,
        max_summary_chars: int = 1200,
        fold_every: int = 20,
        max_pending: int = 200,
    ) -> None:
        self._summarize = summarize_fn  # resolved lazily to avoid import cycles
        self.max_summary_chars = max_summary_chars
        self.fold_every = fold_every
        self.max_pending = max_pending

        self.summary: str = ""
        self.folded_count: int = 0          # transcript lines already folded in
        self._pending: list[str] = []       # lines awaiting the next fold

    # ── feeding ────────────────────────────────────────────────────────────
    def add_lines(self, lines: list[str]) -> None:
        """Queue already-formatted transcript lines ('[Speaker]: text') to fold."""
        for ln in lines:
            ln = (ln or "").strip()
            if ln:
                self._pending.append(ln)
        # Bound memory: if summarization keeps failing, drop the oldest pending.
        if len(self._pending) > self.max_pending:
            drop = len(self._pending) - self.max_pending
            del self._pending[:drop]

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def should_fold(self) -> bool:
        return len(self._pending) >= self.fold_every

    # ── folding ────────────────────────────────────────────────────────────
    async def _resolve_summarizer(self) -> SummarizeFn:
        if self._summarize is not None:
            return self._summarize
        from app.bot.summarizer import summarize_transcript  # lazy: avoid cycle
        self._summarize = summarize_transcript
        return self._summarize

    async def fold(self, force: bool = False) -> bool:
        """Fold pending lines into the rolling summary.

        Returns True if the summary was updated. No-op when there is nothing
        pending, or when below the fold threshold and not forced.
        """
        if not self._pending:
            return False
        if not force and not self.should_fold():
            return False

        summarize = await self._resolve_summarizer()
        material = ""
        if self.summary:
            material += f"Summary so far:\n{self.summary}\n\n"
        material += "New transcript:\n" + "\n".join(self._pending)

        try:
            result = await summarize(material)
        except Exception as exc:  # noqa: BLE001 — degrade gracefully
            log.debug("[memory] summarize failed, keeping prior summary: %s", exc)
            return False

        if _looks_like_error(result):
            log.debug("[memory] summarizer unavailable; keeping prior summary")
            return False

        self.summary = self._bound(result)
        self.folded_count += len(self._pending)
        self._pending.clear()
        return True

    def _bound(self, text: str) -> str:
        text = (text or "").strip()
        if len(text) > self.max_summary_chars:
            # Trim on a word boundary and mark truncation.
            text = text[: self.max_summary_chars].rsplit(" ", 1)[0].rstrip() + "\u2026"
        return text

    # ── output ─────────────────────────────────────────────────────────────
    def context_block(self) -> str:
        """Return the summary formatted for prompt injection ('' if none)."""
        if not self.summary:
            return ""
        return f"=== MEETING SUMMARY SO FAR ===\n{self.summary}"
