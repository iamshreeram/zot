"""
Tests for the rolling per-meeting summary memory (issue #83).

Uses an injectable fake summarizer so folding is deterministic and no LLM is
needed. Covers: threshold folding, bounded size, incremental continuity,
graceful degradation when the summarizer is unavailable/raises, and pending
back-pressure.
"""
import pytest

from app.bot.meeting_memory import MeetingMemory


def _make_fake(calls):
    """Return an async summarizer that records inputs and echoes a summary."""
    async def _fake(material: str) -> str:
        calls.append(material)
        # Deterministic 'summary': the number of lines seen so far.
        n_new = material.count("[")  # count '[Speaker]' brackets in material
        return f"SUMMARY(seen~{n_new})"
    return _fake


async def test_no_fold_below_threshold():
    calls = []
    mem = MeetingMemory(_make_fake(calls), fold_every=5)
    mem.add_lines([f"[A]: line {i}" for i in range(3)])
    assert not mem.should_fold()
    folded = await mem.fold()
    assert folded is False
    assert calls == []           # summarizer never called
    assert mem.summary == ""
    assert mem.context_block() == ""


async def test_folds_at_threshold():
    calls = []
    mem = MeetingMemory(_make_fake(calls), fold_every=5)
    mem.add_lines([f"[A]: line {i}" for i in range(5)])
    assert mem.should_fold()
    folded = await mem.fold()
    assert folded is True
    assert len(calls) == 1
    assert mem.summary.startswith("SUMMARY")
    assert mem.folded_count == 5
    assert mem.pending_count == 0
    assert "MEETING SUMMARY SO FAR" in mem.context_block()


async def test_force_fold_below_threshold():
    calls = []
    mem = MeetingMemory(_make_fake(calls), fold_every=99)
    mem.add_lines(["[A]: hello"])
    assert not mem.should_fold()
    assert await mem.fold(force=True) is True
    assert mem.folded_count == 1


async def test_incremental_continuity_feeds_prior_summary():
    calls = []
    mem = MeetingMemory(_make_fake(calls), fold_every=2)
    mem.add_lines(["[A]: one", "[B]: two"])
    await mem.fold()
    first_summary = mem.summary
    mem.add_lines(["[A]: three", "[B]: four"])
    await mem.fold()
    # Second fold must include the prior summary in the material (continuity).
    assert "Summary so far:" in calls[1]
    assert first_summary in calls[1]
    assert mem.folded_count == 4


async def test_summary_is_bounded():
    async def _long(_material: str) -> str:
        return "x " * 5000  # ~10k chars
    mem = MeetingMemory(_long, fold_every=1, max_summary_chars=200)
    mem.add_lines(["[A]: hi"])
    await mem.fold()
    assert len(mem.summary) <= 201  # 200 + ellipsis
    assert mem.summary.endswith("\u2026")


async def test_graceful_when_summarizer_raises():
    async def _boom(_material: str) -> str:
        raise RuntimeError("gateway down")
    mem = MeetingMemory(_boom, fold_every=1)
    mem.add_lines(["[A]: hi"])
    ok = await mem.fold()
    assert ok is False
    assert mem.summary == ""          # prior (empty) summary preserved
    assert mem.pending_count == 1     # lines retained for a later retry


async def test_error_sentinels_do_not_poison_summary():
    async def _err(_material: str) -> str:
        return "No LLM configured. Set LLM_API_KEY."
    mem = MeetingMemory(_err, fold_every=1)
    mem.add_lines(["[A]: hi"])
    assert await mem.fold() is False
    assert mem.summary == ""


async def test_pending_is_bounded_under_backpressure():
    async def _boom(_material: str) -> str:
        raise RuntimeError("down")
    mem = MeetingMemory(_boom, fold_every=10, max_pending=50)
    mem.add_lines([f"[A]: line {i}" for i in range(500)])
    # Even though folding fails, pending is capped.
    assert mem.pending_count == 50


async def test_blank_lines_ignored():
    calls = []
    mem = MeetingMemory(_make_fake(calls), fold_every=2)
    mem.add_lines(["", "   ", "[A]: real"])
    assert mem.pending_count == 1
