"""
Tests for the kafka_ignore_correlation_id escape hatch (pending.resolve_oldest).

When the flag is on, the bot speaks whatever reply_text arrives by resolving the
oldest in-flight request for the meeting, ignoring the correlation_id — while
still keeping concurrent meetings isolated by meeting_id.
"""
import asyncio

import pytest

from app.kafka import pending


@pytest.fixture(autouse=True)
def _clean_registry():
    pending.cancel_all()
    yield
    pending.cancel_all()


@pytest.mark.asyncio
async def test_resolve_oldest_ignores_correlation_id():
    fut = pending.register("cid-real", meeting_id=1)
    # A reply whose correlation_id we never registered still resolves it.
    assert pending.resolve_oldest(1, "spoken text") is True
    assert fut.result() == "spoken text"


@pytest.mark.asyncio
async def test_resolve_oldest_is_fifo():
    f1 = pending.register("cid-1", meeting_id=1)
    f2 = pending.register("cid-2", meeting_id=1)
    assert pending.resolve_oldest(1, "first") is True
    assert f1.result() == "first"
    assert not f2.done()
    assert pending.resolve_oldest(1, "second") is True
    assert f2.result() == "second"


@pytest.mark.asyncio
async def test_resolve_oldest_scoped_by_meeting():
    f_m1 = pending.register("cid-a", meeting_id=1)
    f_m2 = pending.register("cid-b", meeting_id=2)
    # A reply for meeting 2 must NOT resolve meeting 1's request.
    assert pending.resolve_oldest(2, "for m2") is True
    assert f_m2.result() == "for m2"
    assert not f_m1.done()


@pytest.mark.asyncio
async def test_resolve_oldest_meeting_none_matches_any():
    f1 = pending.register("cid-x", meeting_id=7)
    # meeting_id=None (reply had no meeting) resolves the oldest regardless.
    assert pending.resolve_oldest(None, "anything") is True
    assert f1.result() == "anything"


@pytest.mark.asyncio
async def test_resolve_oldest_no_pending_returns_false():
    assert pending.resolve_oldest(1, "nobody waiting") is False


@pytest.mark.asyncio
async def test_normal_resolve_still_works():
    fut = pending.register("cid-keep", meeting_id=3)
    assert pending.is_pending("cid-keep") is True
    assert pending.resolve("cid-keep", "matched") is True
    assert fut.result() == "matched"
    # mismatched cid returns False (unchanged legacy behavior)
    assert pending.resolve("cid-missing", "x") is False
