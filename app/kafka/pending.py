"""
pending.py — In-flight Kafka request registry.

When the bot publishes to the input topic it registers a Future here.
When the response consumer receives the matching correlation_id it resolves
that Future, unblocking _kafka_request() in chat.py.

When ``kafka_ignore_correlation_id`` is enabled, the consumer instead calls
``resolve_oldest(meeting_id, ...)`` — it speaks whatever reply_text arrives by
resolving the oldest still-waiting request for that meeting, regardless of the
correlation_id on the message.
"""
from __future__ import annotations

import asyncio
import logging

log = logging.getLogger(__name__)

# correlation_id -> (Future[str], meeting_id | None)
_pending: dict[str, tuple[asyncio.Future, int | None]] = {}


def register(correlation_id: str, meeting_id: int | None = None) -> asyncio.Future:
    """Create and register a Future. Caller awaits it with a timeout.

    ``meeting_id`` lets ``resolve_oldest`` scope correlation-id-agnostic
    resolution to the right meeting so concurrent meetings don't cross-wire.
    """
    loop = asyncio.get_event_loop()
    fut: asyncio.Future[str] = loop.create_future()
    _pending[correlation_id] = (fut, meeting_id)
    log.debug("[kafka.pending] registered %s (%d in-flight)", correlation_id[:8], len(_pending))
    return fut


def is_pending(correlation_id: str) -> bool:
    """True if a Future is registered and still awaiting for this id."""
    entry = _pending.get(correlation_id)
    return entry is not None and not entry[0].done()


def resolve(correlation_id: str, reply_text: str) -> bool:
    """Resolve the Future — called by the response consumer on receipt.

    Returns True if a waiting Future was found and resolved, else False
    (so the consumer can log a correlation-id mismatch instead of silently
    dropping the reply).
    """
    entry = _pending.pop(correlation_id, None)
    if entry is None or entry[0].done():
        log.warning(
            "[kafka.pending] no in-flight request for cid=%s (in-flight: %s) "
            "- reply dropped (correlation_id mismatch or already timed out)",
            correlation_id[:8], [k[:8] for k in _pending],
        )
        return False
    entry[0].set_result(reply_text)
    log.debug("[kafka.pending] resolved %s", correlation_id[:8])
    return True


def resolve_oldest(meeting_id: int | None, reply_text: str) -> bool:
    """Resolve the OLDEST still-waiting request, ignoring correlation_id.

    Used when ``kafka_ignore_correlation_id`` is on: the bot speaks whatever
    reply comes back. When ``meeting_id`` is given, only requests registered
    for that meeting (or with no meeting_id) are considered, so concurrent
    meetings stay isolated. Dict insertion order = arrival order = "oldest".

    Returns True if a Future was resolved, else False.
    """
    for cid, (fut, mid) in _pending.items():
        if fut.done():
            continue
        if meeting_id is not None and mid is not None and mid != meeting_id:
            continue
        _pending.pop(cid, None)
        fut.set_result(reply_text)
        log.info(
            "[kafka.pending] resolved OLDEST cid=%s (ignore_correlation_id) "
            "meeting=%s", cid[:8], meeting_id,
        )
        return True
    log.warning(
        "[kafka.pending] resolve_oldest: no in-flight request for meeting=%s "
        "- reply dropped", meeting_id,
    )
    return False


def cancel_all() -> None:
    """Cancel all in-flight futures — called on shutdown or session end."""
    for fut, _mid in _pending.values():
        if not fut.done():
            fut.cancel()
    _pending.clear()
    log.debug("[kafka.pending] all pending futures cancelled")
