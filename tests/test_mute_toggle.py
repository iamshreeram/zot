"""
Tests for the bot mic mute/unmute toggle (#mute-toggle).

- manager.set_bot_mute: no-session, mute, unmute, error handling.
- POST /api/meetings/{id}/mute: 404 without a bot, JSON round-trip with one.
"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.auth import hash_password
from app.bot import manager
from app.bot.manager import BotSession
from app.models import User, UserRole


def _fake_session(meeting_db_id=1, meeting_id="123"):
    adapter = MagicMock()
    adapter.mute_mic = AsyncMock()
    adapter.unmute_mic = AsyncMock()
    session = BotSession(meeting_db_id, meeting_id, adapter)
    session.page = MagicMock()  # non-None => "ready"
    return session, adapter


# ── manager.set_bot_mute ──────────────────────────────────────────────────────

async def test_set_bot_mute_no_active_bot():
    result = await manager.set_bot_mute(999, True)
    assert result == {"ok": False, "reason": "no_active_bot", "muted": None}


async def test_set_bot_mute_not_ready_when_page_missing():
    session, _ = _fake_session()
    session.page = None
    manager._active_bots[1] = session
    result = await manager.set_bot_mute(1, True)
    assert result["ok"] is False and result["reason"] == "not_ready"


async def test_set_bot_mute_mutes():
    session, adapter = _fake_session()
    manager._active_bots[1] = session
    result = await manager.set_bot_mute(1, True)
    assert result == {"ok": True, "muted": True}
    adapter.mute_mic.assert_awaited_once_with(session.page)
    adapter.unmute_mic.assert_not_awaited()
    assert session.muted is True


async def test_set_bot_mute_unmutes():
    session, adapter = _fake_session()
    session.muted = True
    manager._active_bots[1] = session
    result = await manager.set_bot_mute(1, False)
    assert result == {"ok": True, "muted": False}
    adapter.unmute_mic.assert_awaited_once_with(session.page)
    adapter.mute_mic.assert_not_awaited()
    assert session.muted is False


async def test_set_bot_mute_handles_adapter_error():
    session, adapter = _fake_session()
    adapter.unmute_mic.side_effect = RuntimeError("zoom exploded")
    manager._active_bots[1] = session
    result = await manager.set_bot_mute(1, False)
    assert result["ok"] is False and result["reason"] == "error"


# ── endpoint ──────────────────────────────────────────────────────────────────

async def _login(client, db_session, username="tester", password="password123"):
    db_session.add(User(username=username, password_hash=hash_password(password),
                        role=UserRole.USER))
    await db_session.commit()
    r = await client.post("/auth/login",
                          data={"username": username, "password": password})
    assert r.status_code in (200, 302, 303)


async def test_mute_endpoint_404_without_bot(client, db_session):
    await _login(client, db_session)
    r = await client.post("/api/meetings/1/mute", data={"muted": "true"})
    assert r.status_code == 404


async def test_mute_endpoint_toggles(client, db_session):
    await _login(client, db_session)
    session, adapter = _fake_session(meeting_db_id=42)
    manager._active_bots[42] = session

    r = await client.post("/api/meetings/42/mute", data={"muted": "true"})
    assert r.status_code == 200
    assert r.json() == {"ok": True, "muted": True}
    adapter.mute_mic.assert_awaited_once()

    r = await client.post("/api/meetings/42/mute", data={"muted": "false"})
    assert r.json() == {"ok": True, "muted": False}
    adapter.unmute_mic.assert_awaited_once()
