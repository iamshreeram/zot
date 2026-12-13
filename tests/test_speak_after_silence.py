"""
Tests for the turn-taking gate: the bot waits for the human speaker to pause
before it speaks (BotSession._wait_for_speaking_gap), so it doesn't interrupt.

The method only reads ``self._last_human_speech_ts`` and the config flags, so we
exercise it as an unbound method with a lightweight stand-in ``self``.
"""
import time
import types

import pytest

from app.bot.manager import BotSession
from app.config import settings


def _fake_self(last_ts: float):
    return types.SimpleNamespace(_last_human_speech_ts=last_ts)


@pytest.mark.asyncio
async def test_no_wait_when_disabled(monkeypatch):
    monkeypatch.setattr(settings, "speak_wait_for_silence", False)
    t0 = time.monotonic()
    await BotSession._wait_for_speaking_gap(_fake_self(time.monotonic()))
    assert time.monotonic() - t0 < 0.15  # returns immediately


@pytest.mark.asyncio
async def test_no_wait_when_no_human_has_spoken(monkeypatch):
    monkeypatch.setattr(settings, "speak_wait_for_silence", True)
    monkeypatch.setattr(settings, "speak_silence_quiet_s", 1.0)
    monkeypatch.setattr(settings, "speak_wait_max_s", 5.0)
    t0 = time.monotonic()
    await BotSession._wait_for_speaking_gap(_fake_self(0.0))  # nobody spoke yet
    assert time.monotonic() - t0 < 0.15


@pytest.mark.asyncio
async def test_waits_for_quiet_gap(monkeypatch):
    monkeypatch.setattr(settings, "speak_wait_for_silence", True)
    monkeypatch.setattr(settings, "speak_silence_quiet_s", 0.5)
    monkeypatch.setattr(settings, "speak_wait_max_s", 5.0)
    # Human spoke "just now" -> bot must wait ~0.5s for the gap to open.
    t0 = time.monotonic()
    await BotSession._wait_for_speaking_gap(_fake_self(time.monotonic()))
    elapsed = time.monotonic() - t0
    assert 0.4 <= elapsed <= 1.2


@pytest.mark.asyncio
async def test_gives_up_after_max_wait(monkeypatch):
    monkeypatch.setattr(settings, "speak_wait_for_silence", True)
    monkeypatch.setattr(settings, "speak_silence_quiet_s", 10.0)  # never reached
    monkeypatch.setattr(settings, "speak_wait_max_s", 0.5)
    # Quiet window (10s) never opens within max_wait (0.5s) -> speak anyway at ~0.5s.
    t0 = time.monotonic()
    await BotSession._wait_for_speaking_gap(_fake_self(time.monotonic()))
    elapsed = time.monotonic() - t0
    assert 0.4 <= elapsed <= 1.0
