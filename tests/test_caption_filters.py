"""
Tests for captions-mode noise filtering (issue: bot echo + Zoom system messages).

- Zoom emits system lines ("You have turned on live transcription") into the
  caption stream -> must be dropped.
- Zoom captions the bot's own TTS voice (speaker shows as avatar-initial 'Z')
  -> must be dropped as a self-echo, incl. while TTS is active (+ tail).
"""
import asyncio

import pytest

from app.bot.caption import CaptionTranscriber, _is_system_caption


@pytest.mark.parametrize("text", [
    "You have turned on live transcription",
    "Alice has turned on live transcription",
    "This meeting is being recorded",
    "Recording has started",
    "Alice has joined the meeting",
    "Alice has left the meeting",
])
def test_system_captions_detected(text):
    assert _is_system_caption(text) is True


@pytest.mark.parametrize("text", [
    "Let's dive into the roadmap",
    "turn on the lights please",         # 'turn on' but not the system phrase
    "I joined a gym last week",          # 'joined' but not '... the meeting'
    "we should record this decision",    # 'record' but not 'recording has ...'
])
def test_real_speech_not_flagged(text):
    assert _is_system_caption(text) is False


def _ct(bot_name="ZBot"):
    return CaptionTranscriber(asyncio.Queue(), asyncio.new_event_loop(),
                              platform="zoom", bot_name=bot_name)


def test_bot_echo_by_full_name():
    assert _ct()._is_bot_echo("ZBot", "hello") is True


def test_bot_echo_by_avatar_initial():
    # Zoom renders the bot's caption speaker as the avatar initial 'Z'.
    assert _ct()._is_bot_echo("Z", "hello") is True


def test_bot_echo_bare_bot():
    assert _ct()._is_bot_echo("Bot", "hello") is True


def test_real_speaker_not_echo():
    assert _ct()._is_bot_echo("Alice", "hello") is False


def test_echo_while_tts_active_drops_everything():
    ct = _ct()
    ct.set_tts_active(True)
    # Even a real speaker's line is dropped while the bot is speaking (it's the
    # bot's own audio bleeding into captions).
    assert ct._is_bot_echo("Alice", "hello") is True


def test_echo_tail_after_tts():
    ct = _ct()
    ct.set_tts_active(True)
    ct.set_tts_active(False)   # tail window still active
    assert ct._is_bot_echo("Alice", "hello") is True
