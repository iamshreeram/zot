"""
base.py — Platform-agnostic contract for meeting bot adapters.

Any meeting platform (Zoom, MS Teams, Google Meet, etc.) must implement
``MeetingPlatformAdapter``.  The rest of the app only ever touches this
interface — zero platform-specific types leak out.

Adding a new platform
---------------------
1. Create ``app/bot/adapters/<platform>_adapter.py``
2. Subclass ``MeetingPlatformAdapter``
3. Register it in ``factory.py``
That's it.  Zero other files need touching.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BotPage:
    """
    Thin, adapter-agnostic handle to a live browser page.

    Platform adapters subclass this to store whatever internal state
    they need (browser handle, context, etc.).  The manager only holds
    ``BotPage`` references — it never touches the underlying browser
    object directly.
    """

    _handle: Any

    def __init__(self, handle: Any = None) -> None:
        self._handle = handle


class MeetingPlatformAdapter(ABC):
    """
    Plug-and-play meeting platform interface.

    Implement this class to add support for a new meeting platform.
    The factory in ``factory.py`` selects which concrete adapter to
    instantiate based on ``settings.meeting_platform``.
    """

    # Human-readable name shown in logs (e.g. "zoom", "teams")
    name: str = "unknown"
    # Platform identifier — used in config, DB, and routing
    platform: str = "unknown"

    # ── Required: core lifecycle ──────────────────────────────────────

    @abstractmethod
    async def join(
        self,
        meeting_id: str,
        passcode: str | None,
        bot_name: str,
        host_key: str | None = None,
    ) -> BotPage:
        """Launch browser, navigate to the meeting, complete the join flow.

        Returns a ``BotPage`` handle that represents the live session.
        """

    @abstractmethod
    async def leave(self, page: BotPage) -> None:
        """Gracefully leave the meeting and shut down the browser.

        Must properly disconnect from the meeting (not just close the
        browser) so the platform removes the bot participant immediately.
        Must not raise — swallow errors and log them.
        """

    @abstractmethod
    async def is_meeting_ended(self, page: BotPage) -> bool:
        """Return True if the platform has signalled the meeting is over."""

    @abstractmethod
    async def get_active_speaker(self, page: BotPage) -> str | None:
        """Scrape the platform DOM for the active speaker name.

        Return None if no speaker is detected or the call fails.
        """

    # ── Optional: chat ────────────────────────────────────────────────

    async def open_chat_panel(self, page: BotPage) -> bool:
        """Open the meeting chat panel.  Returns True on success."""
        return False

    async def send_chat_message(self, page: BotPage, text: str) -> bool:
        """Send a text message in the meeting chat.  Returns True on success."""
        return False

    async def get_chat_messages(self, page: BotPage) -> list[dict]:
        """Read visible chat messages.  Returns [{sender, text}, ...]."""
        return []

    async def start_chat_observer(self, page: BotPage, bot_name_lower: str) -> None:
        """Inject a DOM observer that fires console events for new chat messages."""

    # ── Optional: audio / TTS ─────────────────────────────────────────

    async def inject_audio(self, page: BotPage, base64_wav: str) -> float:
        """Push base64-encoded WAV audio into the meeting's WebRTC stream.

        Returns audio duration in seconds.  Default returns 0 (no-op).
        """
        return 0.0

    async def unmute_mic(self, page: BotPage) -> None:
        """Enable the bot's audio track so TTS reaches participants."""

    async def mute_mic(self, page: BotPage) -> None:
        """Disable the bot's audio track."""

    async def is_muted(self, page: BotPage) -> bool | None:
        """Return True if muted, False if unmuted, None if unknown. Default None."""
        return None

    async def ensure_unmuted(self, page: BotPage) -> bool:
        """Ensure the mic is ON before speaking. Default no-op returns True."""
        return True

    async def dismiss_recording_consent(self, page: BotPage) -> bool:
        """Dismiss a 'meeting is being recorded' consent modal. Default no-op."""
        return False

    # ── Optional: participants ────────────────────────────────────────

    async def get_participant_roster(self, page: BotPage) -> list[str]:
        """Return all visible participant names."""
        return []

    # ── Optional: debugging ───────────────────────────────────────────

    async def take_screenshot(self, page: BotPage, path: str) -> None:
        """Save a debug screenshot.  Default is a no-op."""


