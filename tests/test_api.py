"""
Integration tests for REST API endpoints (/api/meetings/*).

The browser adapter + Zoom join flow is mocked so tests don't need a real
browser or Zoom account. DB operations (transcripts, meetings) use the
in-memory SQLite configured in conftest.py.
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.bot import manager
from app.models import BotStatus, Meeting, Transcript


# ─── join meeting ─────────────────────────────────────────────────────────────

class TestJoinMeeting:
    async def test_local_mode_creates_meeting_and_redirects(self, client):
        """
        A local-mode join should create a Meeting row and redirect to /meetings/{id}.
        No browser is launched.
        """
        response = await client.post(
            "/api/meetings/join",
            data={
                "meeting_id": "123456789",
                "passcode": "abc123",
                "bot_name": "TestBot",
                "mode": "local",
            },
        )
        assert response.status_code == 303
        location = response.headers["location"]
        assert location.startswith("/meetings/")

    async def test_uses_settings_bot_name_when_none_provided(self, client, db_session):
        """
        Empty bot_name in the form should fall back to settings.bot_name,
        not leave the field blank in the database.
        """
        response = await client.post(
            "/api/meetings/join",
            data={"meeting_id": "111222333", "mode": "local"},
        )
        assert response.status_code == 303
        # Extract the meeting id from the redirect
        meeting_db_id = int(response.headers["location"].split("/")[-1])
        meeting = await db_session.get(Meeting, meeting_db_id)
        assert meeting is not None
        assert meeting.bot_name != ""

    async def test_invalid_mode_is_coerced_to_server(self, client, db_session):
        """
        Any mode value other than 'local' or 'server' should be treated as 'server'.
        We mock launch_bot for server mode to avoid browser startup.
        """
        with patch.object(manager, "launch_bot", new_callable=AsyncMock) as mock_launch:
            mock_launch.return_value = 1
            await client.post(
                "/api/meetings/join",
                data={"meeting_id": "999888777", "mode": "hacker_mode"},
            )
        _, kwargs = mock_launch.call_args
        assert kwargs["mode"] == "server"

    async def test_local_mode_generates_agent_token(self, client, db_session):
        """Local-mode meetings must have a non-null agent_token for auth."""
        response = await client.post(
            "/api/meetings/join",
            data={"meeting_id": "555444333", "mode": "local"},
        )
        meeting_db_id = int(response.headers["location"].split("/")[-1])
        meeting = await db_session.get(Meeting, meeting_db_id)
        assert meeting.agent_token is not None
        assert len(meeting.agent_token) > 10


# ─── leave meeting ───────────────────────────────────────────────────────────

class TestLeaveMeeting:
    async def test_returns_404_when_no_active_bot(self, client):
        """Asking an unknown / inactive meeting to leave should return 404."""
        response = await client.post("/api/meetings/999/leave")
        assert response.status_code == 404

    async def test_redirects_to_meeting_page_on_success(self, client):
        """A successful leave should send the browser back to the meeting detail page."""
        with patch.object(manager, "stop_bot", new_callable=AsyncMock, return_value=True):
            response = await client.post("/api/meetings/1/leave")
        assert response.status_code == 303
        assert response.headers["location"] == "/meetings/1"


# ─── delete single transcript ────────────────────────────────────────────────

class TestDeleteTranscript:
    async def test_delete_existing_transcript_returns_empty_200(self, client, db_session):
        """
        HTMX uses hx-swap='outerHTML' on delete — the server must return 200
        with an empty body so the row disappears from the DOM.
        """
        meeting = Meeting(
            meeting_id="abc",
            bot_name="ZBot",
            status=BotStatus.ACTIVE,
            mode="server",
        )
        db_session.add(meeting)
        await db_session.commit()
        await db_session.refresh(meeting)

        transcript = Transcript(meeting_id=meeting.id, text="hello world")
        db_session.add(transcript)
        await db_session.commit()
        await db_session.refresh(transcript)

        response = await client.delete(f"/api/transcripts/{transcript.id}")
        assert response.status_code == 200
        assert response.content == b""

    async def test_returns_404_for_nonexistent_transcript(self, client):
        response = await client.delete("/api/transcripts/99999")
        assert response.status_code == 404

    async def test_transcript_is_gone_from_db_after_deletion(self, client, db_session):
        """Verify the row is actually removed, not just hidden."""
        from sqlalchemy import select

        meeting = Meeting(
            meeting_id="def",
            bot_name="ZBot",
            status=BotStatus.ACTIVE,
            mode="server",
        )
        db_session.add(meeting)
        await db_session.commit()
        await db_session.refresh(meeting)

        transcript = Transcript(meeting_id=meeting.id, text="to be deleted")
        db_session.add(transcript)
        await db_session.commit()
        tid = transcript.id

        await client.delete(f"/api/transcripts/{tid}")

        # Use select() (not get()) to bypass SQLAlchemy's identity map cache
        # and force a real DB query that reflects the deletion.
        result = await db_session.execute(
            select(Transcript).where(Transcript.id == tid)
        )
        assert result.scalar_one_or_none() is None


# ─── delete all transcripts ──────────────────────────────────────────────────

class TestDeleteAllTranscripts:
    async def test_clears_all_transcript_rows_for_meeting(self, client, db_session):
        """All Transcript rows for a meeting must be removed in one call."""
        from sqlalchemy import select

        meeting = Meeting(
            meeting_id="ghi",
            bot_name="ZBot",
            status=BotStatus.ACTIVE,
            mode="server",
        )
        db_session.add(meeting)
        await db_session.commit()
        await db_session.refresh(meeting)

        for text in ["line one", "line two", "line three"]:
            db_session.add(Transcript(meeting_id=meeting.id, text=text))
        await db_session.commit()

        response = await client.delete(f"/api/meetings/{meeting.id}/transcripts")
        assert response.status_code == 200

        result = await db_session.execute(
            select(Transcript).where(Transcript.meeting_id == meeting.id)
        )
        assert result.scalars().all() == []

    async def test_returns_404_when_meeting_not_found(self, client):
        response = await client.delete("/api/meetings/99999/transcripts")
        assert response.status_code == 404


# ─── send chat message ───────────────────────────────────────────────────────

class TestSendChatMessage:
    async def test_returns_404_when_no_active_bot_session(self, client):
        """If the bot isn't in a meeting, sending chat must return 404."""
        response = await client.post(
            "/api/meetings/999/chat",
            data={"message": "hello"},
        )
        assert response.status_code == 404

    async def test_returns_422_for_whitespace_only_message(self, client):
        """Empty/whitespace messages are meaningless — reject with 422."""
        mock_session = MagicMock()
        mock_session.page = MagicMock()  # page is not None → bot is active
        with patch.object(manager, "get_bot_session", return_value=mock_session):
            response = await client.post(
                "/api/meetings/1/chat",
                data={"message": "   "},
            )
        assert response.status_code == 422
