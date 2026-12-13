"""
Integration tests for the local-agent API (/api/agent/*).

These endpoints are used exclusively by local_agent.py running on the user's
machine. Authentication is via a per-meeting one-time token.

Test coverage:
- Happy-path flow: setup → connect → ingest → disconnect
- Auth failures: wrong token, server-mode meeting
- Edge cases: idempotent connect, ingest without speaker
"""
import pytest
from sqlalchemy import select

from app.bot import manager
from app.models import BotStatus, Meeting, Transcript


# ─── GET /api/agent/{id}/setup ───────────────────────────────────────────────

class TestAgentSetup:
    async def test_returns_meeting_config_with_valid_token(self, client, local_meeting):
        """The local agent calls setup to learn what meeting to join."""
        meeting, token = local_meeting
        response = await client.get(
            f"/api/agent/{meeting.id}/setup",
            params={"token": token},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["meeting_id"] == meeting.meeting_id
        assert data["bot_name"] == meeting.bot_name
        assert data["meeting_db_id"] == meeting.id
        assert data["passcode"] == meeting.passcode

    async def test_returns_403_with_wrong_token(self, client, local_meeting):
        meeting, _ = local_meeting
        response = await client.get(
            f"/api/agent/{meeting.id}/setup",
            params={"token": "definitely-wrong"},
        )
        assert response.status_code == 403

    async def test_returns_404_for_nonexistent_meeting(self, client):
        response = await client.get(
            "/api/agent/99999/setup",
            params={"token": "any-token"},
        )
        assert response.status_code == 404

    async def test_returns_400_for_server_mode_meeting(self, client, db_session):
        """
        Agent endpoints are only for local-mode meetings.
        Server-mode meetings must be rejected with 400.
        """
        meeting = Meeting(
            meeting_id="789",
            bot_name="ZBot",
            status=BotStatus.JOINING,
            mode="server",
            agent_token="some-token",
        )
        db_session.add(meeting)
        await db_session.commit()
        await db_session.refresh(meeting)

        response = await client.get(
            f"/api/agent/{meeting.id}/setup",
            params={"token": "some-token"},
        )
        assert response.status_code == 400


# ─── POST /api/agent/{id}/connect ────────────────────────────────────────────

class TestAgentConnect:
    async def test_sets_meeting_active_and_registers_in_memory(
        self, client, local_meeting, db_session
    ):
        """
        On connect: DB status → ACTIVE and meeting ID appears in the
        in-process registry so /api/meetings/{id}/leave can find it.
        """
        meeting, token = local_meeting

        response = await client.post(
            f"/api/agent/{meeting.id}/connect",
            params={"token": token},
        )
        assert response.status_code == 200
        assert response.json()["ok"] is True

        await db_session.refresh(meeting)
        assert meeting.status == BotStatus.ACTIVE
        assert meeting.id in manager._active_local_agents

    async def test_connect_is_idempotent_when_already_active(
        self, client, local_meeting
    ):
        """Calling connect twice must not error — just return ok."""
        meeting, token = local_meeting
        await client.post(f"/api/agent/{meeting.id}/connect", params={"token": token})
        response = await client.post(
            f"/api/agent/{meeting.id}/connect", params={"token": token}
        )
        assert response.status_code == 200

    async def test_returns_403_with_wrong_token(self, client, local_meeting):
        meeting, _ = local_meeting
        response = await client.post(
            f"/api/agent/{meeting.id}/connect",
            params={"token": "bad-token"},
        )
        assert response.status_code == 403


# ─── POST /api/agent/{id}/ingest ─────────────────────────────────────────────

class TestAgentIngest:
    async def test_persists_transcript_with_speaker(
        self, client, local_meeting, db_session
    ):
        """Ingest must create a Transcript row with correct speaker and text."""
        meeting, token = local_meeting

        response = await client.post(
            f"/api/agent/{meeting.id}/ingest",
            params={"token": token},
            json={"speaker": "Alice", "text": "Hello everyone"},
        )
        assert response.status_code == 200
        assert response.json()["ok"] is True

        result = await db_session.execute(
            select(Transcript).where(Transcript.meeting_id == meeting.id)
        )
        transcripts = result.scalars().all()
        assert len(transcripts) == 1
        assert transcripts[0].text == "Hello everyone"
        assert transcripts[0].speaker == "Alice"

    async def test_persists_transcript_without_speaker(
        self, client, local_meeting, db_session
    ):
        """Speaker is optional — Whisper sometimes can't attribute a line."""
        meeting, token = local_meeting

        response = await client.post(
            f"/api/agent/{meeting.id}/ingest",
            params={"token": token},
            json={"text": "Anonymous speech segment"},
        )
        assert response.status_code == 200

        result = await db_session.execute(
            select(Transcript).where(Transcript.meeting_id == meeting.id)
        )
        t = result.scalar_one()
        assert t.text == "Anonymous speech segment"
        assert t.speaker is None

    async def test_multiple_ingest_calls_accumulate_transcripts(
        self, client, local_meeting, db_session
    ):
        """Each ingest creates a new row; order and count must be preserved."""
        meeting, token = local_meeting
        lines = ["First line", "Second line", "Third line"]
        for text in lines:
            await client.post(
                f"/api/agent/{meeting.id}/ingest",
                params={"token": token},
                json={"text": text},
            )

        result = await db_session.execute(
            select(Transcript).where(Transcript.meeting_id == meeting.id)
        )
        texts = [t.text for t in result.scalars().all()]
        assert texts == lines

    async def test_returns_403_with_invalid_token(self, client, local_meeting):
        meeting, _ = local_meeting
        response = await client.post(
            f"/api/agent/{meeting.id}/ingest",
            params={"token": "wrong"},
            json={"text": "should be rejected"},
        )
        assert response.status_code == 403


# ─── POST /api/agent/{id}/disconnect ─────────────────────────────────────────

class TestAgentDisconnect:
    async def test_marks_meeting_left_and_unregisters(
        self, client, local_meeting, db_session
    ):
        """
        Disconnect must:
        1. Set DB status → LEFT with a non-null ended_at timestamp
        2. Remove the meeting from the in-memory local-agent registry
        """
        meeting, token = local_meeting
        manager.register_local_agent(meeting.id)

        response = await client.post(
            f"/api/agent/{meeting.id}/disconnect",
            params={"token": token},
        )
        assert response.status_code == 200
        assert response.json()["ok"] is True

        await db_session.refresh(meeting)
        assert meeting.status == BotStatus.LEFT
        assert meeting.ended_at is not None
        assert meeting.id not in manager._active_local_agents

    async def test_returns_403_with_wrong_token(self, client, local_meeting):
        meeting, _ = local_meeting
        response = await client.post(
            f"/api/agent/{meeting.id}/disconnect",
            params={"token": "wrong"},
        )
        assert response.status_code == 403

    async def test_full_agent_lifecycle_happy_path(
        self, client, local_meeting, db_session
    ):
        """
        End-to-end: setup → connect → ingest × 3 → disconnect.
        Verifies the complete local-agent workflow in one flow.
        """
        meeting, token = local_meeting

        # 1. Setup
        setup_resp = await client.get(
            f"/api/agent/{meeting.id}/setup", params={"token": token}
        )
        assert setup_resp.status_code == 200

        # 2. Connect
        connect_resp = await client.post(
            f"/api/agent/{meeting.id}/connect", params={"token": token}
        )
        assert connect_resp.status_code == 200
        await db_session.refresh(meeting)
        assert meeting.status == BotStatus.ACTIVE

        # 3. Ingest several lines
        for i, line in enumerate(["Hello", "How are you", "Goodbye"], start=1):
            resp = await client.post(
                f"/api/agent/{meeting.id}/ingest",
                params={"token": token},
                json={"speaker": f"User{i}", "text": line},
            )
            assert resp.status_code == 200

        result = await db_session.execute(
            select(Transcript).where(Transcript.meeting_id == meeting.id)
        )
        assert len(result.scalars().all()) == 3

        # 4. Disconnect
        disc_resp = await client.post(
            f"/api/agent/{meeting.id}/disconnect", params={"token": token}
        )
        assert disc_resp.status_code == 200
        await db_session.refresh(meeting)
        assert meeting.status == BotStatus.LEFT
        assert meeting.ended_at is not None
