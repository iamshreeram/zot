"""
Tests for U7: Enhanced transcript viewer with search, speaker filter,
and speaker color-coding.

Covers:
- Transcript search API (GET /api/meetings/:id/transcript?q=...&speaker=...)
- Transcript partial rendering with speaker colors and search UI
"""
import pytest
import pytest_asyncio

from app.models import BotStatus, Meeting, Transcript


@pytest_asyncio.fixture
async def meeting_with_transcript(db_session):
    """A completed meeting with multi-speaker transcript."""
    meeting = Meeting(
        meeting_id="888777666",
        bot_name="TestBot",
        status=BotStatus.LEFT,
        mode="server",
    )
    db_session.add(meeting)
    await db_session.commit()
    await db_session.refresh(meeting)

    lines = [
        ("Alice", "Welcome everyone to the standup"),
        ("Bob", "I worked on the login feature yesterday"),
        ("Alice", "Great progress on the login page"),
        ("Charlie", "I have a blocker with the database migration"),
        ("Bob", "I can help with the database issue after lunch"),
        ("Alice", "Let us wrap up the standup now"),
    ]
    for speaker, text in lines:
        db_session.add(
            Transcript(meeting_id=meeting.id, speaker=speaker, text=text)
        )
    await db_session.commit()
    return meeting


class TestTranscriptSearchAPI:
    """Tests for GET /api/meetings/:id/transcript with search params."""

    @pytest.mark.asyncio
    async def test_returns_all_transcripts_without_filter(
        self, client, meeting_with_transcript
    ):
        """No query params should return all transcript lines."""
        r = await client.get(
            f"/api/meetings/{meeting_with_transcript.id}/transcript"
        )
        assert r.status_code == 200
        data = r.json()
        assert len(data) == 6

    @pytest.mark.asyncio
    async def test_search_filters_by_text(self, client, meeting_with_transcript):
        """q=login should return only lines containing 'login'."""
        r = await client.get(
            f"/api/meetings/{meeting_with_transcript.id}/transcript?q=login"
        )
        assert r.status_code == 200
        data = r.json()
        assert len(data) == 2
        assert all("login" in item["text"].lower() for item in data)

    @pytest.mark.asyncio
    async def test_search_is_case_insensitive(self, client, meeting_with_transcript):
        """Search should work regardless of case."""
        r = await client.get(
            f"/api/meetings/{meeting_with_transcript.id}/transcript?q=DATABASE"
        )
        assert r.status_code == 200
        data = r.json()
        assert len(data) == 2  # Charlie and Bob mention database

    @pytest.mark.asyncio
    async def test_filter_by_speaker(self, client, meeting_with_transcript):
        """speaker=Alice should return only Alice's lines."""
        r = await client.get(
            f"/api/meetings/{meeting_with_transcript.id}/transcript?speaker=Alice"
        )
        assert r.status_code == 200
        data = r.json()
        assert len(data) == 3
        assert all(item["speaker"] == "Alice" for item in data)

    @pytest.mark.asyncio
    async def test_combined_search_and_speaker(
        self, client, meeting_with_transcript
    ):
        """Both q and speaker should AND together."""
        r = await client.get(
            f"/api/meetings/{meeting_with_transcript.id}/transcript?q=login&speaker=Bob"
        )
        assert r.status_code == 200
        data = r.json()
        assert len(data) == 1
        assert data[0]["speaker"] == "Bob"
        assert "login" in data[0]["text"].lower()

    @pytest.mark.asyncio
    async def test_no_results_returns_empty_array(
        self, client, meeting_with_transcript
    ):
        """Search with no matches should return []."""
        r = await client.get(
            f"/api/meetings/{meeting_with_transcript.id}/transcript?q=kubernetes"
        )
        assert r.status_code == 200
        assert r.json() == []

    @pytest.mark.asyncio
    async def test_empty_meeting_returns_empty_array(self, client, db_session):
        """Meeting with no transcripts should return []."""
        meeting = Meeting(
            meeting_id="000000000",
            bot_name="Bot",
            status=BotStatus.LEFT,
            mode="server",
        )
        db_session.add(meeting)
        await db_session.commit()
        await db_session.refresh(meeting)

        r = await client.get(f"/api/meetings/{meeting.id}/transcript")
        assert r.status_code == 200
        assert r.json() == []


class TestTranscriptViewerUI:
    """Tests that the meeting detail page renders transcript UI enhancements."""

    @pytest.mark.asyncio
    async def test_meeting_page_has_search_bar(
        self, client, meeting_with_transcript
    ):
        """Meeting detail page should include the transcript search input."""
        r = await client.get(f"/meetings/{meeting_with_transcript.id}")
        assert r.status_code == 200
        body = r.text
        assert "transcript-search-input" in body
        assert "Search transcript" in body

    @pytest.mark.asyncio
    async def test_meeting_page_has_speaker_legend(
        self, client, meeting_with_transcript
    ):
        """Meeting page should show a speaker legend when multiple speakers."""
        r = await client.get(f"/meetings/{meeting_with_transcript.id}")
        assert r.status_code == 200
        body = r.text
        assert "speaker-legend" in body
        assert "Alice" in body
        assert "Bob" in body
        assert "Charlie" in body

    @pytest.mark.asyncio
    async def test_meeting_page_has_keyboard_shortcuts(
        self, client, meeting_with_transcript
    ):
        """Search should support Ctrl+F keyboard shortcut."""
        r = await client.get(f"/meetings/{meeting_with_transcript.id}")
        body = r.text
        assert "zbotSearchTranscript" in body
        assert "zbotSearchNav" in body

    @pytest.mark.asyncio
    async def test_meeting_page_has_export_link(
        self, client, meeting_with_transcript
    ):
        """Meeting page should have a JSON export link."""
        r = await client.get(f"/meetings/{meeting_with_transcript.id}")
        body = r.text
        assert "transcript-export" in body
        assert "JSON" in body

    @pytest.mark.asyncio
    async def test_transcript_lines_have_speaker_data_attr(
        self, client, meeting_with_transcript
    ):
        """Each transcript line should have data-speaker for JS filtering."""
        r = await client.get(f"/meetings/{meeting_with_transcript.id}")
        body = r.text
        assert 'data-speaker="Alice"' in body
        assert 'data-speaker="Bob"' in body
