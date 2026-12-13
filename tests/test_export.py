"""
Tests for B11: Transcript export in JSON, CSV, SRT, VTT formats.

Covers all four export endpoints under /api/export/meetings/:id/.
"""
import json

import pytest
import pytest_asyncio

from app.models import BotStatus, Meeting, Transcript


@pytest_asyncio.fixture
async def exportable_meeting(db_session):
    """Meeting with 4 transcript lines from 2 speakers."""
    from datetime import datetime, timedelta

    base_time = datetime(2026, 3, 30, 14, 0, 0)
    meeting = Meeting(
        meeting_id="export123",
        bot_name="ExportBot",
        status=BotStatus.LEFT,
        mode="server",
        platform="zoom",
        created_at=base_time,
        ended_at=base_time + timedelta(minutes=10),
    )
    db_session.add(meeting)
    await db_session.commit()
    await db_session.refresh(meeting)

    lines = [
        ("Alice", "Hello everyone", base_time),
        ("Bob", "Hi Alice", base_time + timedelta(seconds=5)),
        ("Alice", "Let us begin", base_time + timedelta(seconds=12)),
        (None, "Some unknown speaker", base_time + timedelta(seconds=20)),
    ]
    for speaker, text, ts in lines:
        db_session.add(
            Transcript(
                meeting_id=meeting.id,
                speaker=speaker,
                text=text,
                created_at=ts,
            )
        )
    await db_session.commit()
    return meeting


class TestJsonExport:
    @pytest.mark.asyncio
    async def test_returns_json_with_download_header(self, client, exportable_meeting):
        r = await client.get(f"/api/export/meetings/{exportable_meeting.id}/json")
        assert r.status_code == 200
        assert "application/json" in r.headers["content-type"]
        assert "attachment" in r.headers.get("content-disposition", "")
        assert "export123" in r.headers["content-disposition"]

    @pytest.mark.asyncio
    async def test_json_structure(self, client, exportable_meeting):
        r = await client.get(f"/api/export/meetings/{exportable_meeting.id}/json")
        data = r.json()
        assert data["meeting_id"] == "export123"
        assert data["bot_name"] == "ExportBot"
        assert data["platform"] == "zoom"
        assert len(data["transcript"]) == 4
        assert data["transcript"][0]["speaker"] == "Alice"
        assert data["transcript"][3]["speaker"] == "Unknown"

    @pytest.mark.asyncio
    async def test_404_for_nonexistent_meeting(self, client):
        r = await client.get("/api/export/meetings/99999/json")
        assert r.status_code == 404


class TestCsvExport:
    @pytest.mark.asyncio
    async def test_returns_csv_with_download_header(self, client, exportable_meeting):
        r = await client.get(f"/api/export/meetings/{exportable_meeting.id}/csv")
        assert r.status_code == 200
        assert "text/csv" in r.headers["content-type"]
        assert "attachment" in r.headers.get("content-disposition", "")

    @pytest.mark.asyncio
    async def test_csv_has_header_and_rows(self, client, exportable_meeting):
        r = await client.get(f"/api/export/meetings/{exportable_meeting.id}/csv")
        lines = [l for l in r.text.strip().splitlines() if l.strip()]
        assert lines[0].strip() == "timestamp,speaker,text"
        assert len(lines) == 5  # header + 4 rows

    @pytest.mark.asyncio
    async def test_csv_null_speaker_becomes_unknown(self, client, exportable_meeting):
        r = await client.get(f"/api/export/meetings/{exportable_meeting.id}/csv")
        assert "Unknown" in r.text


class TestSrtExport:
    @pytest.mark.asyncio
    async def test_returns_srt_format(self, client, exportable_meeting):
        r = await client.get(f"/api/export/meetings/{exportable_meeting.id}/srt")
        assert r.status_code == 200
        body = r.text
        # SRT starts with sequence number 1
        assert body.startswith("1")
        # Contains SRT timestamp format with comma
        assert "-->" in body
        assert "," in body.split("-->")[0]  # SRT uses comma in timestamps

    @pytest.mark.asyncio
    async def test_srt_has_speaker_prefix(self, client, exportable_meeting):
        r = await client.get(f"/api/export/meetings/{exportable_meeting.id}/srt")
        assert "[Alice]" in r.text
        assert "[Bob]" in r.text
        assert "[Unknown]" in r.text

    @pytest.mark.asyncio
    async def test_srt_has_4_entries(self, client, exportable_meeting):
        r = await client.get(f"/api/export/meetings/{exportable_meeting.id}/srt")
        # Each SRT entry starts with a sequence number on its own line
        entries = [line for line in r.text.strip().split("\n") if line.strip().isdigit()]
        assert len(entries) == 4


class TestVttExport:
    @pytest.mark.asyncio
    async def test_returns_vtt_format(self, client, exportable_meeting):
        r = await client.get(f"/api/export/meetings/{exportable_meeting.id}/vtt")
        assert r.status_code == 200
        assert "text/vtt" in r.headers["content-type"]
        assert r.text.startswith("WEBVTT")

    @pytest.mark.asyncio
    async def test_vtt_has_speaker_voice_tags(self, client, exportable_meeting):
        r = await client.get(f"/api/export/meetings/{exportable_meeting.id}/vtt")
        assert "<v Alice>" in r.text
        assert "<v Bob>" in r.text
        assert "<v Unknown>" in r.text

    @pytest.mark.asyncio
    async def test_vtt_uses_dot_timestamps(self, client, exportable_meeting):
        r = await client.get(f"/api/export/meetings/{exportable_meeting.id}/vtt")
        # VTT uses dots (not commas) in timestamps
        timestamp_lines = [l for l in r.text.split("\n") if "-->" in l]
        assert len(timestamp_lines) == 4
        for line in timestamp_lines:
            assert "." in line.split("-->")[0]


class TestEmptyTranscriptExport:
    """All formats should handle empty transcripts gracefully."""

    @pytest_asyncio.fixture
    async def empty_meeting(self, db_session):
        m = Meeting(
            meeting_id="empty000",
            bot_name="Bot",
            status=BotStatus.LEFT,
            mode="server",
        )
        db_session.add(m)
        await db_session.commit()
        await db_session.refresh(m)
        return m

    @pytest.mark.asyncio
    async def test_json_empty(self, client, empty_meeting):
        r = await client.get(f"/api/export/meetings/{empty_meeting.id}/json")
        assert r.status_code == 200
        assert r.json()["transcript"] == []

    @pytest.mark.asyncio
    async def test_csv_empty_has_header_only(self, client, empty_meeting):
        r = await client.get(f"/api/export/meetings/{empty_meeting.id}/csv")
        assert r.status_code == 200
        lines = r.text.strip().split("\n")
        assert len(lines) == 1  # header only

    @pytest.mark.asyncio
    async def test_srt_empty(self, client, empty_meeting):
        r = await client.get(f"/api/export/meetings/{empty_meeting.id}/srt")
        assert r.status_code == 200
        assert r.text.strip() == ""

    @pytest.mark.asyncio
    async def test_vtt_empty(self, client, empty_meeting):
        r = await client.get(f"/api/export/meetings/{empty_meeting.id}/vtt")
        assert r.status_code == 200
        assert r.text.startswith("WEBVTT")
