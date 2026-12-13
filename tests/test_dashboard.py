"""
Tests for U2: Usage dashboard page and stats API.

Covers the /dashboard page rendering and /api/dashboard/stats JSON endpoint.
"""
from datetime import datetime, timedelta

import pytest
import pytest_asyncio

from app.models import BotStatus, Meeting, Transcript


@pytest_asyncio.fixture
async def dashboard_data(db_session):
    """Seed meetings and transcripts for dashboard stats."""
    now = datetime.utcnow()
    meetings = []
    for i in range(5):
        m = Meeting(
            meeting_id=f"dash{i:03d}",
            bot_name="ZBot",
            status=BotStatus.LEFT if i < 4 else BotStatus.ACTIVE,
            mode="server",
            platform="zoom" if i % 2 == 0 else "teams",
            created_at=now - timedelta(days=i),
            ended_at=(now - timedelta(days=i) + timedelta(minutes=30 + i * 10))
            if i < 4
            else None,
        )
        db_session.add(m)
        meetings.append(m)
    await db_session.commit()
    for m in meetings:
        await db_session.refresh(m)

    # Add some transcript lines
    for i in range(12):
        db_session.add(
            Transcript(
                meeting_id=meetings[i % len(meetings)].id,
                speaker=f"Speaker{i % 3}",
                text=f"Line {i}",
            )
        )
    await db_session.commit()
    return meetings


class TestDashboardPage:
    """Tests for GET /dashboard (HTML page)."""

    @pytest.mark.asyncio
    async def test_renders_dashboard_page(self, client, dashboard_data):
        """Dashboard should return 200 with HTML."""
        r = await client.get("/dashboard")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]

    @pytest.mark.asyncio
    async def test_shows_total_meetings(self, client, dashboard_data):
        r = await client.get("/dashboard")
        assert "5" in r.text  # 5 seeded meetings

    @pytest.mark.asyncio
    async def test_shows_transcript_line_count(self, client, dashboard_data):
        r = await client.get("/dashboard")
        assert "12" in r.text  # 12 seeded transcript lines

    @pytest.mark.asyncio
    async def test_shows_chart_elements(self, client, dashboard_data):
        """Page should include Chart.js canvases."""
        r = await client.get("/dashboard")
        body = r.text
        assert "chart-status" in body
        assert "chart-platform" in body
        assert "chart-daily" in body

    @pytest.mark.asyncio
    async def test_shows_top_meetings_table(self, client, dashboard_data):
        r = await client.get("/dashboard")
        body = r.text
        assert "Top Meetings" in body
        assert "dash000" in body  # First meeting should appear

    @pytest.mark.asyncio
    async def test_empty_dashboard_renders(self, client):
        """Dashboard should render even with no data."""
        r = await client.get("/dashboard")
        assert r.status_code == 200
        assert "0" in r.text  # Zero meetings

    @pytest.mark.asyncio
    async def test_nav_link_exists(self, client, dashboard_data):
        """Base template should have a nav link to /dashboard."""
        r = await client.get("/")
        assert r.status_code == 200
        assert '/dashboard' in r.text


class TestDashboardStatsAPI:
    """Tests for GET /api/dashboard/stats (JSON)."""

    @pytest.mark.asyncio
    async def test_returns_json(self, client, dashboard_data):
        r = await client.get("/api/dashboard/stats")
        assert r.status_code == 200
        data = r.json()
        assert isinstance(data, dict)

    @pytest.mark.asyncio
    async def test_contains_expected_keys(self, client, dashboard_data):
        r = await client.get("/api/dashboard/stats")
        data = r.json()
        expected = {
            "total_meetings", "active_now", "total_transcript_lines",
            "avg_duration_min", "status_labels", "status_values",
            "platform_labels", "platform_values",
            "daily_labels", "daily_values", "top_meetings",
        }
        assert expected.issubset(set(data.keys()))

    @pytest.mark.asyncio
    async def test_total_meetings_count(self, client, dashboard_data):
        r = await client.get("/api/dashboard/stats")
        data = r.json()
        assert data["total_meetings"] == 5

    @pytest.mark.asyncio
    async def test_transcript_lines_count(self, client, dashboard_data):
        r = await client.get("/api/dashboard/stats")
        data = r.json()
        assert data["total_transcript_lines"] == 12

    @pytest.mark.asyncio
    async def test_avg_duration_is_reasonable(self, client, dashboard_data):
        """Avg duration should be a positive integer for completed meetings."""
        r = await client.get("/api/dashboard/stats")
        data = r.json()
        assert data["avg_duration_min"] > 0

    @pytest.mark.asyncio
    async def test_daily_labels_has_31_entries(self, client, dashboard_data):
        """Should have 31 days (30 days ago + today)."""
        r = await client.get("/api/dashboard/stats")
        data = r.json()
        assert len(data["daily_labels"]) == 31
        assert len(data["daily_values"]) == 31

    @pytest.mark.asyncio
    async def test_top_meetings_ordered_by_transcript_count(
        self, client, dashboard_data
    ):
        r = await client.get("/api/dashboard/stats")
        data = r.json()
        counts = [m["transcript_count"] for m in data["top_meetings"]]
        assert counts == sorted(counts, reverse=True)

    @pytest.mark.asyncio
    async def test_empty_db_returns_zeros(self, client):
        r = await client.get("/api/dashboard/stats")
        data = r.json()
        assert data["total_meetings"] == 0
        assert data["total_transcript_lines"] == 0
        assert data["avg_duration_min"] == 0
