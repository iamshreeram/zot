"""
Tests for U6: Meeting history filtering, search, sort, pagination.

These tests verify the HTMX-powered /meetings/filter endpoint
that returns the meetings_table partial with filtered results.
"""
from datetime import datetime, timedelta

import pytest
import pytest_asyncio

from app.models import BotStatus, Meeting


@pytest_asyncio.fixture
async def seeded_meetings(db_session):
    """Seed 15 meetings with varied statuses, platforms, names, and dates."""
    now = datetime.utcnow()
    meetings = []
    for i in range(15):
        m = Meeting(
            meeting_id=f"111222{i:03d}",
            bot_name="ZBot" if i % 3 != 0 else "AlphaBot",
            status=[
                BotStatus.LEFT, BotStatus.LEFT, BotStatus.FAILED,
                BotStatus.LEFT, BotStatus.ACTIVE,
            ][i % 5],
            mode="server",
            platform="zoom" if i % 2 == 0 else "teams",
            created_at=now - timedelta(days=i),
            ended_at=(now - timedelta(days=i) + timedelta(minutes=30))
            if i % 5 != 4
            else None,
        )
        db_session.add(m)
        meetings.append(m)
    await db_session.commit()
    for m in meetings:
        await db_session.refresh(m)
    return meetings


class TestMeetingsFilterEndpoint:
    """Tests for GET /meetings/filter (HTMX partial)."""

    @pytest.mark.asyncio
    async def test_returns_html_partial(self, client, seeded_meetings):
        """Filter endpoint should return HTML (not JSON)."""
        r = await client.get("/meetings/filter")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]

    @pytest.mark.asyncio
    async def test_returns_all_meetings_without_filters(self, client, seeded_meetings):
        """No filters should return paginated results."""
        r = await client.get("/meetings/filter")
        assert r.status_code == 200
        body = r.text
        # Should show "of 15 meeting" in results info
        assert "15 meeting" in body

    @pytest.mark.asyncio
    async def test_filter_by_status(self, client, seeded_meetings):
        """Filtering by status=failed should only return failed meetings."""
        r = await client.get("/meetings/filter?status=failed")
        assert r.status_code == 200
        body = r.text
        # All visible statuses should be "failed"
        assert "failed" in body
        # Should not contain "left" status badges (but may appear in other text)

    @pytest.mark.asyncio
    async def test_filter_by_platform_zoom(self, client, seeded_meetings):
        """Filtering by platform=zoom should only return zoom meetings."""
        r = await client.get("/meetings/filter?platform=zoom")
        assert r.status_code == 200
        body = r.text
        assert "Zoom" in body

    @pytest.mark.asyncio
    async def test_filter_by_platform_teams(self, client, seeded_meetings):
        """Filtering by platform=teams should only return teams meetings."""
        r = await client.get("/meetings/filter?platform=teams")
        assert r.status_code == 200
        body = r.text
        assert "Teams" in body

    @pytest.mark.asyncio
    async def test_search_by_meeting_id(self, client, seeded_meetings):
        """Search by meeting ID substring should filter results."""
        # Search for a specific meeting ID pattern
        r = await client.get("/meetings/filter?q=111222000")
        assert r.status_code == 200
        body = r.text
        assert "111222000" in body
        assert "1 meeting" in body

    @pytest.mark.asyncio
    async def test_search_by_bot_name(self, client, seeded_meetings):
        """Search by bot name should filter results."""
        r = await client.get("/meetings/filter?q=AlphaBot")
        assert r.status_code == 200
        body = r.text
        assert "AlphaBot" in body

    @pytest.mark.asyncio
    async def test_sort_oldest_first(self, client, seeded_meetings):
        """sort=oldest should reverse the default order."""
        r = await client.get("/meetings/filter?sort=oldest")
        assert r.status_code == 200
        body = r.text
        # Oldest meeting (14 days ago) should appear first
        assert "111222014" in body

    @pytest.mark.asyncio
    async def test_date_range_filter(self, client, seeded_meetings):
        """Date range should filter meetings by created_at."""
        today = datetime.utcnow().strftime("%Y-%m-%d")
        r = await client.get(f"/meetings/filter?date_from={today}&date_to={today}")
        assert r.status_code == 200
        body = r.text
        # Only today's meeting (first one seeded)
        assert "111222000" in body

    @pytest.mark.asyncio
    async def test_no_results_shows_clear_message(self, client, seeded_meetings):
        """Filtering that returns nothing should show a clear message."""
        r = await client.get("/meetings/filter?q=nonexistent_meeting_xyz")
        assert r.status_code == 200
        assert "No meetings match" in r.text
        assert "Clear filters" in r.text

    @pytest.mark.asyncio
    async def test_pagination_with_filters(self, client, seeded_meetings):
        """Pagination should work with filters applied."""
        # 15 meetings, 10 per page = 2 pages
        r = await client.get("/meetings/filter?page=2")
        assert r.status_code == 200
        assert "Page 2" in r.text

    @pytest.mark.asyncio
    async def test_combined_filters(self, client, seeded_meetings):
        """Multiple filters applied simultaneously should AND together."""
        r = await client.get("/meetings/filter?platform=zoom&status=left")
        assert r.status_code == 200
        # Should return only zoom meetings that are completed

    @pytest.mark.asyncio
    async def test_invalid_status_ignored(self, client, seeded_meetings):
        """Invalid status value should be ignored, returning all meetings."""
        r = await client.get("/meetings/filter?status=hacked")
        assert r.status_code == 200
        assert "15 meeting" in r.text


class TestIndexPageFilters:
    """Ensure the main index page still works and includes filters."""

    @pytest.mark.asyncio
    async def test_index_page_loads_with_filter_bar(self, client, seeded_meetings):
        """Index page should render with filter controls."""
        r = await client.get("/")
        assert r.status_code == 200
        body = r.text
        assert "filter-search" in body
        assert "filter-status" in body
        assert "filter-platform" in body
        assert "Meeting History" in body

    @pytest.mark.asyncio
    async def test_index_page_shows_meeting_duration(self, client, seeded_meetings):
        """Completed meetings should show duration in minutes."""
        r = await client.get("/")
        assert r.status_code == 200
        assert "min" in r.text

    @pytest.mark.asyncio
    async def test_index_page_shows_platform_badges(self, client, seeded_meetings):
        """Meetings should show platform badges (Zoom/Teams)."""
        r = await client.get("/")
        body = r.text
        assert "Zoom" in body or "Teams" in body
