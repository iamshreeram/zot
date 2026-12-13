"""
Shared test fixtures for zbot.

Architecture notes:
- StaticPool: forces all async sessions to share one in-memory SQLite connection,
  so db_session writes are immediately visible to the HTTP client's sessions.
- Manager state is cleared before every test to prevent cross-test contamination.
- 'client' uses follow_redirects=False so tests can assert the redirect itself.
"""
import os
import secrets

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from sqlalchemy.pool import StaticPool

# ── point settings at an in-memory DB before any app module is imported ──────
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")

from app.bot import manager  # noqa: E402 — must come after env override
from app.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models import BotStatus, Meeting  # noqa: E402


# ── shared in-memory engine (StaticPool = single connection = same DB) ────────

_TEST_ENGINE = create_async_engine(
    "sqlite+aiosqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
_TestSession = async_sessionmaker(_TEST_ENGINE, expire_on_commit=False)


@pytest_asyncio.fixture(autouse=True, scope="function")
async def _reset_db():
    """Drop and re-create all tables for each test to guarantee isolation."""
    async with _TEST_ENGINE.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield


@pytest.fixture(autouse=True)
def _reset_manager_state():
    """Clear the in-process bot registry before and after every test."""
    manager._active_bots.clear()
    manager._active_local_agents.clear()
    yield
    manager._active_bots.clear()
    manager._active_local_agents.clear()


# ── per-test fixtures ─────────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def db_session():
    """Direct DB session — use when you need to seed or inspect the database."""
    async with _TestSession() as sess:
        yield sess


@pytest_asyncio.fixture
async def client():
    """
    httpx AsyncClient wired to the FastAPI app.
    Routes that call Depends(get_db) will use the shared test DB.
    """

    async def _override_db():
        async with _TestSession() as sess:
            yield sess

    app.dependency_overrides[get_db] = _override_db

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
        follow_redirects=False,
    ) as ac:
        yield ac

    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def local_meeting(db_session):
    """
    A Meeting pre-seeded in local-agent mode with a known agent_token.
    Returns (meeting, token) so tests can drive the agent API flow.
    """
    token = secrets.token_urlsafe(32)
    meeting = Meeting(
        meeting_id="123456789",
        passcode="pass123",
        bot_name="TestBot",
        status=BotStatus.JOINING,
        mode="local",
        agent_token=token,
    )
    db_session.add(meeting)
    await db_session.commit()
    await db_session.refresh(meeting)
    return meeting, token
