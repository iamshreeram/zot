from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool

from app.config import settings

engine = create_async_engine(
    settings.database_url,
    echo=False,
    poolclass=NullPool,
)
SessionLocal = async_sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


async def get_db() -> AsyncSession:
    async with SessionLocal() as session:
        yield session


async def init_db() -> None:
    async with engine.begin() as conn:
        # Create any missing tables
        await conn.run_sync(Base.metadata.create_all)
        # Run lightweight column migrations for existing tables.
        # SQLite doesn't support ALTER TABLE DROP/MODIFY, but ADD COLUMN is safe.
        await _migrate(conn)


async def _migrate(conn) -> None:
    """
    Idempotent column-level migrations.
    Each ALTER TABLE is wrapped in its own try/except so one failure
    doesn't block the others.
    """
    migrations = [
        # v2: speaker column on Transcript
        "ALTER TABLE transcripts ADD COLUMN speaker VARCHAR(128) NULL",
        # v2: summary column on Meeting
        "ALTER TABLE meetings ADD COLUMN summary TEXT NULL",
        # v3: host_key column on Meeting
        "ALTER TABLE meetings ADD COLUMN host_key VARCHAR(16) NULL",
        # v4: local agent support
        "ALTER TABLE meetings ADD COLUMN mode VARCHAR(16) NOT NULL DEFAULT 'server'",
        "ALTER TABLE meetings ADD COLUMN agent_token VARCHAR(64) NULL",
        # v5: multi-platform support (Zoom, Teams)
        "ALTER TABLE meetings ADD COLUMN platform VARCHAR(16) NOT NULL DEFAULT 'zoom'",
        # v6: per-schedule TTS voice
        "ALTER TABLE scheduled_meetings ADD COLUMN voice VARCHAR(64) NOT NULL DEFAULT 'alba'",
        # v7: action items extraction (spaCy)
        "ALTER TABLE meetings ADD COLUMN action_items JSON NULL",
        # v8: listen-only / shadow mode (join muted, transcribe, never speak)
        "ALTER TABLE meetings ADD COLUMN listen_only BOOLEAN NOT NULL DEFAULT 0",
        # v9: correlation_id on transcripts — thread bot answers to their questions (#82)
        "ALTER TABLE transcripts ADD COLUMN correlation_id VARCHAR(64) NULL",
    ]
    for sql in migrations:
        try:
            await conn.exec_driver_sql(sql)
        except Exception:
            # Column already exists — SQLite raises OperationalError, ignore it
            pass
