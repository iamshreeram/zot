"""
agent.py - API endpoints consumed by local_agent.py AND the browser audio panel.

Every request must carry ?token=<agent_token>.
The token is generated at meeting-creation time and shown once on the meeting page.

Endpoints
---------
GET  /api/agent/{id}/setup        — fetch meeting config before connecting
POST /api/agent/{id}/connect      — mark meeting ACTIVE, register agent/browser
POST /api/agent/{id}/ingest       — push one transcript line to the server
POST /api/agent/{id}/disconnect   — mark meeting LEFT, unregister
"""

from __future__ import annotations

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.bot import manager
from app.database import get_db
from app.models import BotStatus, Meeting, Transcript

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/agent")


# ─── helpers ──────────────────────────────────────────────────────────────────

async def _get_and_auth(
    meeting_db_id: int,
    token: str,
    db: AsyncSession,
) -> Meeting:
    """Load meeting and validate the agent token. Raises 404/403 as needed."""
    meeting = await db.get(Meeting, meeting_db_id)
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")
    if meeting.mode not in ("local", "browser"):
        raise HTTPException(status_code=400, detail="Meeting is not in agent mode")
    if not meeting.agent_token or meeting.agent_token != token:
        raise HTTPException(status_code=403, detail="Invalid agent token")
    return meeting


# ─── schema ─────────────────────────────────────────────────────────────────

class IngestPayload(BaseModel):
    speaker: str | None = None
    text: str


# ─── endpoints ────────────────────────────────────────────────────────────────

@router.get("/{meeting_db_id}/setup")
async def agent_setup(
    meeting_db_id: int,
    token: str,
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    """Return the Zoom meeting config so the local agent knows what to join."""
    meeting = await _get_and_auth(meeting_db_id, token, db)
    return JSONResponse({
        "meeting_id":  meeting.meeting_id,
        "passcode":    meeting.passcode,
        "host_key":    meeting.host_key,
        "bot_name":    meeting.bot_name,
        "meeting_db_id": meeting.id,
    })


@router.post("/{meeting_db_id}/connect")
async def agent_connect(
    meeting_db_id: int,
    token: str,
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    """Local agent calls this once it has joined the Z
    Sets status → ACTIVE and registers the agent in the in-memory tracker.
    """
    meeting = await _get_and_auth(meeting_db_id, token, db)
    if meeting.status == BotStatus.ACTIVE:
        return JSONResponse({"ok": True, "detail": "already active"})
    meeting.status = BotStatus.ACTIVE
    await db.commit()
    manager.register_local_agent(meeting_db_id)
    log.info("Local agent connected for meeting %d", meeting_db_id)
    return JSONResponse({"ok": True})


@router.post("/{meeting_db_id}/ingest")
async def agent_ingest(
    meeting_db_id: int,
    token: str,
    payload: IngestPayload,
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    """Receive a single transcript line from the local agent and persist it."""
    await _get_and_auth(meeting_db_id, token, db)
    db.add(Transcript(
        meeting_id=meeting_db_id,
        speaker=payload.speaker,
        text=payload.text,
    ))
    await db.commit()
    return JSONResponse({"ok": True})


@router.post("/{meeting_db_id}/disconnect")
async def agent_disconnect(
    meeting_db_id: int,
    token: str,
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    """Local agent calls this when the meeting ends or the agent is stopped."""
    meeting = await _get_and_auth(meeting_db_id, token, db)
    manager.unregister_local_agent(meeting_db_id)
    meeting.status = BotStatus.LEFT
    meeting.ended_at = datetime.utcnow()
    await db.commit()
    log.info("Local agent disconnected for meeting %d", meeting_db_id)
    return JSONResponse({"ok": True})
