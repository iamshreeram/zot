"""
trigger.py — external trigger API to auto-join meetings (issue #80).

An external/automation system POSTs meeting details with a shared API key; the
bot enqueues a join job and a background worker joins as soon as it's dequeued.
Status/errors are queryable by job id.

Auth: the whole /api/trigger/* prefix is exempt from the session middleware
(see app/auth.PUBLIC_PREFIXES) and instead requires the X-API-Key header to
match settings.trigger_api_key. The feature is off unless trigger_api_enabled
is true AND a non-empty key is configured.
"""
from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Header, HTTPException, status
from pydantic import BaseModel, Field

from app.config import settings
from app.trigger_queue import trigger_queue

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/trigger")


class TriggerJoinRequest(BaseModel):
    meeting_id: str = Field(..., min_length=1)
    passcode: str = ""
    bot_name: str = ""
    host_key: str = ""
    platform: str = "zoom"
    listen_only: bool = False


def _require_enabled_and_authed(x_api_key: str | None) -> None:
    """Gate: feature enabled + key configured + header matches. Else 4xx."""
    if not settings.trigger_api_enabled or not settings.trigger_api_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Trigger API is disabled.",
        )
    if not x_api_key or x_api_key != settings.trigger_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key.",
        )


@router.post("/join")
async def trigger_join(
    body: TriggerJoinRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    """Enqueue a meeting join. Returns a job_id to poll for status."""
    _require_enabled_and_authed(x_api_key)

    platform = body.platform.strip().lower()
    if platform not in ("zoom", "teams"):
        raise HTTPException(status_code=422, detail=f"Unsupported platform: {platform}")
    # Respect feature flags — don't accept a platform that's turned off.
    if platform == "teams" and not settings.feature_teams_enabled:
        raise HTTPException(status_code=422, detail="Teams platform is not enabled.")

    params = {
        "meeting_id": body.meeting_id.strip(),
        "passcode": body.passcode.strip(),
        "bot_name": body.bot_name.strip() or settings.bot_name,
        "host_key": body.host_key.strip(),
        "platform": platform,
        "listen_only": bool(body.listen_only),
    }
    try:
        job = trigger_queue.enqueue(params)
    except asyncio.QueueFull:
        raise HTTPException(status_code=503, detail="Trigger queue is full; try again shortly.")

    log.info("[trigger] enqueued job %s for meeting %s (%s)",
             job.id, params["meeting_id"], platform)
    return {"job_id": job.id, "status": job.status}


@router.get("/status/{job_id}")
async def trigger_status(
    job_id: str,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    """Return the status of a previously-enqueued job."""
    _require_enabled_and_authed(x_api_key)
    job = trigger_queue.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    return job.as_dict()


async def launch_from_trigger(params: dict) -> int:
    """Worker launch_fn: create a DB session and launch the bot. Returns db id."""
    from app.bot import manager
    from app.database import SessionLocal

    async with SessionLocal() as db:
        return await manager.launch_bot(
            meeting_id=params["meeting_id"],
            passcode=params.get("passcode") or None,
            bot_name=params.get("bot_name") or settings.bot_name,
            host_key=params.get("host_key") or None,
            db=db,
            mode="server",
            platform=params.get("platform", "zoom"),
            listen_only=params.get("listen_only", False),
        )
