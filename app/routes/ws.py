"""
ws.py - WebSocket endpoint for browser-mode audio streaming.

The browser captures system audio via getDisplayMedia(), resamples it
to 16 kHz mono Float32, and sends raw bytes over this socket.
The server buffers chunks, runs Whisper, and saves transcripts to DB.

Protocol (client → server)
--------------------------
  Every message is a raw bytes frame containing Float32LE PCM samples
  at SAMPLE_RATE (16 kHz), mono channel.
  Any text message (e.g. ping) is silently ignored.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select

try:
    from app.bot.audio import SAMPLE_RATE, transcribe_pcm  # unavailable in container (no soundcard/whisper)
    _audio_available = True
except ImportError:
    SAMPLE_RATE = 16_000  # fallback constant — WebSocket audio route disabled in captions mode
    transcribe_pcm = None  # type: ignore[assignment]
    _audio_available = False
from app.bot import manager
from app.database import SessionLocal
from app.models import BotStatus, Meeting, Transcript

log = logging.getLogger(__name__)
router = APIRouter()

# How many seconds of audio to buffer before running Whisper.
_CHUNK_SECONDS = 5
_CHUNK_FRAMES = SAMPLE_RATE * _CHUNK_SECONDS


@router.websocket("/ws/meetings/{meeting_db_id}/audio")
async def browser_audio(
    websocket: WebSocket,
    meeting_db_id: int,
    token: str,
) -> None:
    """Receive Float32 PCM audio from the user's browser, run Whisper, save transcripts."""

    # ── Authenticate before accepting ────────────────────────────────────
    async with SessionLocal() as db:
        meeting = await db.get(Meeting, meeting_db_id)
        if (
            not meeting
            or meeting.mode != "browser"
            or not meeting.agent_token
            or meeting.agent_token != token
        ):
            await websocket.close(code=4003, reason="Forbidden")
            return

    await websocket.accept()
    log.info("Browser audio WS connected for meeting %d", meeting_db_id)

    # Mark ACTIVE + register so the HTMX status checks see it as live
    async with SessionLocal() as db:
        meeting = await db.get(Meeting, meeting_db_id)
        if meeting and meeting.status != BotStatus.ACTIVE:
            meeting.status = BotStatus.ACTIVE
            await db.commit()
    manager.register_local_agent(meeting_db_id)

    # ── Audio buffer ────────────────────────────────────────────────
    buf: list[np.ndarray] = []
    buf_frames: int = 0

    try:
        while True:
            message = await websocket.receive()

            # Text frames (keepalives, pings) — ignore
            if "text" in message:
                continue

            raw = message.get("bytes")
            if not raw:
                continue

            # Deserialise Float32LE PCM
            chunk = np.frombuffer(raw, dtype=np.float32)
            buf.append(chunk)
            buf_frames += len(chunk)

            if buf_frames < _CHUNK_FRAMES:
                continue

            # We have a full chunk — transcribe in a thread so we don't block
            audio = np.concatenate(buf)
            buf, buf_frames = [], 0

            if not _audio_available or transcribe_pcm is None:
                log.warning("Browser audio WS: audio transcription unavailable (container mode)")
                continue
            text = await asyncio.to_thread(transcribe_pcm, audio)
            if text:
                log.info("[browser] %s", text)
                async with SessionLocal() as db:
                    db.add(Transcript(
                        meeting_id=meeting_db_id,
                        speaker=None,
                        text=text,
                    ))
                    await db.commit()

    except WebSocketDisconnect:
        log.info("Browser audio WS disconnected for meeting %d", meeting_db_id)
    except Exception as exc:
        log.error("Browser audio WS error for meeting %d: %s", meeting_db_id, exc)
    finally:
        manager.unregister_local_agent(meeting_db_id)
        async with SessionLocal() as db:
            meeting = await db.get(Meeting, meeting_db_id)
            if meeting and meeting.status == BotStatus.ACTIVE:
                meeting.status = BotStatus.LEFT
                meeting.ended_at = datetime.utcnow()
                await db.commit()
        log.info("Browser audio WS cleanup done for meeting %d", meeting_db_id)
