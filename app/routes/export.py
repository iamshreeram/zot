"""
export.py — Transcript export in multiple formats.

Supports: JSON, CSV, SRT (subtitles), VTT (web subtitles).
All formats work from the existing Transcript model.
"""
import csv
import io
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import Meeting, Transcript

router = APIRouter(prefix="/api/export", tags=["export"])


async def _get_transcripts(
    meeting_db_id: int, db: AsyncSession
) -> tuple[Meeting, list[Transcript]]:
    """Fetch meeting + transcripts, raising 404 if not found."""
    meeting = await db.get(Meeting, meeting_db_id)
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")

    rows = (
        await db.execute(
            select(Transcript)
            .where(Transcript.meeting_id == meeting_db_id)
            .order_by(Transcript.created_at)
        )
    ).scalars().all()
    return meeting, rows


def _make_filename(meeting: Meeting, ext: str) -> str:
    """Generate a human-friendly filename for downloads."""
    date_str = meeting.created_at.strftime("%Y%m%d") if meeting.created_at else "export"
    return f"transcript_{meeting.meeting_id}_{date_str}.{ext}"


def _srt_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp format: HH:MM:SS,mmm"""
    td = timedelta(seconds=seconds)
    total_secs = int(td.total_seconds())
    hours, remainder = divmod(total_secs, 3600)
    minutes, secs = divmod(remainder, 60)
    millis = int((seconds - total_secs) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _vtt_timestamp(seconds: float) -> str:
    """Convert seconds to VTT timestamp format: HH:MM:SS.mmm"""
    td = timedelta(seconds=seconds)
    total_secs = int(td.total_seconds())
    hours, remainder = divmod(total_secs, 3600)
    minutes, secs = divmod(remainder, 60)
    millis = int((seconds - total_secs) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def _compute_offsets(transcripts: list[Transcript]) -> list[float]:
    """Compute second-offsets from the first transcript's created_at."""
    if not transcripts or not transcripts[0].created_at:
        return [i * 3.0 for i in range(len(transcripts))]
    base = transcripts[0].created_at
    return [
        (t.created_at - base).total_seconds() if t.created_at else i * 3.0
        for i, t in enumerate(transcripts)
    ]


# ── JSON Export ──────────────────────────────────────────────────────────

@router.get("/meetings/{meeting_db_id}/json")
async def export_json(
    meeting_db_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Export transcript as downloadable JSON."""
    meeting, rows = await _get_transcripts(meeting_db_id, db)
    data = {
        "meeting_id": meeting.meeting_id,
        "bot_name": meeting.bot_name,
        "platform": meeting.platform,
        "created_at": meeting.created_at.isoformat() if meeting.created_at else None,
        "ended_at": meeting.ended_at.isoformat() if meeting.ended_at else None,
        "transcript": [
            {
                "speaker": t.speaker or "Unknown",
                "text": t.text,
                "time": t.created_at.isoformat() if t.created_at else None,
            }
            for t in rows
        ],
    }
    filename = _make_filename(meeting, "json")
    return JSONResponse(
        content=data,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


# ── CSV Export ───────────────────────────────────────────────────────────

@router.get("/meetings/{meeting_db_id}/csv")
async def export_csv(
    meeting_db_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Export transcript as downloadable CSV."""
    meeting, rows = await _get_transcripts(meeting_db_id, db)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["timestamp", "speaker", "text"])
    for t in rows:
        writer.writerow([
            t.created_at.strftime("%Y-%m-%d %H:%M:%S") if t.created_at else "",
            t.speaker or "Unknown",
            t.text,
        ])

    filename = _make_filename(meeting, "csv")
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


# ── SRT Export ───────────────────────────────────────────────────────────

@router.get("/meetings/{meeting_db_id}/srt")
async def export_srt(
    meeting_db_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Export transcript as SRT subtitle file."""
    meeting, rows = await _get_transcripts(meeting_db_id, db)
    offsets = _compute_offsets(rows)

    lines = []
    for i, t in enumerate(rows):
        start = offsets[i]
        end = offsets[i + 1] if i + 1 < len(offsets) else start + 3.0
        speaker = t.speaker or "Unknown"
        lines.append(f"{i + 1}")
        lines.append(f"{_srt_timestamp(start)} --> {_srt_timestamp(end)}")
        lines.append(f"[{speaker}] {t.text}")
        lines.append("")  # blank line separator

    content = "\n".join(lines)
    filename = _make_filename(meeting, "srt")
    return StreamingResponse(
        iter([content]),
        media_type="application/x-subrip",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


# ── VTT Export ───────────────────────────────────────────────────────────

@router.get("/meetings/{meeting_db_id}/vtt")
async def export_vtt(
    meeting_db_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Export transcript as WebVTT subtitle file."""
    meeting, rows = await _get_transcripts(meeting_db_id, db)
    offsets = _compute_offsets(rows)

    lines = ["WEBVTT", ""]
    for i, t in enumerate(rows):
        start = offsets[i]
        end = offsets[i + 1] if i + 1 < len(offsets) else start + 3.0
        speaker = t.speaker or "Unknown"
        lines.append(f"{_vtt_timestamp(start)} --> {_vtt_timestamp(end)}")
        lines.append(f"<v {speaker}>{t.text}")
        lines.append("")  # blank line

    content = "\n".join(lines)
    filename = _make_filename(meeting, "vtt")
    return StreamingResponse(
        iter([content]),
        media_type="text/vtt",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )
