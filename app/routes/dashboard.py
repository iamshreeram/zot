"""
dashboard.py — Usage dashboard route.

Pulls stats from existing Meeting + Transcript tables.
No new DB models needed.
"""
from collections import Counter
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.bot.manager import get_active_bot_ids
from app.database import get_db
from app.models import Meeting, Transcript

router = APIRouter(tags=["dashboard"])
templates = Jinja2Templates(directory="app/templates")
from app.branding import apply_branding
apply_branding(templates)


async def _compute_stats(db: AsyncSession) -> dict:
    """Gather all dashboard statistics from existing DB tables."""
    # Total meetings
    total = (await db.execute(select(func.count(Meeting.id)))).scalar() or 0

    # Active now
    active_ids = get_active_bot_ids()

    # Total transcript lines
    total_lines = (await db.execute(select(func.count(Transcript.id)))).scalar() or 0

    # Average duration for completed meetings
    completed = (await db.execute(
        select(Meeting).where(
            Meeting.ended_at.isnot(None),
            Meeting.created_at.isnot(None),
        )
    )).scalars().all()
    if completed:
        durations = [
            (m.ended_at - m.created_at).total_seconds() / 60
            for m in completed
            if m.ended_at and m.created_at
        ]
        avg_dur = round(sum(durations) / len(durations)) if durations else 0
    else:
        avg_dur = 0

    # Status breakdown
    all_meetings = (await db.execute(select(Meeting))).scalars().all()
    status_counts = Counter(m.status.value for m in all_meetings)
    status_order = ["active", "joining", "left", "failed"]
    status_labels = [s.capitalize() for s in status_order]
    status_values = [status_counts.get(s, 0) for s in status_order]

    # Platform breakdown
    platform_counts = Counter(m.platform for m in all_meetings)
    platform_labels = [p.capitalize() for p in sorted(platform_counts.keys())]
    platform_values = [platform_counts[p] for p in sorted(platform_counts.keys())]

    # Daily activity (last 30 days)
    now = datetime.utcnow()
    thirty_days_ago = now - timedelta(days=30)
    recent = [m for m in all_meetings if m.created_at and m.created_at >= thirty_days_ago]
    daily = Counter(m.created_at.strftime("%Y-%m-%d") for m in recent)
    # Fill in all 30 days
    daily_labels = []
    daily_values = []
    for i in range(30, -1, -1):
        day = (now - timedelta(days=i)).strftime("%Y-%m-%d")
        daily_labels.append((now - timedelta(days=i)).strftime("%b %d"))
        daily_values.append(daily.get(day, 0))

    # Top meetings by transcript count
    top_stmt = (
        select(
            Meeting.id,
            Meeting.meeting_id,
            Meeting.bot_name,
            Meeting.platform,
            Meeting.created_at,
            Meeting.ended_at,
            func.count(Transcript.id).label("transcript_count"),
        )
        .outerjoin(Transcript, Transcript.meeting_id == Meeting.id)
        .group_by(Meeting.id)
        .order_by(func.count(Transcript.id).desc())
        .limit(10)
    )
    top_rows = (await db.execute(top_stmt)).all()
    top_meetings = []
    for row in top_rows:
        dur = None
        if row.ended_at and row.created_at:
            dur = round((row.ended_at - row.created_at).total_seconds() / 60)
        top_meetings.append({
            "id": row.id,
            "meeting_id": row.meeting_id,
            "bot_name": row.bot_name,
            "platform": row.platform,
            "transcript_count": row.transcript_count,
            "duration_min": dur,
            "created_at": row.created_at.strftime("%b %d, %Y") if row.created_at else "",
        })

    return {
        "total_meetings": total,
        "active_now": len(active_ids),
        "total_transcript_lines": total_lines,
        "avg_duration_min": avg_dur,
        "status_labels": status_labels,
        "status_values": status_values,
        "platform_labels": platform_labels,
        "platform_values": platform_values,
        "daily_labels": daily_labels,
        "daily_values": daily_values,
        "top_meetings": top_meetings,
    }


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    """Render the usage dashboard page."""
    stats = await _compute_stats(db)
    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {"stats": stats},
    )


@router.get("/api/dashboard/stats")
async def dashboard_stats_json(
    db: AsyncSession = Depends(get_db),
):
    """JSON API for dashboard stats (useful for HTMX polling or external tools)."""
    stats = await _compute_stats(db)
    return JSONResponse(stats)
