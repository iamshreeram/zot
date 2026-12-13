from datetime import datetime

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import get_current_user
from app.bot.manager import get_active_bot_ids, get_bot_session
from app.bot.tts.voices import get_all_voice_names, list_custom_voices
from app.config import settings
from app.database import get_db
from app.models import BotStatus, Meeting, ScheduledMeeting, Transcript, User

_QWEN_SPEAKERS = ["Ryan", "Aria"]
_TTS_PROVIDERS  = ["kyutai"]  # qwen + hybrid disabled

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")
from app.branding import apply_branding
apply_branding(templates)


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, next: str = Query("")):
    """Show the login page."""
    # If already signed in, skip the form
    if request.session.get("user_id"):
        return Response(status_code=303, headers={"Location": next or "/"})
    return templates.TemplateResponse(
        request,
        "login.html",
        {"error": None, "next": next},
    )


MEETINGS_PER_PAGE = 10


@router.get("/", response_class=HTMLResponse)
async def index(
    request: Request,
    page: int = Query(1, ge=1),
    db: AsyncSession = Depends(get_db),
    current_user: User | None = Depends(get_current_user),
):
    # Count total meetings for pagination
    total = (await db.execute(select(func.count(Meeting.id)))).scalar() or 0
    total_pages = max(1, (total + MEETINGS_PER_PAGE - 1) // MEETINGS_PER_PAGE)
    page = min(page, total_pages)
    offset = (page - 1) * MEETINGS_PER_PAGE

    meetings = (await db.execute(
        select(Meeting)
        .order_by(Meeting.created_at.desc())
        .offset(offset)
        .limit(MEETINGS_PER_PAGE)
    )).scalars().all()

    schedules = (await db.execute(
        select(ScheduledMeeting).order_by(ScheduledMeeting.id)
    )).scalars().all()

    active_ids = get_active_bot_ids()
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "meetings": meetings,
            "active_count": len(active_ids),
            "active_ids": active_ids,
            "current_user": current_user,
            "custom_voices": list_custom_voices(),
            "toggle_record_option": settings.toggle_record_option,
            "feature_schedule_enabled": settings.feature_schedule_enabled,
            "feature_listen_only": settings.feature_listen_only,
            "page": page,
            "total_pages": total_pages,
            "total_meetings": total,
            "schedules": schedules,
            "kyutai_voices": get_all_voice_names(),
            # Default filter values for the meetings_table partial
            "search_query": "",
            "status_filter": "",
            "platform_filter": "",
            "sort_by": "newest",
            "date_from": "",
            "date_to": "",
        },
    )


# ── Meetings filter (HTMX partial) ───────────────────────────────────────────


def _build_meetings_query(
    q: str = "",
    status: str = "",
    platform: str = "",
    date_from: str = "",
    date_to: str = "",
    sort: str = "newest",
):
    """Build a filtered & sorted SQLAlchemy select for Meeting."""
    stmt = select(Meeting)

    if q:
        pattern = f"%{q}%"
        stmt = stmt.where(
            or_(Meeting.meeting_id.ilike(pattern), Meeting.bot_name.ilike(pattern))
        )
    if status:
        try:
            stmt = stmt.where(Meeting.status == BotStatus(status))
        except ValueError:
            pass  # ignore invalid status values
    if platform:
        stmt = stmt.where(Meeting.platform == platform)
    if date_from:
        try:
            dt = datetime.strptime(date_from, "%Y-%m-%d")
            stmt = stmt.where(Meeting.created_at >= dt)
        except ValueError:
            pass
    if date_to:
        try:
            dt = datetime.strptime(date_to, "%Y-%m-%d")
            # Include the whole day
            dt = dt.replace(hour=23, minute=59, second=59)
            stmt = stmt.where(Meeting.created_at <= dt)
        except ValueError:
            pass

    if sort == "oldest":
        stmt = stmt.order_by(Meeting.created_at.asc())
    else:
        stmt = stmt.order_by(Meeting.created_at.desc())

    return stmt


@router.get("/meetings/filter", response_class=HTMLResponse)
async def meetings_filter(
    request: Request,
    q: str = Query(""),
    status: str = Query(""),
    platform: str = Query(""),
    date_from: str = Query(""),
    date_to: str = Query(""),
    sort: str = Query("newest"),
    page: int = Query(1, ge=1),
    db: AsyncSession = Depends(get_db),
):
    """HTMX endpoint — returns filtered meetings table partial."""
    base_stmt = _build_meetings_query(q, status, platform, date_from, date_to, sort)

    # Count total matching
    count_stmt = select(func.count()).select_from(base_stmt.subquery())
    total = (await db.execute(count_stmt)).scalar() or 0
    total_pages = max(1, (total + MEETINGS_PER_PAGE - 1) // MEETINGS_PER_PAGE)
    page = min(page, total_pages)
    offset = (page - 1) * MEETINGS_PER_PAGE

    meetings = (
        await db.execute(base_stmt.offset(offset).limit(MEETINGS_PER_PAGE))
    ).scalars().all()

    active_ids = get_active_bot_ids()
    return templates.TemplateResponse(
        request,
        "partials/meetings_table.html",
        {
            "meetings": meetings,
            "active_ids": active_ids,
            "page": page,
            "total_pages": total_pages,
            "total_meetings": total,
            "search_query": q,
            "status_filter": status,
            "platform_filter": platform,
            "sort_by": sort,
            "date_from": date_from,
            "date_to": date_to,
        },
    )


@router.get("/meetings/{meeting_db_id}", response_class=HTMLResponse)
async def meeting_detail(request: Request, meeting_db_id: int, db: AsyncSession = Depends(get_db)):
    meeting = await db.get(Meeting, meeting_db_id)
    if not meeting:
        return HTMLResponse("Meeting not found", status_code=404)

    transcripts = (await db.execute(
        select(Transcript)
        .where(Transcript.meeting_id == meeting_db_id)
        .order_by(Transcript.created_at)
    )).scalars().all()

    is_active = meeting_db_id in get_active_bot_ids()
    # Current mic state for the mute toggle (#mute-toggle).
    _session = get_bot_session(meeting_db_id)
    bot_muted = bool(_session.muted) if _session else False
    # Strip trailing slash — used in local agent command displayed on the page
    server_url = str(request.base_url).rstrip("/")
    # ws:// or wss:// matching the HTTP scheme
    ws_scheme = "wss" if request.url.scheme == "https" else "ws"
    ws_url = f"{ws_scheme}://{request.url.netloc}"

    return templates.TemplateResponse(
        request,
        "meeting.html",
        {
            "meeting":       meeting,
            "transcripts":   transcripts,
            "is_active":     is_active,
            "bot_muted":     bot_muted,
            "server_url":    server_url,
            "ws_url":        ws_url,
            # TTS voice selector context
            "tts_enabled":    settings.tts_enabled,
            "tts_provider":   settings.tts_provider,
            "kyutai_voice":   settings.kyutai_voice,
            "qwen_speaker":   settings.qwen_speaker,
            "kyutai_voices":  get_all_voice_names(),
            "qwen_speakers":  _QWEN_SPEAKERS,
            "tts_providers":  _TTS_PROVIDERS,
        },
    )


@router.get("/meetings/{meeting_db_id}/active-check")
async def active_check(
    meeting_db_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Polled every 5 s by the meeting page while the bot is active.

    Returns 204 (no content) while still live so HTMX does nothing.
    Returns HX-Redirect: / once the meeting is no longer active —
    HTMX picks this up and navigates the user home.
    """
    still_active = meeting_db_id in get_active_bot_ids()
    if still_active:
        return Response(status_code=204)
    # Double-check the DB — if the meeting was never active or is truly done
    meeting = await db.get(Meeting, meeting_db_id)
    if meeting and meeting.status.value in ("left", "failed"):
        return Response(
            status_code=200,
            headers={"HX-Redirect": "/"},
        )
    return Response(status_code=204)


@router.get("/meetings/{meeting_db_id}/local-agent-panel", response_class=HTMLResponse)
async def local_agent_panel(
    request: Request,
    meeting_db_id: int,
    db: AsyncSession = Depends(get_db),
):
    """HTMX partial — shows connection status for local-mode meetings."""
    meeting = await db.get(Meeting, meeting_db_id)
    if not meeting:
        return HTMLResponse("", status_code=404)
    server_url = str(request.base_url).rstrip("/")
    return templates.TemplateResponse(
        request,
        "partials/local_agent_panel.html",
        {
            "meeting": meeting,
            "server_url": server_url,
        },
    )


@router.get("/meetings/{meeting_db_id}/transcript-partial", response_class=HTMLResponse)
async def transcript_partial(
    request: Request,
    meeting_db_id: int,
    db: AsyncSession = Depends(get_db),
):
    """HTMX polling endpoint — returns only the transcript rows."""
    transcripts = (await db.execute(
        select(Transcript)
        .where(Transcript.meeting_id == meeting_db_id)
        .order_by(Transcript.created_at)
    )).scalars().all()

    is_active = meeting_db_id in get_active_bot_ids()

    return templates.TemplateResponse(
        request,
        "partials/transcript.html",
        {
            "transcripts": transcripts,
            "is_active": is_active,
            "meeting_db_id": meeting_db_id,
        },
    )
