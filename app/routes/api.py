import asyncio
import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.bot import manager
from app.bot.filler_words import detect_fillers
from app.bot.summarizer import summarize_transcript
from app.config import settings
from app.database import get_db
from app.bot.tts.voices import (
    BUILTIN_VOICES as _KYUTAI_BUILTIN,
    get_all_voice_names,
    list_custom_voices,
    resolve_voice,
    save_voice,
    delete_voice,
    verify_voice_sample,
)
from app.bot.tts.voice_profile import (
    VoiceProfile,
    get_profile as get_voice_profile,
    save_profile as save_voice_profile,
    delete_profile as delete_voice_profile,
    list_all_profiles,
)
from app.models import Meeting, ScheduledMeeting, Transcript

# ── TTS voice catalog ─────────────────────────────────────────────────
def _kyutai_voices() -> list[str]:
    """All Kyutai voices: built-in + custom."""
    return get_all_voice_names()

_QWEN_SPEAKERS = ["Ryan", "Aria"]
_TTS_PROVIDERS = ["kyutai"]  # qwen + hybrid disabled

router = APIRouter(prefix="/api")
log = logging.getLogger(__name__)


@router.post("/meetings/join")
async def join_meeting(
    meeting_id: str = Form(...),
    passcode: str = Form(""),
    bot_name: str = Form(""),
    host_key: str = Form(""),
    mode: str = Form("server"),
    platform: str = Form("zoom"),
    voice: str = Form(""),
    listen_only: bool = Form(False),
    db: AsyncSession = Depends(get_db),
):
    """Launch the bot (server mode) or create a waiting record (local mode)."""
    actual_name = bot_name.strip() or settings.bot_name
    actual_passcode = passcode.strip() or None
    actual_host_key = host_key.strip() or None
    actual_mode = mode.strip() if mode.strip() in ("server", "local", "browser") else "server"
    actual_platform = platform.strip() if platform.strip() in ("zoom", "teams") else "zoom"
    actual_voice = voice.strip() or None

    # Apply voice setting for this session so TTS uses the selected voice
    if actual_voice:
        settings.kyutai_voice = actual_voice

    db_id = await manager.launch_bot(
        meeting_id=meeting_id.strip(),
        passcode=actual_passcode,
        bot_name=actual_name,
        host_key=actual_host_key,
        db=db,
        mode=actual_mode,
        platform=actual_platform,
        listen_only=listen_only,
    )
    return RedirectResponse(url=f"/meetings/{db_id}", status_code=303)


@router.post("/meetings/kill-all")
async def kill_all_bots():
    """Nuclear option — immediately stop EVERY active bot/agent.

    Redirects back to the home page so the user sees the cleared state.
    """
    stopped = await manager.stop_all_bots()
    return RedirectResponse(url=f"/?killed={stopped}", status_code=303)


@router.post("/meetings/{meeting_db_id}/leave")
async def leave_meeting(meeting_db_id: int):
    """Tell the bot to leave the meeting."""
    found = await manager.stop_bot(meeting_db_id)
    if not found:
        raise HTTPException(status_code=404, detail="No active bot for this meeting")
    return RedirectResponse(url=f"/meetings/{meeting_db_id}", status_code=303)


@router.post("/meetings/{meeting_db_id}/mute")
async def set_mute(meeting_db_id: int, muted: bool = Form(...)):
    """Mute/unmute the active bot's mic (#mute-toggle).

    Returns JSON {ok, muted, reason?} for the meeting-page toggle. 404 when no
    active bot exists for this meeting.
    """
    result = await manager.set_bot_mute(meeting_db_id, muted)
    if not result["ok"] and result.get("reason") == "no_active_bot":
        raise HTTPException(status_code=404, detail="No active bot for this meeting")
    return JSONResponse(result)


@router.post("/meetings/{meeting_db_id}/force-stop")
async def force_stop_meeting(
    meeting_db_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Force-deactivate a zombie session.

    Marks the meeting as 'left' in the DB without requiring an active bot.
    Use this to clean up sessions stuck in 'active' or 'joining' after a
    server restart or unexpected crash.
    """
    from datetime import datetime
    from app.models import BotStatus

    meeting = await db.get(Meeting, meeting_db_id)
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")

    # Also stop the bot if it's somehow still running
    await manager.stop_bot(meeting_db_id)

    meeting.status = BotStatus.LEFT
    if not meeting.ended_at:
        meeting.ended_at = datetime.utcnow()
    await db.commit()

    return RedirectResponse(url=f"/meetings/{meeting_db_id}", status_code=303)


@router.post("/meetings/{meeting_db_id}/summarize")
async def summarize_meeting(
    meeting_db_id: int,
    db: AsyncSession = Depends(get_db),
):
    """
    Generate an LLM summary of the meeting transcript and store it.
    Powered by the configured LLM gateway.
    """
    from sqlalchemy.orm import selectinload

    result = await db.execute(
        select(Meeting)
        .options(selectinload(Meeting.transcripts))
        .where(Meeting.id == meeting_db_id)
    )
    meeting = result.scalar_one_or_none()
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")

    full_text = " ".join(t.text for t in meeting.transcripts)
    summary = await summarize_transcript(full_text)

    meeting.summary = summary
    await db.commit()

    return RedirectResponse(url=f"/meetings/{meeting_db_id}", status_code=303)


@router.post("/meetings/{meeting_db_id}/chat")
async def send_to_chat(
    meeting_db_id: int,
    message: str = Form(...),
):
    """
    Send a chat message from the bot into the active Zoom meeting.
    Optionally also speak it via TTS if enabled.
    """
    session = manager.get_bot_session(meeting_db_id)
    if not session:
        raise HTTPException(status_code=404, detail="No active bot session for this meeting")

    # Joining is async: the meeting appears active in the UI as soon as the
    # BotSession is registered, but session.page is only populated after the
    # browser actually joins. Chat sends made during that window used to fail
    # with a misleading 404. Wait a bit instead; humans click faster than bots
    # can convince Zoom/Teams to behave. Rude, but predictable.
    for _ in range(90):
        if session.page:
            break
        await asyncio.sleep(1)
    if not session.page:
        raise HTTPException(
            status_code=409,
            detail="Bot is still joining this meeting; try again in a moment",
        )

    text = message.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Message cannot be empty")

    # Speak FIRST so a flaky Zoom chat panel can never block the bot's voice.
    # This is the primary "bot talks with nuance" behavior; session.speak() is a
    # no-op if TTS is disabled. It must run regardless of chat-panel success.
    spoke = False
    try:
        spoke = bool(await session.speak(text))
    except Exception as exc:
        log.warning("[chat] TTS speak failed for meeting %d: %s", meeting_db_id, exc)

    # Best-effort: also type the message into the in-meeting chat panel. Zoom's
    # chat DOM changes often; a failure here must NOT stop the bot from speaking
    # or from recording the message.
    sent = False
    send_chat = getattr(session.adapter, "send_chat_message", None)
    if send_chat:
        try:
            sent = bool(await send_chat(session.page, text))
        except Exception as exc:
            log.warning("[chat] send_chat_message errored for meeting %d: %s", meeting_db_id, exc)
    if not sent:
        log.warning("[chat] Zoom chat panel send failed for meeting %d (spoke=%s)", meeting_db_id, spoke)

    # Record the bot's message so it appears in the meeting page transcript/chat view,
    # even if typing into Zoom's own chat panel failed.
    try:
        bot_name = getattr(session, "_bot_name", None) or settings.bot_name
        session.transcript_queue.put_nowait((bot_name, text))
    except Exception as exc:
        log.debug("[chat] could not record bot message to transcript: %s", exc)

    if not spoke and not sent:
        raise HTTPException(
            status_code=409,
            detail="Bot is active but could not speak or reach the chat panel; try again in a moment",
        )

    return RedirectResponse(url=f"/meetings/{meeting_db_id}", status_code=303)


@router.get("/meetings/{meeting_db_id}/transcript")
async def get_transcript_json(
    meeting_db_id: int,
    q: str = "",
    speaker: str = "",
    db: AsyncSession = Depends(get_db),
):
    """JSON transcript endpoint with optional search and speaker filter.

    Returns [{id, speaker, text, time}] in chronological order.
    Used by the meeting page JS poller and the transcript search feature.

    Query params:
      - q: full-text search substring (case-insensitive)
      - speaker: filter by speaker name (exact, case-insensitive)
    """
    stmt = (
        select(Transcript)
        .where(Transcript.meeting_id == meeting_db_id)
        .order_by(Transcript.created_at)
    )
    if q:
        stmt = stmt.where(Transcript.text.ilike(f"%{q}%"))
    if speaker:
        stmt = stmt.where(Transcript.speaker.ilike(speaker))

    rows = (await db.execute(stmt)).scalars().all()

    return JSONResponse([
        {
            "id":      r.id,
            "speaker": r.speaker or "Unknown",
            "text":    r.text,
            "time":    r.created_at.strftime("%H:%M:%S") if r.created_at else "",
        }
        for r in rows
    ])


@router.get("/meetings/{meeting_db_id}/threaded")
async def get_threaded_transcript(
    meeting_db_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Transcript grouped into Q&A threads by correlation_id (#82).

    Returns a chronological list of items:
      - {"kind": "line", "row": {...}}                      # ordinary chatter
      - {"kind": "qa", "question": {...}, "answers": [...]}  # threaded Q&A

    Degrades gracefully: rows without a matched correlation_id render as lines.
    """
    from app.bot.transcript_threading import thread_transcripts_json

    rows = (await db.execute(
        select(Transcript)
        .where(Transcript.meeting_id == meeting_db_id)
        .order_by(Transcript.created_at)
    )).scalars().all()

    def _fmt(r):
        return {
            "id": r.id,
            "speaker": r.speaker or "Unknown",
            "text": r.text,
            "correlation_id": r.correlation_id,
            "time": r.created_at.strftime("%H:%M:%S") if r.created_at else "",
            "created_at": r.created_at.isoformat() if r.created_at else "",
        }

    items = thread_transcripts_json([_fmt(r) for r in rows])
    return JSONResponse(items)


@router.delete("/transcripts/{transcript_id}")
async def delete_transcript(
    transcript_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Delete a single transcript line by its ID.

    Returns an empty 200 so HTMX can swap the row out of the DOM.
    The deletion is permanent — the next transcript poll won't resurface it
    because the DB is the source of truth.
    """
    result = await db.execute(
        select(Transcript).where(Transcript.id == transcript_id)
    )
    transcript = result.scalar_one_or_none()
    if not transcript:
        raise HTTPException(status_code=404, detail="Transcript not found")
    await db.delete(transcript)
    await db.commit()
    # Return empty HTML so HTMX can swap the row out (hx-swap="outerHTML")
    return HTMLResponse(content="", status_code=200)


@router.delete("/meetings/{meeting_db_id}/transcripts")
async def delete_all_transcripts(
    meeting_db_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Delete ALL transcript lines for a meeting.

    Returns empty transcript partial HTML so HTMX can swap #transcript-container.
    """
    from sqlalchemy import delete as sql_delete
    from fastapi.templating import Jinja2Templates
    from fastapi import Request

    result = await db.execute(
        select(Meeting).where(Meeting.id == meeting_db_id)
    )
    meeting = result.scalar_one_or_none()
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")
    await db.execute(
        sql_delete(Transcript).where(Transcript.meeting_id == meeting_db_id)
    )
    await db.commit()
    # Return the empty-state partial so HTMX can swap it in
    is_active = meeting_db_id in manager.get_active_bot_ids()
    templates = Jinja2Templates(directory="app/templates")
    from app.branding import apply_branding
    apply_branding(templates)
    # We need a dummy request for Jinja2Templates
    return HTMLResponse(
        content=templates.get_template("partials/transcript.html").render(
            {"transcripts": [], "is_active": is_active}
        )
    )


@router.delete("/meetings/{meeting_db_id}")
async def delete_meeting(
    meeting_db_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Delete a meeting and all its transcripts."""
    from sqlalchemy import delete as sql_delete

    meeting = await db.get(Meeting, meeting_db_id)
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")

    # Don't allow deleting active meetings
    if meeting_db_id in manager.get_active_bot_ids():
        raise HTTPException(status_code=409, detail="Cannot delete an active meeting")

    # Cascade: delete transcripts first, then the meeting
    await db.execute(
        sql_delete(Transcript).where(Transcript.meeting_id == meeting_db_id)
    )
    await db.delete(meeting)
    await db.commit()
    return JSONResponse({"ok": True})


@router.get("/tts/voices")
async def get_tts_voices():
    """Return available voices per provider and the current runtime TTS config."""
    return JSONResponse({
        "current": {
            "enabled":      settings.tts_enabled,
            "provider":     settings.tts_provider,
            "kyutai_voice": settings.kyutai_voice,
            "qwen_speaker": settings.qwen_speaker,
        },
        "voices": {
            "kyutai": _kyutai_voices(),
            "qwen":   _QWEN_SPEAKERS,
        },
        "custom_voices": list_custom_voices(),
        "providers": _TTS_PROVIDERS,
    })


@router.post("/tts/config")
async def update_tts_config(
    enabled:      bool = Form(...),
    provider:     str  = Form(...),
    kyutai_voice: str  = Form("alba"),
    qwen_speaker: str  = Form("Ryan"),
):
    """
    Update TTS provider/voice at runtime without restarting the server.
    Changes take effect on the next TTS call. The ack cache is cleared so
    the new voice is used immediately.
    """
    if provider not in _TTS_PROVIDERS:
        raise HTTPException(status_code=422, detail=f"Invalid provider '{provider}'. Must be one of: {_TTS_PROVIDERS}")
    all_kyutai = _kyutai_voices()
    if kyutai_voice not in all_kyutai:
        raise HTTPException(status_code=422, detail=f"Invalid Kyutai voice '{kyutai_voice}'")
    if qwen_speaker not in _QWEN_SPEAKERS:
        raise HTTPException(status_code=422, detail=f"Invalid Qwen speaker '{qwen_speaker}'")
    # Mutate the singleton settings object — takes effect immediately for all
    # subsequent TTS calls without needing a server restart.
    settings.tts_enabled  = enabled
    settings.tts_provider = provider
    settings.kyutai_voice = kyutai_voice
    settings.qwen_speaker = qwen_speaker

    # Clear pre-generated ack cache so the new voice is used on next ack
    from app.bot.tts import _ACK_CACHE
    _ACK_CACHE.clear()

    return HTMLResponse(
        content='<span id="tts-save-status" class="text-sm text-green-600 font-medium">✅ Voice settings applied!</span>',
        status_code=200,
    )


@router.post("/meetings/{meeting_db_id}/tts/test")
async def test_tts_voice(meeting_db_id: int):
    """Generate a TTS preview and play it in the browser.

    Two modes:
    1. Bot is live → inject into the meeting AND return browser audio
    2. Bot not live → just return browser audio preview
    """
    if not settings.tts_enabled:
        return HTMLResponse(
            content='<span class="text-sm text-amber-600">⚠️ TTS is disabled. Enable it above first.</span>',
            status_code=200,
        )

    from app.bot.tts import generate_audio_b64

    test_phrase = "Hello! I am your Zoom bot. Voice settings applied successfully."
    b64_wav = await generate_audio_b64(test_phrase)
    if not b64_wav:
        return HTMLResponse(
            content='<span class="text-sm text-red-600">❌ TTS generation failed — check server logs.</span>',
            status_code=200,
        )

    # If bot is live in a meeting, also inject into the call
    session = manager.get_bot_session(meeting_db_id)
    meeting_note = ""
    if session:
        spoke = await session.speak(test_phrase)
        meeting_note = " and in the meeting" if spoke else ""

    # Return inline audio player so the user can hear the voice locally
    return HTMLResponse(
        content=(
            f'<span class="text-sm text-blue-600">🔊 Playing preview{meeting_note}…</span>'
            f'<audio autoplay src="data:audio/wav;base64,{b64_wav}"></audio>'
        ),
        status_code=200,
    )


# ── Custom Voice Upload / Delete ──────────────────────────────────────

@router.post("/tts/voices/upload")
async def upload_custom_voice(
    voice_name: str = Form(...),
    voice_file: UploadFile = File(...),
    expected_text: str = Form(""),
    verbal_tics: str = Form(""),
    speech_style: str = Form(""),
    tempo: float = Form(1.0),
    transitions: str = Form(""),
    greetings: str = Form(""),
):
    """Upload a WAV file as a custom voice for Kyutai voice cloning.

    Optionally saves a voice profile (nuance) alongside the voice.
    The voice is saved permanently and appears in the dropdown.
    """
    import tempfile
    from pathlib import Path

    name = voice_name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="Voice name cannot be empty")

    if not voice_file.filename or not voice_file.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=422, detail="Only .wav files are supported")

    # Save upload to a temp file, then register it
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        content = await voice_file.read()
        if len(content) < 1000:
            raise HTTPException(status_code=422, detail="File too small \u2014 is this a valid WAV?")
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        voice_key = save_voice(name, tmp_path)
    except ValueError as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc))
    finally:
        tmp_path.unlink(missing_ok=True)

    # Quality gate: transcribe the saved clip and compare to the read script.
    # If it doesn't match well enough, discard the voice and ask to re-record.
    heard_transcript = ""
    if settings.voice_verify_enabled and expected_text.strip():
        passed, heard, similarity = verify_voice_sample(
            Path(resolve_voice(voice_key)), expected_text)
        heard_transcript = heard or ""
        if not passed:
            delete_voice(name)  # discard the bad sample
            raise HTTPException(status_code=422, detail={
                "error": "voice_unclear",
                "message": "Recording didn't match the script clearly enough. "
                           "Please speak clearly and try again.",
                "heard": heard,
                "expected": expected_text.strip(),
                "similarity": round(similarity, 2),
            })

    # Save voice profile/nuance if any fields were provided
    tics_list = [t.strip() for t in verbal_tics.split(",") if t.strip()]
    trans_list = [t.strip() for t in transitions.split(",") if t.strip()]
    greet_list = [g.strip() for g in greetings.strip().splitlines() if g.strip()]
    if tics_list or speech_style.strip() or abs(tempo - 1.0) > 0.05 or trans_list:
        profile = VoiceProfile(
            verbal_tics=tics_list,
            speech_style=speech_style.strip(),
            tempo=max(0.5, min(2.0, tempo)),
            transitions=trans_list,
            greetings=greet_list,
        )
        save_voice_profile(voice_key, profile)

    # Return updated dropdown HTML so HTMX can swap it in. Surface any detected
    # filler words (issue #85) via a response header so the UI can nudge the user
    # without changing the HTMX swap body. Best-effort: only when we transcribed.
    resp = _render_voice_dropdown_html(voice_key)
    if heard_transcript:
        import json as _json
        report = detect_fillers(heard_transcript)
        if report.fillers:
            resp.headers["X-Detected-Fillers"] = _json.dumps(report.as_dict())
    return resp


@router.post("/tts/voices/analyze-fillers")
async def analyze_fillers(text: str = Form("")):
    """Analyze a transcript for characteristic filler words / verbal tics (#85).

    Pure text analysis (no STT), so the in-browser recorder can send the
    enrollment transcript and show the speaker their fillers. Returns only
    generic filler tokens — never arbitrary transcript words — so no PII leaks.
    """
    return JSONResponse(detect_fillers(text).as_dict())


@router.delete("/tts/voices/{voice_name}")
async def delete_custom_voice(voice_name: str):
    """Delete a custom voice by name."""
    if not delete_voice(voice_name):
        raise HTTPException(status_code=404, detail=f"Custom voice '{voice_name}' not found")

    # If the deleted voice was currently selected, reset to default
    if settings.kyutai_voice == f"custom:{voice_name}":
        settings.kyutai_voice = "alba"

    return _render_voice_dropdown_html(settings.kyutai_voice)


@router.post("/tts/voices/test")
async def test_voice(
    voice: str = Form(""),
    text: str = Form("Hi everyone, I'm joining this meeting to help out!"),
):
    """Generate a TTS audio preview for a given voice. Returns WAV as base64."""
    from app.bot.tts import generate_audio_b64
    from app.config import settings

    voice_key = voice.strip() or settings.kyutai_voice
    test_text = text.strip() or "Hi everyone, I'm joining this meeting to help out!"

    # Temporarily override the voice setting for this generation
    original_voice = settings.kyutai_voice
    settings.kyutai_voice = voice_key
    try:
        b64_wav = await generate_audio_b64(test_text)
    finally:
        settings.kyutai_voice = original_voice

    if not b64_wav:
        raise HTTPException(status_code=500, detail="TTS generation failed")

    return {"audio_b64": b64_wav, "voice": voice_key, "text": test_text}

def _render_voice_dropdown_html(selected: str) -> HTMLResponse:
    """Render the Kyutai voice <select> options as an HTML partial."""
    voices = _kyutai_voices()
    options = []
    for v in voices:
        sel = ' selected' if v == selected else ''
        if v.startswith('custom:'):
            label = f"🎤 {v.removeprefix('custom:').replace('-', ' ').title()}"
        else:
            label = v.capitalize()
        options.append(f'<option value="{v}"{sel}>{label}</option>')

    html = '\n'.join(options)
    return HTMLResponse(
        content=f'<select id="kyutai-voice" name="kyutai_voice" '
                f'class="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm '
                f'focus:outline-none focus:ring-2 focus:ring-brand-primary bg-white">'
                f'{html}</select>'
                f'<span class="text-sm text-green-600 ml-2">✅ Voice saved!</span>',
        status_code=200,
    )


# ── Scheduled meetings ────────────────────────────────────────────────────────

@router.get("/schedules")
async def list_schedules(db: AsyncSession = Depends(get_db)):
    """Return all scheduled meetings as JSON."""
    rows = (await db.execute(select(ScheduledMeeting).order_by(ScheduledMeeting.id))).scalars().all()
    return JSONResponse([
        {
            "id": s.id, "label": s.label, "meeting_id": s.meeting_id,
            "passcode": s.passcode or "", "bot_name": s.bot_name,
            "platform": s.platform, "days": s.days, "join_time": s.join_time,
            "enabled": s.enabled, "voice": s.voice,
            "last_triggered_at": s.last_triggered_at.isoformat() if s.last_triggered_at else None,
        }
        for s in rows
    ])


@router.post("/schedules")
async def create_schedule(
    label:      str  = Form(...),
    meeting_id: str  = Form(...),
    join_time:  str  = Form(...),
    days:       str  = Form("daily"),
    passcode:   str  = Form(""),
    bot_name:   str  = Form(""),
    platform:   str  = Form("zoom"),
    host_key:   str  = Form(""),
    voice:      str  = Form("alba"),
    db: AsyncSession = Depends(get_db),
):
    """Create a new scheduled meeting."""
    from app.config import settings as s
    # Validate voice — must be a known voice name
    all_voices = get_all_voice_names()
    actual_voice = voice.strip() if voice.strip() in all_voices else "alba"

    # Normalise join_time to HH:MM (browser may send HH:MM:SS)
    raw_time = join_time.strip()
    time_parts = raw_time.split(":")
    normalised_time = f"{int(time_parts[0]):02d}:{int(time_parts[1]):02d}" if len(time_parts) >= 2 else raw_time

    schedule = ScheduledMeeting(
        label=label.strip(),
        meeting_id=meeting_id.strip().replace(" ", "").replace("-", ""),
        join_time=normalised_time,
        days=days.strip() or "daily",
        passcode=passcode.strip() or None,
        bot_name=bot_name.strip() or s.bot_name,
        platform=platform.strip() or "zoom",
        host_key=host_key.strip() or None,
        voice=actual_voice,
        enabled=True,
    )
    db.add(schedule)
    await db.commit()
    return RedirectResponse(url="/", status_code=303)


@router.patch("/schedules/{schedule_id}/toggle")
async def toggle_schedule(schedule_id: int, db: AsyncSession = Depends(get_db)):
    """Enable or disable a schedule."""
    schedule = await db.get(ScheduledMeeting, schedule_id)
    if not schedule:
        raise HTTPException(status_code=404, detail="Schedule not found")
    schedule.enabled = not schedule.enabled
    await db.commit()
    return JSONResponse({"id": schedule.id, "enabled": schedule.enabled})


@router.patch("/schedules/{schedule_id}/voice")
async def update_schedule_voice(
    schedule_id: int,
    voice: str = Form(...),
    db: AsyncSession = Depends(get_db),
):
    """Update the TTS voice for a scheduled meeting."""
    schedule = await db.get(ScheduledMeeting, schedule_id)
    if not schedule:
        raise HTTPException(status_code=404, detail="Schedule not found")

    all_voices = get_all_voice_names()
    if voice.strip() not in all_voices:
        raise HTTPException(status_code=422, detail=f"Unknown voice '{voice}'")

    schedule.voice = voice.strip()
    await db.commit()
    return JSONResponse({"id": schedule.id, "voice": schedule.voice})


@router.delete("/schedules/{schedule_id}")
async def delete_schedule(schedule_id: int, db: AsyncSession = Depends(get_db)):
    """Delete a scheduled meeting."""
    schedule = await db.get(ScheduledMeeting, schedule_id)
    if not schedule:
        raise HTTPException(status_code=404, detail="Schedule not found")
    await db.delete(schedule)
    await db.commit()
    return JSONResponse({"deleted": schedule_id})


# ── Voice Profile API ───────────────────────────────────────────────────


@router.get("/voice-profiles")
async def get_all_voice_profiles():
    """Return all voice profiles (built-in defaults + user overrides)."""
    profiles = list_all_profiles()
    return JSONResponse({
        key: profile.to_dict() for key, profile in profiles.items()
    })


@router.get("/voice-profiles/{voice_key:path}")
async def get_single_voice_profile(voice_key: str):
    """Get the profile for a single voice."""
    profile = get_voice_profile(voice_key)
    return JSONResponse(profile.to_dict())


@router.put("/voice-profiles/{voice_key:path}")
async def update_voice_profile(
    voice_key: str,
    verbal_tics: str = Form(""),
    speech_style: str = Form(""),
    tempo: float = Form(1.0),
    transitions: str = Form(""),
    greetings: str = Form(""),
):
    """Create or update a voice profile.

    Form fields:
      verbal_tics:  comma-separated list ("kind of, you know, basically")
      speech_style: free-text LLM prompt description
      tempo:        playback speed (0.5–2.0, default 1.0)
      transitions:  comma-separated list
      greetings:    newline-separated list
    """
    profile = VoiceProfile(
        verbal_tics=[t.strip() for t in verbal_tics.split(",") if t.strip()],
        speech_style=speech_style.strip(),
        tempo=max(0.5, min(2.0, tempo)),
        transitions=[t.strip() for t in transitions.split(",") if t.strip()],
        greetings=[g.strip() for g in greetings.strip().splitlines() if g.strip()],
    )
    save_voice_profile(voice_key, profile)
    return JSONResponse({"voice_key": voice_key, "profile": profile.to_dict()})


@router.delete("/voice-profiles/{voice_key:path}")
async def remove_voice_profile(voice_key: str):
    """Delete a voice profile override (reverts to built-in default)."""
    deleted = delete_voice_profile(voice_key)
    if not deleted:
        raise HTTPException(status_code=404, detail="No override found for this voice")
    return JSONResponse({"deleted": voice_key})


# ── Caption Debug API ─────────────────────────────────────────────────


@router.get("/meetings/{meeting_db_id}/debug-captions")
async def debug_captions(meeting_db_id: int):
    """
    Inspect the live Teams page DOM to diagnose caption capture issues.

    Returns:
      - aria_live_elements: all [aria-live] elements with their current text
      - caption_tid_elements: all elements with data-tid containing 'caption'
      - console_test: result of forcing a test console.log('CAPTION: ...')
      - has_active_transcriber: whether CaptionTranscriber is attached
      - transcript_queue_size: items waiting to be persisted
    """
    session = manager.get_bot_session(meeting_db_id)
    if not session:
        raise HTTPException(status_code=404, detail="No active bot session for this meeting")

    from app.bot.adapters.playwright_browser import PlaywrightPage
    if not session.page or not isinstance(session.page, PlaywrightPage):
        raise HTTPException(status_code=400, detail="Bot page not available or not a Playwright page")

    raw_page = session.page.page

    # 1. Dump all [aria-live] elements with their text content
    aria_live_data = await raw_page.evaluate("""
        () => {
            const els = document.querySelectorAll('[aria-live]');
            return Array.from(els).map(el => ({
                tag: el.tagName,
                ariaLive: el.getAttribute('aria-live'),
                role: el.getAttribute('role'),
                dataTid: el.getAttribute('data-tid'),
                className: el.className.substring(0, 120),
                text: el.innerText ? el.innerText.substring(0, 300) : '',
                childCount: el.children.length,
                id: el.id || null,
            }));
        }
    """)

    # 2. Dump all elements with data-tid containing 'caption'
    caption_tid_data = await raw_page.evaluate("""
        () => {
            const els = document.querySelectorAll('[data-tid*="caption"], [data-tid*="Caption"]');
            return Array.from(els).map(el => ({
                tag: el.tagName,
                dataTid: el.getAttribute('data-tid'),
                className: el.className.substring(0, 120),
                text: el.innerText ? el.innerText.substring(0, 300) : '',
            }));
        }
    """)

    # 3. Check for caption panel / container (common Teams selectors)
    caption_containers = await raw_page.evaluate("""
        () => {
            const selectors = [
                '[data-tid="closed-captions-renderer"]',
                '[data-tid="cc-list"]',
                '[class*="caption"]',
                '[class*="Caption"]',
                '[class*="transcript"]',
                '[class*="Transcript"]',
                '[id*="caption"]',
                '[id*="Caption"]',
            ];
            const results = [];
            for (const sel of selectors) {
                try {
                    const els = document.querySelectorAll(sel);
                    if (els.length > 0) {
                        results.push({
                            selector: sel,
                            count: els.length,
                            sample: els[0].innerText ? els[0].innerText.substring(0, 200) : '',
                            sampleClass: els[0].className.substring(0, 120),
                            sampleTid: els[0].getAttribute('data-tid'),
                        });
                    }
                } catch(e) {}
            }
            return results;
        }
    """)

    # 4. Force a test console.log to verify the Python handler is alive
    await raw_page.evaluate("""
        () => {
            console.log('CAPTION: ' + JSON.stringify({
                speaker: '__DEBUG_TEST__',
                text: 'debug ping ' + Date.now(),
                ts: Date.now()
            }));
        }
    """)

    # 5. Check transcriber state
    transcriber_info = {
        "has_transcriber": session.transcriber is not None,
        "transcriber_type": type(session.transcriber).__name__ if session.transcriber else None,
        "transcript_queue_size": session.transcript_queue.qsize(),
    }

    # 6. Dump current page URL
    current_url = raw_page.url

    return JSONResponse({
        "meeting_db_id": meeting_db_id,
        "page_url": current_url,
        "transcriber": transcriber_info,
        "aria_live_elements": aria_live_data,
        "caption_tid_elements": caption_tid_data,
        "caption_containers": caption_containers,
        "console_test": "CAPTION: debug ping sent — check server logs for '[CaptionTranscriber]' or '_on_console' output",
        "instructions": (
            "If aria_live_elements shows elements with non-empty 'text', the DOM has caption content. "
            "If caption_tid_elements is empty, Teams 2024+ layout is in use. "
            "Check server logs after this call for 'DEBUG_TEST' to confirm console handler is working."
        ),
    })


@router.post("/meetings/{meeting_db_id}/reinject-caption-observer")
async def reinject_caption_observer(meeting_db_id: int):
    """
    Re-inject the Teams caption DOM observer into the live bot page.
    Use this if captions are enabled in Teams but nothing appears in the transcript.
    Also re-registers the console event handler if the transcriber is a CaptionTranscriber.
    """
    session = manager.get_bot_session(meeting_db_id)
    if not session:
        raise HTTPException(status_code=404, detail="No active bot session for this meeting")

    from app.bot.adapters.playwright_browser import PlaywrightPage
    if not session.page or not isinstance(session.page, PlaywrightPage):
        raise HTTPException(status_code=400, detail="Bot page not available or not a Playwright page")

    raw_page = session.page.page
    results = {}

    # Re-inject the JS observers
    try:
        from app.bot.caption import _TEAMS_CAPTION_OBSERVER_JS, _TEAMS_PARTICIPANT_OBSERVER_JS
        await raw_page.evaluate(_TEAMS_PARTICIPANT_OBSERVER_JS)
        await raw_page.evaluate(_TEAMS_CAPTION_OBSERVER_JS)
        results["observer_injection"] = "success"
    except Exception as exc:
        results["observer_injection"] = f"failed: {exc}"

    # Report transcriber state (we don't restart it to avoid double console handlers)
    from app.bot.caption import CaptionTranscriber
    if isinstance(session.transcriber, CaptionTranscriber):
        results["transcriber_status"] = "active CaptionTranscriber — console handler already registered"
    else:
        results["transcriber_status"] = f"transcriber is {type(session.transcriber).__name__} — not a CaptionTranscriber"

    return JSONResponse({
        "meeting_db_id": meeting_db_id,
        "results": results,
        "message": "Observer re-injected. Speak in the meeting and check /meetings/{id} for new transcript entries.",
    })



# ---------------------------------------------------------------------------
# WebRTC audio fallback — receive chunks from the in-browser JS recorder
# ---------------------------------------------------------------------------

async def _resolve_single_participant(session) -> str | None:
    """If exactly one non-bot participant is in the roster, return their name.

    The Zoom web client mixes all audio into one stream, so per-chunk speaker
    attribution relies on the DOM active-speaker indicator — which often does
    not render in a headless / video-off bot. But when there's only ONE other
    human in the meeting, every spoken chunk must be theirs. Reads the roster
    captured by the injected speaker tracker (window.__zbotRoster).
    """
    try:
        page = getattr(session.page, "page", None)
        if page is None:
            return None
        roster = await page.evaluate("() => window.__zbotRoster || []")
        bot_lower = (session._bot_name or "").lower()
        non_bot = [n for n in roster if n and n.lower() != bot_lower]
        if len(non_bot) == 1:
            return non_bot[0]
    except Exception:
        pass
    return None


@router.post("/meetings/{meeting_db_id}/audio-chunk")
async def receive_audio_chunk(
    meeting_db_id: int,
    request: Request,
) -> JSONResponse:
    """
    Receive a webm/opus audio chunk POSTed by the in-browser JS MediaRecorder,
    transcribe it with Whisper, and push the result into the meeting's
    transcript queue exactly like DOM captions would.
    """
    body = await request.body()
    if not body:
        return JSONResponse({"ok": False, "reason": "empty body"})

    # Master switch: when running on Zoom DOM captions, never run Whisper on the
    # WebRTC audio tap (it hallucinates gibberish). Ignore any stray chunks.
    if settings.transcription_source != "audio":
        return JSONResponse({"ok": False, "reason": "whisper disabled (captions mode)"})

    session = manager.get_bot_session(meeting_db_id)
    if not session:
        return JSONResponse({"ok": False, "reason": "no active session"})

    async def _transcribe_and_push():
        try:
            from app.bot.webrtc_audio import transcribe_audio_chunk
            sample_rate = int(request.headers.get("X-Sample-Rate", "16000"))
            content_type = request.headers.get("content-type", "")
            text = await asyncio.get_event_loop().run_in_executor(
                None, transcribe_audio_chunk, body, sample_rate
            )
            if text:
                # Resolve the speaker name. Priority:
                #  1. Live Zoom active-speaker from the DOM tracker (get_speaker)
                #  2. Roster fallback: if exactly ONE non-bot participant exists,
                #     all speech must be theirs (covers 1-on-1s where the active-
                #     speaker video tile doesn't render in headless mode).
                #  3. Generic "Participant" only when genuinely ambiguous.
                speaker = session.get_speaker()
                if not speaker:
                    speaker = await _resolve_single_participant(session)
                speaker = speaker or "Participant"
                log.info("[webrtc-audio] Whisper: [%s] %s", speaker, text[:120])
                session.transcript_queue.put_nowait((speaker, text))
        except Exception as exc:
            log.warning("[webrtc-audio] Chunk processing error: %s", exc)

    asyncio.ensure_future(_transcribe_and_push())
    return JSONResponse({"ok": True, "bytes": len(body)})
