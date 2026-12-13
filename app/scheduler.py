"""
scheduler.py — Background task that auto-joins scheduled recurring meetings.

Checks once per minute whether any enabled ScheduledMeeting is due to fire.
A schedule fires when:
  1. The current day matches `schedule.days` (e.g. "Mon,Wed,Fri" or "daily")
  2. The current HH:MM matches `schedule.join_time`
  3. It hasn't already been triggered in this same minute (last_triggered_at guard)

Feature-flagged: only runs when SCHEDULER_ENABLED=true (config.yaml).
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime

from app.config import settings
from app.database import SessionLocal
from app.models import ScheduledMeeting

log = logging.getLogger(__name__)

# Short day name → abbreviation used in `days` field
_DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _normalize_time(raw: str) -> str:
    """Normalise a time string to HH:MM (strip seconds, whitespace).

    Handles: "09:11", "09:11:00", " 9:05 ", "14:30:59"
    """
    t = raw.strip()
    # Browser <input type="time"> may send HH:MM:SS — keep only HH:MM
    parts = t.split(":")
    if len(parts) >= 2:
        return f"{int(parts[0]):02d}:{int(parts[1]):02d}"
    return t  # fallback — return as-is


def _is_due(schedule: ScheduledMeeting, now: datetime) -> bool:
    """Return True if this schedule should fire right now."""
    # Check day
    today = _DAY_NAMES[now.weekday()]   # 0=Mon … 6=Sun
    if schedule.days.strip().lower() != "daily":
        allowed = {d.strip() for d in schedule.days.split(",")}
        if today not in allowed:
            log.info(
                "[scheduler] '%s' skipped — today is %s, allowed: %s",
                schedule.label, today, allowed,
            )
            return False

    # Check time (HH:MM match) — normalise stored value to strip seconds
    schedule_time = _normalize_time(schedule.join_time)
    current_time = now.strftime("%H:%M")
    if current_time != schedule_time:
        log.info(
            "[scheduler] '%s' skipped — current %s ≠ scheduled %s",
            schedule.label, current_time, schedule_time,
        )
        return False

    # Guard: don't fire twice in the same minute
    if schedule.last_triggered_at:
        delta = now - schedule.last_triggered_at
        if delta.total_seconds() < 60:
            log.info(
                "[scheduler] '%s' skipped — already triggered %ds ago",
                schedule.label, int(delta.total_seconds()),
            )
            return False

    return True


async def _tick() -> None:
    """Check all enabled schedules and launch bots for any that are due."""
    now = datetime.now()
    from sqlalchemy import select

    async with SessionLocal() as db:
        result = await db.execute(
            select(ScheduledMeeting).where(ScheduledMeeting.enabled == True)
        )
        schedules = result.scalars().all()

    if not schedules:
        log.info("[scheduler] tick at %s — no enabled schedules", now.strftime("%H:%M"))
        return

    log.info(
        "[scheduler] tick at %s — checking %d enabled schedule(s)",
        now.strftime("%H:%M"), len(schedules),
    )

    for schedule in schedules:
        if not _is_due(schedule, now):
            continue

        log.info(
            "[scheduler] Triggering '%s' (meeting=%s) at %s",
            schedule.label, schedule.meeting_id, now.strftime("%H:%M"),
        )

        try:
            from app.bot import manager
            from app.config import settings as app_settings
            from app.database import SessionLocal as _SessionLocal

            # Apply per-schedule voice before launching
            if hasattr(schedule, 'voice') and schedule.voice:
                app_settings.kyutai_voice = schedule.voice
                log.info("[scheduler] Using voice '%s' for '%s'", schedule.voice, schedule.label)

            async with _SessionLocal() as db:
                meeting_db_id = await manager.launch_bot(
                    meeting_id=schedule.meeting_id,
                    passcode=schedule.passcode or "",
                    bot_name=schedule.bot_name,
                    host_key=schedule.host_key,
                    db=db,
                    platform=schedule.platform,
                )

            # Update last_triggered_at
            async with _SessionLocal() as db:
                s = await db.get(ScheduledMeeting, schedule.id)
                if s:
                    s.last_triggered_at = now
                    await db.commit()

            log.info(
                "[scheduler] Bot launched for '%s' → meeting DB id %d",
                schedule.label, meeting_db_id,
            )
        except Exception as exc:
            log.error(
                "[scheduler] Failed to launch bot for '%s': %s",
                schedule.label, exc, exc_info=True,
            )


async def run_scheduler() -> None:
    """
    Background loop: wake every 30 s, fire _tick() on the minute boundary.
    Runs for the lifetime of the application when SCHEDULER_ENABLED=true.
    """
    log.info("[scheduler] started — checking schedules every minute")
    last_minute: str = ""

    try:
        while True:
            await asyncio.sleep(30)
            current_minute = datetime.now().strftime("%H:%M")
            if current_minute != last_minute:
                last_minute = current_minute
                try:
                    await _tick()
                except Exception as exc:
                    log.error("[scheduler] tick error: %s", exc, exc_info=True)
    except asyncio.CancelledError:
        log.info("[scheduler] stopped")
