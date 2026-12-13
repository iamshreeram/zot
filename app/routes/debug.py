"""
debug.py — Debug/diagnostic API endpoints.

Only active when FEATURE_DEBUG=true in .env.
Registered conditionally in main.py.
"""

import asyncio

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from app.bot.manager import get_bot_session
from app.bot.adapters.playwright_browser import PlaywrightPage

router = APIRouter(prefix="/api/debug", tags=["debug"])


def _get_page(meeting_db_id: int):
    """Validate session exists and return the Playwright page."""
    session = get_bot_session(meeting_db_id)
    if not session or not session.page:
        raise HTTPException(status_code=404, detail="No active session")
    if not isinstance(session.page, PlaywrightPage):
        raise HTTPException(status_code=400, detail="Playwright only")
    return session.page.page


@router.get("/{meeting_db_id}/buttons")
async def debug_buttons(meeting_db_id: int):
    """Dump all buttons in the Zoom page."""
    p = _get_page(meeting_db_id)
    buttons = await p.evaluate("""
        () => {
            const out = [];
            document.querySelectorAll('button').forEach(btn => {
                out.push({
                    text: (btn.textContent || '').trim().slice(0, 80),
                    aria: btn.getAttribute('aria-label') || '',
                    cls: (typeof btn.className === 'string' ? btn.className : '').slice(0, 120),
                    id: btn.id || '',
                    visible: btn.offsetParent !== null,
                });
            });
            return out;
        }
    """)
    return JSONResponse({"button_count": len(buttons), "buttons": buttons})


@router.get("/{meeting_db_id}/inspect")
async def debug_inspect(meeting_db_id: int):
    """Live DOM dump for diagnosing speaker detection."""
    p = _get_page(meeting_db_id)
    speaker = await p.evaluate("() => window.__zbotSpeaker || null")
    roster = await p.evaluate("() => window.__zbotRoster || []")
    pmap = await p.evaluate("() => window.__zbotParticipantMap || {}")
    participants = await p.evaluate("""
        () => {
            const out = [];
            const rows = document.querySelectorAll(
                '[class*="participants-item"], [class*="participant-item"], '
                + '[class*="ParticipantsList"] li, [class*="participants-list"] li'
            );
            rows.forEach(r => {
                out.push({
                    cls: (typeof r.className === 'string' ? r.className : '').slice(0, 120),
                    txt: (r.innerText || '').trim().slice(0, 60),
                    aria: r.getAttribute('aria-label') || '',
                    html: (r.innerHTML || '').slice(0, 300),
                });
            });
            return out;
        }
    """)
    speaking_hints = await p.evaluate("""
        () => {
            const out = [];
            document.querySelectorAll('*').forEach(el => {
                const cls = (typeof el.className === 'string' ? el.className : '');
                const aria = el.getAttribute && (el.getAttribute('aria-label') || '');
                if (/speak|talking|audio-active|is-speaking|voice-active/i.test(cls + ' ' + aria)) {
                    out.push({ tag: el.tagName, cls: cls.slice(0,100), aria: (aria||'').slice(0,60) });
                }
            });
            return out.slice(0, 30);
        }
    """)
    return JSONResponse({
        "zbot_speaker": speaker,
        "zbot_roster": roster,
        "zbot_participant_map": pmap,
        "participants_panel": participants,
        "speaking_hints": speaking_hints,
    })
