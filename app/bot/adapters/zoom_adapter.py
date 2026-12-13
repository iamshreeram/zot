"""
zoom_adapter.py — Zoom Web Client meeting platform adapter.

Handles all Zoom-specific DOM interactions: join flow, leave flow,
speaker tracking, chat, captions, and participant roster.
Uses shared Playwright browser utilities from playwright_browser.py.
"""

from __future__ import annotations

import asyncio
import logging
import re

from playwright.async_api import Page

from app.bot.adapters.base import BotPage, MeetingPlatformAdapter
from app.bot.adapters import zoom_leave
from app.bot.adapters.playwright_browser import (
    PlaywrightPage,
    force_leave_via_js,
    inject_audio as _inject_audio,
    launch_browser,
    set_track_enabled,
    take_screenshot as _take_screenshot,
    teardown,
)
from app.bot.adapters.zoom_js import (
    CHAT_OBSERVER_JS as _ZOOM_CHAT_OBSERVER_JS,
    CHAT_SEND_JS as _ZOOM_CHAT_SEND_JS,
    SPEAKER_TRACKER_JS as _ZOOM_SPEAKER_TRACKER_JS,
)
from app.config import settings

log = logging.getLogger(__name__)

# Chat message-input selector (shared by open_chat_panel + send_chat_message so
# the "is the panel already open?" check and the actual send use the SAME target).
_CHAT_INPUT_SEL = (
    "[contenteditable='true'][aria-label*='message' i], "
    "[contenteditable='true'][aria-placeholder*='message' i], "
    "[contenteditable='true'][aria-placeholder*='type' i], "
    "[contenteditable='true'][aria-placeholder*='chat' i], "
    "[contenteditable='true'][role='textbox'], "
    "div.chat-rtf-box__editor [contenteditable='true'], "
    "textarea[aria-label*='chat' i], textarea[aria-label*='message' i]"
)


class ZoomAdapter(MeetingPlatformAdapter):
    """Meeting platform adapter for Zoom Web Client."""

    name = "zoom"
    platform = "zoom"

    # ── Core lifecycle ──────────────────────────────────────────────

    async def join(
        self, meeting_id: str, passcode: str | None,
        bot_name: str, host_key: str | None = None,
        meeting_db_id: int = 0,
    ) -> PlaywrightPage:
        clean_id = meeting_id.replace(" ", "").replace("-", "")
        join_url = f"https://app.zoom.us/wc/{clean_id}/join"

        log.info("[%s] Launching browser for meeting %s", self.name, clean_id)
        pw_page = await launch_browser(tts_enabled=settings.tts_enabled)

        # Inject WebRTC audio recorder BEFORE navigation so it patches
        # RTCPeerConnection before Zoom creates any peer connections.
        # ONLY when transcription_source == "audio" — in captions mode we rely
        # solely on Zoom's DOM captions, so we skip the recorder entirely to
        # avoid running Whisper (which hallucinates on the WebRTC audio tap).
        if meeting_db_id and settings.transcription_source == "audio":
            try:
                from app.bot.webrtc_audio import get_recorder_js
                init_js = get_recorder_js(meeting_db_id)
                await pw_page.page.context.add_init_script(init_js)
                log.info("[%s] WebRTC audio recorder init-script installed (meeting %d)",
                         self.name, meeting_db_id)
            except Exception as _e:
                log.warning("[%s] WebRTC init-script failed: %s", self.name, _e)
        elif meeting_db_id:
            log.info("[%s] transcription_source=captions — WebRTC/Whisper recorder "
                     "NOT injected (captions-only)", self.name)

        log.info("[%s] Navigating to %s", self.name, join_url)
        await pw_page.page.goto(join_url, wait_until="domcontentloaded", timeout=30_000)
        await asyncio.sleep(3)

        await self._pre_join_flow(pw_page.page, bot_name, passcode)
        await self._stop_video_in_meeting(pw_page.page)
        await self._open_participants_panel(pw_page.page)
        await self._inject_speaker_tracker(pw_page.page, bot_name)
        await self._inject_participant_map(pw_page.page)

        if settings.transcription_source == "captions":
            # Retry CC enable — Zoom UI needs a few seconds to fully render
            # the footer toolbar before the More button is clickable.
            for _attempt in range(3):
                await asyncio.sleep(5)
                enabled = await self._enable_live_captions(pw_page.page)
                if enabled:
                    break
                log.warning("[%s] CC enable attempt %d/3 failed — retrying", self.name, _attempt + 1)

        if settings.tts_enabled and not getattr(self, "listen_only", False):
            await asyncio.sleep(2)
            await self._unmute_mic(pw_page.page)
            log.info("[%s] \U0001f399\ufe0f  Unmuted at join", self.name)
        elif getattr(self, "listen_only", False):
            # Listen-only / shadow mode: stay muted. Also click Mute to force the
            # UI state in case the web client joined with the mic hot.
            await asyncio.sleep(2)
            await self._mute_mic(pw_page.page)
            log.info("[%s] Listen-only \u2014 joined MUTED", self.name)

        if host_key:
            await self._claim_host(pw_page.page, host_key)

        return pw_page

    async def leave(self, page: BotPage) -> None:
        assert isinstance(page, PlaywrightPage)
        p = page.page

        # Attempt 1: JS-based leave (most reliable — bypasses toolbar visibility)
        left = await zoom_leave.leave_via_js(p, self.name)

        if not left:
            # Attempt 2: hover toolbar + Playwright selectors
            log.info("[%s] JS leave failed — trying toolbar click", self.name)
            await zoom_leave.reveal_toolbar(p, self.name)
            await asyncio.sleep(0.5)
            left = await zoom_leave.click_leave_button(p, self.name)

        if not left:
            # Attempt 3: keyboard shortcut (Alt+Q opens leave dialog on Zoom)
            log.info("[%s] Retrying leave — keyboard shortcut Alt+Q", self.name)
            try:
                await p.keyboard.press("Alt+q")
                await asyncio.sleep(1.5)
                left = await zoom_leave.click_leave_confirm(p, self.name)
            except Exception as exc:
                log.debug("[%s] Alt+Q shortcut failed: %s", self.name, exc)

        if not left:
            # Attempt 4: brute-force close all WebRTC + fire beforeunload
            log.warning("[%s] All UI leave attempts failed — force-closing", self.name)
            await force_leave_via_js(p)

        # Give Zoom a moment to send its leave beacon to the server
        departed = await zoom_leave.wait_for_leave(p, self.name, timeout_s=5.0)
        if not departed:
            log.info("[%s] Zoom didn't redirect — will close with beforeunload", self.name)

        # THE KEY: close page with run_before_unload=True so Zoom's
        # beforeunload handler fires and sends the leave beacon to the server
        await teardown(page, run_before_unload=True)

    async def is_meeting_ended(self, page: BotPage) -> bool:
        assert isinstance(page, PlaywrightPage)
        try:
            url = page.page.url
            if "zoom.us" in url and "/wc/" not in url:
                log.info("[%s] Meeting ended: URL left /wc/", self.name)
                return True
            return await page.page.evaluate("""
                () => {
                    const t = (document.body?.innerText || '').toLowerCase();
                    return [
                        'this meeting has been ended by the host',
                        'the meeting has been ended',
                        'meeting is over',
                        'you have been removed from the meeting',
                        'this meeting has ended',
                    ].some(s => t.includes(s));
                }
            """)
        except Exception:
            return True

    async def get_active_speaker(self, page: BotPage) -> str | None:
        assert isinstance(page, PlaywrightPage)
        try:
            name = await page.page.evaluate("""
                () => {
                    const raw = window.__zbotSpeaker || null;
                    if (!raw) return null;
                    const map = window.__zbotParticipantMap || {};
                    return map[raw] || map[raw.toUpperCase()] || raw;
                }
            """)
            if name:
                return name
            return await page.page.evaluate("""
                () => {
                    const map = window.__zbotParticipantMap || {};
                    const resolve = (r) => r ? (map[r] || map[r.toUpperCase()] || r) : null;
                    const f = document.querySelector('.speaker-bar-container__video-frame--active');
                    if (f) {
                        const el = f.querySelector('.video-avatar__avatar-name, .video-avatar__avatar-footer span');
                        const n = el?.innerText?.trim();
                        if (n) return resolve(n);
                    }
                    const a = document.querySelector('[aria-label$=" is speaking"]');
                    if (a) {
                        const r = (a.getAttribute('aria-label')||'').replace(/ is speaking$/i,'').trim();
                        if (r) return resolve(r);
                    }
                    return null;
                }
            """)
        except Exception:
            return None

    # ── Chat ────────────────────────────────────────────────────────

    async def open_chat_panel(self, page: BotPage) -> bool:
        assert isinstance(page, PlaywrightPage)
        # IDEMPOTENCY GUARD: the Zoom "Chat" button is a TOGGLE. If the panel is
        # already open, clicking it again CLOSES it (which made every chat send
        # after the first fail with "no chat input found"). So if a chat input is
        # already visible, the panel is open — return without toggling.
        try:
            if await page.page.locator(_CHAT_INPUT_SEL).first.is_visible(timeout=800):
                return True
        except Exception:
            pass  # not open (or check failed) — fall through and open it
        try:
            btn = page.page.locator(
                "button[aria-label='Chat'], "
                "button[aria-label*='chat' i], "
                "button:has-text('Chat'), #chat-button"
            ).first
            await btn.wait_for(state="visible", timeout=6_000)
            await btn.scroll_into_view_if_needed(timeout=2_000)
            try:
                await btn.click(timeout=5_000)
            except Exception:
                # Zoom sometimes resolves the button but refuses a Playwright
                # click because the footer is partially outside the viewport.
                # If the element is visible enough for JS, click it directly.
                handle = await btn.element_handle()
                if not handle:
                    raise
                await page.page.evaluate("el => el.click()", handle)
            await asyncio.sleep(1)
            log.info("[%s] Chat panel opened", self.name)
            return True
        except Exception as exc:
            log.warning("[%s] Could not open chat panel: %s", self.name, exc)
            return False

    async def send_chat_message(self, page: BotPage, text: str) -> bool:
        assert isinstance(page, PlaywrightPage)
        # 1) Playwright path with a SHORT timeout (Zoom's chat DOM drifts; don't
        #    hang 30s on a stale selector).
        try:
            if not await self.open_chat_panel(page):
                pass  # keep going; the JS fallback may still find the box
            chat_input = page.page.locator(_CHAT_INPUT_SEL).first
            await chat_input.wait_for(state="visible", timeout=5_000)
            await chat_input.click(timeout=5_000)
            await chat_input.fill(text, timeout=5_000)
            await asyncio.sleep(0.15)
            await page.page.keyboard.press("Enter")
            log.info("[%s] \U0001f4ac Chat sent (playwright): %s", self.name, text[:60])
            return True
        except Exception as exc:
            log.warning("[%s] chat send (playwright) failed: %s \u2014 trying JS fallback", self.name, str(exc)[:120])

        # 2) JS fallback: resilient to selector drift — find the chat editor in the
        #    DOM, set its text, and dispatch input + Enter events directly.
        try:
            ok = await page.page.evaluate(_ZOOM_CHAT_SEND_JS, text)
            if ok:
                log.info("[%s] \U0001f4ac Chat sent (js fallback): %s", self.name, text[:60])
                return True
            log.warning("[%s] chat send: no chat input found (js fallback)", self.name)
        except Exception as exc:
            log.warning("[%s] chat send js fallback failed: %s", self.name, str(exc)[:120])
        return False

    async def get_chat_messages(self, page: BotPage) -> list[dict]:
        assert isinstance(page, PlaywrightPage)
        messages: list[dict] = []
        try:
            items = page.page.locator(
                ".chat-message__text-box, .chat-item__content, "
                "[class*='chat-message'], [class*='chat-item'], "
                "[class*='chatItem'], [class*='message-item']"
            )
            count = await items.count()
            for i in range(count):
                item = items.nth(i)
                sender = ""
                try:
                    s = item.locator("[class*='sender'], [class*='author'], .chat-message__name").first
                    sender = (await s.inner_text()).strip()
                except Exception:
                    pass
                text = ""
                try:
                    t = item.locator("[class*='text'], [class*='body'], .chat-message__text").first
                    text = (await t.inner_text()).strip()
                except Exception:
                    pass
                # Strip Zoom UI chrome appended to message text:
                # "message text 💬 Sender to Everyone02:52 PM 💬 to 💬 Everyone..."
                # Everything after the first "to Everyone" or timestamp pattern is junk.
                if text:
                    import re as _re
                    text = _re.split(r'\s*to\s+Everyone|\s*\d{1,2}:\d{2}\s*(?:AM|PM)', text, flags=_re.IGNORECASE)[0].strip()
                if text:
                    messages.append({"sender": sender or "Unknown", "text": text})
        except Exception as exc:
            log.debug("[%s] get_chat_messages error: %s", self.name, exc)
        return messages

    async def start_chat_observer(self, page: BotPage, bot_name_lower: str) -> None:
        assert isinstance(page, PlaywrightPage)
        try:
            await page.page.evaluate(_ZOOM_CHAT_OBSERVER_JS, bot_name_lower)
            log.info("[%s] Chat observer injected (bot_name=%s)", self.name, bot_name_lower)
        except Exception as exc:
            log.warning("[%s] Chat observer injection failed: %s", self.name, exc)

    # ── Audio / TTS ───────────────────────────────────────────────

    async def inject_audio(self, page: BotPage, base64_wav: str) -> float:
        assert isinstance(page, PlaywrightPage)
        return await _inject_audio(page, base64_wav)

    async def unmute_mic(self, page: BotPage) -> None:
        assert isinstance(page, PlaywrightPage)
        await set_track_enabled(page, enabled=True)
        clicked = await self._unmute_mic(page.page)
        log.info("[%s] unmute_mic: track enabled, zoom button clicked=%s", self.name, clicked)

    async def mute_mic(self, page: BotPage) -> None:
        assert isinstance(page, PlaywrightPage)
        await set_track_enabled(page, enabled=False)
        clicked = await self._mute_mic(page.page)
        log.info("[%s] mute_mic: track disabled, zoom button clicked=%s", self.name, clicked)

    # ── Participants ──────────────────────────────────────────────

    async def get_participant_roster(self, page: BotPage) -> list[str]:
        assert isinstance(page, PlaywrightPage)
        try:
            return await page.page.evaluate("() => window.__zbotRoster || []") or []
        except Exception:
            return []

    # ── Debugging ─────────────────────────────────────────────────

    async def take_screenshot(self, page: BotPage, path: str) -> None:
        assert isinstance(page, PlaywrightPage)
        await _take_screenshot(page, path)

    # ── Private: Zoom-specific join flow ─────────────────────────────

    async def _pre_join_flow(self, page: Page, bot_name: str, passcode: str | None) -> None:
        # 1. Stop video
        try:
            btn = page.get_by_role("button", name=re.compile(r"stop video", re.I))
            await btn.wait_for(state="visible", timeout=5_000)
            await btn.click()
            log.info("[%s] Video disabled (pre-join)", self.name)
            await asyncio.sleep(0.5)
        except Exception:
            log.debug("[%s] Stop Video not found (already off)", self.name)

        # 2. Dismiss camera modal
        try:
            btn = page.locator("text=Continue without camera")
            await btn.wait_for(state="visible", timeout=6_000)
            await btn.click()
            await asyncio.sleep(0.5)
        except Exception:
            pass

        # 2.5 Listen-only / shadow mode: mute the mic on the PREVIEW screen so the
        # bot joins already muted (never goes hot). Anchored regex so it matches
        # "Mute" / "Mute my audio" but never "Unmute".
        if getattr(self, "listen_only", False):
            try:
                btn = page.get_by_role("button", name=re.compile(r"^mute", re.I)).first
                await btn.wait_for(state="visible", timeout=5_000)
                await btn.click()
                log.info("[%s] Listen-only \u2014 muted mic on preview screen", self.name)
                await asyncio.sleep(0.3)
            except Exception:
                log.debug("[%s] Preview Mute not found (already muted?)", self.name)

        # 3. Fill name
        try:
            name_field = page.locator("#input-for-name")
            await name_field.wait_for(state="attached", timeout=10_000)
            await name_field.fill(bot_name)
            log.info("[%s] Filled bot name: %s", self.name, bot_name)
        except Exception as exc:
            log.error("[%s] Could not fill name: %s", self.name, exc)
        await asyncio.sleep(0.5)

        # 3.5 Passcode (pre-join)
        if passcode:
            await self._try_fill_passcode(page, passcode)

        # 4. Click Join
        try:
            await page.wait_for_function(
                "() => !document.querySelector('button.preview-join-button')?.classList.contains('disabled')",
                timeout=8_000,
            )
            log.info("[%s] Join button enabled, clicking", self.name)
        except Exception:
            pass
        try:
            await page.eval_on_selector("button.preview-join-button", "btn => btn.click()")
            log.info("[%s] Clicked Join", self.name)
        except Exception as exc:
            log.error("[%s] Could not click Join: %s", self.name, exc)

        await asyncio.sleep(3)
        if passcode:
            await self._try_fill_passcode(page, passcode)
        await asyncio.sleep(3)
        await self._dismiss_popups(page)
        log.info("[%s] Bot is now in the meeting", self.name)

    async def _try_fill_passcode(self, page: Page, passcode: str) -> bool:
        selectors = (
            "input#inputpasscode, input[type='password'], "
            "input[placeholder*='passcode' i], input[placeholder*='password' i]"
        )
        try:
            pwd = page.locator(selectors).first
            await pwd.wait_for(state="visible", timeout=4_000)
            await pwd.clear()
            await pwd.fill(passcode)
            await asyncio.sleep(0.3)
            await page.keyboard.press("Enter")
            log.info("[%s] Entered passcode", self.name)
            await asyncio.sleep(1)
            return True
        except Exception:
            return False

    async def _dismiss_popups(self, page: Page) -> None:
        try:
            ok = page.locator("button:has-text('OK')")
            await ok.wait_for(state="visible", timeout=5_000)
            await ok.click()
            log.info("[%s] Dismissed floating reactions popup", self.name)
        except Exception:
            pass
        for sel in ["button[aria-label='Close']", ".notification-item__close"]:
            try:
                btn = page.locator(sel).first
                if await btn.is_visible(timeout=500):
                    await btn.click()
            except Exception:
                continue

    async def _stop_video_in_meeting(self, page: Page) -> None:
        try:
            btn = page.get_by_role("button", name=re.compile(r"stop video", re.I))
            await btn.wait_for(state="visible", timeout=4_000)
            await btn.click()
            log.info("[%s] Video disabled in meeting", self.name)
        except Exception:
            pass

    # ── Private: panels & UI helpers ───────────────────────────────

    async def _open_participants_panel(self, page: Page) -> None:
        try:
            btn = page.locator(
                "button[aria-label='Participants'], "
                "button[aria-label*='participant'], "
                "button:has-text('Participants'), #participants-button"
            ).first
            await btn.click(timeout=5_000)
            await asyncio.sleep(0.8)
            log.info("[%s] Opened participants panel", self.name)
        except Exception as exc:
            log.debug("[%s] Could not open participants panel: %s", self.name, exc)

    async def _reveal_toolbar(self, page: Page) -> None:
        """Wake Zoom's auto-hiding footer toolbar by nudging the mouse.

        Zoom hides the mute/video toolbar after a few seconds of no pointer
        movement. When it's hidden the button isn't actionable, so a normal
        click waits (up to ~15-30s) for it to reappear. Moving the mouse makes
        it reappear immediately — giving us a fast AND reliable real click.
        """
        try:
            await page.mouse.move(640, 360)
            await page.mouse.move(640, 520)  # 2nd move ensures a mousemove event fires
        except Exception:
            pass

    async def _click_mic_button(self, page: Page, pattern: str) -> bool:
        """Reveal the toolbar and click the mic button matching ``pattern``.

        Reliability ladder (recording overlays intercept pointer events, and in
        headed mode the footer can be off-screen — 'Element is outside of the
        viewport' — so plain clicks fail):
          1. normal Playwright click (fast when visible & in-viewport)
          2. JS: find the button in the DOM, scroll it into view, and dispatch a
             full synthetic pointer+mouse event sequence (works off-screen and
             through overlays; React/Zoom responds to the bubbled events).
        Returns True as soon as one lands.
        """
        # The recording-consent modal blocks ALL clicks — clear it first.
        try:
            await self._dismiss_consent_raw(page)
        except Exception:
            pass
        await self._reveal_toolbar(page)
        # 1) normal click — quick path when the toolbar is visible & in-viewport
        try:
            btn = page.get_by_role("button", name=re.compile(pattern, re.I)).first
            await btn.wait_for(state="visible", timeout=1_500)
            await btn.click(timeout=2_500)
            return True
        except Exception as exc:
            log.info("[%s] normal click failed (%s) — trying JS dispatch", self.name, exc)
        # 2) JS DOM dispatch — viewport/overlay-proof
        try:
            ok = await page.evaluate(
                """(pattern) => {
                    const re = new RegExp(pattern, 'i');
                    const btns = Array.from(document.querySelectorAll('button'));
                    const btn = btns.find(b =>
                        re.test(b.getAttribute('aria-label') || '') ||
                        re.test((b.textContent || '').trim())
                    );
                    if (!btn) return false;
                    try { btn.scrollIntoView({block:'center', inline:'center'}); } catch(e) {}
                    const r = btn.getBoundingClientRect();
                    const opts = {bubbles:true, cancelable:true, view:window,
                                  clientX: r.left + r.width/2, clientY: r.top + r.height/2, button:0};
                    ['pointerover','pointerenter','pointerdown','mousedown',
                     'pointerup','mouseup','click'].forEach(t => {
                        try {
                            const Ev = t.startsWith('pointer') ? PointerEvent : MouseEvent;
                            btn.dispatchEvent(new Ev(t, opts));
                        } catch(e) {
                            btn.dispatchEvent(new MouseEvent(t, opts));
                        }
                    });
                    return true;
                }""",
                pattern,
            )
            if ok:
                return True
            log.warning("[%s] JS dispatch: no button matched %r", self.name, pattern)
        except Exception as exc:
            log.warning("[%s] JS dispatch failed for %r: %s", self.name, pattern, exc)
        return False

    async def _unmute_mic(self, page: Page) -> bool:
        """Click Zoom's Unmute button ('unmute my microphone'). Returns success."""
        return await self._click_mic_button(page, r"^\s*unmute")

    async def _mute_mic(self, page: Page) -> bool:
        """Click Zoom's Mute button ('mute my microphone'). Returns success."""
        return await self._click_mic_button(page, r"^\s*mute")

    async def is_muted(self, page: BotPage) -> bool | None:
        """Read Zoom's mic state from the DOM (visibility-independent).

        Zoom keeps exactly one of the mute/unmute buttons in the DOM. Returns
        True if the 'unmute' button exists (=> muted), False if 'mute' exists
        (=> unmuted), None if neither is found.
        """
        assert isinstance(page, PlaywrightPage)
        try:
            state = await page.page.evaluate(
                """() => {
                    const btns = Array.from(document.querySelectorAll('button'));
                    const has = (re) => btns.some(b => re.test(b.getAttribute('aria-label') || ''));
                    if (has(/^unmute/i)) return 'muted';
                    if (has(/^mute/i))   return 'unmuted';
                    return 'unknown';
                }"""
            )
            if state == "muted":
                return True
            if state == "unmuted":
                return False
        except Exception as exc:
            log.debug("[%s] is_muted check failed: %s", self.name, exc)
        return None

    async def ensure_unmuted(self, page: BotPage) -> bool:
        """Make sure Zoom's mic is ON (e.g. before speaking during a recording).

        Clicks Unmute only if currently muted. Returns True if unmuted (or was
        already). Fast no-op when already unmuted. Dismisses the recording
        consent modal first — it blocks ALL clicks (including the mute button).
        """
        assert isinstance(page, PlaywrightPage)
        await self.dismiss_recording_consent(page)
        muted = await self.is_muted(page)
        if muted is False:
            return True  # already unmuted
        clicked = await self._unmute_mic(page.page)
        log.info("[%s] ensure_unmuted: was_muted=%s clicked=%s", self.name, muted, clicked)
        return clicked

    async def dismiss_recording_consent(self, page: BotPage) -> bool:
        """Click 'Agree' on Zoom's 'This meeting is being recorded' modal.

        This modal appears whenever recording starts (or at join if already
        recording) and BLOCKS every other interaction — including the mute
        button — until dismissed. We click ONLY the exact 'Agree' button and
        never 'Leave Meeting'. Uses a viewport/overlay-proof JS dispatch.
        Returns True if an Agree button was clicked. Best-effort, never raises.
        """
        assert isinstance(page, PlaywrightPage)
        return await self._dismiss_consent_raw(page.page)

    async def _dismiss_consent_raw(self, page: Page) -> bool:
        """Raw-Page implementation of dismiss_recording_consent (see above)."""
        try:
            clicked = await page.evaluate(
                """() => {
                    const btns = Array.from(document.querySelectorAll('button'));
                    // Exact 'Agree' only — never 'Leave Meeting'.
                    const btn = btns.find(b => {
                        const t = (b.textContent || '').trim().toLowerCase();
                        return t === 'agree' || t === 'i agree' || t === 'continue' || t === 'got it';
                    });
                    if (!btn) return false;
                    try { btn.scrollIntoView({block:'center'}); } catch(e) {}
                    const r = btn.getBoundingClientRect();
                    const opts = {bubbles:true, cancelable:true, view:window,
                                  clientX: r.left + r.width/2, clientY: r.top + r.height/2, button:0};
                    ['pointerover','pointerenter','pointerdown','mousedown',
                     'pointerup','mouseup','click'].forEach(t => {
                        try {
                            const Ev = t.startsWith('pointer') ? PointerEvent : MouseEvent;
                            btn.dispatchEvent(new Ev(t, opts));
                        } catch(e) { btn.dispatchEvent(new MouseEvent(t, opts)); }
                    });
                    return true;
                }"""
            )
            if clicked:
                log.info("[%s] dismissed recording-consent modal (clicked Agree)", self.name)
            return bool(clicked)
        except Exception as exc:
            log.debug("[%s] dismiss_recording_consent failed: %s", self.name, exc)
            return False

    async def _claim_host(self, page: Page, host_key: str) -> None:
        log.info("[%s] Attempting to claim host", self.name)
        try:
            btn = page.locator("button:has-text('Claim Host'), [aria-label='Claim Host']").first
            await btn.wait_for(state="visible", timeout=8_000)
            await btn.click()
            await asyncio.sleep(1)
            inp = page.locator("input[aria-label='Host Key'], input[type='password']").first
            await inp.wait_for(state="visible", timeout=6_000)
            await inp.fill(host_key)
            await asyncio.sleep(0.3)
            confirm = page.locator("button:has-text('Claim Host'), button:has-text('OK')").last
            await confirm.click(timeout=4_000)
            log.info("[%s] Host key submitted", self.name)
        except Exception as exc:
            log.error("[%s] Failed to claim host: %s", self.name, exc)

    # ── Private: live captions ───────────────────────────────────

    async def _enable_live_captions(self, page: Page) -> bool:
        """Try to enable Zoom live captions. Returns True on success."""
        try:
            # Step 0: already showing — nothing to do.
            # Checks in priority order (most reliable first):
            # 1. live-transcription-subtitle__box present (CC on, Zoom Workplace)
            # 2. lt-subtitle-wrap has content (CC on, classic Zoom)
            # 3. 'Caption Language' text in DOM — appears once CC is enabled,
            #    persists even during silence (language selector stays in DOM)
            # 4. 'Hide Captions' button visible — CC overlay is active
            already = await page.evaluate("""() => {
                if (document.querySelector('.live-transcription-subtitle__box')) return true;
                const wrap = document.querySelector('.lt-subtitle-wrap');
                if (wrap && wrap.textContent.trim()) return true;
                // Caption Language text stays in DOM once CC is enabled
                for (const el of document.querySelectorAll('*')) {
                    const t = (el.textContent || '').trim();
                    if (t === 'Caption Language:' || t === 'Caption Language') return true;
                }
                // 'Hide Captions' button visible => captions already on
                for (const el of document.querySelectorAll('button,[role="button"]')) {
                    const t = (el.textContent || el.getAttribute('aria-label') || '').toLowerCase();
                    if (t.includes('hide captions') || t.includes('hide subtitle')) return true;
                }
                return false;
            }""")
            if already:
                log.info("[%s] Live captions already active", self.name)
                return True

            # Step 0b: close any open panels (chat/participants) so they don't
            # shift the layout and move the More button off its expected position.
            await page.evaluate("""() => {
                // Click the X on any visible slide-out panel
                for (const btn of document.querySelectorAll(
                    '[aria-label="Close"], [aria-label="close"], .chat-close, .panel-close'
                )) {
                    const r = btn.getBoundingClientRect();
                    if (r.width > 0) btn.click();
                }
            }""")
            await asyncio.sleep(0.5)

            # Step 0c: 'Show Captions' shortcut — visible when host already enabled CC
            show_rect = await page.evaluate("""() => {
                for (const btn of document.querySelectorAll('button, [role="button"]')) {
                    const txt = (btn.textContent || btn.getAttribute('aria-label') || '').toLowerCase();
                    if (txt.includes('show caption')) {
                        const r = btn.getBoundingClientRect();
                        if (r.width > 0) return {x: r.left + r.width/2, y: r.top + r.height/2};
                    }
                }
                return null;
            }""")
            if show_rect:
                log.info("[%s] Clicking 'Show Captions' at (%.0f, %.0f)",
                         self.name, show_rect["x"], show_rect["y"])
                await page.mouse.click(show_rect["x"], show_rect["y"])
                await asyncio.sleep(1)
                return True

            # Hover to reveal the auto-hiding toolbar.
            log.info("[%s] Hovering footer to reveal toolbar", self.name)
            vp = page.viewport_size or {"width": 1280, "height": 900}
            await page.mouse.move(vp["width"] // 2, vp["height"] - 20)
            await asyncio.sleep(1.5)

            # Dump every visible toolbar button so we know exactly what's there
            toolbar_btns = await page.evaluate("""
                () => Array.from(document.querySelectorAll('button,[role="button"]'))
                    .filter(el => el.getBoundingClientRect().width > 0)
                    .map(el => ({
                        txt: (el.textContent || '').trim().slice(0, 40),
                        lbl: el.getAttribute('aria-label') || ''
                    }))
            """)
            log.info("[%s] Toolbar buttons visible: %s", self.name, toolbar_btns)

            # Take a screenshot at join time so we can see what the UI looks like
            try:
                shot = f"/tmp/zbot_join_{int(asyncio.get_event_loop().time())}.png"
                await page.screenshot(path=shot)
                log.info("[%s] Join screenshot: %s", self.name, shot)
            except Exception:
                pass

            # Dismiss any stray dialog that may be covering the toolbar
            # (e.g. Zoom AI opens a "Request access" dialog on first click)
            try:
                await page.locator("button:has-text('Not now')").first.click(timeout=1_500)
                log.info("[%s] Dismissed stray dialog", self.name)
                await asyncio.sleep(0.5)
            except Exception:
                pass

            # ── Click the More (...) toolbar button ──────────────────────────
            # Zoom's footer is fixed-position and sometimes outside Playwright's
            # scroll viewport, so we use a JS click which ignores that check.
            log.info("[%s] Clicking More button via JS", self.name)
            js_clicked = await page.evaluate("""
                () => {
                    for (const el of document.querySelectorAll('button')) {
                        const txt = (el.textContent || '').trim();
                        const lbl = el.getAttribute('aria-label') || '';
                        // Match the main footer More button, not the audio/video sub-buttons
                        if ((txt === 'More' || lbl.toLowerCase() === 'more') &&
                            !lbl.toLowerCase().includes('audio') &&
                            !lbl.toLowerCase().includes('video')) {
                            el.click();
                            return el.className;
                        }
                    }
                    return null;
                }
            """)
            if not js_clicked:
                log.warning("[%s] More button not found in DOM", self.name)
                return False
            log.info("[%s] More button JS-clicked (class=%s)", self.name, js_clicked)

            # Wait for the popup menu to render
            await asyncio.sleep(1.5)

            # ── Click 'Captions' by text — most reliable after menu is open ──
            # Confirmed visible in screenshot: CC icon + 'Captions' label at top of More menu.
            caption_clicked = False
            for label in ("Captions", "CC", "Live Transcription", "Transcription"):
                try:
                    btn = page.get_by_text(label, exact=True).first
                    await btn.wait_for(state="visible", timeout=2_000)
                    await btn.click(force=True)
                    log.info("[%s] Clicked '%s' in More menu", self.name, label)
                    caption_clicked = True
                    break
                except Exception:
                    pass

            if not caption_clicked:
                # Fallback: aria-label scan across everything visible
                found = await page.evaluate("""
                    () => {
                        const kw = ['captions', 'live transcription', 'transcription'];
                        for (const el of document.querySelectorAll('*')) {
                            const txt = (el.textContent || '').trim().toLowerCase();
                            const lbl = (el.getAttribute('aria-label') || '').toLowerCase();
                            const r = el.getBoundingClientRect();
                            if (r.width > 0 && kw.some(k => txt === k || lbl.includes(k))) {
                                el.click();
                                return txt || lbl;
                            }
                        }
                        return null;
                    }
                """)
                if found:
                    log.info("[%s] Clicked caption element via fallback scan: '%s'", self.name, found)
                    caption_clicked = True
                else:
                    log.warning("[%s] 'Captions' not found in More menu after JS click", self.name)
                    try:
                        shot = f"/tmp/zbot_cc_fail_{int(asyncio.get_event_loop().time())}.png"
                        await page.screenshot(path=shot)
                        log.warning("[%s] Screenshot: %s", self.name, shot)
                    except Exception:
                        pass
                    return False

            # Wait for any sub-dialog that appears after clicking Captions
            # (Zoom Workplace shows "Captions and Translation" panel with "Show Captions" button)
            await asyncio.sleep(2.0)
            try:
                shot3 = f"/tmp/zbot_captions_dialog_{int(asyncio.get_event_loop().time())}.png"
                await page.screenshot(path=shot3)
                log.info("[%s] Post-captions-click screenshot: %s", self.name, shot3)
            except Exception:
                pass

            # Click the follow-up confirmation button if present.
            # "Show Captions" is the label in the Zoom Workplace "Captions and Translation" panel.
            for follow_label in ("Show Captions", "Show Subtitles", "Enable", "Start", "Turn On", "OK", "Allow", "Continue"):
                try:
                    follow_btn = page.get_by_text(follow_label, exact=True).first
                    await follow_btn.wait_for(state="visible", timeout=1_500)
                    await follow_btn.click(force=True)
                    log.info("[%s] Clicked follow-up button: '%s'", self.name, follow_label)
                    # Zoom then pops the "Set the caption language for this meeting"
                    # dialog whose **Save** button is what ACTUALLY enables CC.
                    # Click it explicitly (default language English is fine).
                    # Without this, CC never turns on and no captions render.
                    await asyncio.sleep(1.0)
                    try:
                        save_btn = page.get_by_role(
                            "button", name=re.compile(r"^\s*save\s*$", re.I)
                        ).first
                        await save_btn.wait_for(state="visible", timeout=3_000)
                        await save_btn.click()
                        log.info("[%s] Clicked 'Save' on caption-language dialog — CC enabling", self.name)
                        await asyncio.sleep(1.0)
                    except Exception:
                        log.debug("[%s] no caption-language Save dialog (already enabled?)", self.name)
                    dismissed = await page.evaluate("""
                        () => {
                            // Prefer committing the caption-language dialog via Save.
                            for (const btn of document.querySelectorAll(
                                '.ReactModal__Content button, [role="dialog"] button'
                            )) {
                                const t = (btn.textContent || '').trim().toLowerCase();
                                if (t === 'save') { btn.click(); return 'btn:save'; }
                            }
                            // Otherwise close/confirm a consent/privacy modal.
                            for (const btn of document.querySelectorAll(
                                '.ReactModal__Content button, [role="dialog"] button'
                            )) {
                                const t = (btn.textContent || '').trim().toLowerCase();
                                if (!t || ['ok','close','got it','dismiss','continue','allow','accept'].includes(t)) {
                                    btn.click();
                                    return 'btn:' + t;
                                }
                            }
                            // Fall back: click the overlay background to dismiss it,
                            // but ONLY when no dialog with a Save button is open (so
                            // we never cancel the caption-language dialog).
                            const hasSave = Array.from(document.querySelectorAll(
                                '.ReactModal__Content button, [role="dialog"] button'
                            )).some(b => (b.textContent||'').trim().toLowerCase() === 'save');
                            const overlay = document.querySelector('.ReactModal__Overlay');
                            if (overlay && !hasSave) { overlay.click(); return 'overlay'; }
                            return null;
                        }
                    """)
                    if dismissed:
                        log.info("[%s] Dismissed post-CC modal: %s", self.name, dismissed)
                    await asyncio.sleep(0.5)
                    # Screenshot to confirm CC state after dismiss
                    try:
                        shot4 = f"/tmp/zbot_cc_after_{int(asyncio.get_event_loop().time())}.png"
                        await page.screenshot(path=shot4)
                        log.info("[%s] Post-CC-dismiss screenshot: %s", self.name, shot4)
                    except Exception:
                        pass
                    return True
                except Exception:
                    pass

            # No follow-up dialog — clicking Captions was enough
            log.info("[%s] Captions clicked, no follow-up dialog — assuming active", self.name)
            return True

        except Exception as exc:
            log.warning("[%s] Could not enable live captions: %s", self.name, exc)
            return False

    async def _click_toolbar_btn_by_text(self, page: "Page", labels: list[str]) -> bool:
        """Click a visible toolbar button matching any of the given label strings."""
        clicked = await page.evaluate(f"""() => {{
            const labels = {labels};
            for (const el of document.querySelectorAll('button,[role="button"]')) {{
                const txt = (el.textContent || el.getAttribute('aria-label') || '').toLowerCase().trim();
                if (labels.some(l => txt.includes(l))) {{
                    const r = el.getBoundingClientRect();
                    if (r.width > 0) {{ el.click(); return txt; }}
                }}
            }}
            return null;
        }}""")
        if clicked:
            log.info("[%s] Clicked toolbar button: '%s'", self.name, clicked)
        return bool(clicked)

    async def _click_popup_caption_item(self, page: "Page") -> bool:
        """
        After a popup/menu is open, find and click any caption/transcription item.
        Handles Zoom Workplace popup structures: dialog, menu, list, popup divs.
        """
        KEYWORDS = ["live transcription", "captions", "live caption", "transcription", "caption"]
        # Broad selector covering all Zoom popup variants
        POPUP_SEL = '[role="menuitem"],[role="listitem"],[role="option"],[role="dialog"] button,[class*="popup"] li,[class*="popup"] button,[class*="menu"] li,[class*="menu"] button,[class*="more"] button,[class*="dropdown"] li,[class*="dropdown"] button'
        clicked = await page.evaluate(f"""() => {{
            const keywords = {KEYWORDS};
            const sels = {repr(POPUP_SEL)};
            for (const el of document.querySelectorAll(sels)) {{
                const label = (el.textContent || el.getAttribute('aria-label') || '').toLowerCase().trim();
                if (keywords.some(k => label.includes(k)) && label.length < 80) {{
                    el.click();
                    return label;
                }}
            }}
            return null;
        }}""")
        if clicked:
            log.info("[%s] Clicked caption popup item: '%s'", self.name, clicked)
        return bool(clicked)

    # ── Private: speaker tracking JS ───────────────────────────────

    async def _inject_speaker_tracker(self, page: Page, bot_name: str) -> None:
        """Inject MutationObserver for Zoom speaker detection."""
        try:
            await page.evaluate(_ZOOM_SPEAKER_TRACKER_JS.replace("__BOT_NAME__", repr(bot_name)))
            log.info("[%s] Speaker tracker injected", self.name)
        except Exception as exc:
            log.warning("[%s] Speaker tracker injection failed: %s", self.name, exc)

    async def _inject_participant_map(self, page: Page) -> None:
        from app.bot.caption import _PARTICIPANT_OBSERVER_JS
        try:
            await page.evaluate(_PARTICIPANT_OBSERVER_JS)
            log.info("[%s] Participant map observer injected", self.name)
        except Exception as exc:
            log.warning("[%s] Participant map observer failed: %s", self.name, exc)

