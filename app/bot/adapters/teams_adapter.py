"""
teams_adapter.py — Microsoft Teams meeting platform adapter.

Handles all Teams-specific DOM interactions: join flow, leave flow,
speaker tracking, chat, and captions.
Uses shared Playwright browser utilities from playwright_browser.py.

Teams Web Client: https://teams.microsoft.com
Join URL format:  https://teams.microsoft.com/l/meetup-join/<encoded-path>
"""

from __future__ import annotations

import asyncio
import logging

from playwright.async_api import Page

from app.bot.adapters.base import BotPage, MeetingPlatformAdapter
from app.bot.adapters.playwright_browser import (
    PlaywrightPage,
    force_leave_via_js,
    inject_audio as _inject_audio,
    launch_browser,
    set_track_enabled,
    take_screenshot as _take_screenshot,
    teardown,
)
from app.config import settings

log = logging.getLogger(__name__)


class TeamsAdapter(MeetingPlatformAdapter):
    """Meeting platform adapter for Microsoft Teams Web Client."""

    name = "teams"
    platform = "teams"

    # ── Core lifecycle ──────────────────────────────────────────────

    async def join(
        self, meeting_id: str, passcode: str | None,
        bot_name: str, host_key: str | None = None,
    ) -> PlaywrightPage:
        """Join a Teams meeting via the web client.

        ``meeting_id`` should be a full Teams meeting URL or a meeting ID.
        If it looks like a raw ID, we construct the join URL.
        """
        join_url = self._build_join_url(meeting_id)
        log.info("[%s] Launching browser for Teams meeting", self.name)
        pw_page = await launch_browser(tts_enabled=settings.tts_enabled)

        log.info("[%s] Navigating to %s", self.name, join_url)
        await pw_page.page.goto(join_url, wait_until="domcontentloaded", timeout=30_000)
        await asyncio.sleep(3)

        # Dismiss startup popup before the "Continue on this browser" link renders
        await self._dismiss_startup_popup(pw_page.page, wait_for_popup=5)

        # Click "Continue on this browser" on the Teams launcher page
        await self._click_continue_in_browser(pw_page.page)

        # Dismiss any further popup after the continue-in-browser step
        await self._dismiss_startup_popup(pw_page.page, wait_for_popup=3)

        # Fill bot name on the pre-join screen
        await self._fill_name(pw_page.page, bot_name)

        # Disable camera + mic BEFORE clicking Join
        await self._disable_camera_and_mic(pw_page.page)

        # Click Join and wait for call controls toolbar
        await self._click_join_and_wait(pw_page.page)

        # Start background tasks immediately after join — these run concurrently
        # with the rest of the setup and throughout the session.
        # FIX 1: popup dismissal is background-only (no blocking synchronous calls)
        asyncio.create_task(
            self._popup_dismissal_loop(pw_page.page),
            name="teams-popup-dismissal",
        )

        # Inject speaker tracker
        await self._inject_speaker_tracker(pw_page.page, bot_name)

        # FIX 2: captions are enabled and verified as a background task so join()
        # returns quickly (like Zoom does).  The caption observer is already
        # injected before join() returns (FIX 4 below), so even if captions are
        # slow to appear in the DOM the observer will catch them whenever they do.
        asyncio.create_task(
            self._enable_live_captions(pw_page.page),
            name="teams-enable-captions",
        )

        # FIX 4: inject the caption observer NOW, before join() returns.
        # manager.py will also call CaptionTranscriber.start() which re-injects it,
        # but injecting early ensures we don't miss captions that appear in the
        # window between join() returning and manager.py setting up the transcriber.
        await self._inject_early_caption_observer(pw_page.page)

        if settings.tts_enabled and not getattr(self, "listen_only", False):
            await asyncio.sleep(2)
            await self._unmute_mic_ui(pw_page.page)
            log.info("[%s] \U0001f399\ufe0f  Unmuted at join", self.name)
        elif getattr(self, "listen_only", False):
            # Listen-only / shadow mode: stay muted; force Mute UI state.
            await asyncio.sleep(2)
            await self._mute_mic_ui(pw_page.page)
            log.info("[%s] Listen-only \u2014 joined MUTED", self.name)

        return pw_page

    async def leave(self, page: BotPage) -> None:
        assert isinstance(page, PlaywrightPage)
        left = await self._click_leave_button(page.page)
        if not left:
            await force_leave_via_js(page.page)
        await asyncio.sleep(2)
        await teardown(page)

    async def is_meeting_ended(self, page: BotPage) -> bool:
        assert isinstance(page, PlaywrightPage)
        try:
            url = page.page.url
            # Teams meeting URLs come in two formats:
            #   Legacy: https://teams.microsoft.com/l/meetup-join/...
            #   Modern: https://teams.microsoft.com/meet/<id>?p=...
            #   Teams 2.0 (v2): https://teams.microsoft.com/v2/...
            #   New Teams client: https://teams.microsoft.com/_#/calv2/...
            #
            # We only fire the URL-based ended check if:
            #  1. We are on a teams domain AND
            #  2. The URL has clearly landed on a non-meeting page (e.g. /home, /calendar)
            # We deliberately do NOT trigger on intermediate redirects during join
            # (e.g. /dl/launcher, /auth, blank pages) because those are transient.
            ENDED_URL_PATHS = ("/home", "/calendar", "/chat", "/files", "/teams", "/activity")
            _is_meeting_url = (
                "/meetup-join" in url
                or "/meet/" in url
                or "teams.microsoft.com/v2/" in url
                or "/_#/calv2/" in url
                or "/calv2/" in url
                or "/l/meetup" in url
            )
            _is_known_exit_url = any(
                url.rstrip("/").endswith(p) or f"{p}/" in url
                for p in ENDED_URL_PATHS
            )
            if "teams.microsoft.com" in url and not _is_meeting_url and _is_known_exit_url:
                log.debug("[%s] URL looks like a post-meeting redirect: %s", self.name, url)
                return True

            return await page.page.evaluate("""
                () => {
                    const t = (document.body?.innerText || '').toLowerCase();
                    return [
                        'the meeting has ended',
                        'you left the meeting',
                        'meeting has been ended',
                        'this meeting has ended',
                        'you have been removed',
                        'call ended',
                    ].some(s => t.includes(s));
                }
            """)
        except Exception:
            return True

    async def get_active_speaker(self, page: BotPage) -> str | None:
        """Detect the active speaker in a Teams meeting.

        Teams marks the active speaker with several signals:
        - A blue border around the speaker's video tile
        - aria-label attributes containing "is speaking"
        - A "speaking" class on participant tiles
        """
        assert isinstance(page, PlaywrightPage)
        try:
            return await page.page.evaluate("""
                () => {
                    const raw = window.__zbotSpeaker || null;
                    if (raw) return raw;

                    // Fallback: aria-label containing "is speaking"
                    const el = document.querySelector('[aria-label*="is speaking" i]');
                    if (el) {
                        const r = (el.getAttribute('aria-label') || '')
                            .replace(/is speaking/i, '').trim();
                        if (r) return r;
                    }
                    // Fallback: data-tid active speaker
                    const active = document.querySelector('[data-tid="active-speaker-name"]');
                    if (active) return active.textContent?.trim() || null;

                    return null;
                }
            """)
        except Exception:
            return None

    # ── Chat ────────────────────────────────────────────────────────

    async def open_chat_panel(self, page: BotPage) -> bool:
        assert isinstance(page, PlaywrightPage)
        try:
            btn = page.page.locator(
                "button[aria-label*='Chat' i], "
                "button[data-tid='chat-button'], "
                "#chat-button"
            ).first
            await btn.wait_for(state="visible", timeout=10_000)
            await btn.click()
            await asyncio.sleep(1)
            log.info("[%s] Chat panel opened", self.name)
            return True
        except Exception as exc:
            log.warning("[%s] Could not open chat panel: %s", self.name, exc)
            return False

    async def send_chat_message(self, page: BotPage, text: str) -> bool:
        assert isinstance(page, PlaywrightPage)
        try:
            # Teams chat input is a contenteditable div (not a real <input>).
            # Using fill() on contenteditable is slow because Playwright clears +
            # re-types character-by-character.  Instead we:
            #   1. Click to focus
            #   2. Inject text instantly via clipboard paste (execCommand insertText)
            #   3. Press Enter to send
            chat_input = page.page.locator(
                "[data-tid='ckeditor-replyConversation'] [contenteditable='true'], "
                "[contenteditable='true'][aria-label*='message' i], "
                "[contenteditable='true'][role='textbox']"
            ).first
            if not await chat_input.is_visible():
                if not await self.open_chat_panel(page):
                    return False
                await chat_input.wait_for(state="visible", timeout=8_000)
            await chat_input.click()
            # Clear any existing text then insert new text atomically via JS
            await page.page.evaluate(
                """([el, txt]) => {
                    el.focus();
                    // Select all and delete
                    document.execCommand('selectAll', false, null);
                    document.execCommand('delete', false, null);
                    // Insert new text in one shot (no per-char delay)
                    document.execCommand('insertText', false, txt);
                }""",
                [await chat_input.element_handle(), text],
            )
            await asyncio.sleep(0.1)
            await page.page.keyboard.press("Enter")
            log.info("[%s] \U0001f4ac Chat sent: %s", self.name, text[:60])
            return True
        except Exception as exc:
            log.warning("[%s] send_chat_message failed: %s", self.name, exc)
            return False

    async def start_chat_observer(self, page: BotPage, bot_name_lower: str) -> None:
        assert isinstance(page, PlaywrightPage)
        try:
            await page.page.evaluate(_TEAMS_CHAT_OBSERVER_JS, bot_name_lower)
            log.info("[%s] Chat observer injected", self.name)
        except Exception as exc:
            log.warning("[%s] Chat observer injection failed: %s", self.name, exc)

    # ── Audio / TTS ───────────────────────────────────────────────

    async def inject_audio(self, page: BotPage, base64_wav: str) -> float:
        assert isinstance(page, PlaywrightPage)
        return await _inject_audio(page, base64_wav)

    async def unmute_mic(self, page: BotPage) -> None:
        assert isinstance(page, PlaywrightPage)
        await set_track_enabled(page, enabled=True)
        await self._unmute_mic_ui(page.page)

    async def mute_mic(self, page: BotPage) -> None:
        assert isinstance(page, PlaywrightPage)
        await set_track_enabled(page, enabled=False)
        await self._mute_mic_ui(page.page)

    # ── Participants ──────────────────────────────────────────────

    async def get_participant_roster(self, page: BotPage) -> list[str]:
        assert isinstance(page, PlaywrightPage)
        try:
            return await page.page.evaluate("""
                () => {
                    const names = new Set();
                    document.querySelectorAll(
                        '[data-tid="participant-item"] [data-tid="display-name"], ' +
                        '[data-cid="roster-participant"]'
                    ).forEach(el => {
                        const t = el.textContent?.trim();
                        if (t) names.add(t);
                    });
                    return Array.from(names);
                }
            """) or []
        except Exception:
            return []

    # ── Debugging ─────────────────────────────────────────────────

    async def take_screenshot(self, page: BotPage, path: str) -> None:
        assert isinstance(page, PlaywrightPage)
        await _take_screenshot(page, path)

    # ── Private: captions ────────────────────────────────────────

    async def _enable_live_captions(self, page: Page) -> None:
        """Enable Teams live captions via the meeting toolbar.

        Runs as a background task (fire-and-forget from join()).
        Tries two strategies in order:
        1. Click a direct captions toggle button if visible
        2. Click the More (⋯) menu → "Turn on live captions"
           (or More → "Language and speech" → "Turn on live captions" on newer Teams)
        Failure is non-fatal — the caption observer will log a DIAG if no
        caption DOM nodes appear.
        """
        # Small delay to let Teams finish rendering the in-meeting UI
        await asyncio.sleep(2)

        # Wait for toolbar to be interactive before looking for caption buttons.
        # Teams can take up to 45s to fully render the in-meeting toolbar after join.
        try:
            await page.wait_for_selector(
                "button[aria-label='Leave'], "
                "button[aria-label='More'], "
                "button[aria-label='More actions'], "
                "[data-tid='call-controls'], "
                "[data-tid='callingButtons-showMoreBtn'], "
                "button[aria-label*='Leave' i]",
                timeout=45_000,
            )
            log.debug("[%s] Toolbar ready for caption enabling", self.name)
        except Exception:
            log.warning("[%s] Toolbar not detected in 45s — attempting captions anyway", self.name)
            await asyncio.sleep(3)

        # Strategy 1: More (⋯) menu → "Captions" → "Turn on"
        # From live log: More menu contains {'label': 'Captions', 'txt': 'Captions'}
        # This is the new Teams UI (2024+). Clicking "Captions" opens a captions panel/submenu
        # where we then click "Turn on" or "Turn on live captions".
        try:
            more_btn = page.locator(
                "button[aria-label='More'], "
                "button[aria-label='More actions'], "
                "button[data-tid='callingButtons-showMoreBtn'], "
                "button[data-tid='more-button'], "
                "button[data-tid='calling-more-button']"
            ).first
            if await more_btn.is_visible(timeout=8_000):
                await more_btn.click()
                log.debug("[%s] Opened More menu", self.name)
                await asyncio.sleep(1.0)

                # Path A: New Teams UI — "Captions" menu item (opens submenu/panel)
                captions_menu_item = page.locator(
                    "[role='menuitem'][aria-label='Captions'], "
                    "[role='menuitem']:has-text('Captions'), "
                    "button[aria-label='Captions'], "
                    "li[aria-label='Captions']"
                ).first
                if await captions_menu_item.is_visible(timeout=2_000):
                    await captions_menu_item.click()
                    log.debug("[%s] Clicked Captions menu item — waiting for submenu/panel", self.name)
                    await asyncio.sleep(0.8)

                    # Click "Turn on" inside the captions panel
                    turn_on_btn = page.locator(
                        "button:has-text('Turn on'), "
                        "button:has-text('Turn on live captions'), "
                        "[aria-label='Turn on'], "
                        "[aria-label*='Turn on live captions' i], "
                        "button[role='menuitem']:has-text('Turn on')"
                    ).first
                    if await turn_on_btn.is_visible(timeout=3_000):
                        await turn_on_btn.click()
                        log.info("[%s] ✅ Live captions enabled via More → Captions → Turn on", self.name)
                        asyncio.create_task(self._dump_caption_dom(page, delay=6))
                        return
                    else:
                        log.debug("[%s] Captions panel opened but 'Turn on' not found", self.name)

                # Path B: Older Teams — "Turn on live captions" directly in More menu
                direct_item = page.locator(
                    "[role='menuitem']:has-text('Turn on live captions'), "
                    "button:has-text('Turn on live captions'), "
                    "[aria-label*='Turn on live captions' i]"
                ).first
                if await direct_item.is_visible(timeout=2_000):
                    await direct_item.click()
                    log.info("[%s] ✅ Live captions enabled via More → Turn on live captions", self.name)
                    asyncio.create_task(self._dump_caption_dom(page, delay=6))
                    return

                # Path C: "Language and speech" submenu (some tenants)
                lang_item = page.locator(
                    "[role='menuitem']:has-text('Language and speech'), "
                    "[aria-label*='Language and speech' i]"
                ).first
                if await lang_item.is_visible(timeout=2_000):
                    await lang_item.click()
                    await asyncio.sleep(0.5)
                    live_item = page.locator(
                        "button:has-text('Turn on live captions'), "
                        "[aria-label*='Turn on live captions' i]"
                    ).first
                    if await live_item.is_visible(timeout=3_000):
                        await live_item.click()
                        log.info("[%s] ✅ Live captions enabled via More → Language and speech", self.name)
                        asyncio.create_task(self._dump_caption_dom(page, delay=6))
                        return

                log.warning(
                    "[%s] ⚠️  Could not find caption option in More menu. "
                    "Live captions may be disabled in this tenant's admin policy.",
                    self.name,
                )
                await page.keyboard.press("Escape")
            else:
                log.warning("[%s] More button not found in toolbar", self.name)
        except Exception as exc:
            log.warning("[%s] Caption enable failed: %s", self.name, exc)

        log.warning(
            "[%s] ⚠️  Could not enable live captions automatically. "
            "Ask the meeting organizer to go: More (⋯) → Captions → Turn on.",
            self.name,
        )
        await self._dump_caption_dom(page)

    async def _verify_captions_enabled(self, page: Page, timeout_seconds: int = 10) -> bool:
        """Verify that live captions are actually showing up in the DOM.
        
        Teams displays captions in various containers depending on the version:
        - [data-tid='closed-captions-container']
        - [aria-label*='caption' i]
        - [class*='caption']
        
        Returns True if captions DOM is detected, False otherwise.
        """
        try:
            log.debug("[%s] Verifying live captions are enabled...", self.name)
            caption_selectors = [
                "[data-tid='closed-captions-container']",
                "[data-tid='captions-container']",
                "[aria-label*='caption' i][role='region']",
                "[class*='liveCaptions']",
                "[class*='caption-container']",
            ]
            
            for _ in range(timeout_seconds):
                for selector in caption_selectors:
                    try:
                        element = page.locator(selector).first
                        if await element.is_visible(timeout=1_000):
                            log.info("[%s] ✅ Live captions verified via selector: %s", self.name, selector)
                            return True
                    except Exception:
                        continue
                await asyncio.sleep(1)
            
            log.warning("[%s] ⚠️  Caption DOM not detected after %ds", self.name, timeout_seconds)
            return False
        except Exception as exc:
            log.warning("[%s] Caption verification failed: %s", self.name, exc)
            return False

    async def _dump_caption_dom(self, page: Page, delay: int = 0) -> None:
        """Dump caption-related DOM to /tmp/teams_caption_dom.html for debugging.

        Call after captions are enabled.  The file shows the actual data-tid
        values and class names that Teams is using — use this to diagnose why
        caption selectors in _TEAMS_CAPTION_OBSERVER_JS aren't matching.
        """
        if delay:
            await asyncio.sleep(delay)
        try:
            html = await page.evaluate("""
                () => {
                    const parts = [];
                    // All caption-related elements
                    document.querySelectorAll(
                        '[data-tid*="caption"],[data-tid*="Caption"],[class*="caption" i],' +
                        '[aria-live],[class*="subtitle"],[class*="liveCaption"]'
                    ).forEach(el => {
                        parts.push('<div style="border:1px solid #ccc;margin:4px;padding:4px">' +
                            '<b>tag:</b> ' + el.tagName +
                            ' | <b>data-tid:</b> ' + (el.getAttribute('data-tid') || '') +
                            ' | <b>aria-live:</b> ' + (el.getAttribute('aria-live') || '') +
                            ' | <b>class:</b> ' + (el.className || '').toString().slice(0, 100) +
                            '<br><b>text:</b> ' + (el.innerText || el.textContent || '').trim().slice(0, 200) +
                            '</div>');
                    });
                    return parts.length
                        ? '<html><body>' + parts.join('') + '</body></html>'
                        : '<html><body>NO CAPTION ELEMENTS FOUND IN DOM</body></html>';
                }
            """)
            with open("/tmp/teams_caption_dom.html", "w") as f:
                f.write(html or "")
            log.info("[%s] Caption DOM dump → /tmp/teams_caption_dom.html (%d bytes)",
                     self.name, len(html or ""))
        except Exception as exc:
            log.debug("[%s] Caption DOM dump failed: %s", self.name, exc)

    # ── Private: join flow ────────────────────────────────────────

    def _build_join_url(self, meeting_id: str) -> str:
        """Build a Teams join URL from a meeting ID or full URL."""
        if meeting_id.startswith("http"):
            return meeting_id
        # If it looks like a raw meeting ID, construct the join URL
        # Teams join links are complex — for now just pass through
        return meeting_id

    async def _dismiss_startup_popup(self, page: Page, wait_for_popup: float = 0) -> None:
        """Dismiss Teams startup/interstitial popups at any point in the flow.

        Teams shows various popups before AND after joining:
        - "Meetings are just one tool in our belt" → click Cancel/Got it/Close
        - "Rejoin" prompt (when Teams detects previous session) → click Cancel
        - "Open Microsoft Teams?" browser dialog → handled by launch args
        - Cookie/privacy consent banners
        - Generic info modals

        ``wait_for_popup`` (seconds): when called before "Continue on this browser",
        pass a positive value so the method polls until the popup appears or the
        window expires.  This prevents the race where the modal renders 1-2s after
        page load and would otherwise be missed on the first fast pass.

        This method is safe to call multiple times — all actions are non-fatal.
        """
        # Text-based button dismissal — ordered by priority
        # "Cancel" first so the "Meetings are just one tool" modal is dismissed
        # without accidentally clicking a destructive action elsewhere.
        dismiss_texts = [
            "Cancel",           # "Meetings are just one tool" modal + rejoin prompt
            "Got it",           # info modals
            "Not now",          # upgrade/feature prompts
            "Skip",             # onboarding flows
            "Close",            # generic close buttons
            "Dismiss",          # notification banners
            "No thanks",        # feature opt-in prompts
            "Continue without", # "continue without X" CTAs
            "Use web app",      # app download prompt
        ]

        # Retry window: if wait_for_popup > 0, poll until the popup appears
        # (or the window expires) so fast-loading pages don't miss it.
        import time as _t
        deadline = _t.monotonic() + wait_for_popup
        dismissed = False
        while True:
            for text in dismiss_texts:
                try:
                    btn = page.locator(f"button:has-text('{text}')").first
                    if await btn.is_visible(timeout=600):
                        await btn.click()
                        log.info("[%s] Dismissed popup via button %r", self.name, text)
                        await asyncio.sleep(0.4)
                        dismissed = True
                except Exception:
                    continue

            # Also handle aria-label close / data-tid modal close buttons
            try:
                modal_close = page.locator(
                    "button[aria-label='Close'], "
                    "button[aria-label='Dismiss'], "
                    "[role='dialog'] button:last-child, "
                    "[data-tid='modal-close-button']"
                ).first
                if await modal_close.is_visible(timeout=600):
                    await modal_close.click()
                    log.info("[%s] Dismissed modal via close button", self.name)
                    await asyncio.sleep(0.3)
                    dismissed = True
            except Exception:
                pass

            # Stop if we dismissed something, hit the deadline, or no wait requested
            if dismissed or wait_for_popup <= 0 or _t.monotonic() >= deadline:
                break
            await asyncio.sleep(0.5)  # short pause before next poll

    async def _popup_dismissal_loop(self, page: Page) -> None:
        """Background task: poll every 3s and dismiss any Teams popups that appear."""
        while True:
            try:
                await asyncio.sleep(3)
                await self._dismiss_startup_popup(page)
            except Exception:
                break  # page closed — stop silently

    async def _inject_early_caption_observer(self, page: Page) -> None:
        """FIX 4: inject the Teams caption observer before join() returns.

        manager.py will re-inject it via CaptionTranscriber.start(), but injecting
        here ensures the observer is live during the window between join() returning
        and the transcriber starting — captions won't be missed.

        Imports caption JS inline to avoid circular imports at module level.
        """
        try:
            from app.bot.caption import _TEAMS_CAPTION_OBSERVER_JS, _TEAMS_PARTICIPANT_OBSERVER_JS
            await page.evaluate(_TEAMS_PARTICIPANT_OBSERVER_JS)
            await page.evaluate(_TEAMS_CAPTION_OBSERVER_JS)
            log.info("[%s] Early caption observer injected", self.name)
        except Exception as exc:
            log.debug("[%s] Early caption observer injection failed (non-fatal): %s", self.name, exc)

    async def _click_continue_in_browser(self, page: Page) -> None:
        """Click 'Continue on this browser' to avoid the desktop app prompt.

        Teams shows this interstitial for all meeting URLs. It may render as:
        - "Continue on this browser"  (classic Teams / corporate tenant)
        - "Continue in this browser"  (Teams 2.0)
        - "Join in the browser"       (new Teams)
        - "Join from this browser"    (variant)
        - "Join on the web instead"   (variant)
        - "Use web app"               (some locales)

        Strategy: try data-tid first (most reliable), then fall back to text match.
        After clicking, wait for URL to change away from launcher.html — this is more
        reliable than waiting for the pre-join input which may render slowly.
        """
        # Try data-tid selectors first — most reliable, unaffected by locale
        TID_SELECTORS = [
            "[data-tid='joinOnWeb']",
            "[data-tid='use-web-instead']",
            "[data-tid='joinOnWebLink']",
        ]
        TEXT_SELECTORS = [
            "button:has-text('Continue on this browser')",
            "a:has-text('Continue on this browser')",
            "button:has-text('Continue in this browser')",
            "a:has-text('Continue in this browser')",
            "button:has-text('Join in the browser')",
            "a:has-text('Join in the browser')",
            "button:has-text('Join from this browser')",
            "a:has-text('Join from this browser')",
            "button:has-text('Join in your browser')",
            "a:has-text('Join in your browser')",
            "button:has-text('Join on the web instead')",
            "a:has-text('Join on the web instead')",
            "button:has-text('Use web app')",
            "a:has-text('Use web app')",
        ]

        clicked = False

        # Wait up to 12s for the joinOnWeb button to appear
        try:
            await page.wait_for_selector(
                "[data-tid='joinOnWeb'], [data-tid='use-web-instead'], [data-tid='joinOnWebLink']",
                timeout=12_000,
            )
        except Exception:
            log.debug("[%s] data-tid join button not found within 12s", self.name)

        # Strategy 1: JS dispatchEvent click — most reliable, bypasses Playwright overlay/intercept
        # Uses MouseEvent dispatch (same as a real user click) rather than el.click() which
        # can be swallowed by Teams' synthetic event system.
        js_clicked = await page.evaluate("""
            () => {
                function fireClick(el) {
                    el.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
                }
                const sels = ['[data-tid="joinOnWeb"]', '[data-tid="use-web-instead"]', '[data-tid="joinOnWebLink"]'];
                for (const sel of sels) {
                    const el = document.querySelector(sel);
                    if (el) { fireClick(el); return sel; }
                }
                // Fallback: button text match
                const texts = [
                    'continue on this browser', 'continue in this browser',
                    'join in the browser', 'join from this browser',
                    'join in your browser', 'join on the web instead', 'use web app'
                ];
                for (const btn of document.querySelectorAll('button, a')) {
                    const t = (btn.textContent || '').trim().toLowerCase();
                    if (texts.some(x => t.includes(x))) { fireClick(btn); return 'text:' + t; }
                }
                return null;
            }
        """)

        if js_clicked:
            log.info("[%s] JS-clicked 'Continue on this browser' via: %s", self.name, js_clicked)
            clicked = True
        else:
            log.warning("[%s] JS click found no matching button — trying Playwright fallback", self.name)

        # Playwright fallback if JS click didn't find anything
        if not clicked:
            for sel in TID_SELECTORS + TEXT_SELECTORS:
                try:
                    el = page.locator(sel).first
                    if await el.is_visible(timeout=2_000):
                        await el.click(force=True)
                        log.info("[%s] Playwright-clicked 'Continue on this browser': %s", self.name, sel)
                        clicked = True
                        break
                except Exception:
                    continue

        if not clicked:
            log.debug("[%s] No 'Continue on browser' button found — may be on pre-join already", self.name)
            await asyncio.sleep(2)
            return

        # Wait for navigation away from launcher.html — reliable signal that the click worked
        try:
            await page.wait_for_function(
                "() => !window.location.href.includes('launcher.html')",
                timeout=15_000,
            )
            log.info("[%s] Navigated away from launcher — URL: %s", self.name, page.url)
        except Exception:
            log.warning("[%s] Still on launcher.html after click — URL: %s", self.name, page.url)

        # Then wait for pre-join screen elements
        try:
            await page.wait_for_selector(
                "input[data-tid='prejoin-display-name-input'], "
                "input[aria-label*='name' i], "
                "input[placeholder*='name' i], "
                "button[data-tid='prejoin-join-button']",
                timeout=15_000,
            )
            log.info("[%s] Pre-join screen loaded", self.name)
        except Exception:
            log.debug("[%s] Pre-join screen not detected after click — continuing anyway", self.name)
            await asyncio.sleep(3)

    async def _fill_name(self, page: Page, bot_name: str) -> None:
        """Fill the bot display name on the Teams pre-join screen."""
        try:
            name_input = page.locator(
                "input[data-tid='prejoin-display-name-input'], "
                "input[aria-label*='name' i], "
                "input[placeholder*='name' i]"
            ).first
            await name_input.wait_for(state="visible", timeout=8_000)
            await name_input.fill(bot_name)
            log.info("[%s] Filled bot name: %s", self.name, bot_name)
        except Exception:
            log.debug("[%s] No name input found (may be authenticated)", self.name)

    async def _click_join_and_wait(self, page: Page) -> None:
        """Click the Join button then wait for the call controls toolbar."""
        # Brief pause so mic/video state changes settle before join
        await asyncio.sleep(0.8)

        # JS dispatchEvent click — same reliable pattern as launcher + camera/mic toggles
        js_clicked = await page.evaluate("""
            () => {
                function fireClick(el) {
                    el.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
                }
                const tidSels = ['[data-tid="prejoin-join-button"]', '[data-tid="join-btn"]'];
                for (const sel of tidSels) {
                    const el = document.querySelector(sel);
                    if (el) { fireClick(el); return 'data-tid:' + sel; }
                }
                const textMatches = ['join now', 'join meeting', 'join', 'ask to join'];
                for (const btn of document.querySelectorAll('button')) {
                    const t = (btn.textContent || '').trim().toLowerCase();
                    if (textMatches.some(x => t === x || t.startsWith(x))) {
                        fireClick(btn); return 'text:' + t;
                    }
                }
                return null;
            }
        """)

        if js_clicked:
            log.info("[%s] Clicked Join via JS: %s", self.name, js_clicked)
        else:
            log.warning("[%s] JS join click found nothing — trying Playwright fallback", self.name)
            try:
                join_btn = page.locator(
                    "button[data-tid='prejoin-join-button'], "
                    "button:has-text('Join now'), "
                    "button:has-text('Join meeting'), "
                    "button:has-text('Join'), "
                    "button:has-text('Ask to join')"
                ).first
                await join_btn.wait_for(state="visible", timeout=10_000)
                await join_btn.click(force=True)
                log.info("[%s] Clicked Join via Playwright fallback", self.name)
            except Exception as exc:
                log.error("[%s] Could not click Join: %s", self.name, exc)

        # Wait for call controls toolbar — confirms bot is inside the meeting.
        try:
            await page.wait_for_selector(
                "[data-tid='call-controls'], "
                "[data-tid='calling-component-container'], "
                "[data-tid='callingButtons-showMoreBtn'], "
                "[data-tid='meeting-composite']",
                timeout=30_000,
            )
            log.info("[%s] Call controls toolbar detected — bot is in the meeting", self.name)
        except Exception:
            log.warning("[%s] Toolbar not detected in 30s — may still be in lobby", self.name)
            await asyncio.sleep(3)
        # Dismiss any lobby or permission dialogs
        await self._dismiss_dialogs(page)
        log.info("[%s] Bot is now in the meeting", self.name)

    async def _disable_camera_and_mic(self, page: Page) -> None:
        """Turn off camera and mic on the Teams pre-join screen.

        Teams pre-join uses hidden <input role="switch" type="checkbox"> toggles:
          - input[data-tid="toggle-video"]  — data-cid="toggle-video-true" means camera ON
          - input[data-tid="toggle-mute"]   — data-cid="toggle-mute-true" means mic ON (unmuted)

        These inputs are visually hidden behind styled divs, so Playwright's is_visible()
        checks fail. We click them directly via JS (same technique as the working Node.js bot).
        """
        # Camera
        camera_result = await page.evaluate("""
            () => {
                const el = document.querySelector('[data-tid="toggle-video"]');
                if (!el) return 'not-found';
                const isOn = el.checked || el.getAttribute('data-cid') === 'toggle-video-true';
                if (!isOn) return 'already-off';
                el.click();
                return 'clicked';
            }
        """)
        log.info("[%s] Camera toggle: %s", self.name, camera_result)
        if camera_result == "clicked":
            await asyncio.sleep(0.4)

        # Mic
        mic_result = await page.evaluate("""
            () => {
                const el = document.querySelector('[data-tid="toggle-mute"]');
                if (!el) return 'not-found';
                const isOn = el.checked || el.getAttribute('data-cid') === 'toggle-mute-true';
                if (!isOn) return 'already-muted';
                el.click();
                return 'clicked';
            }
        """)
        log.info("[%s] Mic toggle: %s", self.name, mic_result)
        if mic_result == "clicked":
            await asyncio.sleep(0.4)

    async def _dismiss_dialogs(self, page: Page) -> None:
        """Dismiss Teams lobby/permission/notification dialogs."""
        for text in ["Got it", "OK", "Dismiss", "Close"]:
            try:
                btn = page.locator(f"button:has-text('{text}')").first
                if await btn.is_visible(timeout=1_000):
                    await btn.click()
                    await asyncio.sleep(0.3)
            except Exception:
                continue

    # ── Private: leave flow ───────────────────────────────────────

    async def _click_leave_button(self, page: Page) -> bool:
        try:
            btn = page.locator(
                "button[data-tid='hangup-button'], "
                "button[aria-label*='Leave' i], "
                "button[aria-label*='Hang up' i], "
                "button:has-text('Leave')"
            ).first
            await btn.wait_for(state="visible", timeout=3_000)
            await btn.click()
            log.info("[%s] Clicked leave button", self.name)
            return True
        except Exception:
            log.warning("[%s] Leave button not found", self.name)
            return False

    async def _unmute_mic_ui(self, page: Page) -> None:
        """Click Teams' Unmute button to sync the UI."""
        try:
            btn = page.locator(
                "button[data-tid='toggle-mute'][aria-pressed='true'], "
                "button[aria-label*='Unmute' i]"
            ).first
            await btn.wait_for(state="visible", timeout=2_000)
            await btn.click()
        except Exception:
            pass

    async def _mute_mic_ui(self, page: Page) -> None:
        """Click Teams' Mute button to sync the UI to muted."""
        try:
            btn = page.locator(
                "button[data-tid='toggle-mute'][aria-pressed='false'], "
                "button[aria-label^='Mute' i]"
            ).first
            await btn.wait_for(state="visible", timeout=2_000)
            await btn.click()
        except Exception:
            pass

    # ── Private: speaker tracking ─────────────────────────────────

    async def _inject_speaker_tracker(self, page: Page, bot_name: str) -> None:
        try:
            await page.evaluate(
                _TEAMS_SPEAKER_TRACKER_JS.replace("__BOT_NAME__", repr(bot_name)),
            )
            log.info("[%s] Speaker tracker injected", self.name)
        except Exception as exc:
            log.warning("[%s] Speaker tracker injection failed: %s", self.name, exc)


# ── Teams-specific JavaScript constants ─────────────────────────────────────

_TEAMS_SPEAKER_TRACKER_JS = """
(() => {
    const BOT_NAME = __BOT_NAME__;
    window.__zbotSpeaker = window.__zbotSpeaker || null;
    window.__zbotRoster  = window.__zbotRoster  || [];

    function setSpeaker(name) {
        if (!name) return;
        const clean = name.trim();
        if (!clean || clean.toLowerCase() === BOT_NAME.toLowerCase()) return;
        if (window.__zbotSpeaker !== clean) {
            window.__zbotSpeaker = clean;
            console.debug('[zbot-teams] speaker ->', clean);
        }
    }

    function check() {
        // Teams marks active speaker with aria labels or data attributes
        const el = document.querySelector('[aria-label*="is speaking" i]');
        if (el) {
            const r = (el.getAttribute('aria-label') || '').replace(/is speaking/i, '').trim();
            if (r) { setSpeaker(r); return; }
        }
        // Active speaker name element
        const active = document.querySelector('[data-tid="active-speaker-name"]');
        if (active) {
            const n = active.textContent?.trim();
            if (n) { setSpeaker(n); return; }
        }
        // Blue border on video tile
        const tiles = document.querySelectorAll('[data-tid="video-tile"]');
        for (const tile of tiles) {
            const border = window.getComputedStyle(tile).borderColor || '';
            if (border && border !== 'rgb(0, 0, 0)' && border !== 'transparent') {
                const nameEl = tile.querySelector('[data-tid="display-name"]');
                if (nameEl) { setSpeaker(nameEl.textContent?.trim()); return; }
            }
        }
    }

    function refreshRoster() {
        const names = new Set();
        document.querySelectorAll('[data-tid="display-name"]').forEach(el => {
            const t = el.textContent?.trim();
            if (t && t.toLowerCase() !== BOT_NAME.toLowerCase()) names.add(t);
        });
        window.__zbotRoster = Array.from(names);
    }

    if (window.__zbotObserver) window.__zbotObserver.disconnect();
    const obs = new MutationObserver(() => { check(); refreshRoster(); });
    obs.observe(document.body, {
        childList: true, subtree: true, attributes: true,
        attributeFilter: ['class', 'aria-label', 'style', 'data-tid'],
    });
    window.__zbotObserver = obs;
    if (window.__zbotTimer) clearInterval(window.__zbotTimer);
    window.__zbotTimer = setInterval(() => { check(); refreshRoster(); }, 500);
    check(); refreshRoster();
})();
"""

_TEAMS_CHAT_OBSERVER_JS = """
(botNameLower) => {
    if (window.__zbotChatObserver) return;
    var RE = new RegExp('@?' + botNameLower + '|hey\\\\s+bot', 'i');
    var process = function(el) {
        if (el.__zbotSeen) return;
        el.__zbotSeen = true;
        var textEl = el.querySelector('[data-tid="message-body"], [class*="message-body"]');
        var senderEl = el.querySelector('[data-tid="message-author"], [class*="message-author"]');
        if (!textEl) return;
        var text = textEl.textContent.trim();
        if (!text) return;
        var sender = senderEl ? senderEl.textContent.trim() : 'Unknown';
        console.log('CHATMSG: ' + JSON.stringify({
            sender: sender, text: text, isMention: RE.test(text)
        }));
    };
    var attach = function(c) {
        if (c.__zbotAttached) return;
        c.__zbotAttached = true;
        c.querySelectorAll('[data-tid="chat-pane-message"]').forEach(process);
        var o = new MutationObserver(function(ms) {
            ms.forEach(function(m) {
                m.addedNodes.forEach(function(n) {
                    if (n.nodeType !== 1) return;
                    if (n.getAttribute && n.getAttribute('data-tid') === 'chat-pane-message') process(n);
                    n.querySelectorAll && n.querySelectorAll('[data-tid="chat-pane-message"]').forEach(process);
                });
            });
        });
        o.observe(c, { childList: true, subtree: true });
        window.__zbotChatObserver = o;
    };
    var find = function() {
        var cs = document.querySelectorAll('[data-tid="chat-pane-list"], [class*="chat-messages"]');
        if (cs.length > 0) { cs.forEach(attach); return true; }
        return false;
    };
    if (!find()) {
        var w = new MutationObserver(function() { if (find()) w.disconnect(); });
        w.observe(document.body, { childList: true, subtree: true });
    }
}
"""
