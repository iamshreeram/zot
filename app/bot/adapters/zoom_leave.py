"""
zoom_leave.py — Zoom leave-meeting flow helpers.

Extracted from zoom_adapter.py to keep each file under the 600-line cap.
All functions are async and operate on a raw ``playwright.async_api.Page``.
"""
from __future__ import annotations

import asyncio
import logging

from playwright.async_api import Page

log = logging.getLogger(__name__)


async def leave_via_js(page: Page, bot_name: str) -> bool:
    """Use JavaScript to find and click the Leave button directly.

    More reliable than Playwright selectors because it bypasses toolbar
    auto-hide — we can click hidden elements and programmatically trigger
    the confirmation dialog.
    """
    try:
        clicked = await page.evaluate("""
            () => {
                // The trigger button has aria-label="Leave" and lives
                // inside .footer__leave-btn-container
                const selectors = [
                    '[aria-label="Leave"]',
                    '.footer__leave-btn-container button',
                    '.footer-button__leave',
                ];
                let trigger = null;
                for (const sel of selectors) {
                    trigger = document.querySelector(sel);
                    if (trigger) break;
                }
                if (!trigger) {
                    for (const btn of document.querySelectorAll('button')) {
                        const t = (btn.textContent || '').trim();
                        if (/^Leave$/i.test(t)) {
                            trigger = btn;
                            break;
                        }
                    }
                }
                if (!trigger) return 'no-trigger';
                trigger.click();
                return 'trigger-clicked';
            }
        """)
        log.info("[%s] JS leave trigger: %s", bot_name, clicked)

        if clicked != "trigger-clicked":
            return False

        # Wait for the confirmation popover to appear
        await asyncio.sleep(2)

        confirmed = await page.evaluate("""
            () => {
                // Real class from Zoom DOM: leave-meeting-options__btn--danger
                // The button has text "Leave Meeting" and NO aria-label.
                const selectors = [
                    'button.leave-meeting-options__btn--danger',
                    '.leave-meeting-options button',
                    '.leave-meeting-options__btn',
                ];
                for (const sel of selectors) {
                    const btn = document.querySelector(sel);
                    if (btn) { btn.click(); return 'confirmed:' + sel; }
                }
                // Fallback: text-match inside the leave container
                const container = document.querySelector('.leave-meeting-options, .footer__inner.leave-option-container');
                if (container) {
                    for (const btn of container.querySelectorAll('button')) {
                        const t = (btn.textContent || '').trim();
                        if (/leave meeting/i.test(t)) {
                            btn.click();
                            return 'confirmed:text-match';
                        }
                    }
                }
                // Last resort: any button with "Leave Meeting" text
                for (const btn of document.querySelectorAll('button')) {
                    const t = (btn.textContent || '').trim();
                    if (t === 'Leave Meeting') {
                        btn.click();
                        return 'confirmed:global-text';
                    }
                }
                return 'no-confirm';
            }
        """)
        log.info("[%s] JS leave confirm: %s", bot_name, confirmed)
        return confirmed.startswith("confirmed")

    except Exception as exc:
        log.debug("[%s] leave_via_js error: %s", bot_name, exc)
        return False


async def click_leave_button(page: Page, bot_name: str) -> bool:
    """Reveal toolbar + click Leave trigger via Playwright selectors."""
    await reveal_toolbar(page, bot_name)
    await asyncio.sleep(0.5)

    leave_selectors = [
        "button[aria-label='Leave']",
        "button[aria-label='leave meeting' i]",
        "button:has-text('Leave')",
        ".footer-button__leave",
        ".footer__leave-btn",
        "[data-testid='leave-button']",
    ]
    clicked = False
    for sel in leave_selectors:
        try:
            btn = page.locator(sel).first
            if await btn.is_visible(timeout=1_500):
                await btn.click(timeout=2_000)
                log.info("[%s] Clicked leave trigger: %s", bot_name, sel)
                clicked = True
                break
        except Exception:
            continue

    if not clicked:
        log.warning("[%s] No leave trigger button found", bot_name)
        return False

    await asyncio.sleep(1)
    return await click_leave_confirm(page, bot_name)


async def click_leave_confirm(page: Page, bot_name: str) -> bool:
    """Click the 'Leave Meeting' confirmation button in the dialog."""
    confirm_selectors = [
        # Actual class from Zoom DOM inspection:
        "button.leave-meeting-options__btn--danger",
        ".leave-meeting-options button",
        ".leave-meeting-options__btn",
        "button:has-text('Leave Meeting')",
    ]
    for sel in confirm_selectors:
        try:
            btn = page.locator(sel).first
            if await btn.is_visible(timeout=2_000):
                await btn.click(timeout=2_000)
                log.info("[%s] Clicked leave confirm: %s", bot_name, sel)
                return True
        except Exception:
            continue
    log.debug("[%s] No leave confirm dialog (may have left already)", bot_name)
    return False


async def reveal_toolbar(page: Page, bot_name: str) -> None:
    """Move mouse to bottom-center of viewport to un-hide Zoom's toolbar."""
    try:
        viewport = page.viewport_size or {"width": 1280, "height": 720}
        cx, cy = viewport["width"] // 2, viewport["height"] // 2
        bx, by = viewport["width"] // 2, viewport["height"] - 30

        await page.mouse.move(bx, by)
        await asyncio.sleep(0.5)
        await page.mouse.click(cx, cy)
        await asyncio.sleep(0.3)
        await page.mouse.move(bx, by)
        log.debug("[%s] Hovered toolbar area to reveal controls", bot_name)
    except Exception as exc:
        log.debug("[%s] Toolbar reveal failed: %s", bot_name, exc)


async def wait_for_leave(page: Page, bot_name: str, timeout_s: float = 5.0) -> bool:
    """Wait for Zoom to redirect away from /wc/ (confirms server-side leave)."""
    try:
        intervals = int(timeout_s / 0.5)
        for _ in range(intervals):
            url = page.url
            if "/wc/" not in url or "zoom.us" not in url:
                log.info("[%s] Leave confirmed — URL: %s", bot_name, url[:80])
                return True
            await asyncio.sleep(0.5)
    except Exception:
        pass
    log.debug("[%s] wait_for_leave timed out after %.1fs", bot_name, timeout_s)
    return False
