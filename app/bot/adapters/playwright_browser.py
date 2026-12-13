"""
playwright_browser.py — Shared Playwright browser utilities.

Platform-agnostic browser management: launch, teardown, WebRTC
audio injection, screenshot, and mic control.  Used by both
ZoomAdapter and TeamsAdapter (and any future platform adapter
that drives a Chromium-based browser via Playwright).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    async_playwright,
)

from app.bot.adapters.base import BotPage
from app.config import settings

log = logging.getLogger(__name__)

import platform as _platform
import shutil as _shutil


def _detect_default_executable() -> str | None:
    """Best-effort detection of a usable Chromium-based browser.

    Priority:
      1. PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH env var (set in container Dockerfile)
      2. Platform-specific well-known paths (macOS / Windows)
      3. PATH lookup (Linux system Chromium from apt)
    """
    import os
    # Container / k8s: honour explicit env var pointing at system Chromium
    env_exe = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH", "")
    if env_exe and os.path.isfile(env_exe):
        return env_exe

    system = _platform.system()
    if system == "Darwin":
        for path in (
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ):
            if os.path.isfile(path):
                return path
    elif system == "Windows":
        for path in (
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        ):
            if os.path.isfile(path):
                return path
    # Linux / fallback — check PATH (covers apt-installed chromium)
    for name in ("google-chrome", "chromium-browser", "chromium"):
        found = _shutil.which(name)
        if found:
            return found
    return None


DEFAULT_EXECUTABLE = _detect_default_executable()

# ── WebRTC audio injection script (injected via context.add_init_script) ──────
# Overrides getUserMedia so the meeting platform receives a controllable
# fake audio stream.  window.__zbotInjectAudio(base64Wav) pushes WAV
# audio into the live stream.  Platform-agnostic.
_WEBRTC_INJECT_SCRIPT = """
(function () {
    const ctx = new AudioContext({ sampleRate: 24000 });
    window.__zbotAudioCtx  = ctx;
    window.__zbotAudioDest = ctx.createMediaStreamDestination();
    window.__zbotAudioStream = window.__zbotAudioDest.stream;

    const _origGUM = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async (constraints) => {
        if (constraints && constraints.audio) {
            const dest = ctx.createMediaStreamDestination();
            window.__zbotAudioDest   = dest;
            window.__zbotAudioStream = dest.stream;
            console.log('[zbot-tts] getUserMedia intercepted \u2014 fresh stream created (enabled)');
            return dest.stream;
        }
        return _origGUM(constraints);
    };

    window.__zbotInjectAudio = async function (base64Wav) {
        try {
            if (ctx.state === 'suspended') {
                await ctx.resume();
                console.log('[zbot-tts] AudioContext resumed \u2192 ' + ctx.state);
            }
            const binary = atob(base64Wav);
            const buf    = new ArrayBuffer(binary.length);
            const view   = new Uint8Array(buf);
            for (let i = 0; i < binary.length; i++) view[i] = binary.charCodeAt(i);
            const audioBuf = await ctx.decodeAudioData(buf);
            console.log('[zbot-tts] decoded ' + audioBuf.duration.toFixed(2) + 's \u2192 injecting');
            const src = ctx.createBufferSource();
            src.buffer = audioBuf;
            src.connect(window.__zbotAudioDest);
            src.start(0);
            return audioBuf.duration;
        } catch (e) {
            console.warn('[zbot-tts] inject error:', e);
            return 0;
        }
    };

    window.__zbotMuteMic = function () {
        const tracks = window.__zbotAudioDest?.stream?.getAudioTracks() ?? [];
        tracks.forEach(t => { t.enabled = false; });
        console.log('[zbot-tts] muted \u2014 ' + tracks.length + ' track(s) disabled');
        return tracks.length;
    };

    window.__zbotUnmuteMic = function () {
        const tracks = window.__zbotAudioDest?.stream?.getAudioTracks() ?? [];
        tracks.forEach(t => { t.enabled = true; });
        console.log('[zbot-tts] unmuted \u2014 ' + tracks.length + ' track(s) enabled');
        return tracks.length;
    };

    // Track RTCPeerConnections for force-leave
    window.__zbotPeerConnections = [];
    const _OrigRTCPC = window.RTCPeerConnection;
    window.RTCPeerConnection = function (...args) {
        const pc = new _OrigRTCPC(...args);
        window.__zbotPeerConnections.push(pc);
        return pc;
    };
    window.RTCPeerConnection.prototype = _OrigRTCPC.prototype;

    console.debug('[zbot-tts] WebRTC audio injection ready');
})();
"""


@dataclass
class PlaywrightPage(BotPage):
    """BotPage subclass carrying Playwright-specific teardown handles."""
    page: Page
    context: BrowserContext
    browser: Browser
    pw: object  # AsyncPlaywright instance

    def __init__(self, page: Page, context: BrowserContext,
                 browser: Browser, pw: object) -> None:
        super().__init__(handle=page)
        self.page = page
        self.context = context
        self.browser = browser
        self.pw = pw


async def launch_browser(*, tts_enabled: bool = False) -> PlaywrightPage:
    """Launch a Playwright Chromium browser with media permissions.

    Returns a PlaywrightPage with a blank page ready for navigation.
    """
    exe = settings.browser_executable or DEFAULT_EXECUTABLE
    # exe=None means use Playwright's own bundled Chromium (works in containers
    # using the mcr.microsoft.com/playwright/python base image).
    pw = await async_playwright().start()
    # Rendering mode:
    #   show_browser=True  -> real headed window (local debugging)
    #   show_browser=False -> Chromium **new** headless (--headless=new), which
    #     renders dynamic React DOM like a real browser. Legacy headless
    #     (Playwright's default headless=True) throttles/garbles Zoom's transient
    #     live-caption overlay, so we must NOT use it. We drive headless
    #     ourselves via the arg and keep Playwright's headless=False.
    _headless_new = not settings.show_browser
    launch_kwargs: dict = dict(
        headless=False,  # we manage headless via --headless=new (see above)
        # No proxy= kwarg — Playwright's proxy={"server":"direct://"} maps to
        # --proxy-server=direct:// which Chromium treats as a broken proxy.
        # --no-proxy-server below is the correct way to disable all proxying.
        args=(["--headless=new"] if _headless_new else []) + [
            "--use-fake-ui-for-media-stream",
            "--autoplay-policy=no-user-gesture-required",
            "--no-first-run",
            "--no-default-browser-check",
            "--window-size=1360,1000",  # keep Zoom's footer toolbar on-screen (mute button actionable)
            "--mute-audio",
            "--no-proxy-server",  # belt-and-suspenders: ignore system proxy env vars
            "--no-sandbox",       # required when running as non-root in containers
            "--disable-dev-shm-usage",  # /dev/shm too small in many container runtimes
            # Anti-detection: hide automation signals that Teams uses to block bots
            "--disable-blink-features=AutomationControlled",
            "--disable-features=IsolateOrigins,site-per-process",
            "--disable-web-security",
            "--allow-running-insecure-content",
        ],
    )
    if exe:
        launch_kwargs["executable_path"] = exe
    browser = await pw.chromium.launch(**launch_kwargs)
    context = await browser.new_context(
        permissions=["microphone", "camera"],
        viewport={"width": 1280, "height": 900},
        # Spoof a real Chrome user agent — Teams detects "HeadlessChrome" and disables interactions
        user_agent=(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
    )
    # Remove the webdriver property that Teams/JS detects to identify automation
    await context.add_init_script("""
        Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
        Object.defineProperty(navigator, 'plugins', { get: () => [1, 2, 3] });
        Object.defineProperty(navigator, 'languages', { get: () => ['en-US', 'en'] });
        window.chrome = { runtime: {} };
    """)
    if tts_enabled:
        await context.add_init_script(_WEBRTC_INJECT_SCRIPT)
        log.info("WebRTC audio injection script registered")

    page = await context.new_page()
    return PlaywrightPage(page=page, context=context, browser=browser, pw=pw)


async def teardown(page: PlaywrightPage, run_before_unload: bool = False) -> None:
    """Close browser context and Playwright instance.

    Args:
        run_before_unload: If True, close the page first with
            ``run_before_unload=True`` so the meeting platform's
            ``beforeunload`` / ``sendBeacon`` cleanup fires and the
            server registers the participant as *left*.
    """
    if run_before_unload:
        try:
            await page.page.close(run_before_unload=True)
            log.info("Page closed with beforeunload handlers")
        except Exception as exc:
            log.debug("page.close(run_before_unload) error: %s", exc)

    for close in (page.context.close, page.browser.close):
        try:
            await close()
        except Exception:
            pass
    try:
        await page.pw.stop()
    except Exception:
        pass
    log.info("Browser closed")


async def force_leave_via_js(page: Page) -> None:
    """Kill ALL WebRTC connections (ours + Zoom's internal ones).

    This severs the media/data channels so the platform's server detects
    the participant dropped.  We also dispatch beforeunload so any
    beacon-based cleanup runs.
    """
    log.info("Force-leaving via JS (closing all RTCPeerConnections)")
    try:
        await page.evaluate("""
            () => {
                // Close our injected audio context
                if (window.__zbotAudioCtx) {
                    try { window.__zbotAudioCtx.close(); } catch(e) {}
                }

                // Close ALL RTCPeerConnections — ours AND Zoom's internal ones
                // We monkey-patched the constructor at page init, so we have a
                // reference list.  But also scan for Zoom's own reference.
                const pcs = new Set(window.__zbotPeerConnections || []);

                // Zoom stores its PeerConnection on various internal objects;
                // walk common global namespaces to find them.
                for (const key of Object.keys(window)) {
                    try {
                        const obj = window[key];
                        if (obj && obj instanceof RTCPeerConnection) pcs.add(obj);
                        if (obj && typeof obj === 'object') {
                            for (const k2 of Object.keys(obj)) {
                                if (obj[k2] instanceof RTCPeerConnection) pcs.add(obj[k2]);
                            }
                        }
                    } catch(e) {}
                }

                let closed = 0;
                pcs.forEach(pc => {
                    try { pc.close(); closed++; } catch(e) {}
                });
                console.log('[zbot] Force-closed ' + closed + ' RTCPeerConnection(s)');

                // Fire beforeunload so Zoom's sendBeacon cleanup runs
                try {
                    window.dispatchEvent(new Event('beforeunload'));
                    window.dispatchEvent(new Event('unload'));
                } catch(e) {}
            }
        """)
    except Exception as exc:
        log.debug("JS force-leave eval error: %s", exc)


async def inject_audio(page: PlaywrightPage, base64_wav: str) -> float:
    """Push base64-encoded WAV into the meeting's WebRTC stream.

    Iterates ALL frames (Zoom/Teams may run WebRTC inside an iframe).
    Returns the audio duration in seconds.
    """
    frames = page.page.frames
    hit_count = 0
    duration = 0.0
    for frame in frames:
        try:
            result = await frame.evaluate(
                """async (b64) => {
                    if (!window.__zbotInjectAudio) return null;
                    return await window.__zbotInjectAudio(b64);
                }""",
                base64_wav,
            )
            if result is not None:
                hit_count += 1
                if isinstance(result, (int, float)) and result > duration:
                    duration = float(result)
        except Exception:
            pass
    if hit_count:
        log.info("Voice injected into WebRTC (%d/%d frames, %.2fs)",
                 hit_count, len(frames), duration)
    else:
        log.warning("inject_audio: __zbotInjectAudio not found in %d frames", len(frames))
    return duration


async def set_track_enabled(page: PlaywrightPage, *, enabled: bool) -> None:
    """Iterate all frames and call __zbotMuteMic / __zbotUnmuteMic."""
    fn = "__zbotUnmuteMic" if enabled else "__zbotMuteMic"
    hit = False
    for frame in page.page.frames:
        try:
            count = await frame.evaluate(f"() => window.{fn} ? window.{fn}() : null")
            if count is not None:
                hit = True
        except Exception:
            pass
    if hit:
        verb = "unmuted" if enabled else "muted"
        log.info("Mic %s via JS track control", verb)


async def take_screenshot(page: PlaywrightPage, path: str) -> None:
    """Save a PNG screenshot for debugging."""
    try:
        await page.page.screenshot(path=path)
        log.debug("Screenshot saved: %s", path)
    except Exception as exc:
        log.warning("Screenshot failed: %s", exc)
