"""
caption.py - DOM caption scraping via Playwright JavaScript injection.

Approach (ported from Bot-rerun-ap/src/bot/browser_utils.js):
  1. Enable live captions via the platform toolbar menu
  2. Inject a participant map observer (avatar/initials → full name)
  3. Inject a MutationObserver on the platform's caption container
  4. Listen to page console events for "CAPTION: [...]" JSON payloads
  5. Push (speaker, text) tuples into the shared transcript_queue

Supports both Zoom and Microsoft Teams web clients.
Drop-in alternative to AudioTranscriber — same transcript_queue interface.
Only works with PlaywrightAdapter (requires page.evaluate + page.on).
"""

import asyncio
import json
import logging
import re

log = logging.getLogger(__name__)


# ── Injected JavaScript ───────────────────────────────────────────────────────

_PARTICIPANT_OBSERVER_JS = """
(() => {
    // Tear down previous observer + poller so re-injection fully refreshes
    if (window.__zbotParticipantObserver) {
        window.__zbotParticipantObserver.disconnect();
        window.__zbotParticipantObserver = null;
    }
    if (window.__zbotParticipantPoller) {
        clearInterval(window.__zbotParticipantPoller);
        window.__zbotParticipantPoller = null;
    }

    if (!window.__zbotParticipantMap) window.__zbotParticipantMap = {};

    // Source 1 — video tiles (always visible, resolves names instantly)
    // Derives initials from full name so caption icons resolve without the panel.
    const buildFromTiles = (map) => {
        const names = [];
        document.querySelectorAll('.video-avatar__avatar-name').forEach(el => {
            const n = el.textContent.trim(); if (n) names.push(n);
        });
        document.querySelectorAll('.video-avatar__avatar-footer span').forEach(el => {
            const n = el.textContent.trim(); if (n && !names.includes(n)) names.push(n);
        });
        names.forEach(fullName => {
            // Map ALL initial lengths (1, 2, 3 chars) → full name.
            // Zoom shows 2-char initials for 2+ word names (e.g. "AM" for
            // "Alice Marie Smith"), but previously we only mapped
            // the 3-char version ("AMS"), causing a lookup miss.
            const parts = fullName.split(/\\s+/).map(w => w[0] || '');
            const joined = parts.join('').toUpperCase();
            for (let len = 1; len <= 3 && len <= joined.length; len++) {
                const key = joined.slice(0, len);
                if (key && !map[key]) map[key] = fullName;
            }
        });
        if (names.length) window.__zbotRoster = names;
    };

    // Source 2 — participants panel (authoritative avatar key → full name)
    const buildFromPanel = (map) => {
        document.querySelectorAll('.participants-item__item-layout').forEach(item => {
            const nameEl = item.querySelector('.participants-item__display-name');
            if (!nameEl) return;
            const displayName = nameEl.textContent.trim();
            if (!displayName) return;
            const avatar = item.querySelector('.participants-item__avatar');
            if (!avatar) return;
            const key = avatar.tagName === 'IMG' ? avatar.src : avatar.textContent.trim();
            if (key) map[key] = displayName;
        });
    };

    const buildMap = () => {
        const map = { ...window.__zbotParticipantMap };
        buildFromTiles(map);  // fast — tiles always present
        buildFromPanel(map);  // accurate — overwrites if panel is open
        window.__zbotParticipantMap = map;
    };

    // Attach MutationObserver to participants panel container when visible
    const attachObserver = () => {
        const container = document.querySelector(
            ".ReactVirtualized__Grid__innerScrollContainer[role='rowgroup']"
        );
        if (container && container !== window.__zbotParticipantContainer) {
            if (window.__zbotParticipantObserver) window.__zbotParticipantObserver.disconnect();
            const obs = new MutationObserver(() => buildMap());
            obs.observe(container, { childList: true, subtree: true });
            window.__zbotParticipantObserver = obs;
            window.__zbotParticipantContainer = container;
            buildMap();
        }
    };

    // Poll every 500ms — tiles are cheap to scan, names resolve in <1s
    window.__zbotParticipantPoller = setInterval(() => {
        attachObserver();
        buildMap();
    }, 500);

    // Run immediately + quick retries to catch React render completing
    attachObserver(); buildMap();
    setTimeout(() => { attachObserver(); buildMap(); }, 300);
    setTimeout(() => { attachObserver(); buildMap(); }, 800);
})();
"""

_CAPTION_OBSERVER_JS = """
(() => {
    // Tear down any previous global observer + poller (safe to re-inject)
    if (window.__zbotCaptionGlobalObs) {
        window.__zbotCaptionGlobalObs.disconnect();
        window.__zbotCaptionGlobalObs = null;
    }
    if (window.__zbotCaptionPoller) {
        clearInterval(window.__zbotCaptionPoller);
        window.__zbotCaptionPoller = null;
    }

    if (!window.__zbotBotStartTime) {
        window.__zbotBotStartTime = Date.now();
    }

    // ── Dedup state — survives re-injections ──────────────────────────────────
    // WeakMap keyed by DOM element (auto-GC'd when element is removed).
    // Persist on window so periodic re-injection doesn't re-emit old captions.
    if (!window.__zbotLastSeenByEl) {
        window.__zbotLastSeenByEl = new WeakMap();
    }
    const lastSeenByEl = window.__zbotLastSeenByEl;

    // String-keyed dedup for text that already went through the pipeline.
    // Catches cases where Zoom replaces DOM elements but keeps the same text.
    if (!window.__zbotRecentTexts) {
        window.__zbotRecentTexts = new Map();  // text → timestamp
    }
    const recentTexts = window.__zbotRecentTexts;
    const RECENT_TTL = 10000;  // 10 s — ignore identical text within this window

    // ── Selector list (try in order, use first that returns elements) ──────────
    const CAPTION_SELECTORS = [
        // Zoom Workplace (June 2026) — live-transcription-subtitle__box is the live container
        '.live-transcription-subtitle__box span',
        '.live-transcription-subtitle__box div',
        '.live-transcription-subtitle__box [class*="item"]',
        '.live-transcription-subtitle__box > *',
        '[class*="live-transcription-subtitle__box"] span',
        '[class*="live-transcription-subtitle__box"] div',
        // Zoom web client lt-subtitle-wrap (observed in production May 2026)
        '.lt-subtitle-wrap span',
        '.lt-subtitle-wrap [class*="item"]',
        '.lt-subtitle-wrap > *',
        '[class*="lt-subtitle"] span',
        '[class*="lt-subtitle"] [class*="item"]',
        // Classic selectors
        '.live-transcription-subtitle__item',
        '[class*="live-transcription-subtitle__item"]',
        '[class*="subtitle__item"]',
        '.live-transcription-subtitle__on-open [class*="item"]',
        '#live-transcription-subtitle [class*="item"]',
        '#live-transcription-subtitle span',
        '[class*="live-transcription"] [class*="item"]',
        '[class*="live-transcription"] span',
        '[class*="live-transcription"] div',
        '[class*="caption"] [class*="item"]',
        // Additional selectors for newer Zoom web client versions
        '[class*="transcription"] [class*="item"]',
        '[class*="transcription"] span',
        '[class*="SubtitleItem"]',
        '[class*="subtitleItem"]',
        '[class*="CaptionItem"]',
        '[class*="captionItem"]',
        '[id*="transcript"] span',
        '[id*="caption"] span',
        '[aria-label*="transcript" i] span',
        '[aria-label*="caption" i] span',
    ];

    // Resolve icon element → full participant name (falls back to initials)
    const getSpeakerFromIcon = (iconEl) => {
        if (!iconEl) return '';
        const map = window.__zbotParticipantMap || {};
        if (iconEl.tagName === 'IMG') return map[iconEl.src] || '';
        const abbrev = iconEl.textContent.trim();
        return map[abbrev] || abbrev;
    };

    const getSpeakerForItem = (item) => {
        const iconEl = item.querySelector(
            '.zmu-data-selector-item__icon, .zmu-caption-speaker-icon, [class*="speaker-icon"], [class*="avatar"]'
        );
        if (iconEl) return getSpeakerFromIcon(iconEl);
        let el = item.parentElement;
        for (let i = 0; i < 4 && el; i++, el = el.parentElement) {
            const icon = el.querySelector('.zmu-data-selector-item__icon, [class*="speaker-icon"]');
            if (icon) return getSpeakerFromIcon(icon);
        }
        return window.__zbotSpeaker || '';
    };

    let diagCounter = 0;

    const checkChanges = () => {
        const now = Date.now();

        // Prune stale entries from recentTexts every ~30 checks
        if (diagCounter % 30 === 0 && recentTexts.size > 50) {
            for (const [k, ts] of recentTexts) {
                if (now - ts > RECENT_TTL) recentTexts.delete(k);
            }
        }

        for (const sel of CAPTION_SELECTORS) {
            const items = document.querySelectorAll(sel);
            if (items.length === 0) continue;

            items.forEach(span => {
                const text = (span.innerText || '').trim();
                if (!text) return;

                // Skip if this exact element already emitted this text
                if (text === (lastSeenByEl.get(span) || '')) return;
                lastSeenByEl.set(span, text);

                // Skip if identical text was emitted recently (handles DOM replacement)
                const dedupKey = text.toLowerCase();
                const lastEmit = recentTexts.get(dedupKey);
                if (lastEmit && now - lastEmit < RECENT_TTL) return;
                recentTexts.set(dedupKey, now);

                const speaker = getSpeakerForItem(span);
                console.log('CAPTION: ' + JSON.stringify([{
                    speaker,
                    text,
                    time: parseFloat(((now - window.__zbotBotStartTime) / 1000).toFixed(2)),
                }]));
            });
            return;
        }

        diagCounter++;
        if (diagCounter % 30 === 1) {
            const found = [];
            document.querySelectorAll('[class*="transcription"],[class*="subtitle"],[class*="caption"],[id*="transcription"],[id*="caption"],[class*="lt-subtitle"]').forEach(el => {
                found.push({
                    tag: el.tagName,
                    id: el.id || '',
                    cls: (el.className || '').toString().slice(0, 80),
                    txt: (el.innerText || '').trim().slice(0, 50),
                    html: (el.innerHTML || '').slice(0, 200),
                    children: el.children.length,
                });
            });
            console.log('CAPTION_DIAG: ' + JSON.stringify({ msg: 'no selector matched', found }));
        }
    };

    let __zbotDebounceTimer = null;
    const debouncedCheck = () => {
        if (__zbotDebounceTimer) return;
        __zbotDebounceTimer = setTimeout(() => {
            __zbotDebounceTimer = null;
            checkChanges();
        }, 50);
    };

    window.__zbotCaptionGlobalObs = new MutationObserver(debouncedCheck);
    window.__zbotCaptionGlobalObs.observe(document.body, { childList: true, subtree: true });

    window.__zbotCaptionPoller = setInterval(checkChanges, 500);

    checkChanges();
    console.log('CAPTION_DIAG: ' + JSON.stringify({ msg: 'observer installed' }));
})();
"""


# ── Teams-specific JavaScript ─────────────────────────────────────────────────

_TEAMS_PARTICIPANT_OBSERVER_JS = """
(() => {
    if (window.__zbotTeamsParticipantPoller) {
        clearInterval(window.__zbotTeamsParticipantPoller);
        window.__zbotTeamsParticipantPoller = null;
    }

    if (!window.__zbotParticipantMap) window.__zbotParticipantMap = {};

    const buildFromRoster = (map) => {
        // Participants panel (open or closed — Teams renders both)
        document.querySelectorAll(
            '[data-tid="participant-item"] [data-tid="display-name"], ' +
            '[data-cid="roster-participant"] [data-tid="display-name"], ' +
            '[data-tid="display-name"]'
        ).forEach(el => {
            const name = el.textContent?.trim();
            if (!name) return;
            map[name] = name;
            // Also map initials (1–3 chars) → full name for fallback resolution
            const parts = name.split(/\\s+/).map(w => w[0] || '');
            const joined = parts.join('').toUpperCase();
            for (let len = 1; len <= 3 && len <= joined.length; len++) {
                const key = joined.slice(0, len);
                if (key && !map[key]) map[key] = name;
            }
        });
        window.__zbotRoster = Object.values(map).filter(v => v.length > 1);
    };

    const buildMap = () => {
        const map = { ...window.__zbotParticipantMap };
        buildFromRoster(map);
        window.__zbotParticipantMap = map;
    };

    window.__zbotTeamsParticipantPoller = setInterval(buildMap, 1000);
    buildMap();
    setTimeout(buildMap, 500);
})();
"""

_TEAMS_CAPTION_OBSERVER_JS = """
(() => {
    // Tear down any previous observer + poller (safe to re-inject)
    if (window.__zbotCaptionGlobalObs) {
        window.__zbotCaptionGlobalObs.disconnect();
        window.__zbotCaptionGlobalObs = null;
    }
    if (window.__zbotCaptionPoller) {
        clearInterval(window.__zbotCaptionPoller);
        window.__zbotCaptionPoller = null;
    }

    if (!window.__zbotBotStartTime) window.__zbotBotStartTime = Date.now();
    if (!window.__zbotSeenEntries) window.__zbotSeenEntries = new WeakMap();
    if (!window.__zbotRecentTexts) window.__zbotRecentTexts = new Map();
    const seenEntries = window.__zbotSeenEntries;
    const recentTexts = window.__zbotRecentTexts;
    const RECENT_TTL  = 10000;

    const emit = (speaker, text, now) => {
        if (!text || text.length < 3) return;
        const dedupKey = ((speaker || '') + '|' + text).toLowerCase();
        const lastEmit = recentTexts.get(dedupKey);
        if (lastEmit && now - lastEmit < RECENT_TTL) return;
        recentTexts.set(dedupKey, now);
        console.log('CAPTION: ' + JSON.stringify([{
            speaker: speaker || '',
            text,
            time: parseFloat(((now - window.__zbotBotStartTime) / 1000).toFixed(2)),
        }]));
    };

    const getText = (el) => (el?.innerText || el?.textContent || '').trim();

    // Scan leaf text nodes inside a container element and emit any changes.
    // Returns true if at least one leaf had new text.
    const scanLeaves = (container, speaker, now) => {
        let hit = false;
        container.querySelectorAll('span, p, div').forEach(leaf => {
            if (leaf.children.length > 0) return;
            const text = getText(leaf);
            if (!text || text.length < 3) return;
            const prev = seenEntries.get(leaf);
            if (text === prev) return;
            seenEntries.set(leaf, text);
            emit(speaker, text, now);
            hit = true;
        });
        return hit;
    };

    let diagCounter = 0;

    const checkChanges = () => {
        const now = Date.now();
        if (diagCounter % 60 === 0 && recentTexts.size > 100) {
            for (const [k, ts] of recentTexts) {
                if (now - ts > RECENT_TTL) recentTexts.delete(k);
            }
        }
        diagCounter++;

        // ── Strategy 0: data-tid caption container (most version-stable) ─────────
        // Try all known Teams caption container data-tid values across versions.
        // Once the container is found, scan closed-caption-entry children first,
        // then fall back to leaf-node scan. Returns as soon as the container fires.
        const CAPTION_CONTAINER_TIDS = [
            'closed-captions-container',
            'closed-captions-renderer',
            'caption-container',
            'captions-renderer',
            'captions-panel',
            'closed-caption-window',
            'live-captions-container',
        ];
        for (const tid of CAPTION_CONTAINER_TIDS) {
            const container = document.querySelector('[data-tid="' + tid + '"]');
            if (!container) continue;

            // Sub-strategy: entry elements with speaker + text data-tids
            const entries = container.querySelectorAll(
                '[data-tid="closed-caption-entry"], [data-tid*="caption-entry"]'
            );
            if (entries.length > 0) {
                entries.forEach(entry => {
                    const speakerEl = entry.querySelector(
                        '[data-tid*="speaker"], [class*="speaker"], [class*="Speaker"]'
                    );
                    const textEl = entry.querySelector(
                        '[data-tid*="caption-text"], [data-tid*="captionText"], ' +
                        '[class*="caption-text"], [class*="captionText"]'
                    );
                    // If no dedicated text element, use the entry itself minus the speaker name
                    const text = getText(textEl || entry);
                    const speaker = getText(speakerEl) || window.__zbotSpeaker || '';
                    const prev = seenEntries.get(entry);
                    if (text && text !== prev) {
                        seenEntries.set(entry, text);
                        emit(speaker, text, now);
                    }
                });
                return;
            }

            // Sub-strategy: no entry children — scan all leaf nodes in the container
            if (scanLeaves(container, window.__zbotSpeaker || '', now)) return;
            // Container found but currently empty — return to avoid falling through
            // to diag (Teams renders the container before text arrives)
            return;
        }

        // ── Strategy 1: aria-live in CAPTION CONTEXT ONLY ───────────────────────
        // IMPORTANT: Do NOT use bare [aria-live] — it matches notification banners
        // ("Recording started", "X joined") which block Strategy 2 from running.
        // Only match aria-live elements nested inside caption-related containers.
        const CAPTION_ARIA_LIVE_SELS = [
            '[data-tid*="caption"] [aria-live]',
            '[data-tid*="Caption"] [aria-live]',
            '[class*="caption" i] [aria-live]',
            '[aria-label*="caption" i] [aria-live]',
        ];
        let ariaHit = false;
        for (const sel of CAPTION_ARIA_LIVE_SELS) {
            document.querySelectorAll(sel).forEach(el => {
                const text = getText(el);
                if (!text || text.length < 3) return;
                const prev = seenEntries.get(el);
                if (text === prev) return;
                seenEntries.set(el, text);
                let speaker = window.__zbotSpeaker || '';
                const nameEl = (el.closest('[data-tid*="caption"]') || el.parentElement || el)
                    .querySelector('[class*="name" i], [class*="speaker" i], [data-tid*="speaker"]');
                if (nameEl) speaker = getText(nameEl) || speaker;
                emit(speaker, text, now);
                ariaHit = true;
            });
        }
        if (ariaHit) return;

        // ── Strategy 2: data-tid="closed-caption-entry" at any DOM depth ────────
        const ccEntries = document.querySelectorAll(
            '[data-tid="closed-caption-entry"], [data-tid*="caption-entry"]'
        );
        if (ccEntries.length > 0) {
            ccEntries.forEach(entry => {
                const speakerEl = entry.querySelector(
                    '[data-tid="closed-caption-speaker-name"], [data-tid*="speaker-name"], ' +
                    '[class*="speaker"]'
                );
                const textEl = entry.querySelector(
                    '[data-tid="closed-caption-text"], [data-tid*="caption-text"], ' +
                    '[class*="caption-text"], [class*="captionText"]'
                );
                const text = getText(textEl) || getText(entry);
                const speaker = getText(speakerEl) || window.__zbotSpeaker || '';
                const prev = seenEntries.get(entry);
                if (text && text !== prev) {
                    seenEntries.set(entry, text);
                    emit(speaker, text, now);
                }
            });
            return;
        }

        // ── Strategy 3: class-based container scan ───────────────────────────────
        const CLASS_CONTAINER_SELS = [
            '[class*="closedCaption"]',
            '[class*="closed-caption"]',
            '[class*="CaptionsPanel"]',
            '[class*="captions-panel"]',
            '[class*="captionPanel"]',
            '[class*="LiveCaptions"]',
            '[class*="liveCaptions"]',
            '[class*="subtitle"]',
        ];
        for (const sel of CLASS_CONTAINER_SELS) {
            const containers = document.querySelectorAll(sel);
            if (containers.length === 0) continue;
            let hit = false;
            containers.forEach(container => {
                if (scanLeaves(container, window.__zbotSpeaker || '', now)) hit = true;
            });
            if (hit) return;
        }

        // ── Diagnostic every ~15s (only fires when no strategy matched) ──────────
        if (diagCounter % 30 === 1) {
            const found = [];
            document.querySelectorAll('[aria-live], [data-tid*="caption"], [data-tid*="Caption"]').forEach(el => {
                found.push({
                    tag: el.tagName,
                    tid: el.getAttribute('data-tid') || '',
                    live: el.getAttribute('aria-live') || '',
                    cls: (el.className || '').toString().slice(0, 60),
                    txt: getText(el).slice(0, 60),
                });
            });
            console.log('CAPTION_DIAG: ' + JSON.stringify({
                msg: 'teams: no caption nodes found',
                found: found.slice(0, 10),
            }));
        }
    };

    const debouncedCheck = (() => {
        let t = null;
        return () => {
            if (t) return;
            t = setTimeout(() => { t = null; checkChanges(); }, 50);
        };
    })();

    window.__zbotCaptionGlobalObs = new MutationObserver(debouncedCheck);
    window.__zbotCaptionGlobalObs.observe(document.body, {
        childList: true, subtree: true, characterData: true,
    });

    window.__zbotCaptionPoller = setInterval(checkChanges, 500);
    checkChanges();
    console.log('CAPTION_DIAG: ' + JSON.stringify({ msg: 'teams caption observer installed (v4)' }));

    // 8s DOM snapshot — caption panel should be visible by now if captions were enabled.
    // Shows ALL data-tid*caption elements and aria-live regions for offline debugging.
    setTimeout(() => {
        const snapshot = [];
        document.querySelectorAll('[data-tid*="caption"], [data-tid*="Caption"]').forEach(el => {
            snapshot.push({
                type: 'caption-tid',
                tid: el.getAttribute('data-tid') || '',
                tag: el.tagName,
                cls: (el.className || '').toString().slice(0, 60),
                txt: getText(el).slice(0, 80),
                children: el.children.length,
            });
        });
        document.querySelectorAll('[aria-live]').forEach(el => {
            snapshot.push({
                type: 'aria-live',
                live: el.getAttribute('aria-live'),
                tag: el.tagName,
                tid: el.getAttribute('data-tid') || '',
                cls: (el.className || '').toString().slice(0, 60),
                txt: getText(el).slice(0, 80),
            });
        });
        console.log('CAPTION_DIAG: ' + JSON.stringify({
            msg: 'teams: 8s DOM snapshot',
            found: snapshot.slice(0, 20),
        }));
    }, 8000);
})();
"""


# ── CaptionTranscriber ────────────────────────────────────────────────────────

# Zoom emits its own status lines into the caption stream (not real speech).
# Drop these so they don't pollute the transcript / Kafka. Conservative
# patterns anchored to Zoom's exact system wording to avoid nuking real talk.
_SYSTEM_CAPTION_RE = re.compile(
    r"(turned on live transcription|turned off live transcription|"
    r"enabled live transcription|live transcription is on|"
    r"this meeting is being recorded|recording (has )?(started|stopped)|"
    r"has (joined|left) the meeting|is now the host|"
    r"caption(s)? (are|is) (now )?(on|off|enabled|disabled))",
    re.IGNORECASE,
)


def _is_system_caption(text: str) -> bool:
    """True if a caption line is a Zoom system notification, not real speech."""
    return bool(_SYSTEM_CAPTION_RE.search(text or ""))


class CaptionTranscriber:
    """
    Transcribes Zoom or Teams meetings by scraping live captions from the DOM.

    Architecture:
      Playwright page (browser)
        → injected MutationObserver watches the platform's caption container
        → console.log("CAPTION: [{speaker, text, time}]")
        → Python page.on("console") handler parses payload
        → pushes (speaker, text) to transcript_queue

    Supports platform="zoom" (default) and platform="teams".

    Usage in manager.py (async):
        transcriber = CaptionTranscriber(transcript_queue, loop, platform="teams")
        await transcriber.start(bot_page)   # must be PlaywrightPage
        ...
        transcriber.stop()

    Drop-in complement to AudioTranscriber — same transcript_queue interface.
    Does NOT require a microphone or Whisper model.
    """

    def __init__(
        self,
        transcript_queue: asyncio.Queue,
        loop: asyncio.AbstractEventLoop,
        platform: str = "zoom",
        bot_name: str = "",
    ) -> None:
        self._queue = transcript_queue
        self._loop = loop
        self._platform = platform
        self._bot_name = (bot_name or "").strip()
        self._raw_page = None          # raw playwright Page object
        self._console_handler = None
        self._reinject_task: asyncio.Task | None = None  # periodic observer refresh
        # Python-side dedup — last N caption texts to skip exact repeats
        self._recent_captions: dict[str, float] = {}  # text_lower → timestamp
        self._RECENT_TTL = 8.0  # seconds
        # Bot self-echo suppression: Zoom captions the bot's own TTS voice.
        # We drop captions that arrive while the bot is speaking (+ a tail,
        # since Zoom captions lag the audio by a second or two).
        self._tts_active: bool = False
        self._tts_active_until: float = 0.0
        self._TTS_TAIL_S = 4.0

    def set_tts_active(self, active: bool) -> None:
        """Mark when the bot is speaking so we can drop its own captioned echo.

        Mirrors AudioTranscriber.set_tts_active. On deactivate we keep a short
        tail because Zoom's live captions arrive a beat after the audio.
        """
        import time as _t
        self._tts_active = active
        if not active:
            self._tts_active_until = _t.monotonic() + self._TTS_TAIL_S

    def _is_bot_echo(self, speaker: str | None, text: str) -> bool:
        """True if this caption is the bot hearing its own voice.

        Two signals: (1) TTS was active (or within the tail window) when the
        caption arrived; (2) the caption speaker matches the bot — including
        Zoom's avatar-initial form (e.g. 'Z' for 'ZBot').
        """
        import time as _t
        if self._tts_active or _t.monotonic() < self._tts_active_until:
            return True
        spk = (speaker or "").strip().lower()
        bot = self._bot_name.lower()
        if not spk or not bot:
            return False
        if spk == bot or spk == "bot":
            return True
        # Zoom shows the avatar INITIAL for the bot (single char = first letter).
        if len(spk) == 1 and bot.startswith(spk):
            return True
        return False

    async def start(self, bot_page) -> None:
        """
        Enable Zoom captions and inject DOM observers.

        Must be called with a live PlaywrightPage after the bot has joined.
        Registers a console-event listener that parses CAPTION: payloads and
        pushes (speaker, text) tuples to the shared transcript_queue.
        """
        # Import here to avoid circular deps & keep audio.py clean
        from app.bot.adapters.playwright_browser import PlaywrightPage

        if not isinstance(bot_page, PlaywrightPage):
            log.warning(
                "[CaptionTranscriber] Requires PlaywrightAdapter — captions disabled"
            )
            return

        self._raw_page = bot_page.page  # playwright.async_api.Page

        # Register console listener BEFORE injecting JS so we don't miss early events
        def _on_console(msg) -> None:
            if msg.type != "log":
                return
            text = msg.text
            if text.startswith("CAPTION_DIAG: "):
                try:
                    diag = json.loads(text[14:])
                    found = diag.get('found', diag.get('related', []))
                    log.warning("[caption] DIAG %s | DOM elements: %s",
                                diag.get('msg', ''), found[:5])
                except Exception:
                    log.warning("[caption] DIAG: %s", text[14:100])
                return
            if not text.startswith("CAPTION: "):
                return
            try:
                captions = json.loads(text[9:])   # strip "CAPTION: " prefix
                for cap in captions:
                    speaker = cap.get("speaker") or None
                    caption_text = (cap.get("text") or "").strip()
                    if not caption_text:
                        continue
                    # Drop Zoom system notifications (e.g. "You have turned on
                    # live transcription") — not real speech.
                    if _is_system_caption(caption_text):
                        log.debug("[caption] system msg skipped: %s", caption_text[:60])
                        continue
                    # Drop the bot's own voice captioned back to us (speaker 'Z'
                    # avatar-initial, or captured while the bot was speaking).
                    if self._is_bot_echo(speaker, caption_text):
                        log.debug("[caption] bot echo skipped [%s]: %s",
                                  speaker or "?", caption_text[:60])
                        continue
                    # Python-side dedup: skip identical text within TTL
                    import time as _time
                    _now = _time.monotonic()
                    _key = caption_text.lower()
                    _last = self._recent_captions.get(_key)
                    if _last and _now - _last < self._RECENT_TTL:
                        log.debug("[caption] dup suppressed (python): %s", caption_text[:50])
                        continue
                    self._recent_captions[_key] = _now
                    # Prune stale entries
                    if len(self._recent_captions) > 100:
                        cutoff = _now - self._RECENT_TTL
                        self._recent_captions = {
                            k: v for k, v in self._recent_captions.items() if v > cutoff
                        }
                    log.info("[caption] ✅ [%s]: %s", speaker or "?", caption_text)
                    self._loop.call_soon_threadsafe(
                        self._queue.put_nowait, (speaker, caption_text)
                    )
            except Exception as exc:
                log.debug("[CaptionTranscriber] console parse error: %s", exc)

        self._console_handler = _on_console
        self._raw_page.on("console", _on_console)

        # Note: live captions are enabled by the adapter's join() before we get here.

        # Select the right JS pair for the platform
        if self._platform == "teams":
            participant_js = _TEAMS_PARTICIPANT_OBSERVER_JS
            caption_js = _TEAMS_CAPTION_OBSERVER_JS
            log.info("[CaptionTranscriber] platform=teams — using Teams DOM selectors")
        else:
            participant_js = _PARTICIPANT_OBSERVER_JS
            caption_js = _CAPTION_OBSERVER_JS
            log.info("[CaptionTranscriber] platform=zoom — using Zoom DOM selectors")

        # Inject JS: participant map observer (avatar/initials → full name)
        await self._inject(bot_page.page, participant_js, "participant-map-observer")

        # Inject JS: caption DOM observer
        await self._inject(bot_page.page, caption_js, "caption-observer")

        # Periodically re-inject the caption observer as a safety net.
        # The platform's SPA can replace DOM subtrees silently; re-injection
        # tears down and replaces the global observer+poller with a fresh one.
        self._reinject_task = asyncio.create_task(
            self._periodic_reinject(bot_page.page, caption_js), name="caption-reinject"
        )

        log.info("[CaptionTranscriber] started — watching DOM live captions (%s)", self._platform)

    def stop(self) -> None:
        """Remove the console listener and cancel background tasks."""
        if self._reinject_task and not self._reinject_task.done():
            self._reinject_task.cancel()
        self._reinject_task = None
        if self._raw_page and self._console_handler:
            try:
                self._raw_page.remove_listener("console", self._console_handler)
            except Exception:
                pass
        self._raw_page = None
        self._console_handler = None
        log.info("[CaptionTranscriber] stopped")

    # ── Private helpers ──────────────────────────────────────────────────────

    async def _periodic_reinject(self, page, caption_js: str) -> None:
        """Re-inject the caption observer every 60 s as a belt-and-suspenders guard.

        The JS observer is idempotent (tears down previous instance first), so
        this is safe to run repeatedly.  Handles edge cases where the platform SPA
        navigation or a React full-subtree replacement silently kills the observer.
        """
        try:
            while True:
                await asyncio.sleep(60)
                await self._inject(page, caption_js, "caption-observer (refresh)")
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            log.warning("[CaptionTranscriber] periodic reinject error: %s", exc)

    async def _inject(self, page, js: str, label: str) -> None:
        try:
            await page.evaluate(js)
            log.info("[CaptionTranscriber] %s injected", label)
        except Exception as exc:
            log.warning("[CaptionTranscriber] %s injection failed: %s", label, exc)
