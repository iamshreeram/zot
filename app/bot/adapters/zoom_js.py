"""
zoom_js.py — JavaScript snippets injected into the Zoom Web Client DOM.

Kept in a separate module so zoom_adapter.py stays under the 600-line cap.
All constants are plain strings — no side-effects at import time.
"""

# ── Speaker tracker (MutationObserver) ───────────────────────────────────
# Replaces __BOT_NAME__ at injection time with repr(bot_name).

SPEAKER_TRACKER_JS = """
(() => {
    const BOT_NAME = __BOT_NAME__;
    window.__zbotSpeaker = window.__zbotSpeaker || null;
    window.__zbotRoster  = window.__zbotRoster  || [];

    function enrichMap(fullName) {
        if (!fullName) return;
        if (!window.__zbotParticipantMap) window.__zbotParticipantMap = {};
        const initials = fullName.split(/\\s+/).map(w => w[0]||'').join('').slice(0,3).toUpperCase();
        if (initials && !window.__zbotParticipantMap[initials]) {
            window.__zbotParticipantMap[initials] = fullName;
        }
        window.__zbotParticipantMap[fullName] = fullName;
    }

    function setSpeaker(name) {
        if (!name) return;
        const clean = name.trim();
        if (!clean || clean.toLowerCase() === BOT_NAME.toLowerCase()) return;
        enrichMap(clean);
        if (window.__zbotSpeaker !== clean) {
            window.__zbotSpeaker = clean;
            console.debug('[zbot] speaker ->', clean);
        }
    }

    function checkActiveTile() {
        const f = document.querySelector('.speaker-bar-container__video-frame--active');
        if (!f) return;
        const el = f.querySelector('.video-avatar__avatar-name, .video-avatar__avatar-footer span');
        const n = el?.innerText?.trim();
        if (n) setSpeaker(n);
    }

    function checkAvatarShadow() {
        for (const av of document.querySelectorAll('.video-avatar__avatar')) {
            const s = window.getComputedStyle(av).boxShadow || '';
            if (!s || s === 'none' || !s.includes('inset')) continue;
            const el = av.querySelector('.video-avatar__avatar-name, .video-avatar__avatar-footer span');
            const n = el?.innerText?.trim();
            if (n) { setSpeaker(n); return; }
        }
    }

    function checkAriaLabels() {
        const el = document.querySelector('[aria-label$=" is speaking"]');
        if (!el) return;
        const r = (el.getAttribute('aria-label')||'').replace(/ is speaking$/i,'').trim();
        if (r) setSpeaker(r);
    }

    function refreshRoster() {
        const names = new Set();
        document.querySelectorAll('.video-avatar__avatar-name, .video-avatar__avatar-footer span')
            .forEach(el => {
                const t = el.innerText?.trim();
                if (t && t.toLowerCase() !== BOT_NAME.toLowerCase()) {
                    names.add(t); enrichMap(t);
                }
            });
        window.__zbotRoster = Array.from(names);
    }

    function checkAll() {
        checkActiveTile();
        if (window.__zbotSpeaker) return;
        checkAvatarShadow();
        if (window.__zbotSpeaker) return;
        checkAriaLabels();
    }

    if (window.__zbotObserver) window.__zbotObserver.disconnect();
    const obs = new MutationObserver(() => { checkAll(); refreshRoster(); });
    obs.observe(document.body, {
        childList: true, subtree: true, attributes: true,
        attributeFilter: ['class', 'aria-label', 'style'],
    });
    window.__zbotObserver = obs;
    if (window.__zbotTimer) clearInterval(window.__zbotTimer);
    window.__zbotTimer = setInterval(() => { checkAll(); refreshRoster(); }, 500);
    checkAll(); refreshRoster();
})();
"""

# ── Chat observer (MutationObserver) ─────────────────────────────────────
# Called with (botNameLower) as argument.

CHAT_OBSERVER_JS = """
(botNameLower) => {
    if (window.__zbotChatObserver) return;
    var RE = new RegExp('@?' + botNameLower + '|hey\\\\s+bot', 'i');
    // Broad selectors covering standard layout + screen-share layout + future layouts
    var MSG_SEL = '[class*="chat-message"], [class*="chat-item"], [class*="msg-item"], [class*="chatItem"], [class*="message-item"]';
    var TEXT_SEL = '[class*="chat-message__text"], [class*="message-item__text"], [class*="msg-text"], [class*="chatMessage__text"], [class*="msgContent"]';
    var SENDER_SEL = '[class*="sender"], [class*="display-name"], [class*="chat-message__name"], [class*="chatMessage__name"], [class*="authorName"]';
    var extract = function(el) {
        var t = el.querySelector(TEXT_SEL) || el;
        var s = el.querySelector(SENDER_SEL);
        var text = t.textContent.trim();
        if (!text) return null;
        // When Zoom groups consecutive messages from the same sender, the second+
        // messages have no sender element in the DOM.  Walk up to the parent group
        // to find the sender label — if still missing, fall back to 'Unknown'.
        if (!s) {
            var group = el.parentElement;
            for (var i = 0; i < 4 && group; i++, group = group.parentElement) {
                s = group.querySelector(SENDER_SEL);
                if (s) break;
            }
        }
        // Strip Zoom UI chrome appended after the actual message text:
        // "msg text 💬 Sender to Everyone11:13 AM 💬 to 💬 Everyone..."
        // Note: Zoom sometimes omits the space before the timestamp.
        text = text.split(/\s*to\s+Everyone/i)[0]
                   .replace(/\s*\d{1,2}:\d{2}\s*(?:AM|PM).*$/i, '')
                   .trim();
        if (!text) return null;
        return { sender: s ? s.textContent.trim() : 'Unknown', text: text };
    };
    var process = function(el) {
        if (el.__zbotSeen) return;
        el.__zbotSeen = true;
        var msg = extract(el);
        if (!msg) return;
        console.log('CHATMSG: ' + JSON.stringify({ sender: msg.sender, text: msg.text, isMention: RE.test(msg.text) }));
    };
    // Always observe document.body so we catch chat messages regardless of
    // which layout Zoom is using (standard, screen-share, webinar, etc.)
    var o = new MutationObserver(function(ms) {
        ms.forEach(function(m) {
            m.addedNodes.forEach(function(n) {
                if (n.nodeType !== 1) return;
                var cls = typeof n.className === 'string' ? n.className : '';
                if (/chat-message|chat-item|msg-item|chatItem|message-item/i.test(cls)) process(n);
                n.querySelectorAll(MSG_SEL).forEach(process);
            });
        });
    });
    o.observe(document.body, { childList: true, subtree: true });
    window.__zbotChatObserver = o;
    // Process any messages already in the DOM
    document.querySelectorAll(MSG_SEL).forEach(process);
}
"""


# Resilient chat-send fallback: find the chat editor regardless of Zoom's
# current DOM, set the text, and submit. Called as evaluate(CHAT_SEND_JS, text).
CHAT_SEND_JS = r"""
(text) => {
  try {
    const sels = [
      "[contenteditable='true'][aria-label*='message' i]",
      "[contenteditable='true'][aria-placeholder*='message' i]",
      "[contenteditable='true'][aria-placeholder*='type' i]",
      "[contenteditable='true'][aria-placeholder*='chat' i]",
      "[contenteditable='true'][role='textbox']",
      "div.chat-rtf-box__editor [contenteditable='true']",
      "textarea[aria-label*='chat' i]",
      "textarea[aria-label*='message' i]",
      "textarea[placeholder*='message' i]"
    ];
    let el = null;
    for (const s of sels) { const e = document.querySelector(s); if (e) { el = e; break; } }
    if (!el) return false;
    el.focus();
    const tag = el.tagName;
    if (tag === 'TEXTAREA' || tag === 'INPUT') {
      const proto = tag === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype
                                       : window.HTMLInputElement.prototype;
      const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
      setter.call(el, text);
      el.dispatchEvent(new Event('input', { bubbles: true }));
    } else {
      el.textContent = '';
      let inserted = false;
      try { inserted = document.execCommand('insertText', false, text); } catch (e) {}
      if (!inserted || !el.textContent) { el.textContent = text; }
      el.dispatchEvent(new InputEvent('input', { bubbles: true, data: text, inputType: 'insertText' }));
    }
    const opts = { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true };
    el.dispatchEvent(new KeyboardEvent('keydown', opts));
    el.dispatchEvent(new KeyboardEvent('keypress', opts));
    el.dispatchEvent(new KeyboardEvent('keyup', opts));
    return true;
  } catch (e) { return false; }
}
"""
