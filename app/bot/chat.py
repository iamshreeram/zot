"""
chat.py — LLM-powered chat reply engine for ZBot.

Responsibilities:
  - Maintain a rolling buffer of recent chat messages
  - Detect @mentions of the bot name in chat or transcribed speech
  - Call the configured LLM (OpenAI-compatible API or Ollama) to generate a reply
  - Debounce replies so the bot doesn't spam
  - Return the reply string for the caller to send + optionally speak
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
from collections import deque
from typing import Awaitable, Callable

import httpx
from openai import AsyncOpenAI
from sqlalchemy import select

from app.bot.persona import (
    Persona,
    build_system_prompt,
    get_all_ack_phrases as _persona_all_ack_phrases,
    get_persona,
    inject_verbal_tic,
    pick_ack,
    pick_greeting,
)
from app.config import settings

log = logging.getLogger(__name__)


def _extract_first_name(name: str) -> str:
    """Return a usable first name from a speaker string, or '' if not usable.

    Skips initials (e.g. 'TL', 'ABC') — all-uppercase, no spaces, ≤4 chars.
    These are Zoom avatar abbreviations, not real names.
    """
    if not name or name.lower() in ("unknown", "", "participant", "someone"):
        return ""
    # Looks like initials — skip (e.g. "TL", "JD", "APJ")
    if name == name.upper() and len(name.replace(" ", "")) <= 4 and " " not in name:
        return ""
    return name.split()[0]


# Legacy SYSTEM_PROMPT kept as fallback — persona.build_system_prompt() is preferred
SYSTEM_PROMPT = """
You are {bot_name}, a real person on a Zoom call.
You're warm, sharp, and genuinely engaged. Talk naturally.
Keep responses to 1-3 sentences. Use contractions. No markdown.
Never start with your own name, labels, or brackets.
"""

# Quick spoken acknowledgements while the LLM processes the real reply.
# Spoken only — never sent to chat — so the meeting doesn't feel laggy.
#
# Each ack has a keyword pattern + phrase so the response MATCHES what was said.
# _pick_ack() scans top-down and returns the first match.
# Order matters: specific patterns before broad categories.

_ACK_RULES: list[tuple[re.Pattern, str]] = [
    # ── Greetings (must be first — don't overthink a hello) ───────────────
    (re.compile(r"^(hi|hey|hello|howdy)\b", re.I),                     "Hey!"),
    (re.compile(r"^good morning", re.I),                                "Good morning!"),
    (re.compile(r"^good afternoon", re.I),                              "Good afternoon!"),
    (re.compile(r"^good evening", re.I),                                "Good evening!"),

    # ── Specific task verbs ────────────────────────────────────────────
    (re.compile(r"\b(explain|describe|walk.?through)\b", re.I),         "Sure, let me explain..."),
    (re.compile(r"\b(help|assist|support)\b", re.I),                    "Of course!"),
    (re.compile(r"\b(fix|debug|solve|troubleshoot)\b", re.I),           "Let me look into that..."),
    (re.compile(r"\b(build|create|make|write|generate)\b", re.I),       "On it!"),
    (re.compile(r"\b(find|search|look.?up|check)\b", re.I),             "Let me check..."),
    (re.compile(r"\b(show|display|list|give me)\b", re.I),              "Sure!"),
    (re.compile(r"\b(update|change|modify|edit)\b", re.I),              "Got it!"),
    (re.compile(r"\b(run|deploy|execute|start|launch)\b", re.I),        "On it!"),
    (re.compile(r"\b(review|look at|take a look)\b", re.I),             "Let me take a look..."),
    (re.compile(r"\b(compare|diff|difference)\b", re.I),                "Good question, let me compare..."),

    # ── Opinion / thought questions ───────────────────────────────────
    (re.compile(r"\bwhat do you think\b", re.I),                        "Hmm, let me think..."),
    (re.compile(r"\b(should we|should I|would you)\b", re.I),           "Good question..."),
    (re.compile(r"\b(opinion|thoughts|take on)\b", re.I),               "Hmm, interesting..."),

    # ── Broad question words (after specific patterns) ────────────────
    (re.compile(r"\bhow\b", re.I),                                      "Good question..."),
    (re.compile(r"\bwhy\b", re.I),                                      "Let me think..."),
    (re.compile(r"\bwhat\b", re.I),                                     "Let me check..."),
    (re.compile(r"\bwhen\b", re.I),                                     "One sec..."),
    (re.compile(r"\bwhere\b", re.I),                                    "Let me find that..."),
    (re.compile(r"\bwho\b", re.I),                                      "Let me check..."),
    (re.compile(r"\?", re.I),                                           "Good question..."),

    # ── Polite requests ──────────────────────────────────────────────
    (re.compile(r"^(please|can you|could you)\b", re.I),                "Sure!"),
    (re.compile(r"\b(thanks|thank you)\b", re.I),                       "You're welcome!"),
]

# ── Ultimate fallback ──────────────────────────────────────────────────
_ACK_FALLBACK_PHRASE = "One sec..."

# Speak a filler ack only when the request is at least this many words (wake-word
# stripped). Short mentions reply fast enough that a filler is just noise.
_ACK_MIN_WORDS = 6

# Summarize-specific acks — spoken while the summary is being generated
_ACK_SUMMARIZE = [
    "Summarizing now...",
    "Give me a moment...",
    "On it, pulling up the summary...",
]
# Spoken after the summary is sent to chat
_ACK_SUMMARY_DONE = [
    "Summary's in the chat!",
    "Done! Check the chat.",
]


def all_ack_phrases() -> list[str]:
    """Return every unique ack phrase — used by warm_ack_cache() at startup."""
    phrases: list[str] = []
    seen: set[str] = set()
    # Rule-based acks
    for _, phrase in _ACK_RULES:
        if phrase not in seen:
            seen.add(phrase)
            phrases.append(phrase)
    # Fallback
    if _ACK_FALLBACK_PHRASE not in seen:
        phrases.append(_ACK_FALLBACK_PHRASE)
    # Summarize acks
    for p in _ACK_SUMMARIZE:
        if p not in seen:
            seen.add(p)
            phrases.append(p)
    # Summary done acks
    for p in _ACK_SUMMARY_DONE:
        if p not in seen:
            seen.add(p)
            phrases.append(p)
    return phrases


# Detect summarise/recap requests — checked before the generic LLM path
_RE_SUMMARIZE = re.compile(
    r"summar(ize|ise|y)|recap|key points?|action items?|"
    r"what (did|was) (we|the (meeting|call)|discussed)|"
    r"what('s| is| was) (discussed|covered|said|talked about)|"
    r"give (me )?(a |the )?(summary|overview|recap)|"
    r"meeting (summary|notes|recap|overview)|"
    r"(summarize|recap) (the )?(meeting|call|discussion)",
    re.IGNORECASE,
)


def _is_complex_request(text: str) -> bool:
    """Only speak a filler ack for longer / complex requests.

    Short mentions (e.g. "hey bot", "thanks") get an instant reply anyway, so a
    spoken filler there just adds noise and risks interrupting. Longer asks take
    the LLM a moment, so the humanising "one sec..." filler earns its place.
    Threshold is word count of the request with the wake-word prefix stripped.
    """
    t = re.sub(r"@?\w*bot\b[,:]?\s*", "", (text or "").strip(), flags=re.I).strip()
    return len(t.split()) >= _ACK_MIN_WORDS


def _pick_ack(text: str) -> str:
    """Pick a contextual ack by scanning _ACK_RULES top-down.

    First regex match wins.  This is deterministic — the same input
    always produces the same ack — which makes caching effective and
    the bot feel consistent rather than random.
    """
    t = text.strip()
    # Strip the bot mention prefix so patterns match the actual request
    t = re.sub(r"@?\w*bot\b[,:]?\s*", "", t, flags=re.I).strip()
    for pattern, phrase in _ACK_RULES:
        if pattern.search(t):
            return phrase
    return _ACK_FALLBACK_PHRASE


class ChatReplyEngine:
    """
    Stateful LLM chat reply engine for one meeting session.
    Mirrors bot-rerun-ap's scheduleLLMReply pattern:
      - True debounce (timer resets on each new mention, fires on last one)
      - Regex-based @mention detection
      - Self-contained: calls reply_fn / speak_fn directly when reply is ready

    Usage:
        engine = ChatReplyEngine(
            bot_name="ZBot",
            meeting_db_id=42,
            reply_fn=lambda text: adapter.send_chat_message(page, text),
            speak_fn=session.speak,
        )
        await engine.on_chat_message(sender="Alice", text="@ZBot what's 2+2?")
    """

    def __init__(
        self,
        bot_name: str,
        meeting_db_id: int | None = None,
        reply_fn: Callable[[str], Awaitable[None]] | None = None,
        speak_fn: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self.bot_name        = bot_name
        self._bot_lower      = bot_name.lower()
        self._meeting_db_id  = meeting_db_id
        self._reply_fn       = reply_fn   # called with reply text when ready
        self._speak_fn       = speak_fn   # called with reply text for TTS
        # Rolling buffer of last 15 chat messages for LLM context
        self._buffer: deque[str] = deque(maxlen=15)
        # True debounce — asyncio task that resets on each new trigger
        self._debounce_task: asyncio.Task | None = None
        self._debounce_s: float = settings.chat_reply_debounce_ms / 1000.0
        # Reusable LLM client — lazily created, then cached for connection reuse
        self._llm_client: AsyncOpenAI | None = None
        self._llm_model: str = ""
        # Dedupe: track last seen message keys to avoid re-processing
        self._seen_texts: deque[str] = deque(maxlen=50)
        # Cooldowns — prevent repeated firing of one-shot handlers within N seconds
        self._action_items_last_s: float = 0.0   # monotonic time of last action items request
        self._summarize_last_s: float = 0.0       # monotonic time of last summarize request
        # Last action items list posted to chat — avoid posting identical list twice
        self._last_action_items_posted: str = ""
        # Last reply the bot actually spoke — used for local "repeat that" handling
        # (re-speak without going to the brain).
        self._last_reply: str = ""
        # Per-speaker: text length that has already triggered a reply.
        # on_voice_mention checks only the NEW suffix (text[offset:]) for a mention,
        # so growing captions don't fire the bot twice for the same utterance.
        self._voice_replied_offset: dict[str, int] = {}
        # Strong refs for fire-and-forget tasks — prevents GC mid-execution
        self._background_tasks: set[asyncio.Task] = set()
        # Mention regex: @BotName, zoom bot, hey bot, \bbot\b + any BOT_ALIASES
        # Matches: "hey nova", "@nova", "zbot", "hey bot", "bot" etc.
        escaped = re.escape(self._bot_lower)
        pattern = rf"@?\b{escaped}\b|@?zoom\s*bot|hey\s+bot|hey\s+zoom\s*bot|\bbot\b"
        for alias in settings.bot_aliases.split(","):
            alias = alias.strip()
            if alias:
                pattern += rf"|@?\b{re.escape(alias.lower())}\b"
        self._mention_re = re.compile(pattern, re.IGNORECASE)

        # ── Conversation Mode ───────────────────────────────────────────────
        # After responding to someone, stay "engaged" so they don't need
        # to say "Hey ZBot" for follow-up questions.
        self._engaged_speaker: str | None = None        # lowercase speaker name
        self._engaged_until: float = 0.0                 # monotonic time when engagement expires
        self._engaged_turns: int = 0                     # count of exchanges in current conversation
        self._pending_speaker: str | None = None         # speaker we're about to reply to
        # Solo mode: when only one human is in the meeting (1-on-1 with the bot),
        # respond to ALL speech without requiring a wake word. Set by the
        # manager's participant poller. Whisper mis-hears the wake word too often
        # for it to be reliable in a 1-on-1, so this makes the bot conversational.
        self.solo_mode: bool = False

        # #82 (accurate): we persist an authoritative reply row (exact text +
        # correlation_id) at reply-time. Keep the normalized text of recent
        # replies so the manager can drop the Whisper-captured echo, and stash
        # the cid of the latest Kafka reply for the Q&A persist step.
        self._recent_reply_norms: deque[str] = deque(maxlen=10)
        self._last_kafka_cid: str | None = None

        # ── Rolling per-meeting summary memory (#83) ────────────────────────
        # Folds older transcript into a bounded summary so long meetings stay
        # context-aware. Feature-flagged (meeting_memory_enabled).
        from app.bot.meeting_memory import MeetingMemory
        self._memory = MeetingMemory(
            fold_every=settings.meeting_memory_fold_every,
            max_summary_chars=settings.meeting_memory_max_chars,
        )
        self._memory_fed_rows: int = 0   # transcript rows already fed into memory

    def add_to_buffer(self, sender: str, text: str) -> None:
        """Record a chat message in the context buffer (without triggering a reply)."""
        self._buffer.append(f"[{sender}]: {text}")

    # ── Conversation Mode helpers ─────────────────────────────────────────

    def _is_engaged(self, speaker: str) -> bool:
        """
        Check if the bot is currently engaged in conversation with this speaker.
        Returns True if:
          - conversation_mode_enabled is True
          - speaker matches the engaged speaker (case-insensitive)
          - engagement hasn't timed out
          - max turns hasn't been exceeded (if configured)
        """
        if not settings.conversation_mode_enabled:
            return False
        if not self._engaged_speaker:
            return False
        if speaker.lower() != self._engaged_speaker:
            return False

        import time
        now = time.monotonic()
        if now > self._engaged_until:
            log.info("[chat]  Conversation mode expired for %s", speaker)
            self._disengage()
            return False

        max_turns = settings.conversation_mode_max_turns
        if max_turns > 0 and self._engaged_turns >= max_turns:
            log.info("[chat]  Max conversation turns (%d) reached for %s", max_turns, speaker)
            self._disengage()
            return False

        return True

    def _engage_speaker(self, speaker: str) -> None:
        """
        Start or extend conversation mode with a speaker.
        Resets the timeout and increments turn count.
        """
        if not settings.conversation_mode_enabled:
            return

        import time
        speaker_lower = speaker.lower()

        # New conversation or same speaker continuing
        if self._engaged_speaker != speaker_lower:
            self._engaged_speaker = speaker_lower
            self._engaged_turns = 1
            log.info("[chat]  Conversation mode started with %s (timeout=%ds)",
                     speaker, settings.conversation_mode_timeout_s)
        else:
            self._engaged_turns += 1
            log.info("[chat]  Conversation mode extended with %s (turn %d)",
                     speaker, self._engaged_turns)

        self._engaged_until = time.monotonic() + settings.conversation_mode_timeout_s

    def _disengage(self) -> None:
        """End conversation mode."""
        if self._engaged_speaker:
            log.info("[chat]  Conversation mode ended with %s", self._engaged_speaker)
        self._engaged_speaker = None
        self._engaged_until = 0.0
        self._engaged_turns = 0

    async def on_chat_message(self, sender: str, text: str) -> None:
        """
        Process an incoming chat message.
        Schedules a debounced LLM reply if the bot is mentioned.
        Fire-and-forget — reply is delivered via reply_fn/speak_fn.
        """
        # Deduplicate — Playwright polling may surface the same message twice
        key = f"{sender}:{text}"
        if key in self._seen_texts:
            return
        self._seen_texts.append(key)

        # Filter: ignore own messages (Zoom returns bot's replies as "You" or bot_name).
        # Must happen BEFORE add_to_buffer so the bot's own replies never
        # pollute the LLM context window.
        sender_lower = sender.lower()
        if sender_lower in (self._bot_lower, "you"):
            return

        self.add_to_buffer(sender, text)

        if not settings.llm_chat_reply_enabled:
            return

        # Check if bot is mentioned OR if we're in conversation mode with this sender
        has_mention = bool(self._mention_re.search(text))
        is_engaged = self._is_engaged(sender)

        if not has_mention and not is_engaged:
            return

        # Log how the bot was triggered
        if has_mention:
            trigger_reason = "mention"
        else:
            trigger_reason = f"conversation mode (turn {self._engaged_turns + 1})"

        from app.bot.intent import classify
        intent = classify(text)

        if intent == "action_items":
            import time as _t
            if _t.monotonic() - self._action_items_last_s < 8.0:
                log.debug("[chat] action_items cooldown — skipping repeat request")
                return
            self._action_items_last_s = _t.monotonic()
            log.info("[chat] 📋 Action items intent in chat from %s", sender)
            _task = asyncio.create_task(self._handle_action_items_request())
            self._background_tasks.add(_task)
            _task.add_done_callback(self._background_tasks.discard)
            return

        if intent == "summarize":
            import time as _t
            if _t.monotonic() - self._summarize_last_s < 30.0:
                log.debug("[chat] summarize cooldown — skipping repeat request")
                return
            self._summarize_last_s = _t.monotonic()
            log.info("[chat] 📋 Summarize intent in chat from %s", sender)
            _task = asyncio.create_task(self._handle_summarize_request())
            self._background_tasks.add(_task)
            _task.add_done_callback(self._background_tasks.discard)
            return

        first_name = _extract_first_name(sender)
        name_ctx = f"Address them by their first name ({first_name}). " if first_name else ""

        log.info("[chat] Chat trigger from %s (%s) - scheduling reply...", sender, trigger_reason)
        self._pending_speaker = sender  # track for conversation mode
        self._schedule_reply(
            f'{name_ctx}{sender} said in chat: "{text}". Reply directly and conversationally.',
            raw_text=text,
            speak_ack=False,
        )

    async def on_voice_mention(self, speaker: str, text: str) -> None:
        """
        Process a transcribed speech segment.
        Schedules a debounced LLM reply if:
          - The bot is mentioned by voice, OR
          - Conversation mode is active with this speaker
        Fire-and-forget — reply is delivered via reply_fn/speak_fn.

        Dedup: captions grow incrementally (each update is a longer merged
        string).  We only check the NEW suffix — text beyond the length that
        already triggered a reply — for a fresh bot mention.  This prevents
        "Hey Nova, how do we start?" from re-triggering on every subsequent
        caption update that just appends more of Alice's continued speech.
        """
        if not settings.llm_chat_reply_enabled:
            return

        # Only inspect the portion of the text that is new since the last reply.
        # If the caption text is shorter than the saved offset the speaker has
        # started a fresh utterance — reset so the new sentence is fully checked.
        speaker_key = speaker or ""
        offset = self._voice_replied_offset.get(speaker_key, 0)
        if len(text) <= offset:
            # New utterance — clear the stale offset
            self._voice_replied_offset.pop(speaker_key, None)
            offset = 0
        new_suffix = text[offset:]

        # Check if bot is mentioned OR if we're in conversation mode with this speaker
        has_mention = bool(self._mention_re.search(new_suffix))
        is_engaged = self._is_engaged(speaker)

        if not has_mention and not is_engaged and not self.solo_mode:
            return

        # Log how the bot was triggered
        if has_mention:
            trigger_reason = "mention"
        elif is_engaged:
            trigger_reason = f"conversation mode (turn {self._engaged_turns + 1})"
        else:
            trigger_reason = "solo mode (1-on-1, no wake word needed)"

        from app.bot.intent import classify
        intent = classify(text)

        log.info(
            "[chat] intent=%s | text=%r",
            intent, text[:80],
        )

        # Local intent: "can you repeat that?" — ZBot re-speaks its last reply
        # itself. No brain call, instant, exact same words (works even if the
        # brain is down). Audio only; we don't re-post to chat.
        if intent == "repeat":
            self._voice_replied_offset[speaker_key] = len(text)  # mark utterance seen
            if self._last_reply and self._speak_fn:
                log.info("[chat] \U0001f501 Repeat request from %s — re-speaking last reply", speaker)
                _task = asyncio.create_task(self._speak_streamed(self._last_reply))
                self._background_tasks.add(_task)
                _task.add_done_callback(self._background_tasks.discard)
            elif self._speak_fn:
                log.info("[chat] repeat requested but nothing to repeat yet")
                _task = asyncio.create_task(
                    self._speak_streamed("Sorry, I haven't said anything yet."))
                self._background_tasks.add(_task)
                _task.add_done_callback(self._background_tasks.discard)
            return

        if intent == "action_items":
            import time as _t
            if _t.monotonic() - self._action_items_last_s < 8.0:
                log.debug("[chat] action_items cooldown — skipping repeat voice request")
                return
            self._action_items_last_s = _t.monotonic()
            log.info("[chat] 📋 Action items intent by voice from %s", speaker)
            _task = asyncio.create_task(self._handle_action_items_request())
            self._background_tasks.add(_task)
            _task.add_done_callback(self._background_tasks.discard)
            return

        if intent == "summarize":
            import time as _t
            if _t.monotonic() - self._summarize_last_s < 30.0:
                log.debug("[chat] summarize cooldown — skipping repeat voice request")
                return
            self._summarize_last_s = _t.monotonic()
            log.info("[chat] 📋 Summarize intent by voice from %s", speaker)
            _task = asyncio.create_task(self._handle_summarize_request())
            self._background_tasks.add(_task)
            _task.add_done_callback(self._background_tasks.discard)
            return

        first_name = _extract_first_name(speaker)
        name_ctx = f"Address them by their first name ({first_name}). " if first_name else ""

        # Mark this speaker's full text length as "seen" — future caption
        # updates that only extend the same utterance won't re-trigger a reply.
        self._voice_replied_offset[speaker_key] = len(text)

        log.info("[chat] Voice trigger from %s (%s) - scheduling reply...", speaker, trigger_reason)
        self._pending_speaker = speaker  # track for conversation mode
        self._schedule_reply(
            f'{name_ctx}{speaker or "Someone"} just said: "{text}". Reply directly and conversationally.',
            raw_text=text,
        )

    # ── Private ────────────────────────────────────────────────────────────────

    def _schedule_reply(
        self,
        instruction: str,
        raw_text: str = "",
        speak_ack: bool = True,
    ) -> None:
        """
        True debounce — mirrors bot-rerun-ap's scheduleLLMReply / clearTimeout pattern.
        Cancels any pending task and schedules a fresh one.
        Only the LAST trigger within the debounce window fires.

        speak_ack controls whether an audible ack phrase is spoken immediately.
        Set to True for voice mentions, False for typed chat mentions.
        raw_text is the original spoken/typed text, used to pick a context-aware ack.
        """
        is_first = self._debounce_task is None or self._debounce_task.done()
        if self._debounce_task and not self._debounce_task.done():
            self._debounce_task.cancel()
        self._debounce_task = asyncio.create_task(
            self._debounced_reply(instruction)
        )
        # Speak ack immediately on the first trigger only — voice mentions only,
        # and only for longer/complex requests (short asks reply fast; a filler
        # there is just noise and risks interrupting).
        if is_first and speak_ack and self._speak_fn and _is_complex_request(raw_text):
            _task = asyncio.create_task(self._fire_ack(raw_text))
            self._background_tasks.add(_task)
            _task.add_done_callback(self._background_tasks.discard)

    async def _fire_ack(self, raw_text: str = "") -> None:
        """Speak a contextual ack phrase immediately — runs concurrently with debounce.

        Only speaks if the phrase is in the pre-warmed TTS cache (instant
        playback).  A slow ack (≈2.4s TTS generation) is worse than no ack
        because it arrives AFTER the LLM reply starts generating, creating
        an awkward overlap.
        """
        from app.bot.tts import get_cached_ack

        ack = _pick_ack(raw_text)

        # Only speak if we have a cache hit — skip slow TTS entirely
        if not get_cached_ack(ack):
            log.info("[chat] ⏭️  Ack '%s' not in cache — skipping (would be too slow)", ack)
            return

        log.info("[chat] 🔔 Ack: %s", ack)
        try:
            await self._speak_fn(ack)
        except Exception as exc:
            log.warning("[chat] Ack speak_fn failed: %s", exc)

    async def _handle_summarize_request(self) -> None:
        """
        Dedicated handler for summarize/recap voice or chat requests.

        Flow:
          1. Speak an immediate ack from the pre-warmed cache (~0ms)
          2. Fetch the full meeting transcript from the DB (no row limit)
          3. Call summarize_transcript() — proper summarizer prompt, max 600 tokens
          4. Send the full summary to Zoom chat via reply_fn
          5. Speak a short "done" confirmation (~0ms from cache)
        """
        # 1. Immediate spoken ack
        if self._speak_fn:
            ack = random.choice(_ACK_SUMMARIZE)
            log.info("[chat] 📋 Summarize ack: %s", ack)
            _task = asyncio.create_task(self._speak_fn(ack))
            self._background_tasks.add(_task)
            _task.add_done_callback(self._background_tasks.discard)

        # 2. Fetch full transcript
        transcript_text = await self._get_full_transcript()
        if not transcript_text.strip():
            msg = "No transcript available yet — nothing to summarize."
            log.info("[chat] 📋 %s", msg)
            if self._reply_fn:
                await self._reply_fn(msg)
            if self._speak_fn:
                await self._speak_fn("No transcript yet, keep talking!")
            return

        # 3. Generate summary using the dedicated summarizer (600 tokens, structured prompt)
        from app.bot.summarizer import summarize_transcript
        log.info("[chat] 📋 Generating summary for meeting %s (%d transcript chars)…",
                 self._meeting_db_id, len(transcript_text))
        summary = await summarize_transcript(transcript_text)

        # 4. Send summary to Zoom chat — split into chunks if > 900 chars
        #    (Zoom silently truncates messages over ~1000 chars)
        if self._reply_fn:
            CHUNK_SIZE = 900
            if len(summary) <= CHUNK_SIZE:
                await self._reply_fn(summary)
            else:
                # Split on paragraph boundaries to keep context intact
                chunks: list[str] = []
                current = ""
                for para in summary.split("\n\n"):
                    if len(current) + len(para) + 2 > CHUNK_SIZE and current:
                        chunks.append(current.strip())
                        current = para
                    else:
                        current = (current + "\n\n" + para).lstrip()
                if current.strip():
                    chunks.append(current.strip())
                for i, chunk in enumerate(chunks, 1):
                    prefix = f"[{i}/{len(chunks)}] " if len(chunks) > 1 else ""
                    await self._reply_fn(prefix + chunk)
                    if i < len(chunks):
                        await asyncio.sleep(0.5)  # brief gap between messages
            log.info("[chat] 📋 Summary sent to chat (%d chars)", len(summary))

        # 4b. Persist summary to DB so it appears on the meeting detail page
        if self._meeting_db_id:
            try:
                from app.database import SessionLocal
                from app.models import Meeting
                async with SessionLocal() as db:
                    row = await db.get(Meeting, self._meeting_db_id)
                    if row:
                        row.summary = summary
                        await db.commit()
                        log.info("[chat] 📋 Summary saved to DB for meeting %s", self._meeting_db_id)
            except Exception as exc:
                log.warning("[chat] 📋 Failed to save summary to DB: %s", exc)

        # 5. Speak short "done" confirmation
        if self._speak_fn:
            done_ack = random.choice(_ACK_SUMMARY_DONE)
            log.info("[chat] 📋 Summary done ack: %s", done_ack)
            await self._speak_fn(done_ack)

    async def _handle_action_items_request(self) -> None:
        """
        Handle action items request from voice or chat @mention.

        Flow:
          1. Speak immediate ack
          2. Get action items via BotSession (accumulated in-memory or bulk LLM extraction)
          3. Post formatted list to chat
          4. Speak short spoken summary
        """
        from app.bot.manager import get_bot_session

        # 1. Immediate spoken ack
        if self._speak_fn:
            _task = asyncio.create_task(self._speak_fn("Let me get the action items from this meeting."))
            self._background_tasks.add(_task)
            _task.add_done_callback(self._background_tasks.discard)

        # 2. Get action items via active bot session
        session = get_bot_session(self._meeting_db_id) if self._meeting_db_id else None
        if session:
            result = await session.get_action_items_reply()
        else:
            # Fallback: bulk extract from transcript — filter out bot lines first
            transcript_text = await self._get_full_transcript()
            bot_lower = self._bot_lower
            filtered = "\n".join(
                line for line in transcript_text.splitlines()
                if not line.lower().startswith(f"[{bot_lower}]")
            )
            from app.bot.action_items import format_action_items_list, get_all_action_items
            items = await get_all_action_items(filtered)
            result = format_action_items_list(items)

        # 3. Post to chat — skip if identical to last posted list (prevents double-posting)
        if self._reply_fn:
            if result != self._last_action_items_posted:
                self._last_action_items_posted = result
                await self._reply_fn(result)
                log.info("[chat] 📋 Action items sent to chat (%d chars)", len(result))
            else:
                log.debug("[chat] 📋 Action items unchanged — skipping duplicate post")

        # 4. Spoken summary
        if self._speak_fn:
            item_count = result.count("✅") + result.count("🔗")
            if item_count > 0:
                await self._speak_fn(f"I found {item_count} action item{'s' if item_count != 1 else ''}. Check the chat for details.")
            else:
                await self._speak_fn("No action items detected in this meeting so far.")

    async def _get_full_transcript(self) -> str:
        """
        Fetch ALL transcript rows for this meeting in chronological order.
        No row limit — used by the summarizer which needs the full context.
        """
        if not self._meeting_db_id:
            return ""
        try:
            from app.database import SessionLocal
            from app.models import Transcript

            async with SessionLocal() as db:
                result = await db.execute(
                    select(Transcript)
                    .where(Transcript.meeting_id == self._meeting_db_id)
                    .order_by(Transcript.created_at)
                )
                rows = result.scalars().all()

            if not rows:
                return ""

            lines = [f"[{r.speaker or 'Unknown'}]: {r.text}" for r in rows]
            return "\n".join(lines)
        except Exception as exc:
            log.warning("[chat] Could not fetch full transcript: %s", exc)
            return ""

    def _address_by_name(self, reply: str, speaker: str | None) -> str:
        """Optionally open the reply with the asker's first name (ZBot-owned).

        Rules (kept deliberately simple so it feels natural, not robotic):
          - only if a *real* first name is available (skips Unknown/initials),
          - only on the FIRST turn (not while already engaged in a back-and-forth),
          - never double-address if the reply already starts with the name.
        """
        if not settings.address_by_name_enabled or not reply or not speaker:
            return reply
        name = _extract_first_name(speaker)
        if not name:
            return reply
        # During an ongoing exchange we've likely already used their name — skip.
        if self._is_engaged(speaker):
            return reply
        # Already addresses them? leave it.
        if reply.lstrip().lower().startswith(name.lower()):
            return reply
        opener = random.choice([f"{name}, ", f"Hey {name}, ", f"So {name}, "])
        body = reply[0].lower() + reply[1:] if len(reply) > 1 else reply
        return f"{opener}{body}"

    async def _debounced_reply(self, instruction: str) -> None:
        """
        Wait debounce_s seconds, then fire the LLM call and deliver the reply.
        Ack is handled separately in _fire_ack (called immediately from _schedule_reply).

        Routes:
          KAFKA_ENABLED   → Kafka broker → input processor → response consumer
          default         → direct LLM call (OpenAI-compatible API or Ollama)
        """
        try:
            await asyncio.sleep(self._debounce_s)
            self._last_kafka_cid = None  # #82: reset per reply; set by _kafka_request

            log.info("[chat] _debounced_reply: kafka_enabled=%s", settings.kafka_enabled)
            if settings.kafka_enabled:
                # KAFKA-ONLY: when kafka_enabled, Kafka is the sole brain path.
                # If Kafka does not answer, the bot stays silent.
                reply = await self._kafka_request(instruction)
            # Direct LLM.
            # Streaming Ollama can return HTTP 200 and then hang while the
            # async iterator waits for chunks. Use non-streaming until that
            # path has a proper read/iteration timeout. Boring, but correct.
            else:
                reply = await self._generate_reply(instruction)

            if not reply:
                return

            # ZBot-owned: open with the asker's name when we know it (first turn).
            reply = self._address_by_name(reply, self._pending_speaker)
            self._last_reply = reply   # remember for local "repeat that" requests

            # #82 (accurate): persist authoritative Q&A BEFORE speaking, so the
            # Whisper echo (arriving during TTS) can be deduped against it.
            if self._last_kafka_cid:
                await self._persist_qa(self._pending_speaker, reply, self._last_kafka_cid)

            if self._reply_fn:
                await self._reply_fn(reply)
            if self._speak_fn:
                try:
                    await self._speak_streamed(reply)
                except Exception as exc:
                    log.error("[chat] speak_fn raised an exception: %s", exc, exc_info=True)

            # Engage speaker for conversation mode after successful reply
            if self._pending_speaker:
                self._engage_speaker(self._pending_speaker)
                self._pending_speaker = None

        except asyncio.CancelledError:
            pass  # superseded by a newer trigger - silently discard

    async def _speak_streamed(self, text: str) -> None:
        """Speak `text` sentence-by-sentence for low time-to-first-word.

        The Kafka/direct brain returns the whole reply at once. Synthesising one
        big WAV means the bot stays silent until the entire reply is generated.
        Splitting into sentences lets playback of sentence 1 start as soon as it's
        synthesised (short -> fast), while later sentences follow. With the kyutai
        daemon (model kept warm) per-sentence generation is sub-second.

        Sentences are spoken sequentially because manager.speak() holds a lock —
        concurrent calls would race and play out of order. Set
        TTS_SENTENCE_STREAMING=false to fall back to one-shot synthesis.
        """
        if not self._speak_fn:
            return
        if not settings.tts_sentence_streaming:
            await self._speak_fn(text)
            return

        # Split into sentences, then coalesce very short fragments so we don't
        # generate a separate clip for "Yes." / "OK." (overhead > benefit).
        raw = [s.strip() for s in self._SENTENCE_END.split(text) if s.strip()]
        sentences: list[str] = []
        for s in raw:
            if sentences and len(sentences[-1]) < 25:
                sentences[-1] = f"{sentences[-1]} {s}"
            else:
                sentences.append(s)

        if len(sentences) <= 1:
            await self._speak_fn(text)
            return

        log.info("[chat] \U0001f50a sentence-streaming reply in %d parts", len(sentences))
        for i, sentence in enumerate(sentences, 1):
            try:
                log.info("[chat] \U0001f50a part %d/%d: %s", i, len(sentences), sentence[:60])
                await self._speak_fn(sentence)
            except Exception as exc:
                log.warning("[chat] sentence-stream part %d failed: %s", i, exc)

    async def _kafka_request(self, instruction: str) -> str | None:
        """
        Publish a BotInputEvent to zbot.bot.input and await the reply on
        zbot.bot.response via a correlation-id-keyed asyncio.Future.
        Times out after 90 s; falls back to direct LLM on any error.
        """
        import uuid
        from app.kafka import pending
        from app.kafka.events import BotInputEvent
        from app.kafka.producer import TOPIC_INPUT, publish

        if not self._meeting_db_id:
            log.warning("[chat] _kafka_request: no meeting_db_id — Kafka-only mode, no reply")
            return None

        correlation_id = str(uuid.uuid4())
        persona = get_persona(settings.kyutai_voice)
        # ZBot OWNS the persona: send the brain a content-only prompt (no speech
        # patterns); we apply persona nuance to the reply ourselves below.
        system = build_system_prompt(persona, self.bot_name, include_persona=False)
        # ZBot OWNS the memory: attach our own transcript history (full
        # back-and-forth incl. the bot's turns) so the brain stays stateless.
        context = await self._get_transcript_context(include_bot=True)
        # Prepend the rolling meeting summary (#83) so the brain keeps continuity
        # on long meetings without us shipping the entire transcript.
        memory_block = await self._get_memory_context()
        if memory_block:
            context = f"{memory_block}\n\n{context}" if context else memory_block

        event = BotInputEvent(
            meeting_id=self._meeting_db_id,
            correlation_id=correlation_id,
            speaker="",
            text="",
            intent="chat",
            instruction=instruction,
            system_prompt=system,
            bot_name=self.bot_name,
            context=context,
        )

        fut = pending.register(correlation_id, self._meeting_db_id)
        try:
            await publish(TOPIC_INPUT, event)
            log.info("[chat] -> Kafka %s | cid=%s ctx=%d chars",
                     TOPIC_INPUT, correlation_id[:8], len(context))
            reply = await asyncio.wait_for(fut, timeout=settings.kafka_reply_timeout_s)
            if not reply:
                return None
            # ZBot-owned persona layer: apply nuance the brain was NOT told about.
            reply = inject_verbal_tic(reply, persona)
            log.info("[chat] <- Kafka reply: %s", reply[:80])
            # #82 (accurate): remember which request this reply answered; the
            # authoritative Q&A rows are persisted in _debounced_reply once the
            # final (persona/name-adjusted) reply text is known.
            self._last_kafka_cid = correlation_id
            return reply
        except asyncio.TimeoutError:
            log.warning("[chat] Kafka reply timed out cid=%s — Kafka-only mode, no reply", correlation_id[:8])
            pending.resolve(correlation_id, "")
            return None
        except Exception as exc:
            log.error("[chat] Kafka request failed: %s — Kafka-only mode, no reply", exc)
            return None

    async def _persist_qa(self, asker: str | None, reply: str, correlation_id: str) -> None:
        """Persist an accurate Q&A pair for threading (#82). Best-effort; never raises.

        - Tags the asker's most recent un-tagged transcript row with
          ``correlation_id`` (the question side). Falls back to the latest
          non-bot row when the asker is unknown.
        - Inserts an AUTHORITATIVE bot reply row: exact ``reply`` text +
          ``correlation_id`` (not the mangled Whisper echo).
        - Records the normalized reply so the manager can suppress the echo.

        Called BEFORE the reply is spoken, so the authoritative row exists
        before the Whisper echo arrives during TTS playback.
        """
        if not correlation_id or not self._meeting_db_id or not reply:
            return
        from app.bot.qa_threading import normalize
        # Record for echo-dedup first (cheap, and useful even if the DB write fails).
        self._recent_reply_norms.append(normalize(reply))
        try:
            from app.database import SessionLocal
            from app.models import Transcript

            async with SessionLocal() as db:
                # Question side: tag the asker's most recent un-tagged row.
                q = (
                    select(Transcript)
                    .where(Transcript.meeting_id == self._meeting_db_id)
                    .where(Transcript.correlation_id.is_(None))
                    .order_by(Transcript.created_at.desc())
                    .limit(25)
                )
                rows = (await db.execute(q)).scalars().all()
                asker_lower = (asker or "").strip().lower()
                chosen = None
                for r in rows:  # newest first
                    spk = (r.speaker or "").strip().lower()
                    if spk in (self._bot_lower, "bot"):
                        continue  # never tag a bot row as the question
                    if asker_lower and spk != asker_lower:
                        continue  # prefer the actual asker
                    chosen = r
                    break
                if chosen is None:  # asker not found — fall back to latest human row
                    for r in rows:
                        if (r.speaker or "").strip().lower() not in (self._bot_lower, "bot"):
                            chosen = r
                            break
                if chosen is not None:
                    chosen.correlation_id = correlation_id

                # Answer side: authoritative reply row with exact text + cid.
                db.add(Transcript(
                    meeting_id=self._meeting_db_id,
                    speaker=self.bot_name,
                    text=reply,
                    correlation_id=correlation_id,
                ))
                await db.commit()
        except Exception as exc:
            log.debug("[chat] _persist_qa failed: %s", exc)

    def is_bot_echo(self, fragment: str) -> bool:
        """True if a captured fragment echoes a recent authoritative reply (#82)."""
        from app.bot.qa_threading import is_echo_of_any
        return is_echo_of_any(fragment, self._recent_reply_norms)

    async def _get_transcript_context(self, include_bot: bool = False) -> str:
        """
        Fetch the last N transcript rows from the DB for this meeting and
        format them as '[Speaker]: text' lines — mirrors bot-rerun-ap's
        captionBuffer.  Returns an empty string if the feature is disabled
        or no meeting_db_id was provided.

        include_bot=True keeps the bot's own past replies in the context so the
        brain sees the full back-and-forth (better follow-ups). Default False
        (used by the direct-LLM path) filters them so the model doesn't parrot
        its own prior answers.
        """
        if not settings.llm_transcript_context_enabled:
            return ""
        if not self._meeting_db_id:
            return ""

        try:
            # Lazy import to avoid circular dependency at module load time
            from app.database import SessionLocal
            from app.models import Transcript

            async with SessionLocal() as db:
                result = await db.execute(
                    select(Transcript)
                    .where(Transcript.meeting_id == self._meeting_db_id)
                    .order_by(Transcript.created_at.desc())
                    .limit(settings.llm_transcript_context_lines)
                )
                rows = result.scalars().all()

            if not rows:
                return ""

            # Rows are DESC — reverse to chronological order.
            # Filter out the bot's own messages so it doesn't regurgitate
            # its previous replies (they're stored as speaker=bot_name).
            bot_lower = self._bot_lower
            lines = [
                f"[{r.speaker or 'Unknown'}]: {r.text}"
                for r in reversed(rows)
                if include_bot or (r.speaker or "").lower() != bot_lower
            ]
            return "\n".join(lines)

        except Exception as exc:
            log.debug("[chat] Could not fetch transcript context: %s", exc)
            return ""

    async def _get_memory_context(self) -> str:
        """Rolling per-meeting summary of everything older than the recent window (#83).

        Incrementally feeds new transcript rows into MeetingMemory and folds
        them into a bounded summary. Returns the summary block for prompt
        injection, or '' when disabled/empty. Never raises.
        """
        if not settings.meeting_memory_enabled or not self._meeting_db_id:
            return ""
        try:
            from app.database import SessionLocal
            from app.models import Transcript

            async with SessionLocal() as db:
                result = await db.execute(
                    select(Transcript)
                    .where(Transcript.meeting_id == self._meeting_db_id)
                    .order_by(Transcript.created_at.asc())
                    .offset(self._memory_fed_rows)
                )
                rows = result.scalars().all()

            if rows:
                bot_lower = self._bot_lower
                new_lines = [
                    f"[{r.speaker or 'Unknown'}]: {r.text}"
                    for r in rows
                    if (r.speaker or "").lower() != bot_lower
                ]
                self._memory_fed_rows += len(rows)   # advance past ALL fetched rows
                self._memory.add_lines(new_lines)
                if self._memory.should_fold():
                    await self._memory.fold()
            return self._memory.context_block()
        except Exception as exc:
            log.debug("[chat] memory context error: %s", exc)
            return ""

    # ── Shared LLM helpers ───────────────────────────────────────────────────────────────
    def _get_llm_client(self) -> tuple[AsyncOpenAI, str]:
        """Return (client, model_name) via the shared factory."""
        from app.bot.llm_client import make_llm_client
        client, model = make_llm_client()
        # Cache locally so callers can keep using self._llm_client / self._llm_model
        self._llm_client = client
        self._llm_model = model or ""
        return client, model or ""

    async def _build_llm_messages(self, instruction: str) -> list[dict]:
        """Build [system, user] messages for the LLM.

        Shared by both streaming and non-streaming paths so context
        construction stays DRY.
        """
        transcript_lines = await self._get_transcript_context(include_bot=True)
        memory_block = await self._get_memory_context()
        chat_lines = "\n".join(self._buffer) if self._buffer else "(no prior chat messages)"

        memory_prefix = f"{memory_block}\n\n" if memory_block else ""
        if transcript_lines:
            user_content = (
                f"{memory_prefix}"
                f"=== MEETING TRANSCRIPT (spoken) ===\n{transcript_lines}\n\n"
                f"=== CHAT MESSAGES ===\n{chat_lines}\n\n"
                f"{instruction}"
            )
        else:
            user_content = f"{memory_prefix}Recent chat:\n{chat_lines}\n\n{instruction}"

        persona = get_persona(settings.kyutai_voice)
        system = build_system_prompt(persona, self.bot_name)
        system += (
            "\n\nIMPORTANT: Give only the final spoken answer. "
            "Do not include planning, analysis, chain-of-thought, or reasoning. "
            "Do not think out loud."
        )

        return [
            {"role": "system", "content": system},
            {"role": "user",   "content": user_content},
        ]

    async def _generate_reply(self, instruction: str) -> str | None:
        """Non-streaming LLM call.  Used as fallback for non-timeout errors."""
        client, model = self._get_llm_client()
        if client is None:
            log.warning("[chat] No LLM configured — cannot generate reply")
            return None
        messages = await self._build_llm_messages(instruction)

        try:
            response = await asyncio.wait_for(
                client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0.7,
                    max_tokens=512,
                ),
                timeout=settings.llm_request_timeout_s,
            )
            reply = response.choices[0].message.content.strip()

            if not reply or re.fullmatch(r"[.\s\u2026\u22ef]+", reply):
                log.warning("[chat] LLM returned empty reply, skipping")
                return None

            persona = get_persona(settings.kyutai_voice)
            reply = inject_verbal_tic(reply, persona)

            log.info("[chat] 💬 LLM reply: %s", reply[:80])
            return reply

        except asyncio.TimeoutError:
            log.warning("[chat] LLM reply timed out (%ss)", settings.llm_request_timeout_s)
            return None
        except Exception as exc:
            log.warning("[chat] LLM reply failed: %s: %s", type(exc).__name__, exc)
            return None

    # ── Streaming LLM → chunked TTS ───────────────────────────────────────────

    _SENTENCE_END = re.compile(r'(?<=[.!?])\s+')

    async def _stream_reply_and_speak(self, instruction: str) -> str | None:
        """Stream LLM reply token-by-token, speaking each sentence as it completes.

        This dramatically reduces perceived latency: the bot starts talking
        within ~1–2s instead of waiting for the full reply.

        Falls back to the non-streaming _generate_reply only on connection
        errors — NOT on timeouts (if streaming times out, the same cold model
        will also time out non-streaming, doubling the wait pointlessly).
        """
        client, model = self._get_llm_client()
        if client is None:
            return await self._generate_reply(instruction)
        messages = await self._build_llm_messages(instruction)

        try:
            stream = await asyncio.wait_for(
                client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0.7,
                    max_tokens=512,
                    stream=True,
                ),
                timeout=settings.llm_request_timeout_s,
            )
        except asyncio.TimeoutError:
            # Model is cold / overloaded — no point trying non-streaming.
            log.warning("[chat] Streaming LLM timed out (%ss) — giving up", settings.llm_request_timeout_s)
            return None
        except Exception as exc:
            # Connection error, bad config, etc. — try non-streaming.
            log.warning(
                "[chat] Streaming LLM failed (%s: %s) — falling back to non-streaming",
                type(exc).__name__, exc,
            )
            return await self._generate_reply(instruction)

        # Accumulate tokens, speak each complete sentence in order.
        # We use sequential awaits (not create_task) because manager.speak()
        # has a _speak_lock — tasks would race for the lock and sentences
        # could play out of order.
        buffer = ""
        full_reply = ""
        chunks_spoken = 0

        try:
            async for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                buffer += delta

                # Split on sentence boundaries
                parts = self._SENTENCE_END.split(buffer)
                if len(parts) > 1:
                    for sentence in parts[:-1]:
                        sentence = sentence.strip()
                        if sentence:
                            full_reply += (" " if full_reply else "") + sentence
                            if self._speak_fn:
                                log.info("[chat] 🔊 Speaking chunk %d: %s",
                                         chunks_spoken + 1, sentence[:60])
                                await self._speak_fn(sentence)
                                chunks_spoken += 1
                    buffer = parts[-1]

            # Flush remaining buffer
            remainder = buffer.strip()
            if remainder:
                full_reply += (" " if full_reply else "") + remainder
                if self._speak_fn:
                    log.info("[chat] 🔊 Speaking final chunk: %s", remainder[:60])
                    await self._speak_fn(remainder)
                    chunks_spoken += 1

        except Exception as exc:
            log.warning("[chat] Stream reading error: %s", exc)
            if not full_reply:
                return await self._generate_reply(instruction)

        if not full_reply or re.fullmatch(r"[.\s\u2026\u22ef]+", full_reply):
            return None

        full_reply = inject_verbal_tic(full_reply, get_persona(settings.kyutai_voice))
        log.info("[chat] 💬 Streamed reply (%d chunks): %s", chunks_spoken, full_reply[:80])
        return full_reply
