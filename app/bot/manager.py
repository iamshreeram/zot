"""
manager.py - Orchestrates the lifecycle of a bot session.

Responsibilities:
  - Spin up the configured browser adapter + audio transcriber
  - Persist transcripts to DB
  - Poll for active speaker
  - Auto-stop when meeting ends
  - Global registry of active bots

The manager is 100% adapter-agnostic: it only touches BotPage and
MeetingPlatformAdapter from app.bot.adapters — zero Playwright
types leak in here.
"""

import asyncio
import json
import logging
import secrets
import time
from collections import deque
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.bot.action_items import (
    detect_action_item,
    format_action_item_chat,
    format_action_items_list,
    get_all_action_items,
)
from app.bot.adapters import BotPage, MeetingPlatformAdapter, get_adapter
from app.bot.qa_threading import is_bot_speaker
from app.bot.caption import CaptionTranscriber
from app.bot.chat import ChatReplyEngine, all_ack_phrases
from app.bot.tts import generate_audio_b64, warm_ack_cache
from app.bot.utils import find_new_text, merge_growing, wav_playback_seconds
from app.bot.zoom_api import zoom_api
from app.config import settings
from app.database import SessionLocal
from app.models import BotStatus, Meeting, Transcript

log = logging.getLogger(__name__)

# Kafka topic for real-time transcript segments
TOPIC_TRANSCRIPTS = "zbot.transcripts"


# Global registry: db meeting.id -> BotSession  (server-mode bots)
_active_bots: dict[int, "BotSession"] = {}
# Set of meeting IDs whose local agent has connected and is running
_active_local_agents: set[int] = set()
# Strong refs for module-level fire-and-forget tasks (launch, stop, etc.)
_global_background_tasks: set[asyncio.Task] = set()


class BotSession:
    """All runtime state for one active meeting bot."""

    def __init__(self, meeting_db_id: int, meeting_id: str, adapter: MeetingPlatformAdapter) -> None:
        self.meeting_db_id = meeting_db_id
        self.meeting_id = meeting_id  # raw meeting ID (for API calls)
        self.adapter = adapter
        self.page: BotPage | None = None
        # Listen-only / shadow mode: join muted, transcribe, NEVER emit audio.
        # Set by launch_bot before start(). speak() is short-circuited when True.
        self.listen_only: bool = False
        # Current mic state (best-effort mirror of Zoom's UI). Toggled via the
        # meeting page's mute button -> manager.set_bot_mute (#mute-toggle).
        self.muted: bool = False
        self.transcriber: "AudioTranscriber | CaptionTranscriber | None" = None  # type: ignore[assignment]
        self.transcript_queue: asyncio.Queue = asyncio.Queue()
        self._current_speaker: str | None = None
        self._speaker_last_changed: float = 0.0  # monotonic time
        self._last_human_speech_ts: float = 0.0  # monotonic: last real human utterance (turn-taking gate)
        self._known_participants: list[str] = []   # refreshed from Zoom API + roster
        # Keep hard task refs — asyncio can GC tasks without them
        self._persist_task: asyncio.Task | None = None
        self._watcher_task: asyncio.Task | None = None
        self._speaker_task: asyncio.Task | None = None
        self._participants_task: asyncio.Task | None = None
        self._chat_task: asyncio.Task | None = None
        self._consent_task: asyncio.Task | None = None
        self._kafka_task: asyncio.Task | None = None  # per-session Kafka response consumer
        # Chat reply engine (initialised in start() once bot_name is known)
        self._chat_engine: ChatReplyEngine | None = None
        self._bot_name: str = settings.bot_name
        # Serialise speak() calls — prevents ack and reply from overlapping
        # on the same WebRTC stream (second injection stomps the first).
        self._speak_lock = asyncio.Lock()
        # Raw Playwright page + console handler for CHATMSG events (for cleanup in stop())
        self._chat_raw_page = None
        self._chat_console_handler = None
        # Strong refs for fire-and-forget tasks — prevents GC mid-execution
        self._background_tasks: set[asyncio.Task] = set()
        # Recent bot chat messages — used to filter own replies that Zoom returns
        # with sender="Unknown" or "" instead of "You" / bot_name
        self._sent_chat_texts: deque[str] = deque(maxlen=30)
        # Action items accumulated during this session
        self._action_items: list[dict] = []
        # Dedup: set of lowered task descriptions already posted to chat
        self._action_item_seen: set[str] = set()
        # Kafka transcript streaming — monotonic sequence + stable session UUID
        self._transcript_seq: int = 0
        self._session_uuid: str = secrets.token_hex(16)

    def get_speaker(self) -> str | None:
        """Thread-safe read (CPython GIL makes str assignment atomic)."""
        return self._current_speaker

    async def start(
        self, meeting_id: str, passcode: str | None,
        bot_name: str, host_key: str | None,
    ) -> None:
        loop = asyncio.get_event_loop()
        self._bot_name = bot_name or settings.bot_name

        # 1. Browser join (via whichever adapter is configured)
        self.page = await self.adapter.join(
            meeting_id, passcode, bot_name, host_key,
            meeting_db_id=self.meeting_db_id,
        )
        await _set_status(self.meeting_db_id, BotStatus.ACTIVE)

        # Listen-only / shadow mode: adapters unmute at join so TTS can be
        # transmitted. Re-mute here so the bot appears muted in the roster.
        # speak() is also gated, so no audio is ever produced regardless.
        if self.listen_only and self.page:
            try:
                await self.adapter.mute_mic(self.page)
                log.info("[listen-only] meeting %s — joined MUTED (shadow mode)", self.meeting_db_id)
            except Exception as exc:
                log.warning("[listen-only] mute-at-join failed: %s", exc)

        # 2. Transcription — audio (Whisper) or DOM captions based on config
        if settings.transcription_source == "captions":
            log.info("Transcription source: DOM captions (PlaywrightAdapter)")
            self.transcriber = CaptionTranscriber(
                self.transcript_queue, loop,
                platform=self.adapter.platform,
                bot_name=self._bot_name,
            )
            await self.transcriber.start(self.page)

            # 2b. WebRTC audio fallback registered via add_init_script before
            # navigation — no action needed here, already wired in adapter.join().

            # 2c. Background CC retry — keep trying every 90s in case
            # the host enables CC after the bot joined.
            # First sleep is 90s to give users time to speak before we check.
            async def _cc_retry_loop() -> None:
                enable_cc = getattr(self.adapter, "_enable_live_captions", None)
                if not enable_cc or not self.page:
                    return
                for _ in range(7):            # up to ~10 min (7 x 90s)
                    await asyncio.sleep(90)
                    if not self.page:         # left the meeting
                        break
                    try:
                        # Stop retrying only when the Zoom Workplace CC container
                        # is actually in the DOM. Note: .lt-subtitle-wrap is always
                        # present (even CC-off), so we must NOT include it here.
                        has_cc = await self.page.page.evaluate(
                            "() => !!document.querySelector("
                            "'.live-transcription-subtitle__box'"
                            ")"
                        )
                        if has_cc:
                            log.info("[cc-retry] CC container found in DOM — captions active, stopping retry")
                            break
                        log.info("[cc-retry] No captions yet — retrying CC enable")
                        success = await enable_cc(self.page.page)
                        if success:
                            log.info("[cc-retry] CC enable returned True — stopping retry")
                            break
                    except Exception as _e:
                        log.debug("[cc-retry] %s", _e)

            asyncio.ensure_future(_cc_retry_loop())

        else:
            log.info("Transcription source: audio loopback + Whisper")
            from app.bot.audio import AudioTranscriber  # lazy: soundcard/whisper not installed in container
            self.transcriber = AudioTranscriber(
                self.transcript_queue, loop, get_speaker_fn=self.get_speaker
            )
            self.transcriber.start()

        # 3. Chat reply engine — open chat panel + send greeting (mirrors bot-rerun-ap sendChatGreeting)
        # reply_fn: called by the engine when a debounced LLM reply is ready
        async def _send_reply(text: str) -> None:
            send_chat = getattr(self.adapter, "send_chat_message", None)
            if send_chat and self.page:
                await send_chat(self.page, text)
                # Record sent text so _poll_chat can filter our own messages
                # even when Zoom returns them with sender="Unknown" or "" instead of "You"
                self._sent_chat_texts.append(text.strip())

        self._chat_engine = ChatReplyEngine(
            bot_name=self._bot_name,
            meeting_db_id=self.meeting_db_id,
            reply_fn=_send_reply,
            speak_fn=self.speak,
        )
        open_chat = getattr(self.adapter, "open_chat_panel", None)
        send_chat = getattr(self.adapter, "send_chat_message", None)
        if open_chat and self.page:
            # Wait for meeting UI to fully stabilize before attempting to open chat
            # This prevents race conditions where chat panel might not be ready yet
            await asyncio.sleep(2)
            
            await open_chat(self.page)
            if send_chat:
                # Use persona-aware greeting
                from app.bot.persona import get_persona, pick_greeting
                persona = get_persona(settings.kyutai_voice)
                voice_greeting = pick_greeting(persona, self._bot_name)
                if self.listen_only:
                    chat_greeting = (
                        f" {voice_greeting} I'm {self._bot_name}, joining in "
                        f"listen-only mode — muted, just transcribing this meeting."
                    )
                else:
                    chat_greeting = f" {voice_greeting} I'm {self._bot_name}, joining to transcribe this meeting."

                # Wait a bit more to ensure chat panel is fully open and ready to receive messages
                await asyncio.sleep(1)
                await send_chat(self.page, chat_greeting)
                self._sent_chat_texts.append(chat_greeting.strip())

                # Speak the greeting aloud (fire-and-forget so it doesn't block startup)
                # Skipped entirely in listen-only mode (bot never speaks).
                if settings.tts_enabled and not self.listen_only:
                    _t = asyncio.create_task(
                        self._speak_greeting(voice_greeting),
                        name=f"greeting-{self.meeting_db_id}",
                    )
                    self._background_tasks.add(_t)
                    _t.add_done_callback(self._background_tasks.discard)

        # Inject DOM chat observer + register console listener for CHATMSG events
        # Mirrors bot-rerun-ap's startChatObserver — detects messages instantly via MutationObserver
        start_chat_obs = getattr(self.adapter, "start_chat_observer", None)
        if start_chat_obs and self.page:
            await start_chat_obs(self.page, self._bot_name.lower())

            # Store raw page reference for cleanup in stop()
            from app.bot.adapters.playwright_browser import PlaywrightPage
            if isinstance(self.page, PlaywrightPage):
                self._chat_raw_page = self.page.page

                def _on_chatmsg(msg) -> None:
                    if msg.type != "log" or not msg.text.startswith("CHATMSG: "):
                        return
                    try:
                        data = json.loads(msg.text[9:])
                        sender = data.get("sender", "Unknown")
                        text = data.get("text", "")
                        if text and self._chat_engine:
                            # Persist chat message to transcript
                            self.transcript_queue.put_nowait(
                                (sender, f"💬 {text}")
                            )
                            _t = asyncio.create_task(
                                self._chat_engine.on_chat_message(sender, text)
                            )
                            self._background_tasks.add(_t)
                            _t.add_done_callback(self._background_tasks.discard)
                    except Exception as exc:
                        log.debug("[chat] CHATMSG parse error: %s", exc)

                self._chat_console_handler = _on_chatmsg
                self._chat_raw_page.on("console", _on_chatmsg)
                log.info("CHATMSG console listener registered")

        # 4. Background async tasks
        self._persist_task = asyncio.create_task(
            self._persist_transcripts(), name=f"persist-{self.meeting_db_id}"
        )
        self._watcher_task = asyncio.create_task(
            self._watch_meeting_end(), name=f"watcher-{self.meeting_db_id}"
        )
        self._speaker_task = asyncio.create_task(
            self._poll_speaker(), name=f"speaker-{self.meeting_db_id}"
        )
        self._participants_task = asyncio.create_task(
            self._poll_participants(), name=f"participants-{self.meeting_db_id}"
        )
        self._chat_task = asyncio.create_task(
            self._poll_chat(), name=f"chat-{self.meeting_db_id}"
        )

        # Auto-dismiss Zoom's 'meeting is being recorded' consent modal. It
        # blocks ALL interaction (mute button, etc.) and holds the bot's audio
        # until someone clicks Agree — so we watch for it and click it.
        self._consent_task = asyncio.create_task(
            self._watch_recording_consent(), name=f"consent-{self.meeting_db_id}"
        )

        # Kafka per-session response consumer (only when KAFKA_ENABLED=true)
        if settings.kafka_enabled:
            try:
                from app.kafka.consumer import run_response_consumer
                self._kafka_task = asyncio.create_task(
                    run_response_consumer(self.meeting_db_id, speak_fn=self.speak),
                    name=f"kafka-response-{self.meeting_db_id}",
                )
                log.info("[kafka] response consumer started for meeting %d", self.meeting_db_id)
            except Exception as exc:
                log.error(
                    "[kafka] failed to start response consumer for meeting %d: %s — "
                    "session continues without Kafka",
                    self.meeting_db_id, exc,
                )

        # Pre-generate all ack phrases in the background — after this completes
        # ack playback is ~0ms (cache hit instead of TTS generation).
        if settings.tts_enabled:
            _t = asyncio.create_task(
                warm_ack_cache(all_ack_phrases()),
                name=f"ack-cache-{self.meeting_db_id}",
            )
            self._background_tasks.add(_t)
            _t.add_done_callback(self._background_tasks.discard)
            log.info("[tts] Warming ack phrase cache in background (%d phrases)…",
                     len(all_ack_phrases()))

    async def stop(self) -> None:
        """Leave the meeting and clean everything up."""
        for task in (
            self._persist_task, self._watcher_task,
            self._speaker_task, self._participants_task,
            self._chat_task, self._kafka_task, self._consent_task,
        ):
            if task and not task.done():
                task.cancel()

        if self.transcriber:
            self.transcriber.stop()

        # Remove CHATMSG console listener
        if self._chat_raw_page and self._chat_console_handler:
            try:
                self._chat_raw_page.remove_listener("console", self._chat_console_handler)
            except Exception:
                pass
            self._chat_raw_page = None
            self._chat_console_handler = None

        if self.page:
            await self.adapter.leave(self.page)
            self.page = None

        await _set_status(self.meeting_db_id, BotStatus.LEFT)
        _active_bots.pop(self.meeting_db_id, None)

    async def _watch_recording_consent(self) -> None:
        """Poll for Zoom's 'meeting is being recorded' consent modal and Agree.

        The modal blocks every interaction (mute button included) and holds the
        bot's audio, so we clear it automatically within a couple seconds of it
        appearing. Cheap DOM check; best-effort; runs until the session ends.
        """
        dismiss = getattr(self.adapter, "dismiss_recording_consent", None)
        if dismiss is None:
            return
        while True:
            try:
                if self.page:
                    await dismiss(self.page)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug("[consent] watcher error: %s", exc)
            await asyncio.sleep(2.0)

    async def _speak_greeting(self, text: str) -> None:
        """Speak the join greeting after a short delay (lets audio settle)."""
        try:
            await asyncio.sleep(3)  # wait for audio/WebRTC to stabilize
            await self.speak(text)
        except Exception as exc:
            log.warning("[greeting] Voice greeting failed: %s", exc)

    async def _wait_for_speaking_gap(self) -> None:
        """Block until the human speaker has paused, so the bot doesn't interrupt.

        Waits until no real human speech has been transcribed for
        ``speak_silence_quiet_s`` seconds, giving up after ``speak_wait_max_s``
        so the bot never stays silent indefinitely. No-op when disabled or when
        no human has spoken yet this session.
        """
        if not settings.speak_wait_for_silence:
            return
        quiet = max(0.0, settings.speak_silence_quiet_s)
        max_wait = max(0.0, settings.speak_wait_max_s)
        if quiet <= 0 or self._last_human_speech_ts <= 0:
            return
        start = time.monotonic()
        waited = False
        while True:
            gap = time.monotonic() - self._last_human_speech_ts
            if gap >= quiet:
                if waited:
                    log.info("[speak] speaker paused (%.1fs gap) — speaking now", gap)
                return
            if time.monotonic() - start >= max_wait:
                log.info("[speak] waited %.1fs for a pause — speaking anyway", max_wait)
                return
            waited = True
            await asyncio.sleep(min(0.2, quiet - gap))

    async def speak(self, text: str) -> bool:
        """
        Synthesise `text` via TTS and inject it into the Zoom WebRTC stream.
        Returns True on success, False if TTS is disabled or generation fails.

        Serialised via _speak_lock so concurrent callers (ack + reply) queue
        up instead of stomping each other’s audio on the WebRTC stream.
        """
        # Listen-only / shadow mode: never emit audio. Log the candidate reply
        # so it can still be reviewed/evaluated, then bail before any TTS.
        if self.listen_only:
            log.info(
                "[listen-only] meeting %s — suppressed candidate reply: %s",
                self.meeting_db_id, (text or "").strip()[:200],
            )
            return False
        async with self._speak_lock:
            return await self._speak_unlocked(text)

    async def _speak_unlocked(self, text: str) -> bool:
        """Inner speak implementation — caller MUST hold _speak_lock.

        The bot stays permanently unmuted at the WebRTC level (unmuted once at
        join time).  Between injections the AudioContext emits silence so Zoom's
        VAD doesn't trigger.  Echo is prevented by --mute-audio on the browser
        (speakers are silenced; mic track transmission is unaffected).
        """
        if not settings.tts_enabled:
            return False
        if not self.page:
            log.warning("[speak] No active page — bot not in meeting")
            return False

        # Turn-taking: wait for the human speaker to pause so we don't talk over
        # them. Bounded by speak_wait_max_s so the bot never stays silent forever.
        await self._wait_for_speaking_gap()

        log.info("[speak] Generating TTS: %s", text[:80])
        b64_wav = await generate_audio_b64(text)
        if not b64_wav:
            log.warning("[speak] TTS generation failed")
            return False

        inject = getattr(self.adapter, "inject_audio", None)
        if inject is None:
            log.warning("[speak] Adapter '%s' does not support inject_audio", type(self.adapter).__name__)
            return False

        # Ensure Zoom's mic is ON before speaking. Zoom auto-mutes the bot when
        # the host starts recording (and the injected TTS track alone won't be
        # heard while Zoom's mute is engaged), so click Unmute if needed.
        # Best-effort; never blocks the reply.
        try:
            ensure_unmuted = getattr(self.adapter, "ensure_unmuted", None)
            if ensure_unmuted:
                await ensure_unmuted(self.page)
        except Exception as exc:
            log.debug("[speak] ensure_unmuted failed: %s", exc)

        # Pre-compute WAV duration as fallback (used if inject_audio returns 0)
        playback_s = wav_playback_seconds(b64_wav)

        # Suppress transcription of the bot's own voice while it's speaking —
        # prevents the injected TTS from being re-captured as a garbled duplicate
        # (Whisper loopback in audio mode; Zoom captioning the bot in captions mode).
        try:
            if hasattr(self.transcriber, "set_tts_active"):
                self.transcriber.set_tts_active(True)  # type: ignore[union-attr]
        except Exception:
            pass

        try:
            # inject_audio returns the actual queued duration from the WebRTC
            # AudioContext — use it so the sleep matches real playback time.
            # Falls back to WAV header parse if JS returns 0 (e.g. frame miss).
            actual_s = await inject(self.page, b64_wav)
            if actual_s and actual_s > 0:
                playback_s = actual_s + 0.6  # keep the tail buffer
            log.info("[speak] 🔊 TTS injected (%.1fs): %s", playback_s, text[:60])
            # Wait for the audio to finish playing before lifting suppression
            await asyncio.sleep(playback_s)
        finally:
            try:
                if hasattr(self.transcriber, "set_tts_active"):
                    self.transcriber.set_tts_active(False)  # type: ignore[union-attr]
            except Exception:
                pass

        # Record the bot's own utterance in the transcript (clean, single entry)
        # now that Whisper suppression has ended.
        await self.transcript_queue.put((self._bot_name, text))

        return True

    # ── Background tasks ──────────────────────────────────────────────────

    def _publish_transcript(self, speaker: str | None, text: str) -> None:
        """Fire-and-forget: publish a TranscriptEvent to Kafka (non-blocking).

        Skips:
          - Kafka disabled
          - bot's own TTS utterances
          - chat messages (💬 prefix)
        """
        if not settings.kafka_enabled:
            return
        if (speaker or "").lower() == self._bot_name.lower():
            return
        if text.startswith("💬"):
            return

        from app.kafka import producer as kafka_producer
        from app.kafka.events import TranscriptEvent

        self._transcript_seq += 1
        now_ts = datetime.utcnow().strftime("%H:%M:%S")
        event = TranscriptEvent(
            meeting_id=self.meeting_db_id,
            session_id=self._session_uuid,
            platform=getattr(self.adapter, "platform", "unknown"),
            bot_name=self._bot_name,
            speaker=speaker or "Unknown",
            text=text,
            timestamp=now_ts,
            sequence=self._transcript_seq,
        )
        _t = asyncio.create_task(
            kafka_producer.publish_raw(TOPIC_TRANSCRIPTS, event),
            name=f"kafka-transcript-{self.meeting_db_id}-{self._transcript_seq}",
        )
        self._background_tasks.add(_t)
        _t.add_done_callback(self._background_tasks.discard)

    async def _persist_transcripts(self) -> None:
        """
        Drain (speaker, text) tuples from the queue and write to DB.

        Implements recallai-style deduplication:
          1. find_new_text() extracts only the delta words (not full rolling text)
          2. Consecutive same-speaker deltas within 5s are merged into one DB row
          3. A recent-text set catches residual duplicates from observer re-injection
        """
        # Full rolling text per speaker — used as `last` input to find_new_text()
        last_full_by_speaker: dict[str | None, str] = {}
        # Last saved DB row id + text + timestamp per speaker — for 5s merge
        last_row_by_speaker: dict[str | None, tuple[int, str, float]] = {}
        # Recent delta strings (lowered) — drop exact duplicates within 10 s
        recent_deltas: dict[str, float] = {}
        RECENT_TTL = 10.0

        while True:
            try:
                speaker, text = await self.transcript_queue.get()

                # Step 1 — extract only new words via sliding-window overlap algorithm
                last_full = last_full_by_speaker.get(speaker, "")
                delta = find_new_text(last_full, text)
                last_full_by_speaker[speaker] = text  # always update with full rolling text

                if not delta:
                    continue  # nothing new spoken

                now = time.monotonic()

                # #82 (accurate): the bot's spoken reply is captured back by
                # Whisper as 'Bot' rows. We already persisted an authoritative
                # reply row (exact text + correlation_id) at reply-time, so drop
                # the Whisper echo to avoid a duplicate line. Gated by config.
                if (
                    settings.qa_dedup_bot_echo
                    and self._chat_engine
                    and is_bot_speaker(speaker, self._bot_name)
                    and self._chat_engine.is_bot_echo(delta)
                ):
                    log.debug("[%s] bot-echo suppressed: %s", speaker or "?", delta[:60])
                    continue

                # Step 1b — drop duplicate deltas within RECENT_TTL
                delta_key = " ".join(delta.lower().split())  # normalize whitespace
                # Exact match
                last_emit = recent_deltas.get(delta_key)
                if last_emit and now - last_emit < RECENT_TTL:
                    log.debug("[%s] dup suppressed (exact): %s", speaker or "?", delta[:60])
                    continue
                # Substring match — new delta is contained in a recent one
                is_substring = False
                for seen_key, seen_ts in recent_deltas.items():
                    if now - seen_ts > RECENT_TTL:
                        continue
                    if delta_key in seen_key or seen_key in delta_key:
                        is_substring = True
                        break
                if is_substring:
                    log.debug("[%s] dup suppressed (overlap): %s", speaker or "?", delta[:60])
                    continue
                recent_deltas[delta_key] = now

                # Turn-taking gate: remember when a real human last spoke so the
                # bot can wait for a pause before talking (see _wait_for_speaking_gap).
                # Bot echo never counts (keeps the gap honest during self-speech).
                if not is_bot_speaker(speaker, self._bot_name):
                    self._last_human_speech_ts = now
                # Prune stale entries periodically
                if len(recent_deltas) > 200:
                    cutoff = now - RECENT_TTL
                    recent_deltas = {k: v for k, v in recent_deltas.items() if v > cutoff}

                # Step 2 — merge with previous row if same speaker within 5s
                prev = last_row_by_speaker.get(speaker)
                if prev is not None:
                    prev_id, prev_text, prev_ts = prev
                    if now - prev_ts < 5.0:
                        # Rebuild the row from the full raw caption (not by
                        # appending word-deltas, which garbles mid-word growth
                        # like "guar"+"anteed" and freezes when accumulation
                        # diverges). merge_growing keeps a clean, complete copy.
                        merged = merge_growing(prev_text, text)
                        if merged == prev_text:
                            continue  # caption didn't actually grow
                        # Clean delta = what merge_growing genuinely added.
                        clean_delta = (
                            merged[len(prev_text):].strip()
                            if merged.startswith(prev_text) else delta
                        )
                        async with SessionLocal() as db:
                            row = await db.get(Transcript, prev_id)
                            if row:
                                row.text = merged
                                await db.commit()
                                last_row_by_speaker[speaker] = (prev_id, merged, now)
                                log.info("[%s] ← merged: %s", speaker or "?", merged[:80])
                        # Publish the new delta in real-time (non-blocking)
                        self._publish_transcript(speaker, clean_delta)
                        # Check mention on full merged text — skip chat messages (💬 prefix)
                        if self._chat_engine and (speaker or "").lower() != self._bot_name.lower():
                            if not merged.startswith("💬"):
                                await self._chat_engine.on_voice_mention(speaker, merged)
                        # FIX: action item detection on the full merged sentence.
                        # Previously the `continue` below skipped it entirely, so any
                        # action item spoken across rapid-fire deltas (within the 5s
                        # merge window) was never checked.  The fuzzy dedup in
                        # _detect_and_post_action_item prevents double-posting.
                        is_bot_speaker_m = (speaker or "").lower() == self._bot_name.lower()
                        if (
                            settings.feature_action_items_enabled
                            and not is_bot_speaker_m
                            and len(merged.split()) >= 5
                        ):
                            _t = asyncio.create_task(
                                self._detect_and_post_action_item(merged, speaker=speaker),
                                name=f"action-detect-{self.meeting_db_id}",
                            )
                            self._background_tasks.add(_t)
                            _t.add_done_callback(self._background_tasks.discard)
                        continue

                # Step 3 — insert fresh row
                async with SessionLocal() as db:
                    row = Transcript(
                        meeting_id=self.meeting_db_id,
                        speaker=speaker,
                        text=delta,
                    )
                    db.add(row)
                    await db.commit()
                    await db.refresh(row)
                    last_row_by_speaker[speaker] = (row.id, delta, now)
                    log.info("[%s] + new: %s", speaker or "?", delta[:80])

                # Publish new segment in real-time (non-blocking)
                self._publish_transcript(speaker, delta)

                # Check if bot was mentioned by voice — skip the bot's own utterances
                # and skip chat messages (💬 prefix) which are handled by _poll_chat /
                # the console listener already.  Feeding them here causes triple-replies.
                if self._chat_engine and (speaker or "").lower() != self._bot_name.lower():
                    full_text = last_full_by_speaker.get(speaker, delta)
                    if not full_text.startswith("💬"):
                        await self._chat_engine.on_voice_mention(speaker, full_text)

                # Real-time action item detection on fresh rows — use full accumulated
                # sentence for context (not just the delta fragment).
                is_bot_spk = (speaker or "").lower() == self._bot_name.lower()
                full_text_ai = last_full_by_speaker.get(speaker, delta)
                if (
                    settings.feature_action_items_enabled
                    and not is_bot_spk
                    and len(full_text_ai.split()) >= 5
                ):
                    _t = asyncio.create_task(
                        self._detect_and_post_action_item(full_text_ai, speaker=speaker),
                        name=f"action-detect-{self.meeting_db_id}",
                    )
                    self._background_tasks.add(_t)
                    _t.add_done_callback(self._background_tasks.discard)

            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.error("Persist error: %s", exc)

    def _is_duplicate_action_item(self, new_task: str) -> bool:
        """Return True if new_task is a near-duplicate of an already-seen item.

        Uses two checks:
          1. Exact match (lowered, stripped)
          2. Word-overlap: if >60% of the words in the shorter task appear in
             the longer task, treat them as the same item.
        """
        new_lower = new_task.lower().strip()
        if new_lower in self._action_item_seen:
            return True
        new_words = set(new_lower.split())
        if len(new_words) < 3:
            return False
        for seen_key in self._action_item_seen:
            seen_words = set(seen_key.split())
            shorter = min(new_words, seen_words, key=len)
            longer = new_words if shorter is seen_words else seen_words
            if not shorter:
                continue
            overlap = len(shorter & longer) / len(shorter)
            if overlap >= 0.6:
                log.debug("[action_items] fuzzy-dup suppressed: %r ≈ %r", new_lower[:60], seen_key[:60])
                return True
        return False

    async def _detect_and_post_action_item(
        self, segment: str, speaker: str | None = None
    ) -> None:
        """Background task: detect action item in a transcript segment and post to chat."""
        try:
            # Skip chat messages (💬 prefix) — they are bot replies or user chat,
            # not spoken transcript. Detecting on them causes near-duplicate items.
            if segment.startswith("💬"):
                return
            item = await detect_action_item(segment, speaker=speaker)
            if not item:
                return
            # Dedup by exact + fuzzy word-overlap match
            if self._is_duplicate_action_item(item["task"]):
                log.debug("[action_items] duplicate suppressed: %s", item["task"][:60])
                return
            task_key = item["task"].lower().strip()
            self._action_item_seen.add(task_key)
            self._action_items.append(item)
            log.info("[action_items] New item: %s | %s", item["classification"], item["task"][:80])

            # Post to chat
            msg = format_action_item_chat(item)
            send_chat = getattr(self.adapter, "send_chat_message", None)
            if send_chat and self.page:
                await send_chat(self.page, msg)
        except Exception as exc:
            log.debug("[action_items] detect_and_post error: %s", exc)

    async def get_action_items_reply(self) -> str:
        """Return formatted action items list for @mention on-demand requests.

        Fast path: return in-memory list immediately if items have already been
        accumulated by the real-time detector (no LLM call needed — instant).

        Slow path (first call or empty list): bulk LLM extraction on the full
        transcript, then cache in _action_items for subsequent fast-path hits.
        """
        # Fast path — real-time detector already accumulated items
        if self._action_items:
            return format_action_items_list(self._action_items)

        # Slow path — nothing detected yet, do one bulk extraction
        try:
            async with SessionLocal() as db:
                from sqlalchemy import text as sa_text
                rows = await db.execute(
                    sa_text(
                        "SELECT speaker, text FROM transcripts WHERE meeting_id = :mid ORDER BY id"
                    ),
                    {"mid": self.meeting_db_id},
                )
                bot_lower = self._bot_name.lower()
                # Filter out bot's own utterances and chat messages to prevent hallucination
                transcript_lines = []
                for r in rows.fetchall():
                    speaker_lower = (r.speaker or "").lower()
                    if speaker_lower == bot_lower:
                        continue
                    text = r.text or ""
                    # Skip chat messages (prefixed with 💬)
                    if text.startswith("💬"):
                        continue
                    transcript_lines.append(f"{r.speaker or 'Unknown'}: {text}")
                transcript = "\n".join(transcript_lines)

            if not transcript.strip():
                return "No transcript available yet — nothing to extract action items from."

            items = await get_all_action_items(transcript)

            # Cache so subsequent calls hit the fast path
            self._action_items = items
            for item in items:
                self._action_item_seen.add(item["task"].lower().strip())

            return format_action_items_list(items)
        except Exception as exc:
            log.error("[action_items] bulk fallback error: %s", exc)
            return "Could not retrieve action items at this time."

    async def _watch_meeting_end(self) -> None:
        """Poll every 5 s — auto-stop when Zoom signals meeting over."""
        while True:
            await asyncio.sleep(5)
            if self.page is None:
                continue
            try:
                ended = await self.adapter.is_meeting_ended(self.page)
            except Exception:
                ended = True
            if ended:
                log.info("Meeting %d ended — auto-stopping", self.meeting_db_id)
                _t = asyncio.create_task(self.stop())
                self._background_tasks.add(_t)
                _t.add_done_callback(self._background_tasks.discard)
                break

    async def _poll_speaker(self) -> None:
        """Poll the injected JS tracker every 1 s for active speaker.

        Sticky strategy: keep the last detected name until a *different*
        name appears.  But if no name has been detected for > 30 s we
        reset to None so stale attribution doesn't persist across long
        silences or speaker changes the tracker missed.
        """
        STALE_AFTER = 30.0  # seconds before we reset a stuck speaker
        while True:
            await asyncio.sleep(1)
            if self.page is None:
                continue
            try:
                name = await self.adapter.get_active_speaker(self.page)
                if name:
                    name = self._reconcile_name(name)
                    if name != self._current_speaker:
                        log.info("Active speaker: %s", name)
                        self._speaker_last_changed = time.monotonic()
                    self._current_speaker = name
                else:
                    # No active-speaker highlight detected. Fallback: if exactly
                    # one human (besides the bot) is present, they must be the
                    # speaker — Zoom often doesn't highlight in a 1-on-1, which
                    # otherwise leaves every line attributed to "Unknown".
                    bot_lower = self._bot_name.lower()
                    humans = [
                        n for n in self._known_participants
                        if n and n.lower() != bot_lower
                    ]
                    if len(humans) == 1:
                        solo = self._reconcile_name(humans[0])
                        if solo != self._current_speaker:
                            log.info("Active speaker (solo fallback): %s", solo)
                            self._speaker_last_changed = time.monotonic()
                        self._current_speaker = solo
                    else:
                        # No speaker detected — clear if stale
                        elapsed = time.monotonic() - self._speaker_last_changed
                        if elapsed > STALE_AFTER and self._current_speaker:
                            log.debug("Clearing stale speaker: %s", self._current_speaker)
                            self._current_speaker = None
            except Exception:
                pass

    async def _poll_participants(self) -> None:
        """Refresh participant list every 15 s; greet new joiners."""
        # Track who we've already seen so we can detect new joins.
        # Seed with an empty set — the first poll populates it without
        # spamming greetings for everyone already present.
        _seen: set[str] = set()
        _first_poll = True

        while True:
            await asyncio.sleep(15)
            if self.page is None:
                continue
            try:
                # 1. Platform REST API (Zoom only for now)
                api_names: list[str] = []
                if self.adapter.platform == "zoom" and settings.feature_zoom_api:
                    api_names = await zoom_api.get_participants(self.meeting_id)
                # 2. DOM roster scraped by the injected JS tracker (all adapters)
                dom_names = await self.adapter.get_participant_roster(self.page)
                # Merge both sources, dedup
                combined = list(dict.fromkeys(api_names + dom_names))
                if not combined:
                    continue

                self._known_participants = combined
                log.debug("Participant roster: %s", combined)

                # Solo mode: if exactly one non-bot human is present, let the
                # chat engine respond to all speech without a wake word (Whisper
                # mis-hears the wake word too often in a 1-on-1).
                bot_lower_for_solo = self._bot_name.lower()
                non_bot_count = sum(
                    1 for n in combined if n and n.lower() != bot_lower_for_solo
                )
                if self._chat_engine is not None:
                    new_solo = non_bot_count <= 1
                    if new_solo != self._chat_engine.solo_mode:
                        log.info(
                            "[solo-mode] %s (non-bot participants=%d)",
                            "ENABLED" if new_solo else "disabled", non_bot_count,
                        )
                    self._chat_engine.solo_mode = new_solo

                current_set = {n.lower() for n in combined}
                bot_lower = self._bot_name.lower()

                if _first_poll:
                    # First poll — just seed the set, don't greet everyone
                    _seen = current_set
                    _first_poll = False
                    continue

                # Detect new joiners
                new_joiners = current_set - _seen
                _seen = current_set

                for name_lower in new_joiners:
                    # Don't greet ourselves
                    if name_lower == bot_lower or bot_lower in name_lower:
                        continue
                    # Find the original-cased name
                    display_name = next(
                        (n for n in combined if n.lower() == name_lower),
                        name_lower,
                    )
                    first_name = display_name.split()[0]
                    log.info("[participants] New joiner detected: %s", display_name)
                    await self._greet_new_participant(first_name)

            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.debug("Participant poll error: %s", exc)

    async def _greet_new_participant(self, first_name: str) -> None:
        """Send a chat + voice greeting when a new participant joins."""
        from app.bot.persona import get_persona, pick_ack

        persona = get_persona(settings.kyutai_voice)
        greeting = pick_ack(persona, "greeting")
        # Personalise if we have a real name (not initials)
        if first_name and not (first_name == first_name.upper() and len(first_name) <= 3):
            greeting = f"Hey {first_name}! {greeting}"

        # Send in chat
        send_chat = getattr(self.adapter, "send_chat_message", None)
        if send_chat and self.page:
            try:
                await send_chat(self.page, greeting)
            except Exception as exc:
                log.debug("[participants] Chat greeting failed: %s", exc)

        # Speak it aloud
        if settings.tts_enabled:
            try:
                await self.speak(greeting)
            except Exception as exc:
                log.debug("[participants] Voice greeting failed: %s", exc)

    async def _poll_chat(self) -> None:
        """Poll Zoom chat every 2 s, detect new messages, auto-reply if bot is mentioned."""
        get_msgs = getattr(self.adapter, "get_chat_messages", None)
        send_msg = getattr(self.adapter, "send_chat_message", None)
        if not get_msgs or not send_msg:
            log.debug("Adapter does not support chat — _poll_chat exiting")
            return

        _last_seen: set[str] = set()

        while True:
            await asyncio.sleep(2)
            if self.page is None or self._chat_engine is None:
                continue
            try:
                messages = await get_msgs(self.page)
                for msg in messages:
                    sender = msg.get("sender", "Unknown") if isinstance(msg, dict) else msg[0]
                    text   = msg.get("text", "")          if isinstance(msg, dict) else msg[1]
                    # Dedupe by text alone — Zoom sometimes surfaces the same
                    # message twice with different sender values ("Alice" then
                    # "Unknown"), which would cause two replies for one message.
                    key = f"{sender}:{text}"
                    text_key = text.strip()
                    if key in _last_seen or text_key in _last_seen:
                        continue
                    _last_seen.add(key)
                    _last_seen.add(text_key)

                    # Zoom returns the bot's own messages as sender="You" or
                    # sometimes sender="" / "Unknown" — normalise all of these
                    # to the bot's display name so transcript shows correctly.
                    sender_lower = sender.lower()
                    if sender_lower in ("you", self._bot_name.lower(), "", "unknown"):
                        if text.strip() in self._sent_chat_texts:
                            sender = self._bot_name

                    # Persist chat message to transcript (prefixed with 💬 so it's
                    # visually distinct from spoken captions)
                    await self.transcript_queue.put(
                        (sender, f"💬 {text}")
                    )
                    # engine handles mention detection, debounce, reply + speak internally
                    # Skip feeding the bot's own messages back into the reply engine
                    if sender.lower() != self._bot_name.lower():
                        await self._chat_engine.on_chat_message(sender, text)
                # Trim the seen-set so it doesn't grow unbounded
                if len(_last_seen) > 200:
                    _last_seen.clear()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.debug("Chat poll error: %s", exc)

    def _reconcile_name(self, dom_name: str) -> str:
        """Match a DOM-scraped name to a canonical API participant name.

        Zoom sometimes shows truncated or reformatted names in the DOM.
        We do a simple case-insensitive prefix match against the known list.
        Falls back to the raw DOM name if nothing matches.
        """
        if not self._known_participants:
            return dom_name
        dom_lower = dom_name.lower()
        for canonical in self._known_participants:
            if (
                canonical.lower() == dom_lower
                or canonical.lower().startswith(dom_lower)
                or dom_lower.startswith(canonical.lower())
            ):
                return canonical
        return dom_name


# ── Public API ────────────────────────────────────────────────────

async def launch_bot(
    meeting_id: str,
    passcode: str | None,
    bot_name: str,
    host_key: str | None,
    db: AsyncSession,
    mode: str = "server",
    platform: str = "zoom",
    listen_only: bool = False,
) -> int:
    """Create a Meeting record then:
    - server mode: spin up a BotSession immediately
    - local mode:  generate an agent token and wait; the local agent connects separately
    Returns the DB meeting id in both cases.
    """
    token = secrets.token_urlsafe(32) if mode in ("local", "browser") else None
    meeting = Meeting(
        meeting_id=meeting_id, passcode=passcode,
        host_key=host_key, bot_name=bot_name,
        status=BotStatus.JOINING,
        mode=mode,
        platform=platform,
        agent_token=token,
        listen_only=listen_only,
    )
    db.add(meeting)
    await db.commit()
    await db.refresh(meeting)

    if mode in ("local", "browser"):
        log.info("Meeting %d created in %s-agent mode (token generated)", meeting.id, mode)
        return meeting.id

    adapter = get_adapter(platform=meeting.platform if hasattr(meeting, 'platform') else None)
    session = BotSession(meeting.id, meeting_id, adapter)
    session.listen_only = listen_only
    # Also flag the adapter so its join() flow stays muted (skips unmute-at-join).
    adapter.listen_only = listen_only
    _active_bots[meeting.id] = session
    _t = asyncio.create_task(
        _safe_start(session, meeting_id, passcode, bot_name, host_key)
    )
    _global_background_tasks.add(_t)
    _t.add_done_callback(_global_background_tasks.discard)
    return meeting.id


async def stop_bot(meeting_db_id: int) -> bool:
    # Server-mode bot
    session = _active_bots.get(meeting_db_id)
    if session:
        await session.stop()
        return True
    # Local or browser-mode agent: mark as left if it's registered
    if meeting_db_id in _active_local_agents:
        unregister_local_agent(meeting_db_id)
        await _set_status(meeting_db_id, BotStatus.LEFT)
        return True
    log.warning("No active bot for meeting %d", meeting_db_id)
    return False


async def set_bot_mute(meeting_db_id: int, muted: bool) -> dict:
    """Mute or unmute the active server bot's mic (#mute-toggle).

    Clicks Zoom's real Mute/Unmute button via the adapter, so the bot's TTS
    (which is injected into its mic track) can be heard again after Zoom
    auto-mutes it on record. Returns a status dict for the API/UI.

    Note: if the host disallows self-unmute, Zoom silently blocks the click;
    we report ok=True but the state may not actually change on Zoom's side.
    """
    session = _active_bots.get(meeting_db_id)
    if not session:
        return {"ok": False, "reason": "no_active_bot", "muted": None}
    if session.page is None:
        return {"ok": False, "reason": "not_ready", "muted": None}
    try:
        if muted:
            await session.adapter.mute_mic(session.page)
        else:
            await session.adapter.unmute_mic(session.page)
        session.muted = muted
        log.info("[%s] mic %s via toggle", session.meeting_id,
                 "muted" if muted else "unmuted")
        return {"ok": True, "muted": muted}
    except Exception as exc:
        log.error("set_bot_mute failed for meeting %d: %s", meeting_db_id, exc)
        return {"ok": False, "reason": "error", "muted": session.muted}


async def stop_all_bots() -> int:
    """Gracefully stop every active server bot and local/browser agent.

    Returns the number of sessions that were stopped.
    """
    stopped = 0
    # Snapshot keys so we don't mutate while iterating
    for mid in list(_active_bots.keys()):
        session = _active_bots.get(mid)
        if session:
            await session.stop()
            stopped += 1
    for mid in list(_active_local_agents):
        unregister_local_agent(mid)
        await _set_status(mid, BotStatus.LEFT)
        stopped += 1
    log.info("stop_all_bots: terminated %d session(s)", stopped)
    return stopped


def get_active_bot_ids() -> list[int]:
    """IDs of ALL currently active meetings (server bots + local agents)."""
    return list(_active_bots.keys()) + list(_active_local_agents)


def get_bot_session(meeting_db_id: int) -> "BotSession | None":
    return _active_bots.get(meeting_db_id)


def register_local_agent(meeting_db_id: int) -> None:
    """Called when a local agent successfully POSTs /connect."""
    _active_local_agents.add(meeting_db_id)
    log.info("Local agent registered for meeting %d", meeting_db_id)


def unregister_local_agent(meeting_db_id: int) -> None:
    """Called when the local agent POSTs /disconnect or the server stops it."""
    _active_local_agents.discard(meeting_db_id)
    log.info("Local agent unregistered for meeting %d", meeting_db_id)


# ── Private helpers ──────────────────────────────────────────────────

async def _safe_start(
    session: BotSession,
    meeting_id: str,
    passcode: str | None,
    bot_name: str,
    host_key: str | None,
) -> None:
    try:
        await session.start(meeting_id, passcode, bot_name, host_key)
    except Exception as exc:
        log.error("Bot failed to start for meeting %s: %s", meeting_id, exc)
        await _set_status(session.meeting_db_id, BotStatus.FAILED)
        _active_bots.pop(session.meeting_db_id, None)


async def _set_status(meeting_db_id: int, status: BotStatus) -> None:
    async with SessionLocal() as db:
        meeting = await db.get(Meeting, meeting_db_id)
        if meeting:
            meeting.status = status
            if status in (BotStatus.LEFT, BotStatus.FAILED):
                meeting.ended_at = datetime.utcnow()
            await db.commit()
