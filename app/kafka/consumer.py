"""
consumer.py — Kafka consumers for ZBot.

1. run_input_processor()
   Topic: zbot.bot.input
   Role:  Calls LLM and publishes reply to zbot.bot.response.
   Runs:  App-level background task (started at startup).

2. run_response_consumer(meeting_id)
   Topic: zbot.bot.response
   Role:  Polls for replies for this meeting, resolves pending Futures.
   Runs:  Per-BotSession background task.
"""
from __future__ import annotations

import asyncio
import logging

from aiokafka import AIOKafkaConsumer

from app.config import settings
from app.kafka import pending
from app.kafka.events import BotInputEvent, BotResponseEvent
from app.kafka.producer import TOPIC_INPUT, TOPIC_RESPONSE, publish, _sasl_kwargs

log = logging.getLogger(__name__)

# Upper bound on an UNSOLICITED (proactive, no in-flight request) reply we're
# willing to speak. Guards against absurd payloads (e.g. a 500k-char blob) while
# comfortably allowing any real brain reply.
_MAX_UNSOLICITED_REPLY_CHARS = 2000


async def _maybe_speak_unsolicited(speak_fn, meeting_id: int, reply_text: str) -> None:
    """Speak a valid reply that had no in-flight request to resolve.

    The brain can push a proactive reply (no prior bot request, hence no pending
    Future). Rather than drop it, speak it directly — with guards so empty/absurd
    payloads are ignored. Goes through the session speak path (turn-taking gate,
    speak lock) like any other utterance.
    """
    text = (reply_text or "").strip()
    if not text:
        return
    if len(text) > _MAX_UNSOLICITED_REPLY_CHARS:
        log.warning(
            "[kafka.response] unsolicited reply too long (%d chars) — not speaking",
            len(text),
        )
        return
    if speak_fn is None:
        log.warning(
            "[kafka.response] unsolicited reply but no speak_fn wired — dropped: %r",
            text[:80],
        )
        return
    log.info(
        "[kafka.response] speaking UNSOLICITED reply (no in-flight request) "
        "meeting=%s: %r",
        meeting_id, text[:80],
    )
    try:
        await speak_fn(text)
    except Exception as exc:
        log.error("[kafka.response] unsolicited speak failed: %s", exc)


# ── 1. Input processor ────────────────────────────────────────────────────────

async def run_input_processor() -> None:
    """
    Consume zbot.bot.input, call LLM, publish reply to zbot.bot.response.
    Runs for the lifetime of the application when KAFKA_ENABLED=true.

    Gracefully degrades: if the broker is unreachable, logs an error and
    exits — the rest of the app continues without Kafka processing.
    """
    consumer = AIOKafkaConsumer(
        TOPIC_INPUT,
        bootstrap_servers=settings.kafka_brokers,
      # group_id=f"{settings.kafka_group_id}-processor",
      group_id=f"test-processor",
        auto_offset_reset="earliest",
        enable_auto_commit=True, 
        **_sasl_kwargs(),
    )
    try:
        await consumer.start()
    except Exception as exc:
        log.error(
            "[kafka.processor] failed to connect to %s: %s — "
            "input processor disabled, app continues without it",
            settings.kafka_brokers, exc,
        )
        return

    log.info("[kafka.processor] started — listening on %s", TOPIC_INPUT)

    try:
        async for msg in consumer:
            try:
                event = BotInputEvent.from_json(msg.value)
                log.info(
                    "[kafka.processor] <- %s | meeting=%d | intent=%s | cid=%s",
                    event.speaker, event.meeting_id, event.intent, event.correlation_id[:8],
                )
                reply_text = await _process(event)
                response = BotResponseEvent(
                    meeting_id=event.meeting_id,
                    correlation_id=event.correlation_id,
                    reply_text=reply_text,
                )
                await publish(TOPIC_RESPONSE, response)
                log.info(
                    "[kafka.processor] -> %s | cid=%s | %d chars",
                    TOPIC_RESPONSE, event.correlation_id[:8], len(reply_text),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.error("[kafka.processor] failed to process message: %s", exc, exc_info=True)
    except asyncio.CancelledError:
        log.info("[kafka.processor] shutting down")
    finally:
        try:
            await consumer.stop()
        except Exception as exc:
            log.warning("[kafka.processor] error during consumer stop: %s", exc)


async def _process(event: BotInputEvent) -> str:
    """Call the LLM for the given input event and return the reply text."""
    from app.bot.llm_client import make_llm_client

    client, model = make_llm_client()
    if client is None:
        return ""

    try:
        response = await asyncio.wait_for(
            client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": event.system_prompt},
                    {"role": "user",   "content": event.instruction},
                ],
                temperature=0.7,
                max_tokens=150,
            ),
            timeout=25,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        log.error("[kafka.processor] LLM call failed: %s", exc)
        return ""


# ── 2. Per-session response consumer ─────────────────────────────────────────

async def run_response_consumer(meeting_id: int, speak_fn=None) -> None:
    """
    Consume zbot.bot.response for this meeting and resolve pending Futures.
    Started as a background task inside each BotSession.

    ``speak_fn`` (the session's speak coroutine) lets us speak an UNSOLICITED
    reply — a valid reply from the brain that has no in-flight request to resolve
    (e.g. a proactive push) — instead of dropping it.

    Gracefully degrades: if the broker is unreachable, logs an error and
    exits — the bot session continues without Kafka response handling.
    """
    consumer = AIOKafkaConsumer(
        TOPIC_RESPONSE,
        bootstrap_servers=settings.kafka_brokers,
        group_id=f"{settings.kafka_group_id}-response-{meeting_id}",
        auto_offset_reset="latest",
        enable_auto_commit=True,
        **_sasl_kwargs(),
    )
    try:
        await consumer.start()
    except Exception as exc:
        log.error(
            "[kafka.response] failed to connect to %s for meeting %d: %s — "
            "response consumer disabled, session continues without it",
            settings.kafka_brokers, meeting_id, exc,
        )
        return

    log.info("[kafka.response] started for meeting %d", meeting_id)

    try:
        async for msg in consumer:
            try:
                try:
                    event = BotResponseEvent.from_json(msg.value)
                except Exception as exc:
                    log.error(
                        "[kafka.response] UNPARSEABLE response (%s) — raw=%s",
                        exc, (msg.value or b"")[:500],
                    )
                    continue

                # ── correlation-id-agnostic mode ──────────────────────────
                # When enabled, speak whatever reply_text arrives: resolve the
                # oldest in-flight request for this meeting, ignoring the
                # correlation_id entirely (brain may not echo ours).
                if settings.kafka_ignore_correlation_id:
                    if event.meeting_id and event.meeting_id != meeting_id:
                        continue  # clearly a different meeting — skip
                    log.info(
                        "[kafka.response] <- (ignore_correlation_id) meeting=%s | "
                        "%d chars | reply=%r",
                        event.meeting_id, len(event.reply_text), event.reply_text[:80],
                    )
                    if not event.reply_text.strip():
                        log.warning(
                            "[kafka.response] ignore_correlation_id: reply_text EMPTY "
                            "— nothing to speak",
                        )
                        continue
                    if not pending.resolve_oldest(meeting_id, event.reply_text):
                        # No in-flight request to attach to — the brain pushed a
                        # proactive reply. Speak it directly instead of dropping.
                        await _maybe_speak_unsolicited(
                            speak_fn, meeting_id, event.reply_text
                        )
                    continue

                if not event.correlation_id:
                    # No correlation_id to match, but the payload may be a valid
                    # proactive reply — speak it directly rather than dropping.
                    log.warning(
                        "[kafka.response] response has NO correlation_id — treating "
                        "as unsolicited (meeting=%s)", event.meeting_id,
                    )
                    if event.meeting_id and event.meeting_id != meeting_id:
                        continue  # clearly a different meeting
                    await _maybe_speak_unsolicited(
                        speak_fn, meeting_id, event.reply_text
                    )
                    continue

                # correlation_id (uuid4) is the authoritative key. Only apply the
                # meeting_id filter when the reply is clearly for a *different*
                # meeting AND we are not the ones waiting on this correlation_id.
                if (event.meeting_id and event.meeting_id != meeting_id
                        and not pending.is_pending(event.correlation_id)):
                    continue

                log.info(
                    "[kafka.response] <- meeting=%s | cid=%s | %d chars | reply=%r",
                    event.meeting_id, event.correlation_id[:8],
                    len(event.reply_text), event.reply_text[:80],
                )
                if not pending.resolve(event.correlation_id, event.reply_text):
                    # already logged the mismatch in pending.resolve
                    pass
                elif not event.reply_text.strip():
                    log.warning(
                        "[kafka.response] cid=%s resolved but reply_text is EMPTY — "
                        "bot will stay silent (brain returned no text)",
                        event.correlation_id[:8],
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.error("[kafka.response] failed to process response: %s", exc, exc_info=True)
    except asyncio.CancelledError:
        log.info("[kafka.response] stopped for meeting %d", meeting_id)
    finally:
        pending.cancel_all()
        try:
            await consumer.stop()
        except Exception as exc:
            log.warning("[kafka.response] error during consumer stop for meeting %d: %s", meeting_id, exc)
