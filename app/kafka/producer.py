"""
producer.py — Singleton aiokafka producer for ZBot.

Usage:
    await producer.start()           # called at FastAPI startup
    await producer.publish(topic, event)
    await producer.stop()            # called at FastAPI shutdown
"""
from __future__ import annotations

import logging
import ssl

from aiokafka import AIOKafkaProducer

from app.config import settings
from app.kafka.events import BotInputEvent, BotResponseEvent, TranscriptEvent

log = logging.getLogger(__name__)

_producer: AIOKafkaProducer | None = None

# Topics are config-driven (config.yaml / env KAFKA_TOPIC_INPUT|KAFKA_TOPIC_RESPONSE);
# defaults are zbot.requests / zbot.responses (see config.yaml).
TOPIC_INPUT    = settings.kafka_topic_input
TOPIC_RESPONSE = settings.kafka_topic_response


def _kafka_security_kwargs() -> dict:
    """
    Return aiokafka security kwargs based on config.

    Priority:
      1. mTLS  — if kafka_ssl_certfile + kafka_ssl_keyfile are set
      2. SASL_SSL — if kafka_sasl_username + kafka_sasl_password are set
      3. Plaintext — no auth (local dev only)
    """
    certfile = settings.kafka_ssl_certfile
    keyfile  = settings.kafka_ssl_keyfile

    if certfile and keyfile:
        # mTLS: mutual TLS with client certificate
        ctx = ssl.create_default_context(
            cafile=settings.kafka_ssl_cafile or None
        )
        ctx.load_cert_chain(certfile=certfile, keyfile=keyfile)
        return {"security_protocol": "SSL", "ssl_context": ctx}

    username = settings.kafka_sasl_username
    password = settings.kafka_sasl_password
    if username and password:
        # SASL_SSL: username/password over TLS
        kwargs: dict = {
            "security_protocol": "SASL_SSL",
            "sasl_mechanism": "PLAIN",
            "sasl_plain_username": username,
            "sasl_plain_password": password,
        }
        if settings.kafka_ssl_cafile:
            kwargs["ssl_cafile"] = settings.kafka_ssl_cafile
        return kwargs

    return {}


# Keep old name as alias so consumer.py import doesn't break
_sasl_kwargs = _kafka_security_kwargs


async def start() -> None:
    """Start the singleton producer. Call once at application startup.

    Gracefully degrades: if the broker is unreachable the app continues
    without Kafka — publish() will log a warning and drop messages.
    """
    global _producer
    if _producer is not None:
        return
    try:
        _producer = AIOKafkaProducer(
            bootstrap_servers=settings.kafka_brokers,
            acks="all",
            retry_backoff_ms=200,
            **_kafka_security_kwargs(),
        )
        await _producer.start()
        log.info("[kafka.producer] started — brokers: %s", settings.kafka_brokers)
    except Exception as exc:
        log.error(
            "[kafka.producer] failed to connect to %s: %s — "
            "Kafka features disabled, app continues without it",
            settings.kafka_brokers, exc,
        )
        _producer = None


async def stop() -> None:
    """Flush and stop the producer. Call at application shutdown."""
    global _producer
    if _producer is None:
        return
    try:
        await _producer.stop()
        log.info("[kafka.producer] stopped")
    except Exception as exc:
        log.warning("[kafka.producer] error during stop: %s", exc)
    finally:
        _producer = None


async def publish(topic: str, event: BotInputEvent | BotResponseEvent) -> None:
    """Serialize and publish an event. Fire-and-forget within the caller.

    Silently drops the message if the producer is not connected.
    Uses meeting_id (if present) as the partition key so all segments
    from the same meeting arrive in order.
    """
    if _producer is None:
        log.warning("[kafka.producer] publish() called but producer unavailable — message dropped")
        return
    try:
        payload = event.to_json()
        key = str(getattr(event, "meeting_id", "")).encode() or None
        await _producer.send_and_wait(topic, payload, key=key)
        log.debug("[kafka.producer] -> %s (%d bytes)", topic, len(payload))
    except Exception as exc:
        log.error("[kafka.producer] failed to publish to %s: %s — message dropped", topic, exc)


async def publish_raw(topic: str, event: TranscriptEvent) -> None:
    """Publish a TranscriptEvent using meeting_id as the partition key.

    Partition key ensures all segments from the same meeting land on the
    same partition, preserving delivery order for consumers.
    Silently drops the message if the producer is not connected.
    """
    if _producer is None:
        log.warning("[kafka.producer] publish_raw() called but producer unavailable — message dropped")
        return
    try:
        payload = event.to_json()
        key = str(event.meeting_id).encode()
        await _producer.send_and_wait(topic, payload, key=key)
        log.info(
            "[kafka.producer] transcript -> %s seq=%d speaker=%s (%d bytes)",
            topic, event.sequence, event.speaker, len(payload),
        )
    except Exception as exc:
        log.error("[kafka.producer] failed to publish transcript to %s: %s — dropped", topic, exc)
