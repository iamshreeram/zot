"""
events.py — Kafka message schemas for ZBot.

TranscriptEvent : bot -> zbot.transcripts (real-time spoken segments)
BotInputEvent   : bot -> zbot.requests (LLM query to process)
BotResponseEvent: backend -> zbot.responses (reply from processor)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Literal


@dataclass
class TranscriptEvent:
    """Published on every transcript flush (merge update OR fresh insert).

    Consumers can discriminate this from BotInputEvent by ``event_type == "transcript"``.

    Fields
    ------
    meeting_id  : DB meeting row id — links segments to a meeting
    session_id  : UUID per bot run — disambiguates two runs in the same meeting
    platform    : "zoom" | "teams"
    bot_name    : display name of the bot (e.g. "nova")
    speaker     : name of the person who spoke this segment
    text        : the *delta* spoken since the last flush (not the full sentence)
    timestamp   : wall-clock time of the flush as HH:MM:SS
    sequence    : monotonic counter per session — lets consumers detect gaps / reorder
    event_type  : always "transcript" — discriminator for shared-topic consumers
    """
    meeting_id: int
    session_id: str
    platform:   str
    bot_name:   str
    speaker:    str
    text:       str
    timestamp:  str          # HH:MM:SS
    sequence:   int
    event_type: str = "transcript"

    def to_json(self) -> bytes:
        return json.dumps(asdict(self)).encode()

    @classmethod
    def from_json(cls, data: bytes) -> "TranscriptEvent":
        return cls(**json.loads(data))


@dataclass
class BotInputEvent:
    """Published by the bot when it needs an LLM reply.
    Consumed by the backend processor (run_input_processor).
    """
    meeting_id:     int
    correlation_id: str                           # uuid4 — ties request to its response
    speaker:        str                           # who triggered the mention
    text:           str                           # raw spoken/typed text
    intent:         Literal["chat", "summarize"]  # routing hint for the processor
    instruction:    str                           # formatted LLM instruction
    system_prompt:  str                           # full system prompt for the LLM
    bot_name:       str = "ZBot"
    context:        str = ""                       # ZBot-maintained conversation history
                                                  # (ZBot owns memory; brain stays stateless)

    def to_json(self) -> bytes:
        return json.dumps(asdict(self)).encode()

    @classmethod
    def from_json(cls, data: bytes) -> "BotInputEvent":
        return cls(**json.loads(data))


@dataclass
class BotResponseEvent:
    """Published by the backend processor once a reply is ready.
    Consumed by the BotSession response consumer (run_response_consumer).
    """
    meeting_id:     int
    correlation_id: str
    reply_text:     str

    def to_json(self) -> bytes:
        return json.dumps(asdict(self)).encode()

    @classmethod
    def from_json(cls, data: bytes) -> "BotResponseEvent":
        """Tolerant parse for external brains that vary field names/types.

        Accepts alternate keys and coerces types so a minor schema difference
        on the response topic does not silently drop the reply:
          meeting_id     <- meeting_id | meetingId | meeting
          correlation_id <- correlation_id | correlationId | cid | id
          reply_text     <- reply_text | reply | response | text | answer | content | message
        Unknown extra fields are ignored.
        """
        d = json.loads(data)
        if not isinstance(d, dict):
            raise ValueError(f"response is not a JSON object: {type(d).__name__}")

        def pick(*names, default=None):
            for n in names:
                if d.get(n) is not None:
                    return d[n]
            return default

        raw_mid = pick("meeting_id", "meetingId", "meeting", default=0)
        try:
            meeting_id = int(raw_mid)
        except (TypeError, ValueError):
            meeting_id = 0
        correlation_id = str(pick("correlation_id", "correlationId", "cid", "id", default=""))
        reply_text = pick("reply_text", "reply", "response", "text", "answer", "content", "message", default="")
        return cls(
            meeting_id=meeting_id,
            correlation_id=correlation_id,
            reply_text=str(reply_text or ""),
        )
