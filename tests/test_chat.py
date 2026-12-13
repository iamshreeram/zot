"""
Unit tests for ChatReplyEngine.

Tests focus on behaviour: deduplication, bot-name detection, self-reply prevention,
buffer management, and LLM gating — not on internal implementation details.
"""
import asyncio
import pytest
from unittest.mock import AsyncMock, patch

from app.bot.chat import ChatReplyEngine, _pick_ack


# ─── helpers ─────────────────────────────────────────────────────────────────

def _with_llm_enabled(fn):
    """Patch settings so the LLM gate is open (no real network call needed)."""
    return patch(
        "app.bot.chat.settings",
        llm_chat_reply_enabled=True,
        llm_api_key="test-key",
        llm_api_base="https://fake-llm.test/v1",
        llm_model="gpt-4o",
        chat_reply_debounce_ms=0,
    )(fn)


# ─── fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def engine():
    return ChatReplyEngine(bot_name="ZBot")


# ─── buffer tests ─────────────────────────────────────────────────────────────

class TestAddToBuffer:
    def test_message_stored_in_correct_format(self, engine):
        engine.add_to_buffer("Alice", "hello world")
        assert "[Alice]: hello world" in engine._buffer

    def test_buffer_respects_maxlen_of_15(self, engine):
        for i in range(20):
            engine.add_to_buffer(f"User{i}", f"msg {i}")
        assert len(engine._buffer) == 15

    def test_oldest_messages_evicted_when_full(self, engine):
        for i in range(20):
            engine.add_to_buffer("User", f"msg {i}")
        # First 5 messages are evicted because maxlen=15
        assert "[User]: msg 0" not in engine._buffer
        # Most recent is still present
        assert "[User]: msg 19" in engine._buffer


# ─── on_chat_message tests ────────────────────────────────────────────────────

class TestOnChatMessage:
    async def test_returns_none_when_llm_disabled(self, engine):
        """When llm_chat_reply_enabled is False, never produce a reply regardless of mention."""
        with patch("app.bot.chat.settings") as s:
            s.llm_chat_reply_enabled = False
            s.llm_api_key = ""
            s.chat_reply_debounce_ms = 0
            result = await engine.on_chat_message("Alice", "@ZBot help!")
        assert result is None

    async def test_all_messages_buffered_even_without_reply(self, engine):
        """Every message enriches context regardless of whether a reply is triggered."""
        await engine.on_chat_message("Bob", "just chatting")
        assert "[Bob]: just chatting" in engine._buffer

    async def test_deduplicates_identical_sender_and_text(self, engine):
        """
        Playwright polling can surface the same DOM message twice.
        The second occurrence must be silently dropped.
        """
        await engine.on_chat_message("Alice", "hi there")
        result = await engine.on_chat_message("Alice", "hi there")
        assert result is None

    async def test_same_sender_different_text_not_deduplicated(self, engine):
        """Dedup key is sender+text, so different texts are treated as new messages."""
        initial_len = len(engine._buffer)
        await engine.on_chat_message("Alice", "first message")
        await engine.on_chat_message("Alice", "second message")
        assert len(engine._buffer) == initial_len + 2

    async def test_does_not_reply_to_bots_own_messages(self, engine):
        """
        The bot must never reply to messages it sent itself (infinite-loop guard).
        The sender check is case-insensitive: 'ZBot', 'zbot', 'ZBOT' all match.
        """
        with patch("app.bot.chat.settings") as s:
            s.llm_chat_reply_enabled = True
            s.llm_api_key = "key"
            s.chat_reply_debounce_ms = 0
            result = await engine.on_chat_message("ZBot", "@ZBot what are you?")
        assert result is None

    async def test_no_llm_call_when_bot_not_mentioned(self, engine):
        """_generate_reply must not be called when the bot name is absent."""
        with patch.object(engine, "_generate_reply", new_callable=AsyncMock) as mock_gen:
            with patch("app.bot.chat.settings") as s:
                s.llm_chat_reply_enabled = True
                s.llm_api_key = "key"
                s.chat_reply_debounce_ms = 0
                await engine.on_chat_message("Alice", "what time is it?")
        mock_gen.assert_not_called()

    async def test_triggers_llm_reply_when_bot_mentioned(self, engine):
        """When bot name appears in a chat message, the streaming LLM is invoked."""
        engine._debounce_s = 0  # no delay for testing
        with patch.object(engine, "_stream_reply_and_speak", new_callable=AsyncMock) as mock_stream:
            mock_stream.return_value = "I'm here to help!"
            with patch("app.bot.chat.settings") as s:
                s.llm_chat_reply_enabled = True
                s.llm_api_key = "key"
                s.chat_reply_debounce_ms = 0
                s.kafka_enabled = False
                s.bot_aliases = ""
                s.meeting_memory_enabled = False
                await engine.on_chat_message("Alice", "@ZBot what's 2+2?")
                await asyncio.sleep(0.1)  # let debounced task execute
        mock_stream.assert_called_once()

    async def test_bot_mention_detection_is_case_insensitive(self, engine):
        """'zbot', 'ZBOT', 'ZBot' should all be recognised as a mention."""
        engine._debounce_s = 0  # no delay for testing
        with patch.object(engine, "_stream_reply_and_speak", new_callable=AsyncMock) as mock_stream:
            mock_stream.return_value = "Hello!"
            with patch("app.bot.chat.settings") as s:
                s.llm_chat_reply_enabled = True
                s.llm_api_key = "key"
                s.chat_reply_debounce_ms = 0
                s.kafka_enabled = False
                s.bot_aliases = ""
                s.meeting_memory_enabled = False
                await engine.on_chat_message("Alice", "hey ZBOT, help me out")
                await asyncio.sleep(0.1)  # let debounced task execute
        mock_stream.assert_called_once()


# ─── _pick_ack contextual tests ────────────────────────────────────────────

class TestPickAck:
    """Verify _pick_ack returns deterministic, contextual ack phrases."""

    def test_greeting_hi(self):
        assert _pick_ack("hi ZBot") == "Hey!"

    def test_greeting_good_morning(self):
        assert _pick_ack("good morning bot") == "Good morning!"

    def test_explain_request(self):
        assert _pick_ack("@ZBot explain how this works") == "Sure, let me explain..."

    def test_fix_request(self):
        assert _pick_ack("ZBot fix the build") == "Let me look into that..."

    def test_build_request(self):
        assert _pick_ack("bot create a new service") == "On it!"

    def test_help_request(self):
        assert _pick_ack("@ZBot help me debug this") == "Of course!"

    def test_find_request(self):
        assert _pick_ack("ZBot check if the server is running") == "Let me check..."

    def test_question_how(self):
        assert _pick_ack("@ZBot how does this work?") == "Good question..."

    def test_question_why(self):
        assert _pick_ack("ZBot why is this failing?") == "Let me think..."

    def test_question_what(self):
        assert _pick_ack("bot what is the status?") == "Let me check..."

    def test_opinion_question(self):
        assert _pick_ack("@ZBot what do you think about this approach?") == "Hmm, let me think..."

    def test_should_we_question(self):
        assert _pick_ack("ZBot should we use postgres?") == "Good question..."

    def test_review_request(self):
        assert _pick_ack("@ZBot review my code") == "Let me take a look..."

    def test_thank_you(self):
        assert _pick_ack("thanks ZBot") == "You're welcome!"

    def test_fallback_for_unknown(self):
        assert _pick_ack("@ZBot something completely random") == "One sec..."

    def test_deterministic_same_input_same_output(self):
        """Same input always produces the same ack — no randomness."""
        for _ in range(10):
            assert _pick_ack("explain this") == "Sure, let me explain..."

    def test_strips_bot_mention_prefix(self):
        """Bot name prefix should be stripped before pattern matching."""
        assert _pick_ack("@ZBot explain this") == _pick_ack("explain this")
        assert _pick_ack("bot, find the file") == _pick_ack("find the file")



    async def test_returns_none_when_generate_reply_returns_none(self, engine):
        """If the LLM produces nothing useful, on_chat_message should also return None."""
        with patch.object(engine, "_generate_reply", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = None
            with patch("app.bot.chat.settings") as s:
                s.llm_chat_reply_enabled = True
                s.llm_api_key = "key"
                s.chat_reply_debounce_ms = 0
                result = await engine.on_chat_message("Alice", "@ZBot anything?")
        assert result is None


# ─── on_voice_mention tests ──────────────────────────────────────────────────

class TestOnVoiceMention:
    async def test_returns_none_when_llm_disabled(self, engine):
        """When llm_chat_reply_enabled is False, voice mentions produce no reply."""
        with patch("app.bot.chat.settings") as s:
            s.llm_chat_reply_enabled = False
            s.llm_api_key = ""
            s.chat_reply_debounce_ms = 0
            result = await engine.on_voice_mention("Alice", "hey zbot what time is it?")
        assert result is None

    async def test_returns_none_when_bot_name_not_in_speech(self, engine):
        with patch("app.bot.chat.settings") as s:
            s.llm_chat_reply_enabled = True
            s.llm_api_key = "key"
            s.chat_reply_debounce_ms = 0
            result = await engine.on_voice_mention("Alice", "talking about the weather today")
        assert result is None

    async def test_triggers_reply_when_bot_name_spoken(self, engine):
        """A spoken mention of the bot name should produce an LLM reply."""
        engine._debounce_s = 0  # no delay for testing
        with patch.object(engine, "_stream_reply_and_speak", new_callable=AsyncMock) as mock_stream:
            mock_stream.return_value = "Yes, I'm listening!"
            with patch("app.bot.chat.settings") as s:
                s.llm_chat_reply_enabled = True
                s.llm_api_key = "key"
                s.chat_reply_debounce_ms = 0
                s.llm_transcript_context_enabled = False
                s.kafka_enabled = False
                s.bot_aliases = ""
                s.meeting_memory_enabled = False
                await engine.on_voice_mention("Bob", "Hey ZBot, what do you think?")
                await asyncio.sleep(0.1)  # let debounced task execute
        mock_stream.assert_called_once()
