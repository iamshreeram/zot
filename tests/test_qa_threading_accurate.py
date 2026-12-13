"""
Tests for accurate Q&A threading helpers (issue #82, accurate pass).

Covers the pure echo-detection / bot-speaker logic and the ChatReplyEngine
persist+dedup behavior against an in-memory DB.
"""
import pytest

from app.bot.qa_threading import (
    is_bot_speaker,
    is_echo_of,
    is_echo_of_any,
    normalize,
)


# ── pure helpers ──────────────────────────────────────────────────────────────

def test_normalize_strips_punct_and_case():
    assert normalize("Hello, ATUL!  How's it going?") == "hello atul how's it going"
    assert normalize("") == ""
    assert normalize(None) == ""


def test_is_echo_of_matches_fragment_of_reply():
    reply = normalize("The deadline for the IQS incident is Friday at noon")
    assert is_echo_of("deadline for the IQS incident", reply)
    assert is_echo_of("Friday at noon", reply)


def test_is_echo_of_rejects_non_fragment():
    reply = normalize("The deadline is Friday")
    assert not is_echo_of("completely different sentence here", reply)


def test_is_echo_of_ignores_too_short_fragments():
    reply = normalize("thanks everyone for joining today")
    # "thanks" alone (1 word) must NOT be treated as an echo (real human filler)
    assert not is_echo_of("thanks", reply)
    assert not is_echo_of("ok sure", reply)  # 2 words < min_words


def test_is_echo_of_any():
    norms = [normalize("first authoritative reply text"),
             normalize("second one about latency")]
    assert is_echo_of_any("one about latency", norms)
    assert not is_echo_of_any("unrelated chatter here", norms)


def test_is_echo_empty_reply_list():
    assert not is_echo_of_any("anything at all here", [])


@pytest.mark.parametrize("speaker,expected", [
    ("Bot", True),        # Whisper label
    ("bot", True),
    ("ZBot", True),       # configured name
    ("zbot", True),
    ("Atul Kharat", False),
    ("", False),
    (None, False),
])
def test_is_bot_speaker(speaker, expected):
    assert is_bot_speaker(speaker, "ZBot") is expected


# ── engine persist + dedup ────────────────────────────────────────────────────

@pytest.fixture
def engine(monkeypatch, db_session):
    """A minimal ChatReplyEngine whose _persist_qa writes to the TEST DB."""
    import app.database as database
    import app.bot.chat as chat
    from sqlalchemy.ext.asyncio import async_sessionmaker
    # Bind a sessionmaker to the SAME engine db_session uses, then patch the
    # module attribute (_persist_qa does `from app.database import SessionLocal`
    # at call time, so this routes its writes to the shared test DB).
    test_sessionmaker = async_sessionmaker(db_session.bind, expire_on_commit=False)
    monkeypatch.setattr(database, "SessionLocal", test_sessionmaker)
    return chat.ChatReplyEngine(bot_name="ZBot")


async def _seed_question(db_session, meeting_id, speaker, text):
    from app.models import Transcript
    row = Transcript(meeting_id=meeting_id, speaker=speaker, text=text)
    db_session.add(row)
    await db_session.commit()
    await db_session.refresh(row)
    return row


async def test_persist_qa_tags_question_and_inserts_answer(engine, db_session, local_meeting):
    from sqlalchemy import select
    from app.models import Transcript

    meeting, _token = local_meeting
    engine._meeting_db_id = meeting.id
    q = await _seed_question(db_session, meeting.id, "Atul Kharat", "What's the deadline?")

    await engine._persist_qa("Atul Kharat", "The deadline is Friday.", "cid-xyz")

    # _persist_qa committed via another session; force a fresh read.
    rows = (await db_session.execute(
        select(Transcript).where(Transcript.meeting_id == meeting.id)
        .order_by(Transcript.id)
        .execution_options(populate_existing=True)
    )).scalars().all()
    # question row now tagged
    qrow = next(r for r in rows if r.id == q.id)
    assert qrow.correlation_id == "cid-xyz"
    # authoritative answer row exists with exact text + cid + bot speaker
    ans = [r for r in rows if r.speaker == "ZBot"]
    assert len(ans) == 1
    assert ans[0].text == "The deadline is Friday."
    assert ans[0].correlation_id == "cid-xyz"


async def test_persist_qa_records_echo_norm(engine, db_session, local_meeting):
    meeting, _token = local_meeting
    engine._meeting_db_id = meeting.id
    await engine._persist_qa("Atul", "Latency is back to normal now.", "cid-1")
    # the bot's spoken echo (whisper approximation) should be detected
    assert engine.is_bot_echo("latency is back to normal")
    assert not engine.is_bot_echo("what about the other service")


async def test_persist_qa_falls_back_to_latest_human_when_asker_unknown(engine, db_session, local_meeting):
    from sqlalchemy import select
    from app.models import Transcript
    meeting, _token = local_meeting
    engine._meeting_db_id = meeting.id
    q = await _seed_question(db_session, meeting.id, "Alice", "Any update?")

    await engine._persist_qa(None, "Yes, resolved.", "cid-fallback")

    row = (await db_session.execute(
        select(Transcript).where(Transcript.id == q.id)
        .execution_options(populate_existing=True)
    )).scalar_one()
    assert row.correlation_id == "cid-fallback"


async def test_persist_qa_never_tags_a_bot_row_as_question(engine, db_session, local_meeting):
    from sqlalchemy import select
    from app.models import Transcript
    meeting, _token = local_meeting
    engine._meeting_db_id = meeting.id
    # only a bot row exists (no human) -> nothing to tag, but answer still inserted
    await _seed_question(db_session, meeting.id, "Bot", "earlier bot line")

    await engine._persist_qa("Atul", "New answer.", "cid-2")

    rows = (await db_session.execute(
        select(Transcript).where(Transcript.meeting_id == meeting.id)
    )).scalars().all()
    # the pre-existing bot row must NOT have been tagged as a question
    bot_earlier = next(r for r in rows if r.text == "earlier bot line")
    assert bot_earlier.correlation_id is None
