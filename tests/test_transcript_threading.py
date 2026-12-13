"""
Tests for threading bot answers to questions via correlation_id (issue #82).

- Unit tests for the pure thread_transcripts() grouping.
- Integration tests for GET /api/meetings/{id}/threaded (auth-gated).
"""
import pytest

from app.auth import hash_password
from app.bot.transcript_threading import thread_transcripts, thread_transcripts_json
from app.models import BotStatus, Meeting, Transcript, User, UserRole


def _row(id, speaker, text, cid=None, created="2026-01-01T00:00:00"):
    return {"id": id, "speaker": speaker, "text": text,
            "correlation_id": cid, "created_at": created}


# ── unit: pure threading ──────────────────────────────────────────────────────

def test_empty_input():
    assert thread_transcripts([]) == []


def test_rows_without_cid_are_standalone_lines():
    rows = [_row(1, "Alice", "hi", created="t1"),
            _row(2, "Bob", "hello", created="t2")]
    items = thread_transcripts(rows)
    assert [i.kind for i in items] == ["line", "line"]
    assert items[0].row["text"] == "hi"


def test_pairs_question_and_answer_by_cid():
    rows = [
        _row(1, "Alice", "What's the deadline?", cid="c1", created="t1"),
        _row(2, "ZBot", "The deadline is Friday.", cid="c1", created="t2"),
    ]
    items = thread_transcripts(rows)
    assert len(items) == 1
    qa = items[0]
    assert qa.kind == "qa"
    assert qa.question["text"] == "What's the deadline?"
    assert len(qa.answers) == 1
    assert qa.answers[0]["text"] == "The deadline is Friday."


def test_lone_cid_row_degrades_to_line():
    # A question that never got an answer (only 1 row with that cid) -> line.
    rows = [_row(1, "Alice", "Anyone there?", cid="c1", created="t1")]
    items = thread_transcripts(rows)
    assert len(items) == 1
    assert items[0].kind == "line"


def test_out_of_order_late_reply_still_attaches():
    # Reply row has a later timestamp; interleaved with unrelated chatter.
    rows = [
        _row(1, "Alice", "Q?", cid="c1", created="t1"),
        _row(2, "Bob", "unrelated", created="t2"),
        _row(3, "ZBot", "A!", cid="c1", created="t3"),
    ]
    items = thread_transcripts(rows)
    kinds = [i.kind for i in items]
    # QA anchored at t1, the unrelated line at t2 remains standalone.
    assert kinds == ["qa", "line"]
    qa = items[0]
    assert qa.question["id"] == 1 and qa.answers[0]["id"] == 3


def test_multiple_answers_same_cid():
    rows = [
        _row(1, "Alice", "Q?", cid="c1", created="t1"),
        _row(2, "ZBot", "part 1", cid="c1", created="t2"),
        _row(3, "ZBot", "part 2", cid="c1", created="t3"),
    ]
    items = thread_transcripts(rows)
    assert len(items) == 1
    assert [a["text"] for a in items[0].answers] == ["part 1", "part 2"]


def test_multiple_independent_threads_preserve_order():
    rows = [
        _row(1, "A", "Q1", cid="c1", created="t1"),
        _row(2, "ZBot", "A1", cid="c1", created="t2"),
        _row(3, "B", "chit-chat", created="t3"),
        _row(4, "A", "Q2", cid="c2", created="t4"),
        _row(5, "ZBot", "A2", cid="c2", created="t5"),
    ]
    items = thread_transcripts(rows)
    assert [i.kind for i in items] == ["qa", "line", "qa"]
    assert items[0].question["text"] == "Q1"
    assert items[2].question["text"] == "Q2"


def test_json_form_is_serializable():
    rows = [_row(1, "A", "Q", cid="c1", created="t1"),
            _row(2, "ZBot", "A", cid="c1", created="t2")]
    out = thread_transcripts_json(rows)
    assert out[0]["kind"] == "qa"
    assert out[0]["question"]["text"] == "Q"
    assert out[0]["answers"][0]["text"] == "A"


def test_accepts_objects_not_just_dicts():
    class R:
        def __init__(self, **kw): self.__dict__.update(kw)
    rows = [R(id=1, speaker="A", text="Q", correlation_id="c1", created_at="t1"),
            R(id=2, speaker="ZBot", text="A", correlation_id="c1", created_at="t2")]
    items = thread_transcripts(rows)
    assert items[0].kind == "qa"


# ── integration: the /threaded endpoint ───────────────────────────────────────

async def _login(client, db_session, username="tester", password="password123"):
    db_session.add(User(username=username, password_hash=hash_password(password),
                        role=UserRole.USER))
    await db_session.commit()
    r = await client.post("/auth/login",
                          data={"username": username, "password": password})
    assert r.status_code in (200, 302, 303)


async def _make_meeting(db_session):
    m = Meeting(meeting_id="999", passcode="p", bot_name="ZBot",
                status=BotStatus.JOINING, mode="server")
    db_session.add(m)
    await db_session.commit()
    await db_session.refresh(m)
    return m


async def test_threaded_endpoint_requires_auth(client):
    r = await client.get("/api/meetings/1/threaded")
    assert r.status_code == 401


async def test_threaded_endpoint_groups_qa(client, db_session):
    await _login(client, db_session)
    m = await _make_meeting(db_session)
    db_session.add_all([
        Transcript(meeting_id=m.id, speaker="Alice", text="What time?", correlation_id="cid-1"),
        Transcript(meeting_id=m.id, speaker="ZBot", text="3 PM.", correlation_id="cid-1"),
        Transcript(meeting_id=m.id, speaker="Bob", text="thanks"),
    ])
    await db_session.commit()

    r = await client.get(f"/api/meetings/{m.id}/threaded")
    assert r.status_code == 200
    items = r.json()
    kinds = [i["kind"] for i in items]
    assert "qa" in kinds and "line" in kinds
    qa = next(i for i in items if i["kind"] == "qa")
    assert qa["question"]["text"] == "What time?"
    assert qa["answers"][0]["text"] == "3 PM."


async def test_threaded_endpoint_empty_meeting(client, db_session):
    await _login(client, db_session)
    m = await _make_meeting(db_session)
    r = await client.get(f"/api/meetings/{m.id}/threaded")
    assert r.status_code == 200
    assert r.json() == []
