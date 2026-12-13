"""
Tests for filler-word detection during voice enrollment (issue #85).

- Unit tests for the pure detect_fillers() analyzer.
- Integration test for POST /api/tts/voices/analyze-fillers (auth-gated).
"""
import pytest

from app.auth import hash_password
from app.bot.filler_words import detect_fillers
from app.models import User, UserRole


# ── unit: pure detector ───────────────────────────────────────────────────────

def test_empty_input_returns_empty_report():
    r = detect_fillers("")
    assert r.fillers == []
    assert r.total_words == 0
    assert r.filler_count == 0
    assert r.filler_rate == 0.0
    assert detect_fillers(None).fillers == []


def test_detects_common_single_word_fillers():
    r = detect_fillers("Um, so I was like, um, thinking, you know, actually.")
    phrases = {f["phrase"]: f["count"] for f in r.fillers}
    assert phrases["um"] == 2
    assert phrases["like"] == 1
    assert phrases["actually"] == 1
    assert phrases["you know"] == 1
    assert phrases.get("so") == 1


def test_sorted_by_frequency_desc():
    r = detect_fillers("um um um like like so")
    # Most frequent first
    assert r.fillers[0]["phrase"] == "um"
    assert r.fillers[0]["count"] == 3
    assert r.fillers[1]["phrase"] == "like"


def test_multiword_not_double_counted():
    # "you know" should not also increment a standalone "know" (not a filler anyway),
    # and the phrase span is removed so component words aren't re-counted.
    r = detect_fillers("you know you know")
    phrases = {f["phrase"]: f["count"] for f in r.fillers}
    assert phrases["you know"] == 2


def test_case_insensitive():
    r = detect_fillers("UM Uh LIKE")
    phrases = {f["phrase"] for f in r.fillers}
    assert {"um", "uh", "like"} <= phrases


def test_clean_speech_has_low_or_zero_fillers():
    r = detect_fillers("Thank you all for joining the quarterly review meeting today.")
    # "well/so/right/okay" not present; no fillers expected here.
    assert r.filler_count == 0
    assert r.filler_rate == 0.0


def test_filler_rate_is_bounded_ratio():
    r = detect_fillers("um um")  # 2 words, both fillers
    assert r.total_words == 2
    assert r.filler_count == 2
    assert 0.0 <= r.filler_rate <= 1.0
    assert r.filler_rate == 1.0


def test_no_pii_only_lexicon_tokens_returned():
    # Names / arbitrary words must never appear in the output.
    r = detect_fillers("um Alice actually visited Bangalore you know")
    returned = {f["phrase"] for f in r.fillers}
    assert "alice" not in returned and "bangalore" not in returned
    assert returned <= {"um", "actually", "you know"}


# ── integration: the analyze endpoint ─────────────────────────────────────────

async def _login(client, db_session, username="tester", password="password123"):
    user = User(
        username=username,
        password_hash=hash_password(password),
        role=UserRole.USER,
    )
    db_session.add(user)
    await db_session.commit()
    r = await client.post(
        "/auth/login", data={"username": username, "password": password}
    )
    assert r.status_code in (200, 302, 303), r.text
    return user


async def test_analyze_endpoint_requires_auth(client):
    r = await client.post("/api/tts/voices/analyze-fillers", data={"text": "um uh"})
    assert r.status_code == 401


async def test_analyze_endpoint_returns_fillers(client, db_session):
    await _login(client, db_session)
    r = await client.post(
        "/api/tts/voices/analyze-fillers",
        data={"text": "So um, I was like, you know, basically done."},
    )
    assert r.status_code == 200
    body = r.json()
    phrases = {f["phrase"] for f in body["fillers"]}
    assert {"um", "like", "you know", "basically", "so"} <= phrases
    assert body["total_words"] > 0
    assert body["filler_count"] >= 5


async def test_analyze_endpoint_empty_text_ok(client, db_session):
    await _login(client, db_session)
    r = await client.post("/api/tts/voices/analyze-fillers", data={"text": ""})
    assert r.status_code == 200
    assert r.json()["fillers"] == []
