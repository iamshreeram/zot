"""
Tests for the external trigger API (issue #80).

- Unit tests for TriggerQueue (enqueue, process_one success/failure, pruning,
  passcode redaction) with an injected fake launch_fn (no browser/DB).
- Integration tests for /api/trigger/* (X-API-Key auth, validation, status).
"""
import asyncio

import pytest

from app.config import settings
from app.trigger_queue import TriggerQueue


# ── unit: TriggerQueue ────────────────────────────────────────────────────────

async def test_enqueue_creates_queued_job():
    q = TriggerQueue()
    job = q.enqueue({"meeting_id": "123", "platform": "zoom"})
    assert job.status == "queued"
    assert q.get(job.id) is job
    assert job.id


async def test_process_one_success_marks_active():
    q = TriggerQueue()

    async def fake_launch(params):
        assert params["meeting_id"] == "123"
        return 42

    job = q.enqueue({"meeting_id": "123", "platform": "zoom"})
    processed = await q.process_one(fake_launch)
    assert processed.id == job.id
    assert job.status == "active"
    assert job.meeting_db_id == 42
    assert job.error is None


async def test_process_one_failure_marks_error_and_survives():
    q = TriggerQueue()

    async def boom(params):
        raise RuntimeError("browser exploded")

    job = q.enqueue({"meeting_id": "x", "platform": "zoom"})
    await q.process_one(boom)  # must not raise
    assert job.status == "error"
    assert "browser exploded" in job.error
    assert job.meeting_db_id is None


async def test_status_dict_redacts_passcode():
    q = TriggerQueue()
    job = q.enqueue({"meeting_id": "1", "passcode": "s3cret", "platform": "zoom"})
    d = job.as_dict()
    assert "passcode" not in d["params"]
    assert d["params"]["meeting_id"] == "1"


async def test_job_pruning_bounds_memory():
    q = TriggerQueue(maxsize=1000, max_jobs_tracked=5)
    ids = [q.enqueue({"meeting_id": str(i), "platform": "zoom"}).id for i in range(10)]
    # Oldest jobs pruned; only the last 5 tracked.
    assert q.get(ids[0]) is None
    assert q.get(ids[-1]) is not None


async def test_worker_processes_then_stops():
    q = TriggerQueue()
    seen = []

    async def fake_launch(params):
        seen.append(params["meeting_id"])
        return 7

    q.start_worker(fake_launch)
    q.enqueue({"meeting_id": "abc", "platform": "zoom"})
    for _ in range(50):
        await asyncio.sleep(0.01)
        if seen:
            break
    await q.stop_worker()
    assert seen == ["abc"]


# ── integration: the endpoint ─────────────────────────────────────────────────

@pytest.fixture
def enable_trigger(monkeypatch):
    monkeypatch.setattr(settings, "trigger_api_enabled", True)
    monkeypatch.setattr(settings, "trigger_api_key", "secret-key")
    yield


async def test_join_disabled_returns_403(client):
    # Feature off by default → 403 even with a key.
    r = await client.post("/api/trigger/join",
                          json={"meeting_id": "123"},
                          headers={"X-API-Key": "whatever"})
    assert r.status_code == 403


async def test_join_wrong_key_returns_401(client, enable_trigger):
    r = await client.post("/api/trigger/join",
                          json={"meeting_id": "123"},
                          headers={"X-API-Key": "wrong"})
    assert r.status_code == 401


async def test_join_missing_key_returns_401(client, enable_trigger):
    r = await client.post("/api/trigger/join", json={"meeting_id": "123"})
    assert r.status_code == 401


async def test_join_enqueues_and_returns_job(client, enable_trigger):
    r = await client.post("/api/trigger/join",
                          json={"meeting_id": "123", "platform": "zoom"},
                          headers={"X-API-Key": "secret-key"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "queued"
    assert body["job_id"]

    # status endpoint returns the job
    s = await client.get(f"/api/trigger/status/{body['job_id']}",
                         headers={"X-API-Key": "secret-key"})
    assert s.status_code == 200
    assert s.json()["job_id"] == body["job_id"]


async def test_join_rejects_unsupported_platform(client, enable_trigger):
    r = await client.post("/api/trigger/join",
                          json={"meeting_id": "1", "platform": "webex"},
                          headers={"X-API-Key": "secret-key"})
    assert r.status_code == 422


async def test_join_respects_teams_feature_flag(client, enable_trigger, monkeypatch):
    monkeypatch.setattr(settings, "feature_teams_enabled", False)
    r = await client.post("/api/trigger/join",
                          json={"meeting_id": "1", "platform": "teams"},
                          headers={"X-API-Key": "secret-key"})
    assert r.status_code == 422
    assert "Teams" in r.json()["detail"]


async def test_status_unknown_job_404(client, enable_trigger):
    r = await client.get("/api/trigger/status/nope",
                         headers={"X-API-Key": "secret-key"})
    assert r.status_code == 404


async def test_join_missing_meeting_id_422(client, enable_trigger):
    r = await client.post("/api/trigger/join", json={},
                          headers={"X-API-Key": "secret-key"})
    assert r.status_code == 422
