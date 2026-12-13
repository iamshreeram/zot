"""
trigger_queue.py — in-process job queue for the external trigger API (issue #80).

An external system POSTs meeting details; we enqueue a job and a background
worker joins the meeting as soon as it's dequeued. Kept deliberately small and
injectable (the join is a ``launch_fn`` callable) so the queue/worker logic is
fully unit-testable without a browser or DB.

State lives in-process (single-replica bot). Status is queryable by job id.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

log = logging.getLogger(__name__)

# launch_fn(params) -> meeting_db_id
LaunchFn = Callable[[dict], Awaitable[int]]

VALID_STATUSES = ("queued", "joining", "active", "error")


@dataclass
class TriggerJob:
    id: str
    params: dict
    status: str = "queued"
    meeting_db_id: int | None = None
    error: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def as_dict(self) -> dict:
        return {
            "job_id": self.id,
            "status": self.status,
            "meeting_db_id": self.meeting_db_id,
            "error": self.error,
            "params": {k: v for k, v in self.params.items() if k != "passcode"},
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class TriggerQueue:
    """Bounded async job queue with status tracking."""

    def __init__(self, maxsize: int = 100, max_jobs_tracked: int = 500) -> None:
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=maxsize)
        self._jobs: dict[str, TriggerJob] = {}
        self._order: list[str] = []           # insertion order for pruning
        self._max_jobs_tracked = max_jobs_tracked
        self._worker_task: asyncio.Task | None = None

    # ── producer ──────────────────────────────────────────────────────────
    def enqueue(self, params: dict) -> TriggerJob:
        """Create a job and put it on the queue. Raises asyncio.QueueFull if full."""
        job = TriggerJob(id=uuid.uuid4().hex, params=dict(params))
        self._jobs[job.id] = job
        self._order.append(job.id)
        self._prune()
        self._queue.put_nowait(job.id)  # raises QueueFull if over capacity
        return job

    def _prune(self) -> None:
        while len(self._order) > self._max_jobs_tracked:
            old = self._order.pop(0)
            self._jobs.pop(old, None)

    # ── status ────────────────────────────────────────────────────────────
    def get(self, job_id: str) -> TriggerJob | None:
        return self._jobs.get(job_id)

    def _set_status(self, job: TriggerJob, status: str, *,
                    meeting_db_id: int | None = None, error: str | None = None) -> None:
        job.status = status
        if meeting_db_id is not None:
            job.meeting_db_id = meeting_db_id
        if error is not None:
            job.error = error
        job.updated_at = datetime.now(timezone.utc).isoformat()

    # ── consumer ──────────────────────────────────────────────────────────
    async def process_one(self, launch_fn: LaunchFn) -> TriggerJob | None:
        """Dequeue one job and run it via ``launch_fn``. Returns the job.

        Updates status: queued -> joining -> active (with meeting_db_id) or
        error (with message). Never raises — a bad job must not kill the worker.
        """
        job_id = await self._queue.get()
        try:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            self._set_status(job, "joining")
            try:
                meeting_db_id = await launch_fn(job.params)
                self._set_status(job, "active", meeting_db_id=meeting_db_id)
            except Exception as exc:  # noqa: BLE001 — report, don't crash the worker
                log.error("[trigger] join failed for job %s: %s", job_id, exc)
                self._set_status(job, "error", error=str(exc))
            return job
        finally:
            self._queue.task_done()

    async def _run(self, launch_fn: LaunchFn) -> None:
        log.info("[trigger] worker started")
        while True:
            try:
                await self.process_one(launch_fn)
            except asyncio.CancelledError:
                log.info("[trigger] worker cancelled")
                raise
            except Exception as exc:  # noqa: BLE001 — keep the worker alive
                log.error("[trigger] worker loop error: %s", exc)

    def start_worker(self, launch_fn: LaunchFn) -> asyncio.Task:
        """Start the background worker task (idempotent)."""
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._run(launch_fn), name="trigger-worker")
        return self._worker_task

    async def stop_worker(self) -> None:
        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        self._worker_task = None


# Module-level singleton used by the router + app startup.
trigger_queue = TriggerQueue()
