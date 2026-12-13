"""
transcript_threading.py — pair bot answers with the questions that triggered
them, using the per-request correlation_id (issue #82).

Pure, dependency-free grouping so it is trivially unit-testable and safe to call
on any list of transcript-like rows. Degrades gracefully: rows without a
correlation_id (the vast majority — ordinary chatter) render standalone, and a
reply whose question never matched still renders on its own.

A "row" is any object/dict with: id, speaker, text, correlation_id, created_at.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _get(row: Any, key: str, default=None):
    if isinstance(row, dict):
        return row.get(key, default)
    return getattr(row, key, default)


@dataclass
class ThreadItem:
    """One rendered unit: a standalone line, or a question with its answers."""
    kind: str                       # "line" | "qa"
    row: dict | None = None         # for kind == "line"
    question: dict | None = None    # for kind == "qa"
    answers: list[dict] = field(default_factory=list)  # for kind == "qa"


def _row_dict(row: Any) -> dict:
    return {
        "id": _get(row, "id"),
        "speaker": _get(row, "speaker"),
        "text": _get(row, "text"),
        "correlation_id": _get(row, "correlation_id"),
        "created_at": _get(row, "created_at"),
    }


def thread_transcripts(rows: list[Any], bot_name: str | None = None) -> list[ThreadItem]:
    """Group transcript rows into a threaded view.

    Rules:
    - Rows sharing a correlation_id form a Q&A thread: the earliest such row is
      the *question*, later ones are *answers* (typically the bot's reply).
    - If ``bot_name`` is given and the earliest row of a correlation group is the
      bot, we still treat it as the question anchor (best-effort) — but normally
      the human question comes first chronologically.
    - Rows with no correlation_id (or a unique one) render as standalone lines,
      preserving overall chronological order.
    - Handles out-of-order / late replies: grouping is by id, ordering by
      created_at then id, so a late answer still attaches to its question.

    Returns a list of ThreadItem in chronological order (anchored on each
    group's earliest row).
    """
    norm = [_row_dict(r) for r in rows]

    # Stable chronological sort (created_at, then id) — tolerant of missing keys.
    def _sort_key(d: dict):
        return (str(d.get("created_at") or ""), d.get("id") or 0)

    norm.sort(key=_sort_key)

    # Bucket rows by correlation_id (ignoring falsy ids).
    groups: dict[str, list[dict]] = {}
    for d in norm:
        cid = d.get("correlation_id")
        if cid:
            groups.setdefault(cid, []).append(d)

    # A correlation_id only forms a Q&A thread if it has >= 2 rows (a question
    # AND at least one answer). A lone row with a cid degrades to a line.
    threaded_cids = {cid for cid, rs in groups.items() if len(rs) >= 2}

    items: list[ThreadItem] = []
    emitted_cids: set[str] = set()
    for d in norm:
        cid = d.get("correlation_id")
        if cid and cid in threaded_cids:
            if cid in emitted_cids:
                continue  # already emitted this whole thread at its anchor
            emitted_cids.add(cid)
            members = groups[cid]  # already chronological
            question = members[0]
            answers = members[1:]
            items.append(ThreadItem(kind="qa", question=question, answers=answers))
        else:
            items.append(ThreadItem(kind="line", row=d))
    return items


def thread_transcripts_json(rows: list[Any], bot_name: str | None = None) -> list[dict]:
    """JSON-serializable form of thread_transcripts (for API responses)."""
    out: list[dict] = []
    for it in thread_transcripts(rows, bot_name=bot_name):
        if it.kind == "line":
            out.append({"kind": "line", "row": it.row})
        else:
            out.append({
                "kind": "qa",
                "question": it.question,
                "answers": it.answers,
            })
    return out
