"""
action_items.py — Real-time action item detection and classification.

Hybrid approach:
  - Detection  → rule-based regex (instant, no network)
  - Classification → LLM decides LOCAL vs EXTERNAL / executability
                     Falls back to keyword rules if LLM is unavailable.

Two modes of operation:
  1. detect_action_item(segment, speaker)  — per-segment call during live transcript
     Returns a single action item dict or None if no action item found.

  2. get_all_action_items(transcript) — on-demand bulk extraction
     Returns a list of all action items from the full transcript.

Action item schema:
  {
    "task":            str,   # action item description
    "owner":          str,   # person responsible (or "Unknown")
    "classification":  "LOCAL" | "EXTERNAL",
    "executability":   "CAN_EXECUTE" | "CANNOT_EXECUTE"
  }
"""

from __future__ import annotations

import logging
import re

from app.bot.llm_client import make_llm_client
from app.config import settings

log = logging.getLogger(__name__)


# Module-level singleton — delegated entirely to llm_client.py


def _get_llm_client() -> tuple:
    """Return (client, model) via the shared factory."""
    return make_llm_client()


# ── Classification prompt ─────────────────────────────────────────────────────

_CLASSIFY_SYSTEM = """\
You are a task classifier for meeting action items.

Given a task description, respond with EXACTLY one word — either LOCAL or EXTERNAL.

LOCAL  = the task can be completed RIGHT NOW using only the words already spoken
         in this meeting. No external tools, systems, or people needed.
         Extremely rare. Valid examples ONLY:
           "Summarize what was discussed"
           "List the topics we covered"
           "Draft a recap of this meeting"

EXTERNAL = everything else. Any task involving real-world work, code, files,
           people, deadlines, systems, APIs, emails, meetings, or future action.
           Examples: fix a bug, send a report, schedule a meeting, deploy code,
           update documentation, reach out to someone, review a PR.

When in doubt, answer EXTERNAL.
Respond with exactly one word: LOCAL or EXTERNAL. No explanation.\
"""


# ── Pre-filters — skip these segments entirely ────────────────────────────────

_NOT_ACTION_ITEM = re.compile(
    r"\b(start with|kick off|begin with|let'?s start|we will start|we'?ll start|"
    r"let'?s discuss|we will discuss|we'?ll discuss|going to discuss|"
    r"what are the action items|tell me the action items|give me the action items|"
    r"any action items|do (we|i|you) have any|have any action|"
    r"do we have|do i have|are there any action|are there action|"
    r"what('?s| is| are) (the )?(action items?|tasks?|next steps?)|"
    r"determine if|check if there are|see if there are|"
    r"summarize|summary|recap)\b",
    re.IGNORECASE,
)

_TASK_IS_QUESTION = re.compile(
    r"\?$|^(do |are |is |have |what |when |where |who |how )", re.IGNORECASE
)

# Bot names — segments directed at the bot are never action items
_BOT_NAME_RE = re.compile(r"\b(nova|zbot|hey\s+nova|hey\s+zbot)\b", re.IGNORECASE)

# ── Action verbs — extracted task must contain at least one ───────────────────
# Listed as base forms; the regex matches base + common inflections (-ing, -ed, -s)
_ACTION_VERB_BASES = [
    "update", "fix", "send", "write", "create", "prepare", "schedule",
    "review", "complete", "submit", "deploy", "push", "merge", "test",
    "document", "move", "add", "remove", "change", "implement",
    "configure", "coordinate", "present", "finalize", "approve",
    "escalate", "contact", "email", "call", "book", "request", "build",
    "refactor", "migrate", "upgrade", "monitor", "track", "report",
    "analyze", "resolve", "investigate", "research", "draft", "share",
    "upload", "integrate", "sync", "confirm", "notify", "inform",
    "assign", "delegate", "address", "handle", "raise", "connect",
    "align", "clarify", "collect", "gather", "compile", "consolidate",
    "validate", "follow",           # "follow up"
    "reach",                        # "reach out"
    "look",                         # "look into"
    "set",                          # "set up"
    "clean",                        # "clean up"
]

_ACTION_VERB = re.compile(
    r"\b(" + "|".join(_ACTION_VERB_BASES) + r")(?:e?[sd]|ing|es)?\b",
    re.IGNORECASE,
)

# ── Commitment patterns ───────────────────────────────────────────────────────
# Each tuple: (compiled pattern, owner_type)
# Capture group 1 = task fragment (or name for "named" type)
# Capture group 2 = task fragment for "named" type
#
# owner_type:
#   "speaker"  → the current speaker is the owner  (I will / I need to)
#   "team"     → team commitment; use speaker as proxy (we will)
#   "named"    → group(1) is a name, group(2) is the task
#   "directive" → addressee unknown (can you / please / make sure)

_PATTERNS: list[tuple[re.Pattern, str]] = [
    # ── I will / I'll / I'm going to / I am going to ─────────────────────────
    (re.compile(
        r"\bI(?:'m| am)?\s+(?:going\s+to|will)\s+(?:go\s+ahead\s+and\s+)?(.+)",
        re.I,
    ), "speaker"),
    (re.compile(r"\bI'll\s+(?:go\s+ahead\s+and\s+)?(.+)", re.I), "speaker"),
    # I need/have/got to
    (re.compile(r"\bI\s+(?:need|have|got)\s+to\s+(.+)", re.I), "speaker"),
    # I must / I should
    (re.compile(r"\bI\s+(?:must|should)\s+(.+)", re.I), "speaker"),
    # I'll make sure (to)
    (re.compile(r"\bI'll\s+make\s+sure\s+(?:to\s+)?(.+)", re.I), "speaker"),

    # ── we will / we'll / we're going to ─────────────────────────────────────
    (re.compile(
        r"\bwe(?:'re| are)?\s+(?:going\s+to|will)\s+(?:go\s+ahead\s+and\s+)?(.+)",
        re.I,
    ), "team"),
    (re.compile(r"\bwe'll\s+(?:go\s+ahead\s+and\s+)?(.+)", re.I), "team"),
    # we will go ahead and (explicit)
    (re.compile(r"\bwe\s+will\s+go\s+ahead\s+and\s+(.+)", re.I), "team"),
    # we need/have/got to
    (re.compile(r"\bwe\s+(?:need|have|got)\s+to\s+(.+)", re.I), "team"),
    # we must / we should
    (re.compile(r"\bwe\s+(?:must|should)\s+(.+)", re.I), "team"),

    # ── [Name] will / [Name] needs to ────────────────────────────────────────
    # Name = Capitalized word(s); re.I makes it case-flexible at runtime but
    # the \b[A-Z] heuristic filters common lowercase function words
    (re.compile(
        r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s+(?:will|'ll)\s+(.+)",
        re.I,
    ), "named"),
    (re.compile(
        r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s+"
        r"(?:needs?\s+to|has\s+to|should|must)\s+(.+)",
        re.I,
    ), "named"),

    # ── Directives ────────────────────────────────────────────────────────────
    (re.compile(r"\bcan\s+you\s+(.+)", re.I), "directive"),
    (re.compile(r"\bplease\s+(.+)", re.I), "directive"),
    (re.compile(r"\bmake\s+sure\s+(?:to\s+|you\s+|we\s+)?(.+)", re.I), "directive"),
]

# Common words that look like names in the "named" pattern but aren't
_NOT_A_NAME = re.compile(
    r"^(the|a|an|this|that|these|those|okay|well|right|so|hey|hi|hello|"
    r"let|make|can|will|shall|just|also|even|still|yes|no|but|and|or|"
    r"then|when|where|what|who|how|why|here|there|now|later|soon|today|"
    r"good|great|nice|sure|sorry|thanks|thank|please|maybe|perhaps|"
    r"think|going|look|some|any|all|both|each|every|few|more|most|"
    r"other|same|such|very|really|actually|basically|essentially)$",
    re.IGNORECASE,
)

# Noise suffixes to strip from the end of extracted tasks
_NOISE_SUFFIX = re.compile(
    r"\s+(?:and\s+also\b|and\s+then\b|and\s+I\b|and\s+we\b|"
    r"by\s+the\s+way\b|you\s+know\b|i\s+mean\b|right\b[,?]?"
    r"|so\s+yeah\b|okay\b[,?]?).*$",
    re.IGNORECASE,
)

# Cut at first sentence-ending punctuation (after at least 5 chars)
_SENTENCE_END = re.compile(r"(?<=[a-z])[.!?]\s")

# ── Executability classification ──────────────────────────────────────────────
# LOCAL / CAN_EXECUTE  → pure text-processing tasks completable from the
#                        transcript alone (extremely rare in practice).
#                        Examples: "summarize what was discussed",
#                                  "list the topics covered"
# EXTERNAL / CANNOT_EXECUTE → everything else (real-world work, tools,
#                              systems, people, deadlines, files, code, etc.)
_LOCAL_TASK = re.compile(
    r"\b(summarize|summary|summarise|recap|recapitulate|"
    r"list\s+the\s+topics?|list\s+(?:what|all)|"
    r"draft\s+a\s+(?:summary|recap|list)|"
    r"write\s+(?:up\s+)?(?:a\s+)?(?:summary|recap)|"
    r"compile\s+(?:a\s+)?(?:summary|list|recap))\b",
    re.IGNORECASE,
)

# Any of these words in the task → force EXTERNAL regardless of above
_EXTERNAL_OVERRIDE = re.compile(
    r"\b(update|fix|send|deploy|push|merge|test|schedule|email|call|"
    r"contact|reach\s+out|follow\s+up|review|submit|create|build|"
    r"implement|configure|migrate|upgrade|escalate|notify|assign|"
    r"document|report|monitor|track|resolve|investigate|validate|"
    r"coordinate|approve|request|book|prepare|present|finalize|"
    r"share|upload|integrate|sync|confirm|refactor|clean\s+up|"
    r"collect|gather|handle|raise|connect|align|clarify|delegate)\b",
    re.IGNORECASE,
)


def _classify_fallback(task: str) -> tuple[str, str]:
    """Keyword-based fallback classification when LLM is unavailable."""
    if _LOCAL_TASK.search(task) and not _EXTERNAL_OVERRIDE.search(task):
        return "LOCAL", "CAN_EXECUTE"
    return "EXTERNAL", "CANNOT_EXECUTE"


async def _classify_with_llm(task: str) -> tuple[str, str]:
    """
    Ask the LLM to classify a task as LOCAL or EXTERNAL.

    Gated by feature_llm_classification_enabled.
    Falls back to keyword rules when flag is off, LLM unavailable, or on any error.
    Uses a minimal prompt (single-word response) to keep latency low.
    """
    if not settings.feature_llm_classification_enabled:
        return _classify_fallback(task)

    client, model = _get_llm_client()
    if client is None:
        log.debug("[action_items] no LLM configured — using keyword fallback")
        return _classify_fallback(task)

    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _CLASSIFY_SYSTEM},
                {"role": "user", "content": task},
            ],
            temperature=0.0,
            max_tokens=5,       # we only need one word
        )
        answer = response.choices[0].message.content.strip().upper()
        if answer.startswith("LOCAL"):
            log.debug("[action_items] LLM classified LOCAL: %s", task[:60])
            return "LOCAL", "CAN_EXECUTE"
        log.debug("[action_items] LLM classified EXTERNAL: %s", task[:60])
        return "EXTERNAL", "CANNOT_EXECUTE"
    except Exception as exc:
        log.debug("[action_items] LLM classify failed (%s) — using fallback", exc)
        return _classify_fallback(task)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clean_task(raw: str) -> str:
    """Trim noise from the end of an extracted task fragment."""
    raw = raw.strip()
    # Cut at first sentence end (e.g. "send the report. I'll also update...")
    m = _SENTENCE_END.search(raw, 5)
    if m:
        raw = raw[:m.start() + 1].strip()
    # Remove noise suffix phrases
    raw = _NOISE_SUFFIX.sub("", raw).strip()
    # Strip trailing punctuation except period
    raw = raw.rstrip(",;:!?").strip()
    # Truncate generously
    if len(raw) > 120:
        raw = raw[:120].rsplit(" ", 1)[0] + "..."
    # Capitalize first letter
    return raw[0].upper() + raw[1:] if raw else raw


def _extract_from_segment(segment: str, speaker: str | None = None) -> dict | None:
    """
    Try to extract one action item from a single transcript segment.

    Tries each commitment pattern in order; returns the first match whose
    task fragment contains a concrete action verb.
    """
    # Skip bot-directed utterances
    if _BOT_NAME_RE.search(segment):
        return None

    for pattern, owner_type in _PATTERNS:
        m = pattern.search(segment)
        if not m:
            continue

        if owner_type == "named":
            name_candidate = m.group(1).strip()
            task_raw = m.group(2).strip() if m.lastindex and m.lastindex >= 2 else ""
            # Reject common non-name words
            if _NOT_A_NAME.match(name_candidate):
                continue
            # Reject single-char or all-uppercase short strings (initials)
            if len(name_candidate) <= 2 or (
                name_candidate == name_candidate.upper()
                and len(name_candidate) <= 4
                and " " not in name_candidate
            ):
                continue
        else:
            task_raw = m.group(1).strip() if m.lastindex else ""
            name_candidate = None

        if not task_raw:
            continue

        # Task must contain a concrete action verb
        if not _ACTION_VERB.search(task_raw):
            continue

        # Post-filter: reject meta-questions and agenda statements
        if _NOT_ACTION_ITEM.search(task_raw) or _TASK_IS_QUESTION.search(task_raw):
            continue

        task = _clean_task(task_raw)
        if not task or len(task) < 8:
            continue

        # Determine owner
        if owner_type == "speaker":
            owner = speaker or "Unknown"
        elif owner_type == "team":
            # "we will" — the speaker is committing on behalf of themselves/team
            owner = speaker or "Unknown"
        elif owner_type == "named":
            owner = name_candidate
        else:  # directive — can you / please / make sure
            owner = "Unknown"

        log.debug("[action_items] rule-matched: owner=%s task=%s", owner, task[:60])
        # Classification is deferred — caller will invoke _classify_with_llm
        return {
            "task": task,
            "owner": owner,
            "classification": None,   # filled in by detect_action_item
            "executability": None,
        }

    return None


# ── Public API ─────────────────────────────────────────────────────────────────

async def detect_action_item(
    segment: str, speaker: str | None = None
) -> dict | None:
    """
    Per-segment action item detection.

    Step 1 (sync)  — regex commitment patterns extract task + owner instantly.
    Step 2 (async) — LLM classifies LOCAL vs EXTERNAL / executability.
                     Falls back to keyword rules if LLM is unavailable.

    Returns a single action item dict or None.
    """
    if not segment or len(segment.strip()) < 10:
        return None

    segment = segment.strip()

    # Global pre-filters
    if _NOT_ACTION_ITEM.search(segment) or _TASK_IS_QUESTION.search(segment):
        return None

    item = _extract_from_segment(segment, speaker=speaker)
    if item is None:
        return None

    # LLM classifies executability; keyword fallback if LLM unavailable
    classification, executability = await _classify_with_llm(item["task"])
    item["classification"] = classification
    item["executability"] = executability
    return item


async def get_all_action_items(transcript: str) -> list[dict]:
    """
    Bulk action item extraction from a full transcript string.

    Expects lines in "Speaker: text" format (as stored in DB).
    Processes each line independently and deduplicates by task text.
    Async for API compatibility — runs synchronously.
    """
    if not transcript or not transcript.strip():
        return []

    results: list[dict] = []
    seen_tasks: set[str] = set()

    for line in transcript.splitlines():
        line = line.strip()
        if not line:
            continue

        # Parse "Speaker: text" format
        speaker: str | None = None
        text = line
        if ": " in line:
            parts = line.split(": ", 1)
            candidate = parts[0].strip()
            # Only treat as speaker name if it's short and not a URL/timestamp
            if len(candidate) < 60 and not candidate.startswith("http"):
                speaker = candidate
                text = parts[1].strip()

        if not text or text.startswith("💬"):
            continue

        item = await detect_action_item(text, speaker=speaker)
        if not item:
            continue

        # Exact dedup by task text
        task_key = item["task"].lower().strip()
        if task_key in seen_tasks:
            continue
        seen_tasks.add(task_key)
        results.append(item)

    log.info("[action_items] Rule-based extracted %d items", len(results))
    return results


# ── Formatting (unchanged API) ────────────────────────────────────────────────

def format_action_item_chat(item: dict, index: int | None = None) -> str:
    """Format a single action item for posting in meeting chat."""
    prefix = f"{index}. " if index is not None else "• "
    icon = "✅" if item.get("executability") == "CAN_EXECUTE" else "🔗"
    owner = item.get("owner", "Unknown")
    owner_str = f" — Owner: {owner}" if owner and owner != "Unknown" else ""
    classification = item.get("classification", "EXTERNAL")
    return (
        f"{icon} {prefix}**{item['task']}**{owner_str}\n"
        f"   Type: {classification} | {item.get('executability', 'CANNOT_EXECUTE')}"
    )


def format_action_items_list(items: list[dict]) -> str:
    """Format a full list of action items for chat posting."""
    if not items:
        return "No action items detected in this meeting so far."
    lines = ["📋 **Action Items:**\n"]
    for i, item in enumerate(items, 1):
        lines.append(format_action_item_chat(item, index=i))
    return "\n".join(lines)
