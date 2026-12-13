"""
summarizer.py - LLM-powered meeting summarization via an OpenAI-compatible endpoint.

Uses the configured OpenAI-compatible LLM endpoint (or local Ollama) to generate concise summaries
from accumulated transcript segments.
"""

import re
import logging

from app.bot.llm_client import make_llm_client
from app.config import settings

log = logging.getLogger(__name__)


def _strip_markdown(text: str) -> str:
    """Remove common markdown so the summary is readable in Zoom chat plain text."""
    # Remove headers (## Title, # Title)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Remove bold/italic (**text**, *text*, __text__, _text_)
    text = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)
    text = re.sub(r"_{1,2}([^_]+)_{1,2}", r"\1", text)
    # Remove backtick code spans
    text = re.sub(r"`([^`]+)`", r"\1", text)
    # Collapse 3+ consecutive newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

SYSTEM_PROMPT = f"""
You are a professional meeting assistant for {settings.enterprise_name}.
You will receive a raw transcript from a Zoom meeting.
Your job is to produce a clear, concise summary with:
  1. Key discussion points (bullet list)
  2. Decisions made (if any)
  3. Action items (if any, with owner if mentioned)
  4. Any notable follow-ups or open questions

IMPORTANT FORMATTING RULES:
- Use PLAIN TEXT only. No markdown, no asterisks, no bold, no headers with ##.
- Use simple dashes (-) for bullet points.
- Keep the total summary under 800 characters so it fits in Zoom chat.
- Be concise. If the transcript is too short or unclear to summarize, say so briefly.
"""


async def summarize_transcript(transcript_text: str) -> str:
    """
    Generate a meeting summary using Ollama or the configured OpenAI-compatible endpoint.
    Returns the summary string, or an error message if unavailable.
    """
    client, model = make_llm_client()

    if client is None:
        return (
            " No LLM configured. "
            "Set LLM_API_KEY (OpenAI-compatible API key) in .env "
            "or set OLLAMA_ENABLED=true."
        )

    if not transcript_text.strip():
        return "No transcript content available to summarize."

    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Please summarize this meeting transcript:\n\n{transcript_text}",
                },
            ],
            temperature=0.3,
            max_tokens=600,
        )
        summary = response.choices[0].message.content.strip()
        # Strip markdown formatting — Zoom chat renders it as raw asterisks/hashes
        summary = _strip_markdown(summary)
        log.info("Summary generated (%d chars)", len(summary))
        return summary
    except Exception as exc:
        log.error("Summarization failed: %s", exc)
        return f"Summary generation failed: {exc}"
