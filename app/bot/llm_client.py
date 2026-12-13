"""
llm_client.py -- centralised LLM client factory for ZBot.

Single source of truth for client creation. Every module that calls an LLM
imports make_llm_client() from here -- no copy-paste client setup anywhere.

Precedence:
  1. Ollama (local) when ollama_enabled=true       -> AsyncOpenAI client
  2. Generic OpenAI-compatible endpoint when
     llm_api_key is set                            -> AsyncOpenAI client
  3. (None, None) -> caller must handle gracefully

Generic OpenAI-compatible endpoint:
  Base URL : llm_api_base  (env LLM_API_BASE, default https://api.openai.com/v1)
  Endpoint : POST {llm_api_base}/chat/completions
  Auth     : Bearer token from llm_api_key (env LLM_API_KEY)
  Model    : llm_model     (env LLM_MODEL, default gpt-4o-mini)
  Timeout  : llm_request_timeout_s (env LLM_REQUEST_TIMEOUT_S)
"""

from __future__ import annotations

import logging

import httpx
from openai import AsyncOpenAI

from app.config import settings

log = logging.getLogger(__name__)

# Module-level singleton -- lazy, created on first call, reused thereafter.
_client: AsyncOpenAI | None = None
_model: str = ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def make_llm_client() -> tuple[AsyncOpenAI, str] | tuple[None, None]:
    """Return (client, model_name) ready to call .chat.completions.create().

    Returns (None, None) if no LLM backend is configured -- callers must handle
    this gracefully (log a warning, skip the LLM call, return a sensible default).

    The client is a module-level singleton -- cheap to call repeatedly.
    """
    global _client, _model

    if _client is not None:
        return _client, _model

    if settings.ollama_enabled:
        log.debug(
            "[llm_client] Using Ollama at %s model=%s",
            settings.ollama_base_url,
            settings.ollama_model,
        )
        _client = AsyncOpenAI(
            api_key="ollama",
            base_url=settings.ollama_base_url,
            http_client=httpx.AsyncClient(trust_env=False),
        )
        _model = settings.ollama_model
        return _client, _model

    if not settings.llm_api_key:
        log.warning(
            "[llm_client] No LLM configured. "
            "Set LLM_API_KEY (any OpenAI-compatible API key) or enable OLLAMA_ENABLED."
        )
        return None, None

    log.debug(
        "[llm_client] Using OpenAI-compatible endpoint %s model=%s timeout=%ss",
        settings.llm_api_base,
        settings.llm_model,
        settings.llm_request_timeout_s,
    )
    # The OpenAI SDK applies its own `timeout` per request, which overrides any
    # timeout configured on the httpx client -- so the timeout is passed here.
    _client = AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_api_base,
        timeout=settings.llm_request_timeout_s,
        http_client=httpx.AsyncClient(trust_env=False),
    )
    _model = settings.llm_model
    return _client, _model


def reset_client() -> None:
    """Force the next make_llm_client() call to rebuild the client.

    Call this if settings change at runtime (e.g. in tests).
    """
    global _client, _model
    _client = None
    _model = ""
