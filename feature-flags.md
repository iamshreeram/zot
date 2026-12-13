# ZBot — Feature Flags

Canonical registry of runtime feature flags. Every flag lives in `app/config.py`
(loaded from `config.yaml`, overridable per-deployment via env). Keep this table
in sync when adding/removing a flag.

> Convention: booleans end in `_enabled` (or `toggle_*` for pure UI toggles).
> Env override = the field name UPPER-CASED unless noted.

## Core brains / reply path

| Flag | Default | What it gates |
|------|---------|---------------|
| `kafka_enabled` | false | Route replies through the Kafka "brain" (sole path when on). |
| `ollama_enabled` | false | Local Ollama LLM brain (takes precedence over the OpenAI-compatible endpoint). |
| `llm_chat_reply_enabled` | see config | Allow the LLM to generate chat replies at all. |
| `conversation_mode_enabled` | see config | Free-form conversation vs. command-only. |
| `llm_transcript_context_enabled` | see config | Attach rolling transcript context to brain requests. |
| `feature_llm_classification_enabled` | see config | LLM classifies LOCAL/EXTERNAL intent; false = keyword fallback. |
| `address_by_name_enabled` | true | Open the first reply with the asker's name when known. |

## Speech (STT/TTS)

| Flag | Default | What it gates |
|------|---------|---------------|
| `tts_enabled` | see config | Text-to-speech output. |
| `kyutai_enabled` | see config | Kyutai/pocket-tts TTS provider. |
| `qwen_enabled` | see config | Qwen TTS provider. |
| `moshi_enabled` | false | Route TTS through Moshi speech-to-speech WS. |
| `moshi_fallback_enabled` | false | On Moshi failure: false = stay silent, true = fall back to `tts_provider`. |
| `voice_verify_enabled` | true | Verify recorded voice samples via STT against the read script. |
| `toggle_record_option` (`TOGGLE_RECORD_OPTION`) | false | Show the in-browser voice recorder (needs HTTPS/secure context). |
| `feature_listen_only` | false | Show the "Listen-only (muted)" option on the join form. |

## Meetings / platform

| Flag | Default | What it gates |
|------|---------|---------------|
| `feature_teams_enabled` | see config | Microsoft Teams adapter (in addition to Zoom). |
| `feature_action_items_enabled` | see config | Action-item extraction. |
| `feature_schedule_enabled` | false | Show the "Schedule a Meeting" UI (form + planned schedules). |
| `scheduler_enabled` | false | Auto-join scheduled/recurring meetings (background task). |
| `trigger_api_enabled` | false | External trigger API (`POST /api/trigger/join`); needs `trigger_api_key`. |

## Branding (not flags, but deployment-configurable)

| Config | Env | What it does |
|--------|-----|--------------|
| `enterprise_name` | `ENTERPRISE_NAME` | Tenant/company name in the UI. |
| `app_display_name` | — | Product name after the tenant name. |
| `tenant_theme` | `TENANT_THEME` | Primary brand color (hex). |
| `tenant_theme_accent` | — | Accent color (hex). |

## LLM endpoint (not flags, deployment-configurable)

| Config | Env | What it does |
|--------|-----|--------------|
| `llm_api_key` | `LLM_API_KEY` | Secret key for the OpenAI-compatible endpoint. Empty = no LLM unless Ollama is enabled. |
| `llm_api_base` | `LLM_API_BASE` | Base URL of an OpenAI-compatible API (default `https://api.openai.com/v1`). |
| `llm_model` | `LLM_MODEL` | Model name sent to `llm_api_base` (default `gpt-4o-mini`). |
| `llm_request_timeout_s` | `LLM_REQUEST_TIMEOUT_S` | Per-request timeout in seconds for direct LLM calls (default `30`). |

## Adding a new flag — checklist

When you introduce a flag, do **all** of these in the same PR:

1. [ ] Add the field to `app/config.py` (bool, ending in `_enabled` or `toggle_*`).
2. [ ] Add a default to `config.yaml` with a short comment.
3. [ ] If it gates UI, pass it from the route (e.g. `app/routes/web.py`) and
       wrap the markup in `{% if flag %} … {% endif %}`.
4. [ ] **Document it in a table above** (name, default, what it gates).
5. [ ] If it removes/renames a flag, delete the old doc row too.

The automated guard in `tests/test_feature_flag_registry.py` fails CI if this
file documents a flag that no longer exists in `app/config.py` (stale docs) — so
keep the table honest. Run it with `pytest tests/test_feature_flag_registry.py`.

---

_See also `backlog.md` for planned features._
