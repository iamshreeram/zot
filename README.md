# ZBot

ZBot is a self-hosted meeting bot. It joins a Zoom or Microsoft Teams meeting in a headless Chromium browser, follows the meeting's live captions, stores a speaker-attributed transcript in a local database, and answers people who mention its name. Answers come from an OpenAI-compatible LLM endpoint or a local Ollama server, and can be spoken into the meeting with a text-to-speech (TTS) engine. A FastAPI web UI lists meetings, shows transcripts, and exports them.

> **Before you use it:** recording or transcribing people may require their consent under local law and under the meeting's own policies. Tell participants when the bot is present.

## Features

| Area | What it does |
|---|---|
| Meeting join | Joins Zoom or Microsoft Teams meetings through Playwright-driven Chromium. Set `FEATURE_TEAMS_ENABLED=false` to fall back to Zoom for every meeting. |
| Live transcript | Default `TRANSCRIPTION_SOURCE=captions` reads the meeting's live captions and stores speaker-attributed lines. |
| Local speech-to-text | Optional `TRANSCRIPTION_SOURCE=audio` captures audio in the browser and transcribes it with faster-whisper. |
| Chat replies | When the bot name or an alias is mentioned, the configured LLM answers. The answer is posted to meeting chat and, if TTS is enabled, spoken. |
| Summaries | `POST /api/meetings/{id}/summarize` asks the LLM for a summary of the meeting. |
| Action items | Optional action-item detection (`FEATURE_ACTION_ITEMS_ENABLED`, on by default). |
| Voice (TTS) | Optional spoken replies with Kyutai pocket-tts (default) or Qwen3-TTS. Custom voices can be uploaded as WAV samples. |
| Web UI and exports | Login, meeting list, transcript viewer, and exports as JSON, CSV, SRT, and VTT. |
| Accounts | Username and password accounts with `admin` and `user` roles. |
| Optional integrations (off by default) | External trigger API, scheduled joins, Zoom REST API for participant names, and Kafka. |

## Requirements

- Python 3.11 or newer (`.python-version` pins 3.12).
- [`uv`](https://docs.astral.sh/uv/) or `pip`, using the default public PyPI index.
- Chromium, installed through Playwright (`playwright install chromium`).
- An LLM for chat replies and summaries: either an API key for an OpenAI-compatible endpoint, or a local [Ollama](https://ollama.com) server. Without one, transcription still works and LLM features are skipped.
- Optional: `ffmpeg`. Tempo adjustment and voice denoising are skipped when it is not installed.
- Optional: a TTS engine (see [Voice](#voice-tts)).

## Quick start

These commands use only the public PyPI index. Run them from the project root.

With `uv`:

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"     # runtime + test dependencies
playwright install chromium
cp .env.example .env           # then edit .env (see Configuration)
python run.py
```

With `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
playwright install chromium
cp .env.example .env
python run.py
```

`run.py` starts the server on `APP_HOST` and `APP_PORT` (default `0.0.0.0:8765`). Open http://localhost:8765, then create an admin account:

```bash
python -m app.cli create-admin
```

If you do not want voice replies, set `TTS_ENABLED=false` in `.env`. The database file (`zbot.db` by default) is created on first start.

## Configuration

Settings come from three sources, highest priority first:

1. Environment variables
2. A `.env` file in the project root
3. `config.yaml` (the documented defaults)

Each setting's environment name is its name in `config.yaml` in UPPER_SNAKE_CASE. For example, `llm_model` is set with `LLM_MODEL`. Keep secrets in `.env` or in environment variables, never in `config.yaml`. `.env` is git-ignored.

Key settings:

| Environment variable | Default | Purpose |
|---|---|---|
| `APP_HOST` / `APP_PORT` | `0.0.0.0` / `8765` | Bind address and port. Use `127.0.0.1` for local-only access. |
| `DATABASE_URL` | `sqlite+aiosqlite:///zbot.db` | Database URL. SQLite is the only driver in the dependency list. |
| `SECRET_KEY` | `change-me-in-production` | Signs session cookies. **Replace it.** |
| `ENVIRONMENT` | `development` | `development` or `production`. |
| `ENTERPRISE_NAME` / `APP_DISPLAY_NAME` | `Your Company` / `Meeting Transcriber` | Branding shown in the UI. |
| `TENANT_THEME` / `TENANT_THEME_ACCENT` | `#2563eb` / `#f59e0b` | UI colors (hex). |
| `BOT_NAME` / `BOT_ALIASES` | `ZBot` / comma-separated list | Name the bot answers to, and extra trigger words. |
| `MEETING_PLATFORM` | `teams` | Default platform: `zoom` or `teams`. |
| `SHOW_BROWSER` | `false` | Show the Chromium window instead of running headless. |
| `TRANSCRIPTION_SOURCE` | `captions` | `captions` or `audio`. |
| `WHISPER_MODEL` | `base` | faster-whisper model, used when `TRANSCRIPTION_SOURCE=audio`. |
| `LLM_API_KEY` | empty | API key for an OpenAI-compatible endpoint. Empty disables LLM calls unless Ollama is enabled. |
| `LLM_API_BASE` | `https://api.openai.com/v1` | Base URL of the endpoint. Do not include `/chat/completions`. |
| `LLM_MODEL` | `gpt-4o-mini` | Model name sent to `LLM_API_BASE`. |
| `LLM_REQUEST_TIMEOUT_S` | `30` | Timeout for each LLM request, in seconds. |
| `OLLAMA_ENABLED` | `false` | When `true`, Ollama is used instead of `LLM_API_KEY`. |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434/v1` / `gemma3:4b` | Ollama endpoint and model. |
| `LLM_CHAT_REPLY_ENABLED` | `true` | Answer in chat when the bot is mentioned. |
| `CHAT_REPLY_DEBOUNCE_MS` | `400` | Wait this long after the last mention before answering. |
| `LLM_TRANSCRIPT_CONTEXT_LINES` | `40` | Recent transcript lines sent to the LLM as context. |
| `TTS_ENABLED` / `TTS_PROVIDER` | `true` / `kyutai` | Enable spoken replies; provider is `kyutai` or `qwen`. |
| `KYUTAI_VOICE` | `alba` | Built-in voice name, or a path to a WAV file for voice cloning. |
| `KYUTAI_CLI` | `.venv/bin/python3` | Python interpreter that has `pocket-tts` installed. |
| `HF_TOKEN` | empty | Hugging Face token, if a model download needs one. |
| `FEATURE_ZOOM_API` | `false` | Use the Zoom REST API for participant names (needs the three `ZOOM_*` values). |
| `ZOOM_ACCOUNT_ID` / `ZOOM_CLIENT_ID` / `ZOOM_CLIENT_SECRET` | empty | Zoom Server-to-Server OAuth credentials. |
| `FEATURE_DEBUG` | `true` in `config.yaml` | Enables unauthenticated `/api/debug/*` endpoints. Set `false` on shared servers. |
| `SCHEDULER_ENABLED` / `FEATURE_SCHEDULE_ENABLED` | `false` / `false` | Scheduled joins and their UI. |
| `TRIGGER_API_ENABLED` / `TRIGGER_API_KEY` | `false` / empty | External trigger API (`POST /api/trigger/join`). Requires the key in the `X-API-Key` header. |
| `KAFKA_ENABLED` | `false` | Route LLM requests through Kafka. See [Kafka](#kafka-optional). |

`feature-flags.md` lists every feature flag and what it controls. `.env.example` is a template with the most common overrides.

### LLM selection

1. If `OLLAMA_ENABLED=true`, ZBot uses Ollama at `OLLAMA_BASE_URL`.
2. Otherwise, if `LLM_API_KEY` is set, ZBot uses the OpenAI-compatible endpoint at `LLM_API_BASE`.
3. Otherwise no LLM is configured. Chat replies and summaries are skipped and a warning is logged.

## Running

- **Web UI:** http://localhost:8765. Sign in at `/login`. The home page has the join form and the meeting list.
- **Join from the UI:** submit the join form, which posts to `POST /api/meetings/join`. Form fields: `meeting_id` (required), `passcode`, `bot_name`, `platform` (`zoom` or `teams`), and `mode` (`server`, `browser`, or `local`; the form defaults to `server`).
- **Join from a terminal (Zoom):** `python scripts/join.py <meeting_id> [passcode] [--name NAME]`.
- **Local agent:** to run the bot browser and audio on your own machine and stream the transcript back, use `scripts/local_agent.py` with the server URL, meeting id, and token shown on the meeting page.
- **Health:** `GET /health` returns `{"status": "ok"}`. `GET /health/ready` also checks the database.

### Main API routes

| Route | Purpose |
|---|---|
| `POST /api/meetings/join` | Start the bot in a meeting. |
| `POST /api/meetings/{id}/leave` | Make the bot leave. |
| `POST /api/meetings/{id}/chat` | Send a message to meeting chat. |
| `POST /api/meetings/{id}/summarize` | Generate a meeting summary. |
| `GET /api/meetings/{id}/transcript` | Read the transcript. |
| `GET /api/export/meetings/{id}/{json\|csv\|srt\|vtt}` | Export a transcript. |
| `POST /api/tts/voices/upload` | Upload a WAV sample as a custom voice. |
| `POST /api/trigger/join` | External join request (requires `X-API-Key`). |

Routes marked as public in `app/auth.py` (`/auth/*`, `/api/trigger`, `/api/agent`, `/ws`, `/api/debug`) handle their own checks. See [Security](#security).

## Voice (TTS)

- **Kyutai pocket-tts (default).** Install the engine into the interpreter named by `KYUTAI_CLI`: `pip install pocket-tts scipy`. This is the command the app itself prints when the engine is missing. Download the model with `python scripts/download_kyutai_model.py`. The download needs access to huggingface.co.
- **Qwen3-TTS.** Set `TTS_PROVIDER=qwen` and `QWEN_ENABLED=true`. Its dependencies are not in `pyproject.toml`, so install them separately.
- **Custom voices.** Upload a WAV sample through the voice manager in the UI or through `POST /api/tts/voices/upload`. Voice profiles live in `voices/`.

## Transcription

- **`captions` (default):** reads the captions the meeting platform renders on the page. No local audio capture is used.
- **`audio`:** captures meeting audio in the browser, sends it to the server, and transcribes it with faster-whisper. Tune it with the `WHISPER_*` settings. Download the Whisper model with `python scripts/download_model.py`.

`docs/WORKFLOW.md` describes the data flow from speech to transcript and reply.

## Kafka (optional)

With `KAFKA_ENABLED=true`, ZBot sends LLM requests to `KAFKA_TOPIC_INPUT` (default `zbot.requests`) on `KAFKA_BROKERS`, and expects replies on `KAFKA_TOPIC_RESPONSE` (default `zbot.responses`). The integration is experimental and disabled by default. `app/main.py` currently starts only the producer; the input-consumer call is commented out. `scripts/verify_kafka.py` checks the broker round trip. A service that reads requests and writes replies is not part of this project.

## Testing

```bash
uv pip install -e ".[dev]"     # or: pip install -e ".[dev]"
pytest
```

Tests use an in-memory SQLite database (`tests/conftest.py`). The suite is not fully green on this snapshot. Run `pytest -q` to see which tests fail.

## Project layout

```
app/
  main.py              FastAPI application, startup and shutdown
  config.py            typed settings (env > .env > config.yaml)
  cli.py               user management: create-admin, create-user, list-users
  auth.py              password hashing, sessions, role checks
  database.py          SQLAlchemy engine and session setup
  models.py            database models
  routes/              web UI, API, exports, local agent, trigger API, WebSocket
  bot/
    manager.py         one bot session per meeting; transcript persistence
    adapters/          Zoom and Teams page automation (Playwright)
    caption.py         live-caption capture
    chat.py            mention detection and debounced LLM replies
    llm_client.py      LLM client factory (OpenAI-compatible or Ollama)
    summarizer.py      meeting summaries
    action_items.py    action-item detection
    webrtc_audio.py    in-browser audio capture and playback
    tts/               Kyutai and Qwen TTS engines, voice profiles
  kafka/               optional Kafka producer and consumer
  scheduler.py         scheduled joins (optional)
  templates/           Jinja2 HTML templates
scripts/               model downloads, local agent, terminal join, Kafka check
tests/                 pytest suite
voices/                voice registry and profiles
config.yaml            documented defaults
.env.example           template for secrets and overrides
feature-flags.md       feature flag reference
docs/WORKFLOW.md       end-to-end data flow
```

## Limitations

- Joining and caption capture drive the Zoom and Teams web pages. Changes to those pages can require selector updates.
- Speaker names come from captions and are best-effort. The Zoom REST API improves them when configured.
- SQLite is the only database driver in the dependency list. Other databases need their own driver.
- Kafka support is experimental (see above).
- Some tests fail on this snapshot.

## Security

- Replace `SECRET_KEY` before exposing the server.
- Keep secrets in `.env` or environment variables. Do not commit `.env`.
- `/auth/signup` is public and creates `user` accounts. If other people can reach the server, restrict access at the network layer or remove the signup route.
- `FEATURE_DEBUG` defaults to `true` in `config.yaml`, which exposes `/api/debug/*` without a login. Set `FEATURE_DEBUG=false` on any shared server.
- The external trigger API stays off unless `TRIGGER_API_ENABLED=true` and `TRIGGER_API_KEY` is set. Callers must send the key in the `X-API-Key` header.

## License

No license has been chosen yet.
