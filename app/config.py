"""
config.py — typed settings layer for ZBot.

Sources (highest priority first):
  1. Environment variables
  2. .env file          (secrets and per-environment overrides)
  3. config.yaml        (documented defaults — the canonical source of truth)

Edit config.yaml to change defaults.
Use .env or env vars for secrets (API keys, tokens) and machine-specific paths.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Tuple, Type

from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

# config.yaml lives next to the project root (one level above app/)
_CONFIG_YAML = Path(__file__).parent.parent / "config.yaml"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        yaml_file=str(_CONFIG_YAML),
    )

    # ── Application ───────────────────────────────────────────
    app_host: str
    app_port: int
    environment: str
    secret_key: str

    # ── White-label / tenant branding ─────────────────────────
    # Make the product enterprise-neutral. Override per deployment via env:
    #   ENTERPRISE_NAME="Acme Corp"  TENANT_THEME="#2563eb"
    enterprise_name: str = "Your Company"     # company/tenant name shown in the UI
    app_display_name: str = "Meeting Transcriber"  # product name (after the tenant name)
    tenant_theme: str = "#2563eb"             # primary brand color (hex) — drives the theme
    tenant_theme_accent: str = "#f59e0b"      # accent/secondary brand color (hex)

    # ── Database ─────────────────────────────────────────────
    database_url: str

    # ── Feature Flags ────────────────────────────────────────
    tts_enabled: bool
    llm_chat_reply_enabled: bool
    transcription_source: str       # "audio" | "captions"
    feature_zoom_api: bool
    feature_debug: bool
    feature_teams_enabled: bool
    feature_action_items_enabled: bool
    feature_llm_classification_enabled: bool  # LLM classifies LOCAL/EXTERNAL; false = keyword fallback
    feature_schedule_enabled: bool = True     # show the "Schedule a Meeting" UI (form + planned schedules)
    feature_listen_only: bool = True          # show the "Listen-only (muted)" option on the join form

    # ── Bot ─────────────────────────────────────────────────
    bot_name: str
    bot_aliases: str
    show_browser: bool

    # ── Meeting Platform ─────────────────────────────────────
    meeting_platform: str           # "zoom" | "teams"
    browser_executable: str

    # ── Zoom Server-to-Server OAuth ──────────────────────────
    zoom_account_id: str
    zoom_client_id: str
    zoom_client_secret: str

    # ── LLM Provider ─────────────────────────────────────────────────────────
    ollama_enabled: bool
    ollama_base_url: str
    ollama_model: str
    llm_api_key: str = ""                      # secret — OpenAI-compatible API key, set in .env
    llm_api_base: str = "https://api.openai.com/v1"  # OpenAI-compatible base URL
    llm_model: str = "gpt-4o-mini"              # model name sent to llm_api_base

    # ── TTS ──────────────────────────────────────────────────
    tts_provider: str               # "kyutai" | "qwen"
    hf_token: str                   # secret — set in .env
    kyutai_enabled: bool
    kyutai_cli: str
    kyutai_voice: str
    kyutai_daemon_port: int          # >0 = daemon mode (persistent model)
    qwen_enabled: bool
    qwen_cli: str
    qwen_device: str
    qwen_model_path: str
    qwen_daemon_port: int
    qwen_language: str
    qwen_speaker: str
    qwen_ref_audio: str
    qwen_ref_text: str
    qwen_voice_instruct: str

    # ── Audio Transcription (Whisper) ────────────────────────
    whisper_model: str
    audio_chunk_seconds: int
    whisper_compute_type: str = ""   # "" = auto (int8 CPU / float16 CUDA); or int8_float32, float32
    whisper_beam_size: int = 5       # 1 = fastest/least accurate; 5 = accurate
    whisper_cpu_threads: int = 0     # 0 = auto; pin to the pod CPU limit to avoid oversubscription
    whisper_sample_rate: int = 16000            # PCM sample rate captured in-browser + fed to Whisper
    whisper_no_speech_threshold: float = 0.6    # drop segments above this no-speech prob
    whisper_log_prob_threshold: float = -1.0    # drop low-confidence segments
    whisper_vad_min_silence_ms: int = 400       # VAD: split on pauses >= this
    voice_verify_enabled: bool = True           # verify recorded voices via STT vs the read script
    voice_verify_threshold: float = 0.65        # min fuzzy word-similarity to accept (0-1)
    toggle_record_option: bool = False          # TOGGLE_RECORD_OPTION: show in-browser voice recorder (needs HTTPS)
    whisper_vad_speech_pad_ms: int = 200        # VAD: keep this much around speech

    # ── Chat Reply ───────────────────────────────────────────
    chat_reply_debounce_ms: int
    # Turn-taking: wait for the human speaker to pause before the bot talks, so
    # the bot doesn't step on them (applies to acks AND replies).
    speak_wait_for_silence: bool = True
    speak_silence_quiet_s: float = 2.5   # required gap of no human speech before speaking (captions arrive in coarse bursts, so <2.5s false-fires mid-sentence)
    speak_wait_max_s: float = 8.0        # give up waiting after this and speak anyway
    llm_transcript_context_enabled: bool
    llm_transcript_context_lines: int
    meeting_memory_enabled: bool = False  # rolling per-meeting summary memory (#83)
    meeting_memory_fold_every: int = 20   # fold N pending transcript lines into the summary
    meeting_memory_max_chars: int = 1200  # bound the rolling summary size
    tts_sentence_streaming: bool = True   # speak reply sentence-by-sentence (lower time-to-first-word)
    llm_request_timeout_s: float = 30     # direct-LLM (Ollama/OpenAI-compatible) call timeout, seconds
    address_by_name_enabled: bool = True  # ZBot opens the first reply with the asker's name when known

    # ── Conversation Mode ────────────────────────────────────
    # After bot responds, stay engaged with that speaker for a window
    # so they don't need to say "Hey ZBot" for follow-up questions.
    conversation_mode_enabled: bool
    conversation_mode_timeout_s: int   # seconds of inactivity before requiring trigger again
    conversation_mode_max_turns: int   # max back-and-forth exchanges before requiring new trigger (0=unlimited)

    # ── Kafka ─────────────────────────────────────────────────
    kafka_enabled: bool
    kafka_brokers: str
    kafka_group_id: str
    kafka_topic_input: str = "zbot.requests"     # bot -> backend (LLM requests)
    kafka_topic_response: str = "zbot.responses" # backend -> bot (replies)
    kafka_reply_timeout_s: int = 360  # how long to await a brain reply before giving up (6 min)
    # When True, IGNORE the correlation_id on incoming responses: the bot speaks
    # whatever reply_text arrives, resolving the oldest in-flight request for the
    # meeting. Use when the brain doesn't echo our correlation_id. Default off.
    kafka_ignore_correlation_id: bool = False
    kafka_sasl_username: str   # SASL/PLAIN username — set in .env (unused if using mTLS)
    kafka_sasl_password: str   # SASL/PLAIN password — set in .env (unused if using mTLS)
    kafka_ssl_cafile: str      # path to CA cert PEM for TLS verification; "" = use system CAs
    kafka_ssl_certfile: str    # path to client cert PEM for mTLS — set in .env
    kafka_ssl_keyfile: str     # path to client private key PEM for mTLS — set in .env


    # ── Scheduler ───────────────────────────────────
    scheduler_enabled: bool  # auto-join scheduled recurring meetings

    # ── External Trigger API (#80) ───────────────────────
    trigger_api_enabled: bool = False  # enable POST /api/trigger/join
    trigger_api_key: str = ""          # shared secret; required in X-API-Key header

    # ── Q&A threading (#82, accurate) ────────────────────
    # Drop the Whisper-captured echo of the bot's own reply, since we persist an
    # authoritative reply row (exact text + correlation_id) at reply-time.
    qa_dedup_bot_echo: bool = True

    # ── Moshi full-duplex LLM voice ───────────────────────────
    moshi_enabled: bool       # true = route TTS through Moshi WS, false = use tts_provider
    moshi_ws_url: str         # WebSocket URL for Moshi's /api/chat endpoint
    moshi_timeout_s: float        # max seconds to wait for audio response
    moshi_fallback_enabled: bool  # false = stay silent on Moshi failure; true = fall back to tts_provider

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        # Priority: env vars > .env file > config.yaml
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
        )


settings = Settings()
