import logging
import os

# Force HuggingFace to use standard HTTPS download (not XET protocol)
# xethub.hf.co is blocked on the corporate network
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app.config import settings
from app.database import init_db
from app.auth import AuthMiddleware
from app.routes.agent import router as agent_router
from app.routes.api import router as api_router
from app.routes.auth_routes import router as auth_router
from app.routes.dashboard import router as dashboard_router
from app.routes.export import router as export_router
from app.routes.health import router as health_router
from app.routes.web import router as web_router
from app.routes.ws import router as ws_router
from app.routes.trigger import router as trigger_router

# ── Unified logging format across app + uvicorn ──────────────────────────
_LOG_FMT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

logging.basicConfig(level=logging.INFO, format=_LOG_FMT)

# Force uvicorn's loggers to use the same format so we get one
# consistent style instead of two competing ones.
for _uv_name in ("uvicorn", "uvicorn.access", "uvicorn.error"):
    _uv_logger = logging.getLogger(_uv_name)
    _uv_logger.handlers.clear()
    _uv_handler = logging.StreamHandler()
    _uv_handler.setFormatter(logging.Formatter(_LOG_FMT))
    _uv_logger.addHandler(_uv_handler)
    _uv_logger.propagate = False

app = FastAPI(
    title=f"{settings.enterprise_name} {settings.app_display_name}",
    description="Enterprise Meeting Bot",
    debug=settings.environment == "development",
)

# Auth + session middleware.
#
# Starlette runs middleware in REVERSE registration order — the last one
# added becomes the outermost wrapper. We want:
#
#     request -> SessionMiddleware -> AuthMiddleware -> route
#
# so AuthMiddleware can read request.session. That means AuthMiddleware
# must be registered FIRST (innermost) and SessionMiddleware LAST (outermost).
app.add_middleware(AuthMiddleware)
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.secret_key,
    max_age=86400,  # 24 hours
    same_site="lax",
    https_only=settings.environment == "production",
)

# Ensure the static dir exists so the mount never crashes startup (local runs
# don't always have it; the container creates it at build time).
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

app.include_router(health_router)  # Health checks first (no auth)
app.include_router(auth_router)    # Auth endpoints
app.include_router(dashboard_router)  # Dashboard (before web_router to avoid /meetings/{id} catch)
app.include_router(web_router)
app.include_router(api_router)
app.include_router(export_router)
app.include_router(agent_router)
app.include_router(trigger_router)  # external trigger API (X-API-Key authed) (#80)
app.include_router(ws_router)

# Feature-flagged: debug endpoints only when FEATURE_DEBUG=true
if settings.feature_debug:
    from app.routes.debug import router as debug_router
    app.include_router(debug_router)
    logging.getLogger(__name__).info("Debug endpoints enabled (FEATURE_DEBUG=true)")


@app.on_event("startup")
async def startup():
    await init_db()
    await _cleanup_zombie_sessions()

    if settings.kafka_enabled:
        import asyncio
        try:
            from app.kafka import producer
            await producer.start()
            # run_input_processor() disabled — produce-only mode (no READ ACL on transcripts topic).
            # Re-enable when consume ACL is granted:
            # from app.kafka.consumer import run_input_processor
            # asyncio.create_task(run_input_processor(), name="kafka-input-processor")
            logging.getLogger(__name__).info(
                "[kafka] enabled — brokers: %s | group: %s",
                settings.kafka_brokers, settings.kafka_group_id,
            )
        except Exception as exc:
            logging.getLogger(__name__).error(
                "[kafka] failed to initialise: %s — app continues without Kafka", exc,
            )
    else:
        logging.getLogger(__name__).info(
            "[kafka] disabled — using direct LLM calls (set KAFKA_ENABLED=true to enable)"
        )

    if settings.scheduler_enabled:
        import asyncio
        try:
            from app.scheduler import run_scheduler
            asyncio.create_task(run_scheduler(), name="meeting-scheduler")
            logging.getLogger(__name__).info("[scheduler] enabled — watching for scheduled meetings")
        except Exception as exc:
            logging.getLogger(__name__).error(
                "[scheduler] failed to initialise: %s — app continues without scheduler", exc,
            )
    else:
        logging.getLogger(__name__).info("[scheduler] disabled (set SCHEDULER_ENABLED=true to enable)")

    # External trigger API worker (#80) — only when enabled + a key is configured.
    if settings.trigger_api_enabled and settings.trigger_api_key:
        try:
            from app.trigger_queue import trigger_queue
            from app.routes.trigger import launch_from_trigger
            trigger_queue.start_worker(launch_from_trigger)
            logging.getLogger(__name__).info("[trigger] external trigger API enabled")
        except Exception as exc:
            logging.getLogger(__name__).error(
                "[trigger] failed to start worker: %s — app continues without it", exc,
            )
    else:
        logging.getLogger(__name__).info(
            "[trigger] disabled (set TRIGGER_API_ENABLED=true + TRIGGER_API_KEY to enable)"
        )

    if settings.moshi_enabled:
        logging.getLogger(__name__).info(
            "[moshi] enabled — routing TTS through %s", settings.moshi_ws_url
        )
    else:
        logging.getLogger(__name__).info(
            "[moshi] disabled — using tts_provider '%s' (set MOSHI_ENABLED=true to enable)",
            settings.tts_provider,
        )


async def _cleanup_zombie_sessions() -> None:
    """On startup, mark any active/joining meetings as 'left'.

    When the server restarts all in-memory bot sessions are gone, so any
    meeting still showing 'active' or 'joining' in the DB is a zombie.
    Mark them 'left' so the UI reflects reality.
    """
    from datetime import datetime
    from sqlalchemy import update
    from app.database import SessionLocal
    from app.models import BotStatus, Meeting

    _log = logging.getLogger(__name__)
    async with SessionLocal() as db:
        result = await db.execute(
            update(Meeting)
            .where(Meeting.status.in_([BotStatus.ACTIVE, BotStatus.JOINING]))
            .values(status=BotStatus.LEFT, ended_at=datetime.utcnow())
        )
        count = result.rowcount
        await db.commit()
    if count:
        _log.info("[startup] marked %d zombie session(s) as 'left'", count)


@app.on_event("shutdown")
async def shutdown():
    # Shut down TTS daemons (kyutai / qwen)
    try:
        from app.bot.tts import shutdown_daemons
        await shutdown_daemons()
    except Exception:
        pass

    # Moshi runs as an external process — nothing to shut down on our side
    if settings.moshi_enabled:
        logging.getLogger(__name__).info("[moshi] shutdown — Moshi server runs independently")

    if settings.kafka_enabled:
        try:
            from app.kafka import pending, producer as kafka_producer
            pending.cancel_all()
            await kafka_producer.stop()
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "[kafka] error during shutdown: %s", exc,
            )
