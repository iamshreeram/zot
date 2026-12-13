"""
auth.py - Authentication utilities for enterprise ZBot.

Provides password hashing, verification, session management, and the
request-level middleware that gates the whole app behind a sign-in.
"""

from datetime import datetime, timedelta
from typing import Optional
from urllib.parse import quote

from passlib.context import CryptContext
from fastapi import Depends, HTTPException, status, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, RedirectResponse

from app.database import get_db
from app.models import User, UserRole

# Password hashing context (bcrypt)
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

SESSION_COOKIE_NAME = "zbot_session"
SESSION_EXPIRY_HOURS = 24


def hash_password(password: str) -> str:
    """Hash a plain-text password using bcrypt."""
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    """Verify a password against its hash."""
    return pwd_context.verify(plain, hashed)


async def authenticate_user(
    username: str,
    password: str,
    db: AsyncSession,
) -> Optional[User]:
    """Authenticate a user by username and password.

    Returns the User object if credentials are valid, else None.
    """
    result = await db.execute(
        select(User).where(User.username == username, User.is_active == True)
    )
    user = result.scalar_one_or_none()
    if not user:
        return None
    if not verify_password(password, user.password_hash):
        return None
    # Update last_login
    user.last_login = datetime.utcnow()
    await db.commit()
    return user


async def get_current_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Optional[User]:
    """Dependency: extract the currently logged-in user from the session.

    Returns None if no user is logged in.
    """
    user_id = request.session.get("user_id")
    if not user_id:
        return None
    user = await db.get(User, user_id)
    return user if user and user.is_active else None


async def require_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> User:
    """Dependency: require a logged-in user.

    Raises 401 if not authenticated.
    """
    user = await get_current_user(request, db)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )
    return user


async def require_admin(
    user: User = Depends(require_user),
) -> User:
    """Dependency: require an admin user.

    Raises 403 if the user is not an admin.
    """
    if user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return user


# ─── Request-level auth gate ────────────────────────────────────────────────
#
# Paths anyone may hit without a session. Everything else is private.
# Prefix-matched against `request.url.path`.
#
# Why a default-deny middleware instead of per-route Depends(require_user)?
# Forgetting a dependency on a new route is a classic security bug. A central
# middleware fails closed — add a route, it's protected by default.
PUBLIC_PREFIXES: tuple[str, ...] = (
    "/login",          # GET sign-in page (web_router)
    "/auth",           # /auth/login, /auth/signup, /auth/logout, /auth/onboarding
    "/static",         # CSS/JS/images
    "/health",         # k8s probes
    "/api/agent",      # local-agent endpoints — token-authed separately
    "/api/trigger",    # external trigger API — X-API-Key authed separately (#80)
    "/api/debug",      # diagnostic endpoints — only registered when FEATURE_DEBUG=true
    "/ws",             # WebSocket audio ingest — token-authed separately
    "/favicon.ico",    # browser asset request
    "/docs",           # FastAPI Swagger (only when debug enabled, harmless otherwise)
    "/redoc",
    "/openapi.json",
)


def _is_public_path(path: str) -> bool:
    """Return True if the path matches any public prefix."""
    # In-browser WebRTC audio recorder POSTs PCM chunks to
    # /api/meetings/{id}/audio-chunk via a localhost fetch that carries no
    # session cookie. Exempt that suffix from auth — the handler still
    # requires an active bot session, so this is safe.
    if path.endswith("/audio-chunk"):
        return True
    return any(
        path == prefix or path.startswith(prefix + "/") or path.startswith(prefix + "?")
        for prefix in PUBLIC_PREFIXES
    )


def _wants_json(request: Request) -> bool:
    """True if the caller is an API client (expects JSON, not an HTML page)."""
    if request.url.path.startswith("/api/"):
        return True
    accept = request.headers.get("accept", "")
    if "application/json" in accept and "text/html" not in accept:
        return True
    # HTMX requests render fragments — treat as HTML
    return False


class AuthMiddleware(BaseHTTPMiddleware):
    """Reject unauthenticated requests for any non-public path.

    - Browser (HTML)  -> 303 redirect to /login?next=<original-path>
    - API client (JSON) -> 401 JSON {"detail": "Not authenticated"}

    Session presence is checked via `request.session['user_id']` — set
    by the login route and cleared by logout. No DB hit happens here;
    individual routes can still call `get_current_user` if they need the
    User row itself.
    """

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if _is_public_path(path):
            return await call_next(request)

        if request.session.get("user_id"):
            return await call_next(request)

        # Unauthenticated.
        if _wants_json(request):
            return JSONResponse(
                {"detail": "Not authenticated"},
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        # Preserve where they were trying to go so login can bounce back.
        next_target = path
        if request.url.query:
            next_target = f"{path}?{request.url.query}"
        return RedirectResponse(
            url=f"/login?next={quote(next_target, safe='')}",
            status_code=status.HTTP_303_SEE_OTHER,
        )
