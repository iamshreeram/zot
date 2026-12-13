"""
auth_routes.py - Login/logout/signup endpoints for enterprise ZBot.
"""
import re
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import authenticate_user, hash_password
from app.database import get_db
from app.models import User, UserRole

router = APIRouter(prefix="/auth", tags=["auth"])
templates = Jinja2Templates(directory="app/templates")
from app.branding import apply_branding
apply_branding(templates)

_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_-]{3,64}$")


def _safe_next(raw: str | None) -> str:
    """Validate a ``?next=`` redirect target.

    Only same-origin relative paths are allowed — prevents open-redirect.
    Returns "/" if the value is missing, absolute, or scheme-bearing.
    """
    if not raw:
        return "/"
    parsed = urlparse(raw)
    if parsed.scheme or parsed.netloc:
        return "/"
    if not raw.startswith("/") or raw.startswith("//"):
        return "/"
    return raw


@router.post("/login")
async def login(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    next: str | None = Form(None),
    db: AsyncSession = Depends(get_db),
):
    """Authenticate a user and create a session."""
    user = await authenticate_user(username, password, db)
    if not user:
        return templates.TemplateResponse(
            request,
            "login.html",
            {"error": "Invalid username or password.", "next": _safe_next(next)},
            status_code=401,
        )
    # Create session
    request.session["user_id"] = user.id
    request.session["username"] = user.username
    request.session["role"] = user.role.value
    return RedirectResponse(url=_safe_next(next), status_code=303)


@router.get("/login-page", response_class=HTMLResponse)
async def login_page(request: Request):
    """Render the login page."""
    return templates.TemplateResponse(request, "login.html", {"error": None})


@router.get("/signup", response_class=HTMLResponse)
async def signup_page(request: Request):
    """Render the signup page."""
    return templates.TemplateResponse(
        request, "signup.html", {"error": None, "success": None}
    )


@router.post("/signup")
async def signup(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    password_confirm: str = Form(...),
    db: AsyncSession = Depends(get_db),
):
    """Create a new user account."""
    # Validate username format
    if not _USERNAME_RE.match(username):
        return templates.TemplateResponse(
            request,
            "signup.html",
            {"error": "Username must be 3–64 chacters: letters, numbers, hyphens, underscores.",
             "success": None},
            status_code=422,
        )

    # Validate password length
    if len(password) < 8:
        return templates.TemplateResponse(
            request,
            "signup.html",
            {"error": "Password must be at least 8 characters.", "success": None},
            status_code=422,
        )

    # Confirm passwords match
    if password != password_confirm:
        return templates.TemplateResponse(
            request,
            "signup.html",
            {"error": "Passwords do not match.", "success": None},
            status_code=422,
        )

    # Check for duplicate username
    existing = await db.execute(
        select(User).where(User.username == username)
    )
    if existing.scalar_one_or_none():
        return templates.TemplateResponse(
            request,
            "signup.html",
            {"error": "Username already taken.", "success": None},
            status_code=409,
        )

    # Create user
    user = User(
        username=username,
        password_hash=hash_password(password),
        role=UserRole.USER,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)

    # Auto-login
    request.session["user_id"] = user.id
    request.session["username"] = user.username
    request.session["role"] = user.role.value

    # Redirect to onboarding
    return RedirectResponse(url="/auth/onboarding", status_code=303)


@router.get("/onboarding", response_class=HTMLResponse)
async def onboarding_page(request: Request):
    """Render the getting-started onboarding page."""
    username = request.session.get("username", "there")
    return templates.TemplateResponse(
        request, "onboarding.html", {"username": username}
    )


@router.post("/logout")
async def logout(request: Request):
    """End the current session."""
    request.session.clear()
    return RedirectResponse(url="/", status_code=303)
