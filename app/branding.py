"""branding.py — white-label tenant branding for the UI.

Exposes the tenant name, product name, and theme colors as Jinja globals so
every template (and partial) can render them. Driven entirely by config /
env (enterprise_name, app_display_name, tenant_theme, tenant_theme_accent),
so the app can be rebranded for any company with zero template edits.
"""
from __future__ import annotations

from app.config import settings


def branding_globals() -> dict:
    """Return the branding values exposed to all templates."""
    return {
        "enterprise_name": settings.enterprise_name,
        "app_display_name": settings.app_display_name,
        "tenant_theme": settings.tenant_theme,
        "tenant_theme_accent": settings.tenant_theme_accent,
    }


def apply_branding(templates) -> None:
    """Register branding values as Jinja globals on a Jinja2Templates instance."""
    templates.env.globals.update(branding_globals())
