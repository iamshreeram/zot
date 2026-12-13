"""
zoom_api.py - Zoom Server-to-Server OAuth client.

Fetches real participant names from the Zoom REST API so we don't
have to guess speaker identity from brittle DOM class names.

Setup
-----
1. Go to marketplace.zoom.us → Develop → Build App → Server-to-Server OAuth
2. Add scopes: dashboard_meetings:read:admin  and  meeting:read:admin
3. Copy Account ID, Client ID, Client Secret into .env:
       ZOOM_ACCOUNT_ID=...
       ZOOM_CLIENT_ID=...
       ZOOM_CLIENT_SECRET=...

If credentials are absent the client degrades gracefully — all methods
return empty results and the bot falls back to DOM-only speaker detection.
"""

from __future__ import annotations

import base64
import logging
import time
from typing import Optional

import httpx

from app.config import settings

log = logging.getLogger(__name__)

_TOKEN_URL = "https://zoom.us/oauth/token"
_API_BASE  = "https://api.zoom.us/v2"


class ZoomApiClient:
    """
    Thin async wrapper around the Zoom REST API.

    Token is cached in memory and refreshed automatically when it expires.
    All methods are safe to call even when credentials are unconfigured —
    they return empty/None instead of raising.
    """

    def __init__(self) -> None:
        self._token: str = ""
        self._token_exp: float = 0.0  # unix timestamp

    @property
    def _configured(self) -> bool:
        return bool(
            settings.zoom_account_id
            and settings.zoom_client_id
            and settings.zoom_client_secret
        )

    # ── Auth ─────────────────────────────────────────────────────────────

    async def _get_token(self) -> str:
        """Return cached token or fetch a new one."""
        if self._token and time.time() < self._token_exp - 60:
            return self._token

        creds = base64.b64encode(
            f"{settings.zoom_client_id}:{settings.zoom_client_secret}".encode()
        ).decode()

        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(
                _TOKEN_URL,
                params={"grant_type": "account_credentials",
                        "account_id": settings.zoom_account_id},
                headers={"Authorization": f"Basic {creds}"},
            )
            resp.raise_for_status()
            data = resp.json()
            self._token = data["access_token"]
            self._token_exp = time.time() + data.get("expires_in", 3600)
            log.info("[zoom-api] Access token refreshed (expires in %ds)",
                     data.get("expires_in", 3600))
            return self._token

    async def _get(self, path: str, **params) -> dict:
        """Authenticated GET — returns parsed JSON or {} on error."""
        try:
            token = await self._get_token()
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(
                    f"{_API_BASE}{path}",
                    headers={"Authorization": f"Bearer {token}"},
                    params=params or None,
                )
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            log.warning("[zoom-api] GET %s failed: %s", path, exc)
            return {}

    # ── Public helpers ────────────────────────────────────────────────────

    async def get_participants(self, meeting_id: str) -> list[str]:
        """
        Return a list of display-name strings for everyone currently in the meeting.
        Uses the Dashboard Participants API (requires dashboard_meetings:read:admin).
        Returns [] if unconfigured or the call fails.
        """
        if not self._configured:
            return []

        clean_id = meeting_id.replace(" ", "").replace("-", "")

        # Dashboard live participants endpoint
        data = await self._get(
            f"/metrics/meetings/{clean_id}/participants",
            type="live",
            page_size=300,
        )
        participants = data.get("participants", [])
        names = [p["user_name"] for p in participants if p.get("user_name")]
        if names:
            log.debug("[zoom-api] %d participants: %s", len(names), names)
        return names

    async def get_meeting_info(self, meeting_id: str) -> dict:
        """
        Return basic meeting info (topic, host, status, etc.).
        Returns {} if unconfigured or the call fails.
        """
        if not self._configured:
            return {}
        clean_id = meeting_id.replace(" ", "").replace("-", "")
        return await self._get(f"/meetings/{clean_id}")


# Module-level singleton — import and use directly
zoom_api = ZoomApiClient()
