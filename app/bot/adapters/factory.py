"""
factory.py — Instantiates the configured meeting platform adapter.

To switch platforms, set in .env:
    MEETING_PLATFORM=zoom         # default
    MEETING_PLATFORM=teams        # MS Teams web client

Adding a new platform
---------------------
1. Create ``app/bot/adapters/<platform>_adapter.py``.
2. Subclass ``MeetingPlatformAdapter``.
3. Add a branch in ``_ADAPTERS`` below.
That's it.  Zero other files need touching.
"""

from __future__ import annotations

import importlib
import logging

from app.bot.adapters.base import MeetingPlatformAdapter
from app.config import settings

log = logging.getLogger(__name__)

# Registry: platform key → dotted path to adapter class.
# To add a new platform, add one line here.
_ADAPTERS: dict[str, str] = {
    "zoom":  "app.bot.adapters.zoom_adapter.ZoomAdapter",
    "teams": "app.bot.adapters.teams_adapter.TeamsAdapter",
}


def get_adapter(platform: str | None = None) -> MeetingPlatformAdapter:
    """Return the meeting platform adapter for the given platform key.

    Resolution order:
      1. Explicit ``platform`` argument (used per-meeting)
      2. ``settings.meeting_platform``
    """
    key = (platform or settings.meeting_platform or "zoom").lower().strip()

    # Feature flag: if Teams is disabled, silently fall back to Zoom
    if key == "teams" and not settings.feature_teams_enabled:
        log.warning(
            "feature_teams_enabled=false — Teams is disabled, falling back to zoom"
        )
        key = "zoom"

    dotted = _ADAPTERS.get(key)
    if not dotted:
        known = ", ".join(sorted(_ADAPTERS))
        raise ValueError(
            f"Unknown MEETING_PLATFORM={key!r}. Known platforms: {known}."
        )

    module_path, cls_name = dotted.rsplit(".", 1)
    module = importlib.import_module(module_path)
    cls = getattr(module, cls_name)
    adapter: MeetingPlatformAdapter = cls()
    log.info("Meeting platform adapter: %s (%s)", key, cls_name)
    return adapter
