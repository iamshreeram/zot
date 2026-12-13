"""
test_feature_flag_registry.py — guards docs/feature-flags.md against drift (issue #77).

Acceptance: feature-flags.md is the canonical registry. The most common failure
mode is *stale docs* — a flag is renamed/removed in code but its row lingers in
the doc. This test fails when the registry documents a flag that no longer exists
as a field on the Settings model, keeping the table honest automatically.

It intentionally does NOT require every bool in config to be documented (many are
internal tuning toggles, not user-facing feature flags); the reverse direction is
enforced socially via the checklist in feature-flags.md.
"""
import re
from pathlib import Path

from app.config import Settings

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DOC = _REPO_ROOT / "feature-flags.md"

# Rows in the "Branding" table are config, not flags — skip those names.
_BRANDING = {
    "enterprise_name",
    "app_display_name",
    "tenant_theme",
    "tenant_theme_accent",
}


def _documented_flag_names() -> set[str]:
    """Extract every `backtick_name` that appears in a leftmost table cell."""
    names: set[str] = set()
    for line in _DOC.read_text().splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        first_cell = line.split("|")[1].strip()
        # A cell may look like: `toggle_record_option` (`TOGGLE_RECORD_OPTION`)
        for m in re.findall(r"`([a-z_][a-z0-9_]*)`", first_cell):
            names.add(m)
    return names


def test_feature_flags_doc_exists():
    assert _DOC.exists(), "feature-flags.md registry is missing"


def test_no_stale_flags_documented():
    """Every flag documented in feature-flags.md must exist in Settings."""
    settings_fields = set(Settings.model_fields.keys())
    documented = _documented_flag_names()

    # Env-override tokens (UPPER_CASE) and branding config are not Settings flags.
    candidates = {
        n for n in documented
        if n == n.lower() and n not in _BRANDING
    }
    stale = sorted(candidates - settings_fields)
    assert not stale, (
        f"feature-flags.md documents flags that no longer exist in "
        f"app/config.py: {stale}. Remove their rows or fix the names."
    )


def test_core_user_facing_flags_are_documented():
    """The user-facing feature flags must always be in the registry."""
    documented = _documented_flag_names()
    required = {
        "kafka_enabled",
        "tts_enabled",
        "scheduler_enabled",
        "toggle_record_option",
        "feature_teams_enabled",
    }
    missing = sorted(required - documented)
    assert not missing, f"feature-flags.md is missing required flags: {missing}"
