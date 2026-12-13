"""voice_profile.py — Per-voice nuance/personality profiles.

Each voice (built-in or custom) can have a profile that controls:
  - verbal_tics: words/phrases sprinkled into speech ("kind of", "you know")
  - speech_style: LLM prompt instructions for tone/personality
  - tempo: playback speed multiplier (0.8 = slow, 1.0 = normal, 1.3 = fast)
  - transitions: how the voice segues between thoughts
  - greetings: how the voice greets a room

Profiles are stored in ``voices/profiles.json`` and persist across restarts.
Built-in voices have hardcoded defaults that can be overridden.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

PROFILES_DIR = Path(__file__).resolve().parent.parent.parent.parent / "voices"
PROFILES_FILE = PROFILES_DIR / "profiles.json"


@dataclass
class VoiceProfile:
    """Nuance/personality settings for a single voice."""

    verbal_tics: list[str] = field(default_factory=list)
    speech_style: str = ""
    tempo: float = 1.0  # 0.7–1.5 range; 1.0 = normal
    transitions: list[str] = field(default_factory=list)
    greetings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> VoiceProfile:
        return cls(
            verbal_tics=data.get("verbal_tics", []),
            speech_style=data.get("speech_style", ""),
            tempo=float(data.get("tempo", 1.0)),
            transitions=data.get("transitions", []),
            greetings=data.get("greetings", []),
        )


# ── Built-in defaults (can be overridden via profiles.json) ───────────

_BUILTIN_DEFAULTS: dict[str, VoiceProfile] = {
    "alba": VoiceProfile(
        verbal_tics=["well", "you see", "right", "quite", "sort of"],
        speech_style="Warm, slightly formal British tone. Polished but approachable.",
        tempo=1.0,
        transitions=["right so", "well you see", "sort of"],
        greetings=["Hello everyone!", "Right, shall we get started?"],
    ),
    "marius": VoiceProfile(
        verbal_tics=["look", "honestly", "fair enough", "at the end of the day"],
        speech_style="Direct, confident. Concise and matter-of-fact but not cold.",
        tempo=1.0,
        transitions=["look", "honestly", "at the end of the day"],
        greetings=["Hey team, let's get into it.", "Morning! Where are we at?"],
    ),
    "javert": VoiceProfile(
        verbal_tics=["precisely", "understand", "indeed", "the fact is"],
        speech_style="Authoritative, measured. Precise language, no fluff.",
        tempo=0.95,
        transitions=["precisely", "the fact is", "understand"],
        greetings=["Good. Let's begin.", "Everyone here? Right, let's proceed."],
    ),
    "jean": VoiceProfile(
        verbal_tics=["friend", "you know", "truly", "I believe"],
        speech_style="Warm, thoughtful, empathetic. Speaks with conviction.",
        tempo=0.95,
        transitions=["you know", "I believe", "truly"],
        greetings=["Hello friends! Great to see everyone."],
    ),
    "fantine": VoiceProfile(
        verbal_tics=["I think", "perhaps", "to be honest"],
        speech_style="Gentle, sincere. Careful with words, emotionally present.",
        tempo=0.9,
        transitions=["I think", "perhaps", "to be honest"],
        greetings=["Hi everyone. I'm glad to be here."],
    ),
    "cosette": VoiceProfile(
        verbal_tics=["oh!", "actually", "that's so", "I love that"],
        speech_style="Bright, optimistic, enthusiastic. Naturally cheerful.",
        tempo=1.1,
        transitions=["oh actually", "and also", "that's so cool"],
        greetings=["Hi everyone! Oh this is exciting!"],
    ),
    "eponine": VoiceProfile(
        verbal_tics=["I mean", "like", "whatever", "honestly though"],
        speech_style="Casual, street-smart. Sardonic humor, keeps it real.",
        tempo=1.05,
        transitions=["I mean", "like", "honestly though"],
        greetings=["Hey. So what are we doing?", "Alright, I'm here."],
    ),
    "azelma": VoiceProfile(
        verbal_tics=["right", "sure", "okay so", "I guess"],
        speech_style="Laid-back, easygoing. Goes with the flow.",
        tempo=1.0,
        transitions=["okay so", "right", "I guess"],
        greetings=["Hey everyone.", "Hi, I'm here."],
    ),
}


# ── Persistence ───────────────────────────────────────────────────────

def _load_overrides() -> dict[str, dict]:
    if not PROFILES_FILE.exists():
        return {}
    try:
        return json.loads(PROFILES_FILE.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("[voice_profile] Failed to load profiles: %s", exc)
        return {}


def _save_overrides(data: dict[str, dict]) -> None:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    PROFILES_FILE.write_text(json.dumps(data, indent=2))


# ── Public API ────────────────────────────────────────────────────────

def get_profile(voice_key: str) -> VoiceProfile:
    """Get the profile for a voice, merging user overrides with defaults."""
    overrides = _load_overrides()
    if voice_key in overrides:
        return VoiceProfile.from_dict(overrides[voice_key])
    # Strip 'custom:' prefix for built-in lookup (custom voices won't match)
    return _BUILTIN_DEFAULTS.get(voice_key, VoiceProfile())


def save_profile(voice_key: str, profile: VoiceProfile) -> None:
    """Save a profile override for a voice (persists to disk)."""
    overrides = _load_overrides()
    overrides[voice_key] = profile.to_dict()
    _save_overrides(overrides)
    log.info("[voice_profile] Saved profile for '%s'", voice_key)


def delete_profile(voice_key: str) -> bool:
    """Remove a profile override (reverts to built-in default)."""
    overrides = _load_overrides()
    if voice_key not in overrides:
        return False
    del overrides[voice_key]
    _save_overrides(overrides)
    log.info("[voice_profile] Deleted profile override for '%s'", voice_key)
    return True


def list_all_profiles() -> dict[str, VoiceProfile]:
    """Return profiles for all voices (built-in + overrides)."""
    result = {k: v for k, v in _BUILTIN_DEFAULTS.items()}
    for key, data in _load_overrides().items():
        result[key] = VoiceProfile.from_dict(data)
    return result
