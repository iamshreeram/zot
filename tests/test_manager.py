"""
Unit tests for BotSession methods and the manager's in-process registry.

No browser adapter or database is touched here — these are pure unit tests
of the logic layer.
"""
import pytest
from unittest.mock import MagicMock

from app.bot import manager
from app.bot.manager import BotSession


# ─── fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_adapter():
    return MagicMock()


@pytest.fixture
def session(mock_adapter):
    """A BotSession with a mocked adapter — no real browser launched."""
    return BotSession(meeting_db_id=1, meeting_id="123456789", adapter=mock_adapter)


# ─── name reconciliation ─────────────────────────────────────────────────────

class TestReconcileName:
    """
    Zoom's DOM sometimes shows truncated or reformatted names.
    _reconcile_name fuzzy-matches DOM names back to the canonical API name.
    """

    def test_returns_raw_name_when_participant_list_is_empty(self, session):
        session._known_participants = []
        assert session._reconcile_name("Alice") == "Alice"

    def test_exact_case_insensitive_match(self, session):
        session._known_participants = ["Alice Smith", "Bob Jones"]
        assert session._reconcile_name("alice smith") == "Alice Smith"

    def test_dom_truncated_name_matched_to_full_api_name(self, session):
        """DOM shows 'Alice S' but API has 'Alice Smith' → resolve to canonical."""
        session._known_participants = ["Alice Smith"]
        assert session._reconcile_name("Alice S") == "Alice Smith"

    def test_dom_full_name_matched_to_short_api_name(self, session):
        """API stored 'Alice' but DOM shows 'Alice Smith' → resolve to canonical."""
        session._known_participants = ["Alice"]
        assert session._reconcile_name("Alice Smith") == "Alice"

    def test_returns_dom_name_when_no_candidate_matches(self, session):
        """Unknown name should fall through unchanged rather than silently drop."""
        session._known_participants = ["Bob Jones", "Carol White"]
        result = session._reconcile_name("Unknown Person")
        assert result == "Unknown Person"

    def test_resolves_correct_participant_from_many(self, session):
        session._known_participants = ["Alice", "Bob", "Carol"]
        assert session._reconcile_name("Bob") == "Bob"


# ─── speaker tracking ────────────────────────────────────────────────────────

class TestGetSpeaker:
    def test_initial_speaker_is_none(self, session):
        assert session.get_speaker() is None

    def test_returns_speaker_after_it_is_set(self, session):
        session._current_speaker = "Alice"
        assert session.get_speaker() == "Alice"

    def test_returns_none_after_speaker_is_cleared(self, session):
        session._current_speaker = "Bob"
        session._current_speaker = None
        assert session.get_speaker() is None


# ─── manager global registry ─────────────────────────────────────────────────

class TestManagerRegistry:
    """
    The manager keeps two global structures:
      _active_bots        — server-mode BotSessions (id → session)
      _active_local_agents — local-mode meeting IDs (set)

    Both are cleared by the autouse fixture in conftest.py.
    """

    def test_register_local_agent_adds_meeting_id(self):
        manager.register_local_agent(42)
        assert 42 in manager._active_local_agents

    def test_unregister_local_agent_removes_meeting_id(self):
        manager.register_local_agent(42)
        manager.unregister_local_agent(42)
        assert 42 not in manager._active_local_agents

    def test_unregistering_nonexistent_agent_does_not_raise(self):
        manager.unregister_local_agent(999)  # must be a no-op

    def test_get_active_bot_ids_combines_server_and_local(self, mock_adapter):
        server_session = BotSession(7, "abc123", mock_adapter)
        manager._active_bots[7] = server_session
        manager._active_local_agents.add(8)

        ids = manager.get_active_bot_ids()
        assert 7 in ids
        assert 8 in ids

    def test_get_active_bot_ids_is_empty_initially(self):
        assert manager.get_active_bot_ids() == []

    def test_get_bot_session_returns_none_for_unknown_id(self):
        assert manager.get_bot_session(999) is None

    def test_get_bot_session_returns_the_correct_session(self, mock_adapter):
        s = BotSession(5, "abc", mock_adapter)
        manager._active_bots[5] = s
        assert manager.get_bot_session(5) is s

    def test_get_bot_session_does_not_return_local_agent_sessions(self):
        """Local agents have no BotSession — get_bot_session must return None for them."""
        manager._active_local_agents.add(9)
        assert manager.get_bot_session(9) is None
