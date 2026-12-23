"""An explicit null limit must survive native CLI forwarding."""
import shlex

import pytest

from life_arena.harness.installed_agents import ArenaClaudeCode
from life_arena.core.agent_profile import HarnessProfile


@pytest.mark.parametrize("turns", [None, 400])
def test_cc_turn_limit_reaches_native_cli(tmp_path, monkeypatch, turns):
    monkeypatch.setenv("CLAUDE_CODE_MAX_TURNS", "17")
    agent = ArenaClaudeCode(tmp_path, max_turns=turns)
    flags = shlex.split(agent.build_cli_flags())
    if turns is None:
        assert "--max-turns" not in flags
        assert "max_turns" not in agent._resolved_flags
    else:
        assert flags[flags.index("--max-turns") + 1] == str(turns)

@pytest.mark.parametrize("turns", [0, -1])
def test_cc_nonpositive_numeric_limit_stays_invalid(turns):
    with pytest.raises(ValueError):
        HarnessProfile(adapter="claude_code", version="2.1.240", max_turns=turns)
