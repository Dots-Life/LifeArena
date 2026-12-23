"""Check the boundaries between model, tool and environment errors."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from life_arena.domains.video_edit.tools import TOOLSET
from life_arena.harness.budget import Budget
from life_arena.harness.model_adapter import ModelResponse, ToolCallRequest
from life_arena.harness.reference_agent import (
    MAX_ENV_FAILURES,
    CreationReferenceAgent,
)


class DeadSandbox:
    """Answers every exec the way an expired data-plane token does."""

    def __init__(self, fail_after: int = 0):
        self.fail_after = fail_after
        self.calls = 0

    async def exec(self, *args, **kwargs):
        self.calls += 1
        if self.calls > self.fail_after:
            raise RuntimeError(
                "SandboxApiException: Failed to run command. Status code: 401"
            )
        return SimpleNamespace(return_code=0, stdout="", stderr="")


class OneCommandForever:
    """A model that keeps trying, which is what the real one did."""

    def __init__(self):
        self.calls = 0

    async def generate(self, messages, tools, max_output_tokens):
        self.calls += 1
        call = ToolCallRequest(
            call_id=f"c{self.calls}", name="bash",
            arguments={"command": "python3 compose.py"},
        )
        return ModelResponse(
            content="",
            tool_calls=[call],
            prompt_tokens=1000, completion_tokens=10,
            finish_reason="tool_calls",
            assistant_message={"role": "assistant", "content": "",
                               "tool_calls": [{"id": call.call_id}]},
        )


def _agent(tmp_path: Path, adapter) -> CreationReferenceAgent:
    value = object.__new__(CreationReferenceAgent)
    value.toolset = TOOLSET
    value.domain = "video_edit"
    value.adapter = adapter
    value.model_name = "test-model"
    value.logs_dir = tmp_path / "logs"
    value.budget = Budget(max_steps=200, wall_clock_sec=600)
    value.native_audio_observations = False
    value.native_video_observations = False
    value._images_dir = tmp_path / "logs" / "images"
    value._media_dir = tmp_path / "logs" / "media"
    value._sent_media = []
    value._steps = []
    value._stop_reason = "unknown"
    value._outcome = "infra_failed"
    value._env_failures = 0
    value._last_env_error = ""
    value._tool_definitions = value._build_tool_definitions()
    value._tool_schema_fingerprint = "test"
    value.model_config = SimpleNamespace(to_dict=lambda: {})
    value.logger = SimpleNamespace(
        info=lambda *a, **k: None, warning=lambda *a, **k: None,
        error=lambda *a, **k: None, debug=lambda *a, **k: None,
    )
    return value


def _run(agent, environment) -> dict:
    context = SimpleNamespace(n_input_tokens=0, n_output_tokens=0,
                              n_cache_tokens=0, cost_usd=0.0, metadata={})
    asyncio.run(agent.run("test input", environment, context))
    return json.loads((Path(agent.logs_dir) / "outcome.json").read_text())


def test_a_sandbox_that_stops_answering_ends_the_trial(tmp_path):
    """Three strikes, not eighty-nine."""
    sandbox = DeadSandbox()
    adapter = OneCommandForever()

    outcome = _run(_agent(tmp_path, adapter), sandbox)

    assert outcome["outcome"] == "infra_failed", \
        "our expired token must not be recorded as the model overspending"
    assert "401" in outcome["stop_reason"]
    assert sandbox.calls == MAX_ENV_FAILURES, sandbox.calls
    assert adapter.calls == MAX_ENV_FAILURES, \
        "each retry costs a full context; that is the whole reason to stop"


def test_a_single_hiccup_is_still_the_model_s_to_recover_from(tmp_path):
    """One failed exec is a command that did not work, not a dead sandbox.

    The observation goes back and the run carries on -- and crucially the tally
    resets, so a flaky minute early on cannot add up with an unrelated one an
    hour later and kill a healthy run.
    """
    class Flaky(DeadSandbox):
        async def exec(self, *args, **kwargs):
            self.calls += 1
            if self.calls in (2, 5, 8):
                raise RuntimeError("SandboxApiException: transient")
            return SimpleNamespace(return_code=0, stdout="ok", stderr="")

    sandbox = Flaky()
    agent = _agent(tmp_path, OneCommandForever())
    agent.budget = Budget(max_steps=12, wall_clock_sec=600)

    outcome = _run(agent, sandbox)

    assert outcome["outcome"] == "budget_exhausted", outcome
    assert sandbox.calls == 12, "three scattered failures must not stop a healthy run"


@pytest.mark.parametrize("succeeded_first", [0, 1, 5])
def test_the_tally_counts_failures_in_a_row_only(tmp_path, succeeded_first):
    """Whatever came before, it is the unbroken run of failures that decides."""
    sandbox = DeadSandbox(fail_after=succeeded_first)
    adapter = OneCommandForever()

    outcome = _run(_agent(tmp_path, adapter), sandbox)

    assert outcome["outcome"] == "infra_failed"
    assert sandbox.calls == succeeded_first + MAX_ENV_FAILURES


def test_a_model_call_cannot_outlive_the_wall_clock(tmp_path):
    class NeverAnswers:
        def __init__(self):
            self.calls = 0

        async def generate(self, messages, tools, max_output_tokens):
            self.calls += 1
            await asyncio.sleep(600)   # a gateway that trickles, or a 429 ladder
            raise AssertionError("should have been cut off by the wall clock")

    adapter = NeverAnswers()
    agent = _agent(tmp_path, adapter)
    agent.budget = Budget(max_steps=200, wall_clock_sec=0.5)

    started = time.monotonic()
    outcome = _run(agent, DeadSandbox())
    elapsed = time.monotonic() - started

    assert adapter.calls == 1
    assert outcome["outcome"] == "budget_exhausted", outcome
    assert "wall-clock" in outcome["stop_reason"]
    # The point is that it returned at all; a couple of seconds of slack keeps
    # this from being a timing flake on a loaded machine.
    assert elapsed < 30, elapsed
