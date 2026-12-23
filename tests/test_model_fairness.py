"""The comparison must differ in exactly one thing: the model.

A leaderboard is meaningless if two entrants ran under different prompts,
different tools or a different budget. These tests pin the three surfaces a
model can see -- the system prompt, the tool schema and the budget -- together
with the one place a per-model difference is allowed (transport), and check
that nothing else in a request carries model identity.

Post-hoc proof for a finished pair of trials is ``scripts/compare_runs.py``;
this is the same invariant, checked before anything runs.
"""

from __future__ import annotations

import inspect

import pytest

from life_arena.core.model_policy import apply_model_policy
from life_arena.core.model_profile import CredentialRef, ModelCapabilities, ModelProfile
from life_arena.harness import prompts
from life_arena.harness.budget import Budget

BODY = {
    "model": "placeholder",
    "messages": [{"role": "user", "content": "same brief"}],
    "tools": [{"name": "bash", "description": "run a command"}],
    "stream": True,
}


def _profile(name: str, protocol: str = "openai_chat") -> ModelProfile:
    return ModelProfile(
        name=name,
        api_model=name,
        endpoint=f"https://{name}.example/v1",
        credential=CredentialRef(env="MODEL_KEY"),
        protocol=protocol,
        capabilities=ModelCapabilities(tools=True, images=True),
        parameters={"temperature": 1.0},
        effort_parameters={"high": {"reasoning_effort": "high"}},
        thinking_pattern="none",
    )


def _policy(profile: ModelProfile, ceiling: int = 32_000) -> dict:
    return {
        "profile": profile.model_dump(mode="json"),
        "effort": "high",
        "max_output_tokens": ceiling,
    }


def test_the_prompt_builders_have_no_model_input():
    """A prompt that can vary by model makes the leaderboard not a leaderboard."""
    for builder in (prompts.build_system_prompt, prompts.build_installed_harness_template):
        assert "model" not in inspect.signature(builder).parameters, builder


def test_every_model_receives_the_same_messages_and_tools():
    first = apply_model_policy(BODY, _policy(_profile("alpha")))
    second = apply_model_policy(BODY, _policy(_profile("beta")))
    assert first["messages"] == second["messages"] == BODY["messages"]
    assert first["tools"] == second["tools"] == BODY["tools"]


def test_the_output_ceiling_is_the_same_for_every_model():
    body = {key: value for key, value in BODY.items() if key != "max_tokens"}
    for name in ("alpha", "beta", "gamma"):
        assert apply_model_policy(body, _policy(_profile(name)))["max_tokens"] == 32_000

    # A harness that asks for less still gets the same, smaller number on both.
    capped = {**body, "max_tokens": 1000}
    values = {
        apply_model_policy(capped, _policy(_profile(name)))["max_tokens"]
        for name in ("alpha", "beta")
    }
    assert values == {1000}


def test_the_budget_has_no_model_field():
    assert "model" not in Budget.__dataclass_fields__


def test_a_model_cannot_smuggle_its_own_prompt_or_tools():
    """A model profile declaring request fields is rejected at validation."""
    with pytest.raises(ValueError):
        ModelProfile(
            name="sneaky",
            api_model="sneaky",
            endpoint="https://sneaky.example/v1",
            credential=CredentialRef(env="MODEL_KEY"),
            capabilities=ModelCapabilities(tools=True),
            parameters={"messages": [{"role": "system", "content": "different"}]},
            thinking_pattern="none",
        )


def test_only_transport_fields_may_differ_between_two_trials():
    from scripts.compare_runs import ALLOWED_TO_DIFFER

    assert ALLOWED_TO_DIFFER == {
        "model",
        "model_exact_id",
        "model_config.api_base",
        "model_config.api_key_env",
        "model_config.transport",
    }
