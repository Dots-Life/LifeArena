"""Fallback model route used when no run-config model profile is given.

Per-model endpoints, credentials, wire protocol and API model names belong in
the run config: ``life-arena eval run`` turns each YAML model profile into a
``model_policy`` (endpoint, credential env, protocol, api_model), and every
harness -- the reference adapter and the relay in front of the installed CLIs
-- prefers that policy over anything here.

This module only answers the question for callers that run without such a
profile (direct ``harbor run`` invocations, the legacy web runner, helper
scripts): every model goes through one generic OpenAI-compatible gateway whose
base URL and key come from ``LIFE_ARENA_MODEL_BASE_URL`` and
``LIFE_ARENA_MODEL_API_KEY``.  Keeping that mapping here still prevents route
selection from leaking into prompts, planning, or the tool loop.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelRoute:
    key: str
    api_base_env: str
    api_key_env: str
    transport: str = "litellm"


@dataclass(frozen=True)
class ModelEntry:
    model: str
    route: ModelRoute
    #: The name sent on the wire; defaults to ``model`` without its ``openai/``
    #: prefix. Only needed when a provider's API name differs from the id the
    #: arena records (for example an API name that carries no version). With a
    #: run config, the model profile's ``api_model`` plays this role instead.
    wire_name: str | None = None

    def api_name(self) -> str:
        return self.wire_name or self.model.removeprefix("openai/")


DEFAULT_ROUTE = ModelRoute(
    key="default",
    api_base_env="LIFE_ARENA_MODEL_BASE_URL",
    api_key_env="LIFE_ARENA_MODEL_API_KEY",
)


def entry_for(model: str) -> ModelEntry:
    """Return adapter metadata for ``model``; every model uses the default route."""
    return ModelEntry(model=model, route=DEFAULT_ROUTE)


def api_base_for(model: str) -> str:
    entry = entry_for(model)
    value = os.environ.get(entry.route.api_base_env, "").strip()
    if not value:
        raise RuntimeError(
            f"{entry.route.api_base_env} is not set for model {model!r}"
        )
    return value.rstrip("/")
