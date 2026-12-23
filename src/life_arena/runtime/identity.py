"""Run-owned model identity, serializable across workers and viewers."""

from __future__ import annotations

from pydantic import Field

from life_arena.core.model_profile import Settings


class ModelIdentity(Settings):
    alias: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    name: str = Field(min_length=1)
    api_model: str = Field(min_length=1)

    @classmethod
    def from_profile(cls, key, profile, *, legacy_names=None):
        identity = cls(alias=key, name=profile.name, api_model=profile.api_model)
        # Existing aliases retain their meaning. New aliases belong to this run,
        # never a process-global registration that workers cannot inherit.
        known = (legacy_names or {}).get(key)
        if known is not None and known != identity.name:
            raise ValueError(f"model alias {key!r} already names {known!r}")
        return identity

    @classmethod
    def from_agent(cls, alias, name, agent):
        """Freeze the actual wire name, including legacy catalog mappings."""
        from life_arena.harness import model_catalog

        profile = agent.kwargs.get("runtime_config", {}).get("model")
        if profile is None:
            profile = (
                agent.kwargs.get("model_policy", {}).get("profile")
                if agent.kwargs.get("model_policy")
                else None
            )
        api_model = (
            profile["api_model"]
            if profile is not None
            else model_catalog.entry_for(
                name if "/" in name else "openai/" + name
            ).api_name()
        )
        return cls(alias=alias, name=name, api_model=api_model)
