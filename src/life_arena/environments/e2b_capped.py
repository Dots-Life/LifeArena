"""E2B environment with a configurable sandbox lifetime.

Harbor's stock ``E2BEnvironment`` hardcodes ``timeout=86_400`` when creating a
sandbox (``harbor/environments/e2b.py``). E2B rejects that on the Hobby tier:

    POST /sandboxes {"timeout": 86400}
    -> 400 {"message": "Timeout cannot be greater than 1 hours"}

so every trial fails at environment start. This subclass makes the lifetime a
constructor kwarg instead, which is all the change that is needed -- Harbor
loads it by import path, so upstream stays untouched and pinned:

    harbor run ... --env "life_arena.environments.e2b_capped:CappedE2BEnvironment" \\
                   --ek sandbox_timeout_sec=3600

On a Pro account raise it (up to 24h) or drop the override entirely.

The cap is a hard ceiling on one trial's wall-clock: a sandbox cannot outlive
it and E2B gives no warning when it expires. Keep the task's
``[agent].timeout_sec`` plus verifier time comfortably under it.
"""

from __future__ import annotations

from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from harbor.environments.e2b import E2BEnvironment
from harbor.models.task.config import NetworkMode

# Upper bound for sandbox sessions on the Hobby tier.
HOBBY_MAX_SANDBOX_TIMEOUT_SEC = 3600


class CappedE2BEnvironment(E2BEnvironment):
    """E2BEnvironment whose sandbox lifetime fits the account's tier."""

    def __init__(
        self,
        *args: Any,
        sandbox_timeout_sec: int = HOBBY_MAX_SANDBOX_TIMEOUT_SEC,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        if sandbox_timeout_sec <= 0:
            raise ValueError(
                f"sandbox_timeout_sec must be positive, got {sandbox_timeout_sec}"
            )
        self._sandbox_timeout_sec = sandbox_timeout_sec

    # type() is deliberately not overridden: this is still an E2B environment,
    # and a novel identifier would diverge from what downstream code expects.

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    async def _create_sandbox(self) -> None:
        # Mirrors E2BEnvironment._create_sandbox, with the lifetime unpinned.
        # Imported here so the module still imports without the e2b extra.
        from e2b import AsyncSandbox

        self._sandbox = await AsyncSandbox.create(
            template=self._template_name,
            metadata={
                "environment_name": self.environment_name,
                "session_id": self.session_id,
            },
            envs=self._startup_env(),
            timeout=self._sandbox_timeout_sec,
            allow_internet_access=(
                self.network_policy.network_mode != NetworkMode.NO_NETWORK
            ),
            network=self._sandbox_create_network_options(),
        )
