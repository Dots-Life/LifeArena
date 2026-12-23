"""Harbor's local Docker environment, plus the domain's tool preparation.

Harbor starts the supplied environment. Run the domain's preparation hook
inside the live sandbox before starting the agent.

    harbor run ... --env "life_arena.environments.docker:ArenaDockerEnvironment"

Everything else -- build, compose, egress control, transfers, cleanup -- is
Harbor's own, so upstream stays untouched and pinned.
"""

from __future__ import annotations

import time

from harbor.environments.docker.docker import DockerEnvironment

#: Tools a domain's agent reaches through MCP that need the live sandbox before
#: the agent starts. travel_planning ships ``arena-prepare-tools`` in its
#: task's bin/: it writes the web tools' key file from the task env and probes
#: the dots query services, so the MCP server shows only the tools that answered
#: (each probe can take minutes under rate limiting, longer than an MCP server
#: may take to start). A domain without one skips.
_PREPARE_TOOLS = (
    "if ! command -v arena-prepare-tools >/dev/null 2>&1; then exit 0; fi; "
    "arena-prepare-tools"
)

_PREPARE_TOOLS_TIMEOUT_SEC = 240


class ArenaDockerEnvironment(DockerEnvironment):
    """DockerEnvironment that readies the domain's MCP tools after start."""

    # type() is deliberately not overridden: this is still a Docker
    # environment, and downstream code keys on Harbor's identifier.

    async def start(self, force_build: bool) -> None:
        await super().start(force_build)
        await self._prepare_domain_tools()

    async def _prepare_domain_tools(self) -> None:
        """Ready the domain's MCP tools before the agent is started.

        Raised on failure: a tool the brief says is there and the sandbox could
        not prepare makes a different environment, so the trial fails as
        infrastructure (Harbor still stops the container). A dots service that
        answers badly is not that failure -- the probe records it and the tool
        is left out; only the script itself breaking is.
        """
        started = time.monotonic()
        result = await self.exec(
            _PREPARE_TOOLS, timeout_sec=_PREPARE_TOOLS_TIMEOUT_SEC, user="root"
        )
        # The probe prints which dots tools answered; trials offered different
        # sets are not comparable, so it goes into the log.
        self.logger.info(
            "tool preparation took %.1fs in %s: %s",
            time.monotonic() - started,
            self.session_id,
            (result.stdout or "").strip()[-300:],
        )
        if result.return_code != 0:
            raise RuntimeError(
                f"arena-prepare-tools failed in {self.session_id}: "
                f"{(result.stderr or result.stdout or '').strip()[-300:]}"
            )
