"""Defaults shared by web, CLI and explicit execution plans."""

from __future__ import annotations

import json
import os
from pathlib import Path

from life_arena.core.arena_budget import AGENT_KILL_SEC, SIDE_KILL_SEC, WALL_CLOCK_SEC

BACKEND_TIMEOUTS = {
    # Reserve time within the one-hour E2B lease for setup, verification and cleanup.
    "e2b": {
        "wall_clock_sec": 2400,
        "max_total_images": 40,
        "keep_recent_text_observations": 12,
        "agent_timeout_sec": 2700,
        "side_timeout_sec": 3500,
        "renewable_lease": False,
    },
    # Local Docker has no external lease, so nothing caps these numbers and
    # it carries the arena's six-hour budget with full tool-timeout margins.
    "docker": {
        "wall_clock_sec": WALL_CLOCK_SEC,
        "max_total_images": 150,
        "keep_recent_text_observations": 16,
        "agent_timeout_sec": AGENT_KILL_SEC,
        "side_timeout_sec": SIDE_KILL_SEC,
        "renewable_lease": True,
    },
}

SANDBOX_BACKENDS = {
    "e2b": {
        "label": "E2B",
        "blurb": "公网云沙箱，使用调用方提供的环境；出站白名单真正生效。",
        "import_path": "life_arena.environments.e2b_capped:CappedE2BEnvironment",
        "env_kwargs": ["sandbox_timeout_sec=3600"],
        "required_env": {"E2B_API_KEY": "sandbox provider"},
    },
    "docker": {
        "label": "Docker",
        "blurb": "本机 Docker，使用调用方提供的环境；出站白名单由 Harbor 执行，做不到时直接报错。",
        "import_path": "life_arena.environments.docker:ArenaDockerEnvironment",
        "env_kwargs": [],
        "required_env": {},
    },
}


def backend_timeouts(name: str | None = None) -> dict:
    key = (name or default_backend()).lower()
    return BACKEND_TIMEOUTS.get(key, BACKEND_TIMEOUTS[FALLBACK_BACKEND])


#: One tool call above the budget -- the gap each harbor backstop keeps.
_TOOL_TIMEOUT_SEC = 600


def _effective_limits(name: str | None, task_dir: Path | None = None) -> dict:
    """Backend budget, with per-battle overrides from the task's budget.json.

    The debug console can set wall_clock / max_steps for a single battle. When
    the wall clock is overridden the two harbor backstops are recomputed to sit
    a tool_timeout apart above it, so the strict ordering
    ``wall_clock < agent_timeout < side_timeout`` always holds and a full-budget
    run is never mis-scored as ``infra_failed``.
    """
    limits = dict(backend_timeouts(name))
    if task_dir is not None:
        f = task_dir / "budget.json"
        if f.exists():
            try:
                over = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                over = {}
            for key in (
                "wall_clock_sec",
                "max_steps",
                "agent_timeout_sec",
                "side_timeout_sec",
            ):
                value = over.get(key)
                if isinstance(value, (int, float)) and value > 0:
                    limits[key] = int(value)
    return limits


def budget_overrides(wall_clock_sec: int = 0, max_steps: int = 0) -> dict:
    """A per-battle budget.json payload; keeps the backstops ordered above the
    wall clock. Empty when nothing is overridden."""
    over: dict[str, int] = {}
    if wall_clock_sec and wall_clock_sec > 0:
        over["wall_clock_sec"] = int(wall_clock_sec)
        over["agent_timeout_sec"] = int(wall_clock_sec) + _TOOL_TIMEOUT_SEC
        over["side_timeout_sec"] = int(wall_clock_sec) + 2 * _TOOL_TIMEOUT_SEC
    if max_steps and max_steps > 0:
        over["max_steps"] = int(max_steps)
    return over


# Shared default; explicit YAML or ARENA_SANDBOX may select another backend.
# Local Docker needs no account or credential, so a fresh checkout can run.
FALLBACK_BACKEND = "docker"


def default_backend() -> str:
    name = os.environ.get("ARENA_SANDBOX", FALLBACK_BACKEND).lower()
    return name if name in SANDBOX_BACKENDS else FALLBACK_BACKEND


def sandbox_backend(name: str | None = None) -> dict:
    key = (name or os.environ.get("ARENA_SANDBOX", FALLBACK_BACKEND)).lower()
    if key not in SANDBOX_BACKENDS:
        raise ValueError(
            f"{key!r} is not a sandbox backend: {', '.join(sorted(SANDBOX_BACKENDS))}"
        )
    return SANDBOX_BACKENDS[key]
