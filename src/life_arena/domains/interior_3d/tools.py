"""The interior-design domain's action space: one shell, pointed at Blender.

Structurally identical to the video domain's, and that is the whole claim the
3D domain was built to test: a second creation domain needed a different image
and a different verifier, not different verbs. See ``core.shell_tool``.

The description names Blender rather than describing how to use it. Which
render engine, how many samples, whether to script through bpy or drive the
CLI, whether to model from scratch or assemble the provided models -- all of
that is the task, and a tool description that suggested an approach would be
measuring how closely the entrant follows our advice.
"""

from __future__ import annotations

import json
import os
from typing import Any

from life_arena.core.sandbox_manifest import BLENDER_VERSION
from life_arena.core.shell_tool import (  # noqa: F401 -- re-exported API
    MAX_SHELL_OUTPUT,
    SHELL_TIMEOUT_SEC,
    TOOL_SCHEMA_VERSION,
    ToolContext,
    ToolError,
    bash_tool,
    run_bash,
)
from life_arena.core.shell_tool import dispatch as _dispatch
from life_arena.core.toolspec import Toolset

DESCRIPTION = (
    f"Run a shell command in the sandbox. Blender {BLENDER_VERSION} (headless, "
    "Cycles on CPU) and python3 (numpy, pillow, OpenImageIO) are installed. The "
    "working directory is /work; /task/assets contains the source material."
)

BASH_TOOL = bash_tool(DESCRIPTION)

TOOLSET = Toolset([BASH_TOOL])
PROFILES: dict[str, Toolset] = {"bash": TOOLSET}
DEFAULT_PROFILE = "bash"


def profile(name: str | None = None) -> Toolset:
    key = name or DEFAULT_PROFILE
    if key not in PROFILES:
        raise KeyError(f"unknown toolset profile {key!r}; known: {', '.join(PROFILES)}")
    return PROFILES[key]


def dispatch(ctx: ToolContext, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return _dispatch(ctx, name, arguments, profile(os.environ.get("ARENA_TOOL_PROFILE")))


def toolset_fingerprint(profile_name: str | None = None) -> str:
    return profile(profile_name).fingerprint()


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(TOOLSET.as_openai_tools(), indent=2, ensure_ascii=False))
