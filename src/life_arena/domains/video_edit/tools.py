"""The video domain's action space: one shell, pointed at a media sandbox.

The machinery lives in ``core.shell_tool`` -- it is the same shell for every
domain. What is here is the one sentence that differs: what this image has
installed and where the footage is. See that module for why the semantic
toolset was removed and why the answer generalised.

The description string is load-bearing beyond documentation: it is part of the
tool schema, so it is inside ``toolset_fingerprint``. Editing a word here makes
this run incomparable with every earlier one. It reads as it does because that
is what was measured against.
"""

from __future__ import annotations

import json
import os
from typing import Any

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
    "Run a shell command in the sandbox. ffmpeg, ffprobe and python3 (numpy, "
    "pillow, av, cv2, moviepy, soundfile) are installed. The working directory "
    "is /work; /task/assets contains the source material."
)

BASH_TOOL = bash_tool(DESCRIPTION)

TOOLSET = Toolset([BASH_TOOL])
#: Kept as a single-entry mapping so a second environment profile can be added
#: later without another round of plumbing. There is deliberately only one now:
#: two profiles meant two different things being measured on one leaderboard.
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
