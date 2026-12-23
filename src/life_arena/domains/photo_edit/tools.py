"""The photo-editing domain's action space: one shell, pointed at the image stack.

Same structure as the other two domains (see ``core.shell_tool``): a different
image and a different verifier, not different verbs. The description names
what is installed and where the weights are, never how to use them -- whether
to retouch with ImageMagick, numpy or a model is the task.
"""

from __future__ import annotations

import json
import os
from typing import Any

from life_arena.core.sandbox_manifest import PHOTO_MODELS_DIR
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
    "Run a shell command in the sandbox. ImageMagick, exiftool, darktable-cli and "
    "python3 (numpy, pillow, opencv, scikit-image, onnxruntime, rembg, mediapipe, "
    f"rawpy) are installed; model weights are in {PHOTO_MODELS_DIR}. The working "
    "directory is /work; /task/assets contains the source material."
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
