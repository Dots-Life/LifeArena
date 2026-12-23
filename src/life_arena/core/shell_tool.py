"""The shared shell tool schema and its local implementation.

Each domain describes its own installed software. This text is part of the
toolset fingerprint, so a schema change is visible in run comparisons.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from life_arena.core.toolspec import ToolSpec, Toolset

TOOL_SCHEMA_VERSION = "2.2"

#: Raw shell output handed back to the model. Enough to read a probe or a
#: traceback; not enough for a stray `cat` on a video to blow the context.
MAX_SHELL_OUTPUT = 4000
SHELL_TIMEOUT_SEC = 600


class ToolError(RuntimeError):
    """A tool failed in a way the model can understand and correct."""


@dataclass
class ToolContext:
    assets_dir: Path
    work_dir: Path
    output_dir: Path


def run_bash(
    ctx: ToolContext,
    command: str,
    timeout_sec: int = 120,
    image_paths: list[str] | None = None,
) -> dict[str, Any]:
    if not command.strip():
        raise ToolError("command must not be empty")
    if image_paths is not None and (
        not isinstance(image_paths, list)
        or any(not isinstance(path, str) for path in image_paths)
    ):
        raise ToolError("image_paths must be a list of absolute path strings")
    if image_paths is not None and any(
        not Path(path).is_absolute() for path in image_paths
    ):
        raise ToolError("every image_paths entry must be absolute")
    timeout_sec = max(1, min(int(timeout_sec), SHELL_TIMEOUT_SEC))
    ctx.work_dir.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            ["bash", "-lc", command], capture_output=True, text=True,
            timeout=timeout_sec, cwd=str(ctx.work_dir),
        )
    except subprocess.TimeoutExpired:
        return {
            "timed_out": True,
            "timeout_sec": timeout_sec,
            "note": "The command was killed. Long renders belong in a background "
                    "job or a smaller time range.",
        }

    def clip(text: str | None) -> str:
        text = text or ""
        if len(text) <= MAX_SHELL_OUTPUT:
            return text
        return text[:MAX_SHELL_OUTPUT] + f"\n... [truncated at {MAX_SHELL_OUTPUT} chars]"

    result = {
        "exit_code": proc.returncode,
        "stdout": clip(proc.stdout),
        "stderr": clip(proc.stderr),
        "cwd": str(ctx.work_dir),
    }
    if image_paths is not None:
        result["image_paths"] = image_paths
    return result


def bash_tool(description: str) -> ToolSpec:
    """The bash tool, with one domain's sentence about what is installed.

    Everything except ``description`` is fixed across domains on purpose: the
    parameters are the action space, and a domain that could add a field to it
    would be a domain that changed what is being measured.

    ``image_paths`` is not a second operation. It is the return channel for
    pixels produced by the command -- a remote model cannot see a file merely
    because it exists inside a sandbox. The entrant still decides whether to
    render a preview, how, and which one is worth looking at.
    """
    return ToolSpec(
        "bash",
        description,
        {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The command line to run."},
                "timeout_sec": {
                    "type": "integer",
                    "description": f"Seconds before it is killed, max {SHELL_TIMEOUT_SEC} (default 120).",
                },
                "image_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional absolute paths of JPEG, PNG or WebP files to return "
                        "as visual observations after the command. This only returns "
                        "files; the command must create or select them. Subject to the "
                        "visual budget in the system message."
                    ),
                },
            },
            "required": ["command"],
        },
        run_bash,
        returns_images=True,
    )


def dispatch(
    ctx: ToolContext, name: str, arguments: dict[str, Any], toolset: Toolset
) -> dict[str, Any]:
    """Run one tool call. Raises ToolError for anything the model should fix."""
    try:
        spec = toolset.get(name)
    except KeyError:
        raise ToolError(
            f"unknown tool {name!r}. Available: {', '.join(toolset.names)}"
        ) from None
    if not isinstance(arguments, dict):
        raise ToolError(f"arguments must be a JSON object, got {type(arguments).__name__}")
    allowed = set(spec.parameters.get("properties", {}))
    unknown = set(arguments) - allowed
    if unknown:
        raise ToolError(
            f"{name}: unexpected argument(s) {sorted(unknown)}. Accepted: {sorted(allowed)}"
        )
    missing = set(spec.parameters.get("required", [])) - set(arguments)
    if missing:
        raise ToolError(f"{name}: missing required argument(s) {sorted(missing)}")
    try:
        return spec.handler(ctx, **arguments)
    except ToolError:
        raise
    except TypeError as e:
        raise ToolError(f"{name}: bad arguments -- {e}") from None
