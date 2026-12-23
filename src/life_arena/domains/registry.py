"""Which domain module answers which question.

``harness.reference_agent`` used to ``import life_arena.domains.video_edit.tools``
directly, which made the supposedly domain-neutral harness carry a hard
dependency on one domain. This registry is the seam: the harness asks for "the
toolset for this battle's domain" and never names a domain itself.

Imports are deferred inside the functions on purpose. The verifier ships into a
sandbox that has only its own domain's dependencies vendored, so importing
every domain at module load would make ``creation-verify`` fail on an image
that is otherwise fine.
"""

from __future__ import annotations

import os
from typing import Any

DOMAINS = ("video_edit", "interior_3d", "photo_edit", "travel_planning")
#: Domains whose brief is written for an installed harness (Claude Code,
#: Codex) only. The reference harness has neither a toolset nor a system
#: prompt for them, and asking for one is refused rather than answered with
#: another domain's.
INSTALLED_ONLY = ("travel_planning",)
DEFAULT_DOMAIN = "video_edit"


def current(domain: str | None = None) -> str:
    """The battle's domain.

    ``ARENA_DOMAIN`` is the fallback because the reference harness runs inside
    the ``harbor run`` subprocess, where the launcher sets it -- the same route
    ``ARENA_SANDBOX`` takes. An unknown value falls back rather than raising:
    this is called while building a prompt, and a typo in a deployment variable
    should not take the run down before it starts.
    """
    key = (domain or os.environ.get("ARENA_DOMAIN", DEFAULT_DOMAIN)).lower()
    return key if key in DOMAINS else DEFAULT_DOMAIN


def tools(domain: str | None = None) -> Any:
    key = current(domain)
    if key in INSTALLED_ONLY:
        raise ValueError(f"{key} runs on installed harnesses only; the reference harness has no toolset for it")
    if key == "interior_3d":
        from life_arena.domains.interior_3d import tools as module
    elif key == "photo_edit":
        from life_arena.domains.photo_edit import tools as module
    else:
        from life_arena.domains.video_edit import tools as module
    return module


def constraints_from_brief(brief: str, domain: str | None = None) -> dict[str, Any]:
    key = current(domain)
    if key == "interior_3d":
        from life_arena.domains.interior_3d.constraints import from_brief
    elif key == "photo_edit":
        from life_arena.domains.photo_edit.constraints import from_brief
    elif key == "travel_planning":
        from life_arena.domains.travel_planning.constraints import from_brief
    else:
        from life_arena.domains.video_edit.constraints import from_brief
    return from_brief(brief)
