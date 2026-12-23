"""Which of the brief's stated constraints apply to a video.

The parsing lives in ``core.brief``; what is here is the domain's choice of
which forms are meaningful and what the deliverable is called.
"""

from __future__ import annotations

from typing import Any

from life_arena.core import brief as brief_parser

#: Re-exported: tests and older callers import RANGE from here.
RANGE = brief_parser.RANGE


def from_brief(brief: str) -> dict[str, Any]:
    constraints: dict[str, Any] = {"required_artifacts": ["final.mp4"]}
    if (duration := brief_parser.duration_range(brief)) is not None:
        constraints["duration_range"] = duration
    if (resolution := brief_parser.resolution(brief)) is not None:
        constraints["resolution"] = resolution
    if (ratio := brief_parser.aspect_ratio(brief)) is not None:
        constraints["aspect_ratio"] = ratio
    return constraints
