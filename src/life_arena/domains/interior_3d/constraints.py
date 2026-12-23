"""Which of the brief's stated constraints apply to a render.

Same parser as the video domain, minus duration: a still has none, and
recognising "60-90 秒" here would attach a constraint nothing can check.

Deliberately *not* extracted: room area ("12 平米"), furniture counts, budget.
They appear in real briefs and read like constraints, but none of them is
decidable from a PNG. A check that cannot be run is worse than no check --
scoring it 0 would read as a failed design, and scoring it 1 would claim we
looked.
"""

from __future__ import annotations

from typing import Any

from life_arena.core import brief as brief_parser


def from_brief(brief: str) -> dict[str, Any]:
    constraints: dict[str, Any] = {"required_artifacts": ["final.png"]}
    if (resolution := brief_parser.resolution(brief)) is not None:
        constraints["resolution"] = resolution
    if (ratio := brief_parser.aspect_ratio(brief)) is not None:
        constraints["aspect_ratio"] = ratio
    return constraints
