"""Which of the brief's stated constraints apply to edited photos.

Same parser as the other domains, minus duration. No ``required_artifacts``:
a photo brief may ask for one picture or for a set (a 3x3 grid post), so the
deliverable is "final.* or final_01.* onwards" and the verifier finds it by
pattern rather than by one fixed name.

Deliberately not extracted: how many pictures, which person to remove, what
the caption says. They read like constraints, but none of them is decidable
from the files without judging the picture, and that is the human vote's job.
"""

from __future__ import annotations

from typing import Any

from life_arena.core import brief as brief_parser


def from_brief(brief: str) -> dict[str, Any]:
    constraints: dict[str, Any] = {}
    if (resolution := brief_parser.resolution(brief)) is not None:
        constraints["resolution"] = resolution
    if (ratio := brief_parser.aspect_ratio(brief)) is not None:
        constraints["aspect_ratio"] = ratio
    return constraints
