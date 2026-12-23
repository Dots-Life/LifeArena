"""Conservative extraction of explicit, deterministic constraints from a brief.

Deliberately a parser, not a judge. It recognises only values the user wrote
down unambiguously; creative language never becomes a hidden score.

Shared by every domain because the *syntax* of "1920x1080" and "9:16" does not
change between them, and two copies of a regex is how one of them quietly stops
matching a form the other still handles. What differs per domain is which of
these are meaningful at all -- a render has no duration.
"""

from __future__ import annotations

import re

RANGE = r"(\d+(?:\.\d+)?)\s*(?:-|–|—|~|～|至|到|to)\s*(\d+(?:\.\d+)?)"


def duration_range(brief: str) -> list[float] | None:
    match = re.search(
        RANGE + r"\s*(?:秒|seconds?|secs?|s)(?![A-Za-z])", brief, flags=re.IGNORECASE
    )
    if not match:
        return None
    lo, hi = float(match.group(1)), float(match.group(2))
    return [lo, hi] if 0 < lo <= hi else None


def resolution(brief: str) -> list[int] | None:
    match = re.search(r"(?<!\d)(\d{3,5})\s*[x×X]\s*(\d{3,5})(?!\d)", brief)
    return [int(match.group(1)), int(match.group(2))] if match else None


def aspect_ratio(brief: str) -> list[int] | None:
    match = re.search(r"(?<!\d)(\d{1,3})\s*:\s*(\d{1,3})(?!\d)", brief)
    if not match:
        return None
    width, height = int(match.group(1)), int(match.group(2))
    return [width, height] if width and height else None
