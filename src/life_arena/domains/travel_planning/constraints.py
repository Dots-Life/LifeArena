"""Which of the brief's stated constraints apply to a travel plan: none.

A travel brief states dates, a budget and preferences, and every one of them
is about whether the plan is right -- which only reading it can decide. The
deliverable's own shape (an overview, detail pages, the plan and its sources)
is fixed by the task, not by the brief, so the verifier checks it without
anything extracted here.
"""

from __future__ import annotations

from typing import Any


def from_brief(brief: str) -> dict[str, Any]:
    return {}
