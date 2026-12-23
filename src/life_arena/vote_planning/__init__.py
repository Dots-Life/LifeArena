"""Outcome-blind pair plans and persistent personal-list computation.

The host owns accounts, storage, completion records and blind presentation.
These functions neither connect to a database nor publish a plan.
"""

from .assignments import make_assignments
from .dispatch import next_assignment
from .graph import extend_pairs, graph_diagnostics
from .planning import (build_plan, build_targeted_incremental_plan, eligible_pairs,
                       extend_plan, information_baseline, pair_identity, validate_plan)

__all__ = [
    "build_plan",
    "build_targeted_incremental_plan",
    "eligible_pairs",
    "extend_pairs",
    "extend_plan",
    "graph_diagnostics",
    "information_baseline",
    "make_assignments",
    "next_assignment",
    "pair_identity",
    "validate_plan",
]
