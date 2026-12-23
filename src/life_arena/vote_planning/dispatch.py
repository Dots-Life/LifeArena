"""Pure dispatch of one reviewer's fixed assignment list."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
import math


_SUCCESSFUL_CHOICES = {"a", "b", "tie", "both_bad"}
_SKIP_CHOICES = {"skip", "skipped"}


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def next_assignment(
    assignments: Iterable[dict],
    completions: Iterable[dict],
    *,
    now: float,
    active_assignment_id=None,
    unavailable_pair_ids: Iterable = (),
    excluded_assignment_ids: Iterable = (),
) -> dict | None:
    """Return an unchanged deep copy of the next eligible row, or ``None``.

    The caller supplies one reviewer's complete fixed list and completion
    history. Skips are terminal. Identical completion retries are deduplicated;
    conflicting completions and invalid source references raise ``ValueError``.
    Repeat spacing uses completion timestamps, not assignment sequence numbers:
    distinct successful firsts must be strictly later than the source, and all
    same-pair submissions (including skips) reset the time gap.

    An unfinished active row is already displayed: resume it without expiry or
    rechecking repeat gates, unless its pair is currently unavailable. Sequence
    order only selects new work. This function neither leases nor reassigns rows
    and does not blind metadata; the website owns persistence and presentation.
    """
    if not _finite_number(now):
        raise ValueError("now must be a finite number")

    rows = list(assignments)
    by_id = {}
    reviewers = set()
    sequences = set()
    for row in rows:
        for field in (
            "assignment_id",
            "reviewer_id",
            "pair_id",
            "task_id",
            "artifact_a",
            "artifact_b",
        ):
            value = row.get(field)
            if value is None or value == "":
                raise ValueError(f"{field} is required")
            try:
                hash(value)
            except TypeError as exc:
                raise ValueError(f"{field} must be hashable") from exc
        assignment_id = row["assignment_id"]
        if assignment_id in by_id:
            raise ValueError("duplicate assignment_id")
        by_id[assignment_id] = row
        reviewers.add(row["reviewer_id"])
        sequence = row.get("sequence_no")
        if type(sequence) is not int or sequence < 0 or sequence in sequences:
            raise ValueError("sequence_no must be a unique nonnegative integer")
        sequences.add(sequence)
        if row.get("kind") not in ("first", "repeat"):
            raise ValueError("kind must be first or repeat")
        if row.get("shown_left") not in (row["artifact_a"], row["artifact_b"]):
            raise ValueError("shown_left must be an artifact endpoint ID")
        if row["kind"] == "first":
            if row.get("repeat_source_assignment_id") is not None:
                raise ValueError("a first must not have a repeat source")
            if row.get("repeat_stratum") is not None:
                raise ValueError("a first must not have a repeat_stratum")
        else:
            if row.get("repeat_stratum") not in ("overlap", "nonoverlap"):
                raise ValueError("a repeat must have an overlap/nonoverlap stratum")
            gap = row.get("min_repeat_gap_seconds")
            if not _finite_number(gap) or gap < 0:
                raise ValueError("min_repeat_gap_seconds must be finite and nonnegative")
            count = row.get("min_intervening_firsts")
            if type(count) is not int or count < 0:
                raise ValueError("min_intervening_firsts must be a nonnegative integer")
    if len(reviewers) > 1:
        raise ValueError("assignments must belong to one reviewer")

    for row in rows:
        if row["kind"] == "repeat":
            source = by_id.get(row.get("repeat_source_assignment_id"))
            if (
                source is None
                or source["kind"] != "first"
                or source["reviewer_id"] != row["reviewer_id"]
                or source["pair_id"] != row["pair_id"]
                or source["task_id"] != row["task_id"]
                or source["artifact_a"] != row["artifact_a"]
                or source["artifact_b"] != row["artifact_b"]
            ):
                raise ValueError(
                    "repeat source must be this reviewer's same-pair first with matching task and artifacts"
                )

    completed = {}
    for completion in completions:
        assignment_id = completion.get("assignment_id")
        if assignment_id not in by_id:
            raise ValueError("completion assignment_id is not in the full assignment list")
        if completion.get("choice") not in _SUCCESSFUL_CHOICES | _SKIP_CHOICES:
            raise ValueError("invalid completion choice")
        completed_at = completion.get("completed_at")
        if not _finite_number(completed_at):
            raise ValueError("completed_at must be a finite number")
        if completed_at > now:
            raise ValueError("completed_at cannot be in the future")
        if assignment_id in completed and completed[assignment_id] != completion:
            raise ValueError("conflicting completions for assignment_id")
        completed[assignment_id] = completion

    unavailable = set(unavailable_pair_ids)
    excluded = set(excluded_assignment_ids)
    if active_assignment_id is not None:
        if active_assignment_id not in by_id:
            raise ValueError("active_assignment_id is not in the full assignment list")
        active = by_id[active_assignment_id]
        if active_assignment_id not in completed and active["pair_id"] not in unavailable:
            return deepcopy(active)

    latest_by_pair = {}
    successful_firsts = []
    for assignment_id, completion in completed.items():
        row = by_id[assignment_id]
        pair_id = row["pair_id"]
        timestamp = completion["completed_at"]
        latest_by_pair[pair_id] = max(latest_by_pair.get(pair_id, -math.inf), timestamp)
        if row["kind"] == "first" and completion["choice"] in _SUCCESSFUL_CHOICES:
            successful_firsts.append((pair_id, timestamp))

    for row in sorted(rows, key=lambda item: item["sequence_no"]):
        if row["assignment_id"] in completed or row["pair_id"] in unavailable or row["assignment_id"] in excluded:
            continue
        if row["kind"] == "repeat":
            source_completion = completed.get(row["repeat_source_assignment_id"])
            if not source_completion or source_completion["choice"] not in _SUCCESSFUL_CHOICES:
                continue
            pair_id = row["pair_id"]
            if now - latest_by_pair[pair_id] < row["min_repeat_gap_seconds"]:
                continue
            intervening_pairs = {
                other_pair
                for other_pair, timestamp in successful_firsts
                if other_pair != pair_id and timestamp > source_completion["completed_at"]
            }
            if len(intervening_pairs) < row["min_intervening_firsts"]:
                continue
        return deepcopy(row)
    return None
