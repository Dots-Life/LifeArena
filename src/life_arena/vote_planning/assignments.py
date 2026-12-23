"""Allocate immutable personal lists without accounts, storage, leases or vote outcomes."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from typing import Any, Iterable


_COMPLETED = {"a", "b", "tie", "both_bad"}


def _key(*parts: Any) -> str:
    return sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _pair_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return row["task_id"], *sorted((row["artifact_a"], row["artifact_b"]))


def make_assignments(
    plan: dict[str, Any],
    reviewer_ids: Iterable[str],
    *,
    prior_votes: Iterable[dict[str, Any]] = (),
    existing_assignments: Iterable[dict[str, Any]] = (),
    replacement_rows: Iterable[dict[str, Any]] | None = None,
    assignment_history: Iterable[dict[str, Any]] = (),
    load_assignment_ids: Iterable[str] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Allocate a validated fixed plan; return retained and newly appended rows.

    Reviewer IDs are opaque host identifiers, not names. Prior votes must be
    normalized to artifact order by the host; only completion and provenance are
    used here, never the preference. Historical first votes can fill total goals,
    but only first assignments from this round can supply its repeats.
    Targeted entrant plans allocate only their newly sampled human pairs, never
    repair older first-review deficits. New repeat sources are restricted to that
    increment; repeat rows carry the entrant scope for subsequent runtime repair.

    replacement_rows replaces exactly those first slots and scoped repeat slots,
    without filling older deficits. It balances outstanding work using prior vote
    provenance; assignment_history reserves retired IDs and personal positions.
    load_assignment_ids lets the host count pending work across open rounds while
    retaining the full history for uniqueness, repeat sources and personal positions.

    Skipped assignments keep their places: this function does not reassign them.
    The host persists each row and its completion atomically. No database, account
    mapping or production state is read by this module.
    """
    reviewers = list(reviewer_ids)
    if not reviewers or any(not isinstance(r, str) or not r for r in reviewers) or len(set(reviewers)) != len(reviewers):
        raise ValueError("reviewer_ids must be distinct nonempty strings")
    reviewers.sort()
    if plan.get("mode", "fixed") != "fixed" or plan.get("repeat_source_scope", "current_round") != "current_round":
        raise ValueError("personal lists require fixed mode and current-round repeats")
    round_id, plan_id = plan["round_id"], plan["plan_id"]
    rows = {r["pair_id"]: r for r in plan["rows"]}
    if len(rows) != len(plan["rows"]):
        raise ValueError("duplicate plan pair")
    replacements = None if replacement_rows is None else list(replacement_rows)
    if replacements is not None and (not replacements or any(
            r["round_id"] != round_id or r["pair_id"] not in rows
            or r["kind"] not in {"first", "repeat"} for r in replacements)):
        raise ValueError("replacement_rows must be current-round first or repeat slots")
    replacement_firsts = Counter(r["pair_id"] for r in replacements or () if r["kind"] == "first")
    metadata = plan.get("metadata", {})
    repeat_scope = (set(metadata["new_contestants"])
                    if replacements is None and metadata.get("update_kind") == "targeted_new_contestants" else None)
    increment_pairs = (set(metadata["targeted_added_pair_ids"]) if repeat_scope is not None else set(rows))
    repairing_coverage = metadata.get("update_kind") == "coverage_repair"
    if repairing_coverage:
        increment_pairs = set(metadata["coverage_repair_pair_ids"])
    if not increment_pairs <= rows.keys():
        raise ValueError("allocation pairs must belong to the human plan")
    repeat_pairs = increment_pairs
    by_pair = {_pair_key(r): r for r in rows.values()}
    existing = deepcopy(list(existing_assignments))
    history = {row["assignment_id"]: row for row in assignment_history}
    load_ids = None if load_assignment_ids is None else set(load_assignment_ids)
    if load_ids is not None and not load_ids <= {a["assignment_id"] for a in existing}:
        raise ValueError("load_assignment_ids must belong to retained assignments")
    by_id: dict[str, dict[str, Any]] = {}
    sequence: dict[str, int] = defaultdict(int)
    positions: set[tuple[str, int]] = set()
    occupied: dict[str, set[str]] = defaultdict(set)
    seen: dict[str, set[str]] = defaultdict(set)
    current: dict[str, set[str]] = defaultdict(set)
    load: Counter = Counter()
    domain_load: Counter = Counter()
    firsts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    repeat_counts: Counter = Counter()
    repeated: set[tuple[str, str]] = set()
    for assignment in existing:
        aid, reviewer = assignment["assignment_id"], assignment["reviewer_id"]
        seq = assignment["sequence_no"]
        if aid in by_id or type(seq) is not int or seq < 1 or (reviewer, seq) in positions:
            raise ValueError("existing assignment IDs and personal positions must be unique")
        positions.add((reviewer, seq))
        by_id[aid] = assignment
        sequence[reviewer] = max(sequence[reviewer], seq)
        if load_ids is None or aid in load_ids:
            load[reviewer] += 1
            domain_load[reviewer, assignment["domain"]] += 1
        pair = assignment["pair_id"]
        if assignment["round_id"] == round_id:
            if pair not in rows or _pair_key(assignment) != _pair_key(rows[pair]):
                raise ValueError("a current-round assignment cannot be removed or change pair identity")
        if assignment["kind"] == "first":
            if reviewer in occupied[pair]:
                raise ValueError("a reviewer has multiple first assignments for one pair")
            occupied[pair].add(reviewer)
            seen[pair].add(reviewer)
            firsts[reviewer].append(assignment)
            if assignment["round_id"] == round_id:
                current[pair].add(reviewer)
        elif assignment["kind"] == "repeat":
            source = assignment["repeat_source_assignment_id"]
            if (assignment["round_id"], source) in repeated:
                raise ValueError("a first assignment can be repeated only once per round")
            repeated.add((assignment["round_id"], source))
            if assignment["round_id"] == round_id:
                repeat_counts[assignment["domain"], assignment["repeat_stratum"]] += 1
        else:
            raise ValueError("assignment kind must be first or repeat")
    for reviewer in firsts:
        firsts[reviewer].sort(key=lambda a: a["sequence_no"])
    for assignment in existing:
        if assignment["kind"] == "repeat":
            source_id = assignment["repeat_source_assignment_id"]
            source = by_id.get(source_id) or history.get(source_id)
            if not source or source["kind"] != "first" or source["reviewer_id"] != assignment["reviewer_id"] or source["pair_id"] != assignment["pair_id"]:
                raise ValueError("repeat source must be this reviewer's first assignment for the same pair")

    known_votes: dict[str, dict[str, Any]] = {}
    for vote in prior_votes:
        vote_id = vote["id"]
        if vote_id in known_votes and known_votes[vote_id] != vote:
            raise ValueError("conflicting prior vote ID")
        known_votes[vote_id] = vote
    historical_repeats = set()
    for assignment in history.values():
        reviewer = assignment["reviewer_id"]
        sequence[reviewer] = max(sequence[reviewer], assignment["sequence_no"])
        if assignment["kind"] == "first":
            seen[assignment["pair_id"]].add(reviewer)
        elif assignment["round_id"] == round_id:
            historical_repeats.add((reviewer, assignment["pair_id"]))
    if replacements is not None:
        completed = {v.get("assignment_id") for v in known_votes.values()}
        if load_ids is None:
            load.clear()
            domain_load.clear()
            for assignment in existing:
                if assignment["round_id"] == round_id and assignment["assignment_id"] not in completed:
                    load[assignment["reviewer_id"]] += 1
                    domain_load[assignment["reviewer_id"], assignment["domain"]] += 1
    blocked_sources = {v.get("assignment_id") for v in known_votes.values() if v["choice"] in {"skip", "skipped"}}
    source_votes = {v.get("assignment_id"): v["id"] for v in known_votes.values()
                    if v["choice"] in _COMPLETED and not v.get("repeat_of")}
    source_times = ({v["assignment_id"]: v["completed_at"] for v in known_votes.values()
                     if v.get("assignment_id") and v["choice"] in _COMPLETED and not v.get("repeat_of")}
                    if replacements is not None else {})
    for vote in known_votes.values():
        row = by_pair.get(_pair_key(vote))
        if row is None or vote.get("repeat_of"):
            continue
        seen[row["pair_id"]].add(vote["reviewer_id"])
        if vote["choice"] not in _COMPLETED:
            continue
        # Immutable artifact IDs must not be interpreted as a different revision.
        revisions = {row["artifact_a"]: row["revision_a"], row["artifact_b"]: row["revision_b"]}
        if any(vote.get(f"revision_{side}", revisions[vote[f"artifact_{side}"]]) != revisions[vote[f"artifact_{side}"]] for side in ("a", "b")):
            raise ValueError("prior vote revision does not match the planned artifact")
        seen[row["pair_id"]].add(vote["reviewer_id"])
        if not vote.get("active_for_current", True):
            continue
        occupied[row["pair_id"]].add(vote["reviewer_id"])
        if vote.get("round_id") == round_id or (vote.get("assignment_id") in by_id and by_id[vote["assignment_id"]]["round_id"] == round_id):
            current[row["pair_id"]].add(vote["reviewer_id"])

    for (domain, stratum), count in repeat_counts.items():
        total = plan.get("repeat_target_by_domain", {}).get(domain, 0)
        overlap = round(total * plan.get("repeat_overlap_fraction", .5))
        if stratum not in {"overlap", "nonoverlap"} or count > (overlap if stratum == "overlap" else total - overlap):
            raise ValueError("cannot remove or reduce an already assigned repeat quota")
    for reviewer in firsts:
        firsts[reviewer] = [a for a in firsts[reviewer] if a["assignment_id"] not in blocked_sources
                            and a.get("status") not in {"skipped", "cancelled"}]
    new_firsts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    shortages: list[dict[str, Any]] = []
    gap = plan.get("min_repeat_gap", 900)
    intervening = plan.get("min_repeat_judgments", 15)
    if type(intervening) is not int or intervening < 0:
        raise ValueError("min_repeat_judgments must be a nonnegative integer")

    def create(row, reviewer, kind, source=None, scope=repeat_scope):
        aid = "assignment-" + _key(round_id, row["pair_id"], reviewer, kind)[:24]
        result = {
            "assignment_id": aid, "reviewer_id": reviewer, "sequence_no": 0,
            "round_id": round_id, "plan_id": plan_id, "pair_id": row["pair_id"],
            "task_id": row["task_id"], "domain": row["domain"],
            "artifact_a": row["artifact_a"], "artifact_b": row["artifact_b"],
            "kind": kind, "repeat_source_assignment_id": source["assignment_id"] if source else None,
            "repeat_of": source_votes.get(source["assignment_id"]) if source else None,
            "repeat_stratum": ("overlap" if row["role"] == "consensus" else "nonoverlap") if source else None,
            "shown_left": row["artifact_a"] if int(_key(seed, aid, "left"), 16) % 2 else row["artifact_b"],
            "min_repeat_gap_seconds": gap if source else 0,
            "min_intervening_firsts": intervening if source else 0,
        }
        if source is not None and scope is not None:
            result["repeat_contestant_ids"] = sorted(scope)
        return result

    # Allocation is outcome-blind and does not depend on caller iteration order.
    for row in sorted(rows.values(), key=lambda r: _key(seed, r["pair_id"], "first")):
        pair, domain = row["pair_id"], row["domain"]
        if pair not in increment_pairs:
            continue
        if replacements is not None:
            needed = replacement_firsts[pair]
        elif repairing_coverage:
            needed = max(0, 1 - len(occupied[pair]))
        else:
            needed = max(0, row["target_total_distinct"] - len(occupied[pair]),
                         row.get("target_new_distinct", 0) - len(current[pair]))
        for index in range(needed):
            candidates = [r for r in reviewers if r not in seen[pair]]
            if not candidates:
                shortages.append({"kind": "first", "pair_id": pair, "missing": needed - index})
                break
            reviewer = min(candidates, key=lambda r: (load[r], domain_load[r, domain], _key(seed, pair, r)))
            assignment = create(row, reviewer, "first")
            new_firsts[reviewer].append(assignment)
            seen[pair].add(reviewer)
            occupied[pair].add(reviewer)
            current[pair].add(reviewer)
            load[reviewer] += 1
            domain_load[reviewer, domain] += 1
    for reviewer in reviewers:
        new_firsts[reviewer].sort(key=lambda a: _key(seed, a["assignment_id"], "order"))
        firsts[reviewer].extend(new_firsts[reviewer])

    pools: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    source_ready = {}
    for reviewer in reviewers:
        for index, source in enumerate(firsts[reviewer]):
            source_ready[source["assignment_id"]] = index + 1 + intervening
            if source["round_id"] != round_id or (round_id, source["assignment_id"]) in repeated or source["assignment_id"] in blocked_sources or source.get("status") in {"skipped", "cancelled"}:
                continue
            if (len(firsts[reviewer]) - index - 1 < intervening or source["pair_id"] not in repeat_pairs
                    or (reviewer, source["pair_id"]) in historical_repeats):
                continue
            if replacements is not None:
                source_time = source_times.get(source["assignment_id"])
                possible = [position + 1 for position, a in enumerate(firsts[reviewer][index + 1:], index + 1)
                            if a["round_id"] == round_id and a["pair_id"] != source["pair_id"]
                            and (a["assignment_id"] not in completed or (
                                source_time is not None and a["assignment_id"] in source_times
                                and source_times[a["assignment_id"]] > source_time))]
                if len(possible) < intervening:
                    continue
                source_ready[source["assignment_id"]] = possible[intervening - 1] if intervening else index + 1
            row = rows[source["pair_id"]]
            stratum = "overlap" if row["role"] == "consensus" else "nonoverlap"
            pools[row["domain"], stratum].append(source)
    new_repeats: dict[str, list[dict[str, Any]]] = defaultdict(list)
    task_repeats: Counter = Counter()
    def in_scope(source, scope):
        row = rows[source["pair_id"]]
        return scope is None or bool(set(scope) & {row["contestant_a"], row["contestant_b"]})

    goals = Counter()
    if replacements is not None:
        for row in replacements:
            if row["kind"] == "repeat":
                scope = row.get("repeat_contestant_ids")
                if "repeat_contestant_ids" in row and (not isinstance(scope, list) or not scope
                        or any(not isinstance(s, str) or not s for s in scope)
                        or len(scope) != len(set(scope))):
                    raise ValueError("repeat_contestant_ids must be distinct nonempty strings")
                goals[row["domain"], row["repeat_stratum"], tuple(sorted(scope)) if scope is not None else None] += 1
    elif "repeat_increment_by_domain" in metadata:
        # A publication authorizes only this batch's additional repeat slots.
        # Retired or deferred slots from older batches are not a new deficit.
        assigned_increment = Counter((a["domain"], a["repeat_stratum"]) for a in existing
                                     if a["kind"] == "repeat" and a["round_id"] == round_id
                                     and a["plan_id"] == plan_id)
        for domain, strata in sorted(metadata["repeat_increment_by_domain"].items()):
            if set(strata) != {"overlap", "nonoverlap"}:
                raise ValueError("repeat increment must declare both strata")
            for stratum, count in strata.items():
                if type(count) is not int or count < assigned_increment[domain, stratum]:
                    raise ValueError("repeat increment must be a nonnegative integer covering assigned slots")
                goals[domain, stratum, tuple(sorted(repeat_scope)) if repeat_scope is not None else None] = count - assigned_increment[domain, stratum]
    else:
        for domain, total in sorted(plan.get("repeat_target_by_domain", {}).items()):
            overlap = round(total * plan.get("repeat_overlap_fraction", .5))
            for stratum, target in (("overlap", overlap), ("nonoverlap", total - overlap)):
                goals[domain, stratum, tuple(sorted(repeat_scope)) if repeat_scope is not None else None] = target - repeat_counts[domain, stratum]
    options = {group: [s for s in pools[group[:2]] if in_scope(s, group[2])] for group in goals}
    selected = {}

    def reserve(group, visited):
        domain, stratum, _ = group
        candidates = sorted(options[group], key=lambda a: (
            a["assignment_id"] in selected, load[a["reviewer_id"]], domain_load[a["reviewer_id"], domain],
            task_repeats[domain, stratum, a["task_id"]], _key(seed, a["assignment_id"], "repeat")))
        for source in candidates:
            aid = source["assignment_id"]
            if aid in visited:
                continue
            visited.add(aid)
            previous = selected.get(aid)
            if previous is not None and previous[0] == group:
                continue
            # Reassign an earlier slot when scopes overlap, rather than report a
            # false shortage after a greedy choice consumed its only source.
            if previous is None or reserve(previous[0], visited):
                selected[aid] = (group, source)
                if previous is None:
                    load[source["reviewer_id"]] += 1
                    domain_load[source["reviewer_id"], domain] += 1
                    task_repeats[domain, stratum, source["task_id"]] += 1
                return True
        return False

    groups = list(goals)
    if replacements is not None:
        groups.sort(key=lambda group: (len(options[group]), group[:2], group[2] is None, group[2] or ()))
    for group in groups:
        for index in range(goals[group]):
            if not reserve(group, set()):
                shortages.append({"kind": "repeat", "domain": group[0], "stratum": group[1],
                                  "repeat_contestant_ids": group[2], "missing": goals[group] - index,
                                  "reason": "not enough current-round first assignments with the required intervening firsts"})
                break
    for (domain, stratum, scope), source in selected.values():
        reviewer = source["reviewer_id"]
        new_repeats[reviewer].append(create(rows[source["pair_id"]], reviewer, "repeat", source, scope))

    # Balance only this unpublished batch. Existing personal lists never move.
    used_sources = {a["repeat_source_assignment_id"] for group in new_repeats.values() for a in group}
    while True:
        moved = False
        for reviewer in sorted(reviewers, key=lambda r: (-load[r], r)):
            for assignment in list(new_repeats[reviewer]):
                pool = pools[assignment["domain"], assignment["repeat_stratum"]]
                scope = assignment.get("repeat_contestant_ids")
                options = [s for s in pool if s["assignment_id"] not in used_sources
                           and in_scope(s, scope) and load[s["reviewer_id"]] + 1 < load[reviewer]]
                if not options:
                    continue
                source = min(options, key=lambda s: (load[s["reviewer_id"]], _key(seed, s["assignment_id"], "balance")))
                receiver = source["reviewer_id"]
                new_repeats[reviewer].remove(assignment)
                new_repeats[receiver].append(create(rows[source["pair_id"]], receiver, "repeat", source, scope))
                used_sources.remove(assignment["repeat_source_assignment_id"])
                used_sources.add(source["assignment_id"])
                load[reviewer] -= 1
                load[receiver] += 1
                domain_load[reviewer, assignment["domain"]] -= 1
                domain_load[receiver, assignment["domain"]] += 1
                moved = True
        if not moved:
            break

    additions = []
    for reviewer in reviewers:
        old_first_count = len(firsts[reviewer]) - len(new_firsts[reviewer])
        buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for assignment in new_repeats[reviewer]:
            earliest = max(old_first_count, source_ready[assignment["repeat_source_assignment_id"]])
            point = earliest + int(_key(seed, assignment["assignment_id"], "position"), 16) % (len(firsts[reviewer]) - earliest + 1)
            buckets[point].append(assignment)
        ordered = list(buckets[old_first_count])
        for position, assignment in enumerate(new_firsts[reviewer], old_first_count + 1):
            ordered.append(assignment)
            ordered.extend(buckets[position])
        for assignment in ordered:
            sequence[reviewer] += 1
            assignment["sequence_no"] = sequence[reviewer]
            additions.append(assignment)
    assignments = existing + additions
    counts = Counter((a["reviewer_id"], a["domain"], a["kind"]) for a in assignments)
    personal = {}
    for reviewer in sorted({*reviewers, *(a["reviewer_id"] for a in existing)}):
        domains = sorted({a["domain"] for a in assignments if a["reviewer_id"] == reviewer})
        personal[reviewer] = {
            "total": sum(n for (who, _, _), n in counts.items() if who == reviewer),
            "by_domain": {d: {kind: counts[reviewer, d, kind] for kind in ("first", "repeat")} for d in domains},
        }
    return {
        "assignments": assignments, "new_assignments": additions, "shortages": shortages,
        "summary": {"retained": len(existing), "added": len(additions), "total": len(assignments), "by_reviewer": personal},
    }
