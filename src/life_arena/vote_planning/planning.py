"""Fixed plans with manifest-checked identities and append-only sampling."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
from fractions import Fraction
import json
import math

import numpy as np

from .graph import extend_pairs, graph_diagnostics


def pair_identity(task_id, a, revision_a, b, revision_b):
    """The prototype's canonical, revision-sensitive undirected pair identity."""
    ends = sorted([(str(a), str(revision_a)), (str(b), str(revision_b))])
    payload = json.dumps([str(task_id), ends], ensure_ascii=False, separators=(",", ":"))
    return "pair-" + sha256(payload.encode()).hexdigest()[:24]


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _number(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} finite number")
    return value


def _index(rows, name):
    result = {}
    for row in rows:
        identity = _text(row.get("id"), f"{name} id")
        if identity in result:
            raise ValueError(f"duplicate {name} id: {identity}")
        result[identity] = row
    return result


def eligible_pairs(manifest, domain=None):
    """Enumerate legal pairs and current-frame task/pair weights without mutation.

    IDs and references are checked across the whole manifest, even when filtering
    a domain. A cell has at most one active revision; inactive records may remain.
    Both endpoints must be active/votable and at least one must be delivered.
    """
    tasks = _index(manifest["tasks"], "task")
    contestants = _index(manifest["contestants"], "contestant")
    artifacts = _index(manifest["artifacts"], "artifact")
    for task in tasks.values():
        _text(task.get("domain"), "task domain")
        _number(task.get("weight", 1), "task weight", positive=True)
    grouped, active_cells = defaultdict(list), set()
    for artifact in artifacts.values():
        task = tasks.get(artifact.get("task_id"))
        contestant = contestants.get(artifact.get("contestant_id"))
        if task is None or contestant is None:
            raise ValueError("artifact references an unknown task or contestant")
        _text(artifact.get("revision", artifact["id"]), "artifact revision")
        if "domain" in artifact and artifact["domain"] != task["domain"]:
            raise ValueError("artifact domain does not match its task")
        if not artifact.get("active", True):
            continue
        cell = (task["id"], contestant["id"])
        if cell in active_cells:
            raise ValueError(f"multiple active artifact revisions for cell {cell}")
        active_cells.add(cell)
        if (not task.get("active", True) or not contestant.get("active", True)
                or not artifact.get("votable", True)
                or (domain is not None and task["domain"] != domain)):
            continue
        grouped[task["id"]].append(artifact)
    result, task_totals = [], Counter()
    for task_id, available in sorted(grouped.items()):
        task = tasks[task_id]
        for a, b in combinations(sorted(available, key=lambda row: row["id"]), 2):
            if not (a.get("delivered", False) or b.get("delivered", False)):
                continue
            ra, rb = a.get("revision", a["id"]), b.get("revision", b["id"])
            result.append({
                "pair_id": pair_identity(task_id, a["id"], ra, b["id"], rb),
                "domain": task["domain"], "task_id": task_id,
                "artifact_a": a["id"], "artifact_b": b["id"],
                "revision_a": ra, "revision_b": rb,
                "contestant_a": a["contestant_id"], "contestant_b": b["contestant_id"],
                "task_weight": float(task.get("weight", 1)),
            })
            task_totals[task_id] += 1
    domain_weights = defaultdict(float)
    for task_id in task_totals:
        domain_weights[tasks[task_id]["domain"]] += float(tasks[task_id].get("weight", 1))
    for row in result:
        row["target_weight"] = row["task_weight"] / domain_weights[row["domain"]] / task_totals[row["task_id"]]
    return result


def _quotas(values, domains, name):
    if not isinstance(values, dict) or set(values) - set(domains):
        raise ValueError(f"{name} must map known domains to nonnegative integer targets")
    for count in values.values():
        _integer(count, name)


def _ordinary_target(row):
    return max(row["target_total_distinct"], row["target_new_distinct"])


def _pool_targets(rows):
    result = Counter()
    for row in rows:
        result[row["pool"]] += _ordinary_target(row)
    return result


def quality_targets(unique_pairs):
    """2.5% three-reviewer pairs; 2.5% repeats of the resulting first reviews."""
    _integer(unique_pairs, "unique pairs")
    consensus = round(Fraction(unique_pairs, 40))
    repeats = round(Fraction(unique_pairs + 2 * consensus, 40))
    return consensus, repeats


def allocate_increment(parent: dict, count: int) -> tuple[dict, dict, dict]:
    """Keep the exact requested total, with 2.5%/2.5% quality targets.

    Domains retain their historical workload proportions. Round quality counts
    from the ideal unique budget; put integer residue into one-reviewer pairs.
    This keeps each quality count within one of its fractional target even when
    the exact total cannot meet both separately rounded percentages.
    """
    unique = Counter(row["domain"] for row in parent["rows"])
    consensus = Counter()
    for row in parent["rows"]:
        is_consensus = row["role"] == "consensus"
        target = 3 if is_consensus else 1
        fresh = target if parent.get("failure_policy") == "auto_no_artifact" else 0
        if (row["target_total_distinct"] != target
                or row.get("target_new_distinct", 0) != fresh):
            raise ValueError("只支持父计划已有的单人/三人首评比例，未改变旧规则")
        consensus[row["domain"]] += is_consensus
    repeats = parent["repeat_target_by_domain"]
    weights = {domain: size + 2 * consensus[domain] + repeats.get(domain, 0)
               for domain, size in unique.items()}
    total = sum(weights.values())
    if not total:
        raise ValueError("父计划没有可沿用的分域比例")
    portions = {domain: count * weight // total for domain, weight in weights.items()}
    remainder_order = sorted(weights, key=lambda d: (-(count * weights[d] % total), d))
    for domain in remainder_order[:count - sum(portions.values())]:
        portions[domain] += 1
    added_consensus, final_repeats = {}, dict(repeats)
    for domain, amount in portions.items():
        # Total = unique × (1 + 2/40) × (1 + 1/40) = unique × 861/800.
        ideal_unique = round(Fraction(amount * 800, 861))
        overlap, repeat = quality_targets(ideal_unique)
        unique[domain] += amount - repeat - 2 * overlap
        added_consensus[domain] = overlap
        final_repeats[domain] = repeats.get(domain, 0) + repeat
    return dict(unique), added_consensus, final_repeats


def _repeat_strata(total, fraction):
    # Match the prototype, including round-to-even: 1071 -> 536 / 535.
    overlap = round(total * fraction)
    return overlap, total - overlap


def _content_id(plan):
    payload = {key: value for key, value in plan.items() if key != "plan_id"}
    return "plan-" + sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                      allow_nan=False, separators=(",", ":")).encode()).hexdigest()[:24]


_PAIR_FIELDS = ("pair_id", "task_id", "domain", "artifact_a", "artifact_b",
                "revision_a", "revision_b", "contestant_a", "contestant_b")
_SAMPLING_FIELDS = ("selection_reason", "selection_seed", "selection_probability_conditional",
                    "inclusion_probability", "sampling_index")


def _check_failure_policy(policy):
    if policy not in (None, "auto_no_artifact"):
        raise ValueError("unsupported failure_policy")


def _rule_result(row, artifacts):
    """Snapshot a sampled failure; pair weights describe sampling, not scoring."""
    a, b = (artifacts[row[f"artifact_{side}"]] for side in ("a", "b"))
    if a.get("delivered", False) and b.get("delivered", False):
        return None
    if not (a.get("delivered", False) or b.get("delivered", False)):
        raise ValueError("both-undelivered pairs cannot have rule results")
    winner, loser = (a, b) if a.get("delivered", False) else (b, a)
    failure = loser.get("model_failure")
    if not isinstance(failure, dict):
        raise ValueError(f"pending verification: model_failure evidence required for {loser['id']}")
    for key in ("reason", "evidence_id"):
        _text(failure.get(key), f"pending verification: model_failure {key}")
    return {**{key: deepcopy(row[key]) for key in (*_PAIR_FIELDS, "task_weight", "target_weight",
                                                  *_SAMPLING_FIELDS)},
            "winner_run_id": winner["id"], "loser_run_id": loser["id"],
            "rule_version": "model-no-artifact-v1", "failure": deepcopy(failure)}


def _validate_rule_policy(result, candidates, artifacts, domains):
    """Check the explicit policy without changing legacy normalization semantics."""
    rules, order = result.get("rule_results"), result.get("sampling_order")
    if not isinstance(rules, list) or not isinstance(order, list):
        raise ValueError("rule_results and sampling_order must be lists")
    allowed = {row["pair_id"]: row for row in candidates}
    seen = set()
    for row in [*result["rows"], *rules]:
        candidate = allowed.get(_text(row.get("pair_id"), "pair_id"))
        if candidate is None or any(row.get(key) != candidate[key] for key in _PAIR_FIELDS):
            raise ValueError("plan pair does not match the canonical manifest identity")
        if row["pair_id"] in seen:
            raise ValueError("duplicate pair or human/rule overlap in plan")
        seen.add(row["pair_id"])
        _text(row.get("selection_reason"), "selection_reason")
        _integer(row.get("selection_seed"), "selection_seed")
        index = _integer(row.get("sampling_index"), "sampling_index")
        if index >= len(order) or order[index] != row["pair_id"]:
            raise ValueError("sampling_order does not match sampling_index")
        for key in ("selection_probability_conditional", "inclusion_probability"):
            if key not in row or row[key] is not None:
                raise ValueError("constrained sampling does not claim inclusion probabilities")
        for key in ("task_weight", "target_weight"):
            _number(row.get(key), key, positive=True)
    for row in result["rows"]:
        if _rule_result(row, artifacts) is not None:
            raise ValueError("human rows require two delivered artifacts")
        _text(row.get("pool"), "human row pool")
        target = 3 if row.get("role") == "consensus" else 1
        if (row.get("role") not in ("coverage", "consensus")
                or row.get("target_total_distinct") != target
                or row.get("target_new_distinct") != target):
            raise ValueError("human rows must request fresh one/three-reviewer targets")
    for row in rules:
        expected = _rule_result(row, artifacts)
        if expected is None or row != expected:
            raise ValueError("rule result must match failure evidence, winner/loser and rule version; no vote fields")
    if any(not isinstance(pair, str) for pair in order) or len(order) != len(seen) or set(order) != seen:
        raise ValueError("sampling_order must contain every sampled pair exactly once")
    for rows in (result["rows"], rules):
        ids = {row["pair_id"] for row in rows}
        if [pair for pair in order if pair in ids] != [row["pair_id"] for row in rows]:
            raise ValueError("human rows and rule_results must retain sampling order")
    for key, actual in (("unique_by_domain", Counter(row["domain"] for row in result["rows"])),
                        ("consensus_by_domain", Counter(row["domain"] for row in result["rows"]
                                                        if row["role"] == "consensus"))):
        _quotas(result.get(key), domains, key)
        if Counter(result[key]) != actual:
            raise ValueError(f"{key} conflicts with actual human targets")


def validate_plan(manifest, plan):
    """Return a normalized deep copy; reject forged identities and infeasible goals.

    Supplied row weights are historical design records, not assertions about the
    latest frame. Reviewer counts and legacy daily caps are not capacity limits.
    Diagnostics are informational, not an alternative source of plan targets.
    """
    candidates = eligible_pairs(manifest)
    allowed = {(r["task_id"], r["artifact_a"], r["artifact_b"]): r for r in candidates}
    domains = {task["domain"] for task in manifest["tasks"]}
    result = deepcopy(plan)
    policy = result.get("failure_policy")
    _check_failure_policy(policy)
    if type(result.get("schema_version", 1)) is not int or result.get("schema_version", 1) != 1:
        raise ValueError("unsupported plan schema_version")
    result["schema_version"] = 1
    result["round_id"] = _text(result.get("round_id"), "round_id")
    if result.get("mode", "fixed") != "fixed":
        raise ValueError("only fixed mode is supported")
    result["mode"] = "fixed"
    if not isinstance(result.get("rows"), list):
        raise ValueError("plan rows must be a list")
    if policy is None and (
            any(key in result for key in ("rule_results", "sampling_order", "unique_by_domain", "consensus_by_domain"))
            or any("sampling_index" in row for row in result["rows"])):
        raise ValueError("rule-policy fields require failure_policy='auto_no_artifact'")
    if policy is not None:
        _validate_rule_policy(result, candidates, _index(manifest["artifacts"], "artifact"), domains)
    seen = set()
    for row in result["rows"]:
        task = _text(row.get("task_id"), "row task_id")
        a, b = (_text(row.get(f"artifact_{side}"), f"artifact_{side}") for side in ("a", "b"))
        candidate = allowed.get((task, *sorted((a, b))))
        if candidate is None:
            raise ValueError("plan pair is not eligible in the manifest")
        for key in ("pair_id", "task_id", "domain"):
            if key in row and row[key] != candidate[key]:
                raise ValueError(f"plan {key} does not match the manifest identity")
        for side, artifact in (("a", a), ("b", b)):
            canonical = "a" if artifact == candidate["artifact_a"] else "b"
            for field in ("revision", "contestant"):
                key = f"{field}_{side}"
                if key in row and row[key] != candidate[f"{field}_{canonical}"]:
                    raise ValueError(f"plan {key} does not match the manifest identity")
        if candidate["pair_id"] in seen:
            raise ValueError("duplicate pair in plan")
        seen.add(candidate["pair_id"])
        for key, value in candidate.items():
            if key not in ("task_weight", "target_weight"):
                row[key] = value
        for key in ("task_weight", "target_weight"):
            row[key] = _number(row.get(key, candidate[key]), key, positive=True)
        total = _integer(row.get("target_total_distinct", row.get("n_distinct")), "target_total_distinct")
        if "n_distinct" in row and _integer(row["n_distinct"], "n_distinct") != total:
            raise ValueError("n_distinct conflicts with target_total_distinct")
        fresh = _integer(row.get("target_new_distinct", 0), "target_new_distinct")
        if not max(total, fresh):
            raise ValueError("a plan row must request at least one judgment")
        role = row.get("role", "coverage")
        if role not in ("coverage", "consensus", "control"):
            raise ValueError("invalid role in a fixed plan")
        pool = _text(row.get("pool", f"{row['domain']}:{role}"), "pool")
        if pool.startswith("self_repeat:"):
            raise ValueError("self_repeat pools are reserved for repeat targets")
        row.update(role=role, pool=pool, target_total_distinct=total, target_new_distinct=fresh)
    targets = result.setdefault("repeat_target_by_domain", {})
    _quotas(targets, domains, "repeat target")
    fraction = _number(result.setdefault("repeat_overlap_fraction", .5), "repeat_overlap_fraction")
    if fraction > 1:
        raise ValueError("repeat_overlap_fraction must lie in [0, 1]")
    if result.setdefault("repeat_source_scope", "current_round") != "current_round":
        raise ValueError("only current_round repeat sources are supported")
    _number(result.setdefault("min_repeat_gap", 900), "min_repeat_gap")
    _integer(result.setdefault("min_repeat_judgments", 15), "min_repeat_judgments")
    capacity = Counter()
    for row in result["rows"]:
        capacity[row["domain"], row["role"] == "consensus"] += _ordinary_target(row)
    for domain, total in targets.items():
        overlap, nonoverlap = _repeat_strata(total, fraction)
        if overlap > capacity[domain, True] or nonoverlap > capacity[domain, False]:
            raise ValueError(f"repeat stratum exceeds available original judgments in {domain}")
    pools = result.get("pool_quotas")
    if pools is not None:
        if not isinstance(pools, dict):
            raise ValueError("pool_quotas must be a dict")
        inferred = _pool_targets(result["rows"])
        for pool, count in pools.items():
            _text(pool, "pool quota name")
            if _integer(count, "pool quota") < inferred[pool]:
                raise ValueError("pool quota conflicts with exact pair targets")
    ordinary = sum(_ordinary_target(row) for row in result["rows"])
    repeats = sum(targets.values())
    budget = {"ordinary_total": ordinary, "repeat_total": repeats, "total_votes": ordinary + repeats}
    if policy is not None and "budget" in result and result["budget"] != budget:
        raise ValueError("budget conflicts with actual human targets")
    result["budget"] = budget
    result.setdefault("metadata", {})
    if "plan_id" not in result:
        result["plan_id"] = _content_id(result)
    _text(result["plan_id"], "plan_id")
    if policy is not None and result["plan_id"] != _content_id(result):
        raise ValueError("plan_id does not match plan content")
    return result


def _choose_consensus(rows, count, seed):
    """Representative task-stratified sampling, before any vote outcomes exist."""
    if count > len(rows):
        raise ValueError("new consensus samples require new pairs, not relabelled old rows")
    by_task = defaultdict(list)
    for index, row in enumerate(rows):
        by_task[row["task_id"]].append(index)
    tasks, quotas = sorted(by_task), Counter()
    for _ in range(count):
        task = min((q for q in tasks if quotas[q] < len(by_task[q])),
                   key=lambda q: (quotas[q] + .5) / rows[by_task[q][0]]["task_weight"])
        quotas[task] += 1
    rng, chosen = np.random.default_rng(seed), set()
    for task in tasks:
        selected = rng.choice(by_task[task], quotas[task], replace=False).tolist()
        for index in selected:
            rows[index]["consensus_inclusion_probability_given_coverage"] = quotas[task] / len(by_task[task])
            rows[index]["consensus_stratum"] = task
            chosen.add(index)
    for index, row in enumerate(rows):
        role = "consensus" if index in chosen else "coverage"
        row.update(role=role, pool=f"{row['domain']}:{role}",
                   target_total_distinct=3 if index in chosen else 1, target_new_distinct=0)


def _frame_identity(candidates):
    fields = [(r["pair_id"], r["domain"], r["task_weight"], r["target_weight"]) for r in candidates]
    return sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def _metadata(manifest, candidates, failure_policy=None):
    result = {"manifest_snapshot": manifest.get("snapshot_at"),
            "incremental_frame": _frame_identity(candidates),
            "strategy": "append-only graph information", "consensus_strategy": "representative",
            "fixed_outcome_blind": True,
            "sampling_caveat": "Constrained graph selection has no claimed marginal inclusion probabilities; consensus sampling is conditional on each added task block.",
            "repeat_allocation": "fixed consensus/non-consensus strata; repeats do not wait for other reviewers"}
    if failure_policy is not None:
        result.update(
            fixed_outcome_blind=False,
            sampling_caveat="The full candidate frame is sampled before classification. Top-ups stop at the human target, so the final human sample is delivery-conditioned, not fully outcome-blind. Constrained selection has no claimed marginal inclusion probabilities.",
            rule_result_scoring="Automatic results are stored separately, do not enter scoring, and have no scoring weight.",
            graph_scope="sampled human and automatic pairs; structural diagnostics are not scoring connectivity")
    return result


def _extend_human_pairs(available, existing, desired_human, artifacts, *, seed, offset):
    """Keep the full sampled prefix; top up only the missing human unique count."""
    human_capacity = sum(all(artifacts[row[f"artifact_{side}"]].get("delivered", False)
                             for side in ("a", "b")) for row in available)
    if desired_human > human_capacity:
        raise ValueError(f"insufficient human pair capacity: requested {desired_human}, available {human_capacity}")
    human_count = sum(_rule_result(row, artifacts) is None for row in existing)
    sampled, humans, rules, order = list(existing), [], [], []
    if not sampled and not desired_human:
        return sampled, humans, rules, order
    while True:
        # Repair even at unchanged U: a new failed vertex may need only free edges.
        extended = extend_pairs(available, sampled, len(sampled) + desired_human - human_count,
                                seed=seed, allow_skeleton_growth=True)
        added = extended[len(sampled):]
        if not added and human_count < desired_human:
            raise ValueError(f"sampling made no progress; missing {desired_human - human_count} human pairs")
        for row in added:
            row["sampling_index"] = offset + len(order)
            order.append(row["pair_id"])
            rule = _rule_result(row, artifacts)
            if rule is None:
                humans.append(row)
                human_count += 1
            else:
                rules.append(rule)
        if human_count > desired_human:
            raise ValueError(f"sampled skeleton requires {human_count} human pairs, exceeding target {desired_human}")
        sampled = extended
        if human_count == desired_human:
            return sampled, humans, rules, order


def _safe_graphs(candidates, rows):
    reports = graph_diagnostics(candidates, rows)
    for task, report in reports.items():
        if len(report["components"]) != 1 or (len(report["nodes"]) > 2 and report["bridges"]):
            raise ValueError(f"insufficient budget to connect all vertices without bridges in task {task}")
    return reports


def build_plan(manifest, *, unique_by_domain, consensus_by_domain, repeat_by_domain,
               round_id, seed=0, repeat_overlap_fraction=.5, min_repeat_gap=900,
               min_repeat_judgments=15, failure_policy=None):
    """Build fixed one/three-reviewer rows and exact two-stratum repeat goals.

    With auto_no_artifact, unique quotas count human pairs and all their judgments
    must be fresh; verified no-artifact results are separate, unscored records.
    """
    _check_failure_policy(failure_policy)
    candidates = eligible_pairs(manifest)
    domains = {task["domain"] for task in manifest["tasks"]}
    for quotas, name in ((unique_by_domain, "unique target"), (consensus_by_domain, "consensus target"),
                         (repeat_by_domain, "repeat target")):
        _quotas(quotas, domains, name)
    if set(consensus_by_domain) - set(unique_by_domain):
        raise ValueError("consensus targets require a unique target for that domain")
    _integer(seed, "seed")
    rows, reports, rules, order = [], {}, [], []
    artifacts = _index(manifest["artifacts"], "artifact")
    for index, domain in enumerate(sorted(unique_by_domain)):
        available = [r for r in candidates if r["domain"] == domain]
        if failure_policy is None:
            selected = extend_pairs(available, [], unique_by_domain[domain], seed=seed + 100 * index)
            sampled = selected
        else:
            sampled, selected, automatic, added_order = _extend_human_pairs(
                available, [], unique_by_domain[domain], artifacts, seed=seed + 100 * index, offset=len(order))
            rules.extend(automatic)
            order.extend(added_order)
        _choose_consensus(selected, consensus_by_domain.get(domain, 0), seed + 100 * index + 1)
        if failure_policy is not None:
            for row in selected:
                row["target_new_distinct"] = row["target_total_distinct"]
        if sampled:
            reports.update(_safe_graphs(available, sampled))
        rows.extend(selected)
    result = {
        "schema_version": 1, "round_id": round_id, "mode": "fixed", "seed": seed, "rows": rows,
        "repeat_target_by_domain": dict(repeat_by_domain), "repeat_overlap_fraction": repeat_overlap_fraction,
        "repeat_source_scope": "current_round", "min_repeat_gap": min_repeat_gap,
        "min_repeat_judgments": min_repeat_judgments,
        "metadata": _metadata(manifest, candidates, failure_policy), "graph_diagnostics": reports,
    }
    if failure_policy is not None:
        result.update(failure_policy=failure_policy, rule_results=rules, sampling_order=order,
                      unique_by_domain=dict(unique_by_domain), consensus_by_domain=dict(consensus_by_domain))
    return validate_plan(manifest, result)


def _prepare_coverage_context(context, candidates, artifacts, parent):
    """Validate external coverage without importing another round's vote targets."""
    if not isinstance(context, dict) or any(
            not isinstance(context.get(key), list) for key in ("rows", "rule_results", "sources")):
        raise ValueError("coverage_context requires rows, rule_results and sources lists")
    sources = {}
    for source in context["sources"]:
        round_id = _text(source.get("round_id"), "coverage context round_id")
        version = _integer(source.get("version"), "coverage context version")
        plan_id = _text(source.get("plan_id"), "coverage context plan_id")
        if version < 1 or sources.get((round_id, version), plan_id) != plan_id:
            raise ValueError("coverage context sources have an invalid or conflicting version")
        sources[round_id, version] = plan_id
    allowed = {(row["artifact_a"], row["artifact_b"]): row for row in candidates}
    parent_ids = {row["pair_id"] for row in [*parent["rows"], *parent["rule_results"]]}
    external, identities, ignored = {}, {}, set()
    for key, kind in (("rows", "human"), ("rule_results", "automatic")):
        for row in context[key]:
            for field in _PAIR_FIELDS:
                _text(row.get(field), f"coverage context {field}")
            pair = row["pair_id"]
            if (row["artifact_a"] == row["artifact_b"] or pair != pair_identity(
                    row["task_id"], row["artifact_a"], row["revision_a"],
                    row["artifact_b"], row["revision_b"])):
                raise ValueError("coverage context pair_id does not match its canonical identity")
            identity = {field: row[field] for field in _PAIR_FIELDS}
            identity["kind"] = kind
            if kind == "automatic":
                identity.update({field: row.get(field) for field in
                                 ("winner_run_id", "loser_run_id", "rule_version", "failure")})
            if pair in identities and identities[pair] != identity:
                raise ValueError("coverage context duplicate pair has conflicting identity, classification or failure evidence")
            identities[pair] = identity
            for side in ("a", "b"):
                artifact = artifacts.get(row[f"artifact_{side}"])
                if artifact is not None and (
                        row["task_id"] != artifact["task_id"]
                        or row[f"contestant_{side}"] != artifact["contestant_id"]
                        or row[f"revision_{side}"] != artifact.get("revision", artifact["id"])):
                    raise ValueError("coverage context pair does not match the canonical manifest identity")
            # Look up endpoints as well as the hash: a forged task/revision must
            # not turn a still-eligible pair into an apparently retired record.
            candidate = allowed.get(tuple(sorted((row["artifact_a"], row["artifact_b"]))))
            if candidate is None:
                ignored.add(pair)
                continue
            if any(row[field] != candidate[field] for field in _PAIR_FIELDS):
                raise ValueError("coverage context pair does not match the canonical manifest identity")
            is_human = all(artifacts[row[f"artifact_{side}"]].get("delivered", False) for side in ("a", "b"))
            if is_human != (kind == "human"):
                raise ValueError("coverage context human/automatic classification conflicts with the manifest")
            if kind == "automatic" and row != _rule_result(row, artifacts):
                raise ValueError("coverage context rule result conflicts with failure evidence or winner/loser")
            if pair not in parent_ids:
                external.setdefault(pair, row)
    rows = [deepcopy(external[pair]) for pair in sorted(external)]
    human = Counter(row["domain"] for row in rows if identities[row["pair_id"]]["kind"] == "human")
    automatic = Counter(row["domain"] for row in rows if identities[row["pair_id"]]["kind"] == "automatic")
    identities = [identities[row["pair_id"]] for row in rows]
    metadata = {
        "sources": [{"round_id": r, "version": v, "plan_id": sources[r, v]} for r, v in sorted(sources)],
        "pair_digest": sha256(json.dumps(identities, sort_keys=True, ensure_ascii=False,
                                         allow_nan=False, separators=(",", ":")).encode()).hexdigest(),
        "external_human_by_domain": dict(sorted(human.items())),
        "external_auto_by_domain": dict(sorted(automatic.items())),
        "ignored_pairs": len(ignored),
    }
    return rows, human, metadata


def extend_plan(manifest, previous, *, unique_by_domain, added_consensus_by_domain,
                repeat_by_domain, seed=0, coverage_context=None):
    """Append new rows/repeat goals, retaining every previous row exactly in order.

    An explicitly expanded manifest may add vertices. Old pairs must still be
    eligible: retiring an old endpoint is not an append. New weights describe the
    latest frame; old weights remain immutable records of the original design.

    With auto_no_artifact, coverage_context may supply published human rows and
    rule_results from other rounds. Eligible context pairs participate in graph
    selection only, never in this round's targets or sampling order. Unique quotas
    remain cumulative targets for this round, excluding external human pairs.
    """
    before = validate_plan(manifest, previous)
    candidates = eligible_pairs(manifest)
    domains = {task["domain"] for task in manifest["tasks"]}
    for quotas, name in ((unique_by_domain, "unique target"), (added_consensus_by_domain, "added consensus target"),
                         (repeat_by_domain, "repeat target")):
        _quotas(quotas, domains, name)
    if set(added_consensus_by_domain) - set(unique_by_domain):
        raise ValueError("consensus targets require a unique target for that domain")
    _integer(seed, "seed")
    for domain, count in Counter(r["domain"] for r in before["rows"]).items():
        if unique_by_domain.get(domain, 0) < count:
            raise ValueError("unique pair quota cannot decrease")
    fraction = before["repeat_overlap_fraction"]
    for domain, total in before["repeat_target_by_domain"].items():
        old = _repeat_strata(total, fraction)
        new = _repeat_strata(repeat_by_domain.get(domain, 0), fraction)
        if any(a < b for a, b in zip(new, old)):
            raise ValueError("neither repeat stratum quota may decrease")
    policy = before.get("failure_policy")
    additions, reports, rules = [], {}, []
    order = list(before.get("sampling_order", [])) if policy is not None else []
    artifacts = _index(manifest["artifacts"], "artifact")
    external, external_human, context_metadata = [], Counter(), None
    if coverage_context is not None:
        if policy != "auto_no_artifact":
            raise ValueError("coverage_context requires failure_policy='auto_no_artifact'; legacy plans are not migrated")
        external, external_human, context_metadata = _prepare_coverage_context(
            coverage_context, candidates, artifacts, before)
    if policy is not None:
        sampled_by_id = {r["pair_id"]: r for r in [*before["rows"], *before["rule_results"]]}
    for index, domain in enumerate(sorted(unique_by_domain)):
        old = [r for r in before["rows"] if r["domain"] == domain]
        available = [r for r in candidates if r["domain"] == domain]
        if policy is None:
            extended = extend_pairs(available, old, unique_by_domain[domain], seed=seed + 100 * index)
            fresh = extended[len(old):]
        else:
            prefix = [sampled_by_id[pair] for pair in before["sampling_order"]
                      if sampled_by_id[pair]["domain"] == domain]
            prefix.extend(row for row in external if row["domain"] == domain)
            extended, fresh, automatic, added_order = _extend_human_pairs(
                available, prefix, unique_by_domain[domain] + external_human[domain], artifacts,
                seed=seed + 100 * index, offset=len(order))
            rules.extend(automatic)
            order.extend(added_order)
        _choose_consensus(fresh, added_consensus_by_domain.get(domain, 0), seed + 100 * index + 1)
        if policy is not None:
            for row in fresh:
                row["target_new_distinct"] = row["target_total_distinct"]
        if extended:
            reports.update(_safe_graphs(available, extended))
        additions.extend(fresh)
    result = deepcopy(before)
    result["rows"].extend(additions)
    if policy is not None:
        result["rule_results"].extend(rules)
        result.update(sampling_order=order, unique_by_domain=dict(unique_by_domain),
                      consensus_by_domain=dict(Counter(r["domain"] for r in result["rows"]
                                                       if r["role"] == "consensus")))
        result.pop("budget", None)
    if result.get("pool_quotas") is not None:
        old_pools = _pool_targets(before["rows"])
        for pool, count in _pool_targets(additions).items():
            result["pool_quotas"][pool] = result["pool_quotas"].get(pool, old_pools[pool]) + count
    result.update(seed=seed, repeat_target_by_domain=dict(repeat_by_domain), graph_diagnostics=reports)
    result.pop("diagnostics", None)
    result["metadata"] = _metadata(manifest, candidates, policy)
    result["metadata"].update(
        parent_plan_id=before["plan_id"], parent_frame=before["metadata"].get("incremental_frame"),
        update_kind="append_only",
        fixed_anchors_by_domain=deepcopy(before.get("metadata", {}).get("fixed_anchors_by_domain", {})),
        append_note="Old rows, identities, roles, targets and order are retained; only new pairs and repeat goals are added.",
        weight_policy="Old row weights remain original design records. Analysis must use the latest eligible frame; precision across frames is not claimed comparable.")
    if context_metadata is not None:
        result["metadata"].update(
            coverage_context=context_metadata,
            graph_scope="sampled human and automatic pairs including external coverage context; structural diagnostics are not scoring connectivity")
    result.pop("plan_id", None)
    result = validate_plan(manifest, result)
    # Even default-filling/canonicalization must not rewrite the retained prefix.
    result["rows"][:len(previous["rows"])] = deepcopy(previous["rows"])
    result["plan_id"] = _content_id(result)
    return result


class TargetedIncrementError(ValueError):
    """An explicit targeted-increment precondition is not satisfied."""


def information_baseline(plan, assignments=None, *, domain, contestants=None):
    """Incident design counts; first means assigned humans, not submitted votes.

    Human and automatic pairs contribute to structural coverage. Human unique
    pairs and first assignments exclude automatic results. Without assignments,
    use the plan's first-review targets. Explicit empty assignments mean zero.
    """
    human = [row for row in plan["rows"] if row["domain"] == domain]
    rows = human + [row for row in plan.get("rule_results", []) if row["domain"] == domain]
    by_pair = {row["pair_id"]: row for row in rows}
    names = set(contestants or ()) | {row[key] for row in rows for key in ("contestant_a", "contestant_b")}
    opponents = defaultdict(set)
    first = (Counter(row["pair_id"] for row in assignments if row["kind"] == "first"
                     and row["round_id"] == plan["round_id"])
             if assignments is not None else
             {row["pair_id"]: _ordinary_target(row) for row in human})
    human_ids = {row["pair_id"] for row in human}
    result = {name: {"direct_opponents": 0, "unique_pairs": 0,
                     "human_unique_pairs": 0, "first": 0} for name in sorted(names)}
    for pair, row in by_pair.items():
        for side, other in (("a", "b"), ("b", "a")):
            name = row[f"contestant_{side}"]
            opponents[name].add(row[f"contestant_{other}"])
            result[name]["unique_pairs"] += 1
            if pair in human_ids:
                result[name]["human_unique_pairs"] += 1
                result[name]["first"] += first.get(pair, 0)
    for name in result:
        result[name]["direct_opponents"] = len(opponents[name])
    return result


def build_targeted_incremental_plan(manifest, parent, assignments=None, *, domain,
                                   new_contestants, anchors, batch_anchor=None, seed=None, round_id=None):
    """Append fixed anchors and up to five ordinary opponents, then any missing batch-anchor pairs.

    Existing pairs consume the task budget; previously overfilled tasks are not
    expanded or rewritten. New×new pairs consume both entrants' ordinary slots.
    Seeded selection balances opponent coverage across tasks without reading
    votes. Human connectivity is required within the fixed budget, never repaired
    by silently increasing it. New quality targets use 2.5%/2.5%; old quotas,
    rows, failure policy and repeat constraints remain unchanged.
    """
    initial = parent is None
    domain = _text(domain, "domain")
    if initial:
        _text(round_id, "round_id")
        _integer(seed, "seed")
        # A planning-only seed, never an empty published round or a second path.
        parent = build_plan(
            manifest, unique_by_domain={domain: 0}, consensus_by_domain={domain: 0},
            repeat_by_domain={domain: 0}, round_id=round_id, seed=seed,
            failure_policy="auto_no_artifact")
    before = validate_plan(manifest, parent)
    if before["rows"] != parent["rows"]:
        raise TargetedIncrementError("父计划旧行需先规范化；增量入口不会改写旧行")
    groups = []
    for values, label in ((new_contestants, "new contestants"), (anchors, "anchors")):
        values = list(values)
        if len(set(values)) != len(values) or any(not isinstance(v, str) or not v.strip() for v in values):
            raise TargetedIncrementError(f"{label} 必须是不重复的准确选手 ID")
        groups.append(set(values))
    new, anchor = groups
    if not new:
        raise TargetedIncrementError("new contestants 必须非空")
    if not anchor:
        raise TargetedIncrementError("anchors 必须显式指定完整锚点集合，不能省略既定锚点")
    seed = before.get("seed") if seed is None else seed
    _integer(seed, "seed")
    existing = information_baseline(before, assignments, domain=domain, contestants=new)
    frame = eligible_pairs(manifest)
    old = ({row[key] for row in frame if row["domain"] == domain
            for key in ("contestant_a", "contestant_b")} - new) if initial else set(existing) - new
    if not initial and not old:
        raise TargetedIncrementError("该领域必须有本次补量对象之外的旧选手基线")
    # Known anchors can lack this domain's results; they stay explicit in each
    # task's deferred anchors. Global identity/retirement validation follows below.
    old.update(anchor - new)
    prior_anchors = set(before.get("metadata", {}).get("fixed_anchors_by_domain", {}).get(domain, ()))
    if prior_anchors - anchor:
        raise TargetedIncrementError("不能省略父计划已声明的锚点：" + ", ".join(sorted(prior_anchors - anchor)))
    prior_human = [row for row in before["rows"] if row["domain"] == domain]
    prior = prior_human + [row for row in before.get("rule_results", []) if row["domain"] == domain]
    baseline_plan = {"round_id": before["round_id"],
                     "rows": [row for row in prior_human
                              if {row["contestant_a"], row["contestant_b"]} <= old],
                     "rule_results": [row for row in before.get("rule_results", []) if row["domain"] == domain
                                      and {row["contestant_a"], row["contestant_b"]} <= old]}
    if not initial and not baseline_plan["rows"]:
        raise TargetedIncrementError("排除本次补量对象后，没有该领域旧旧人工比较基线")

    def reachable_from(adjacency, roots):
        reached, pending = set(roots), list(roots)
        while pending:
            neighbors = adjacency[pending.pop()] - reached
            reached.update(neighbors)
            pending.extend(neighbors)
        return reached

    old_adjacency = defaultdict(set)
    for row in baseline_plan["rows"]:
        a, b = row["contestant_a"], row["contestant_b"]
        old_adjacency[a].add(b)
        old_adjacency[b].add(a)
    human_roots = {min(anchor)} if initial else set(old_adjacency)
    if not initial and reachable_from(old_adjacency, [min(human_roots)]) != human_roots:
        raise TargetedIncrementError("父计划该领域旧选手人工比较图存在多个分量，不能作为统一排名的补量基线")
    baseline = information_baseline(baseline_plan, assignments, domain=domain, contestants=old)
    active = {row["id"] for row in manifest["contestants"] if row.get("active", True)}
    if not (new | anchor) <= active:
        raise TargetedIncrementError("选手不在当前正式 manifest 或已失效")
    if batch_anchor is not None and (batch_anchor not in active or batch_anchor in new):
        raise TargetedIncrementError("本批锚点必须是启用且不在本次新增名单中的对手")
    old_humans = prior_human
    old_consensus = sum(row["role"] == "consensus" for row in old_humans)
    if any(row["role"] not in ("coverage", "consensus")
           or _ordinary_target(row) != (3 if row["role"] == "consensus" else 1) for row in old_humans):
        raise TargetedIncrementError("只支持父计划已有的单人/三人首评比例，未改变旧规则")
    policy = before.get("failure_policy")
    prior_ids = {row["pair_id"] for row in prior}
    eligible = [row for row in frame if row["domain"] == domain
                and new & {row["contestant_a"], row["contestant_b"]}
                and {row["contestant_a"], row["contestant_b"]} <= new | old]
    candidates = [row for row in eligible if row["pair_id"] not in prior_ids]
    available = defaultdict(set)
    covered = defaultdict(set)
    opponent_counts = Counter()
    adjacency = deepcopy(old_adjacency)

    def endpoints(row):
        return row["contestant_a"], row["contestant_b"]

    for row in eligible:
        a, b = endpoints(row)
        for name, other in ((a, b), (b, a)):
            if name in new:
                available[name, row["task_id"]].add(other)

    # An imported batch opponent need not be in the parent plan. Keep it out
    # of the ordinary sampling frame unless it was already eligible there.
    batch_pairs = {}
    if batch_anchor is not None:
        for row in frame:
            a, b = endpoints(row)
            if row["domain"] == domain and batch_anchor in (a, b):
                other = b if a == batch_anchor else a
                if other in new:
                    key = (other, row["task_id"])
                    batch_pairs[key] = row
                    available.setdefault(key, set())

    def count_pair(row, *, human_pair):
        a, b = endpoints(row)
        for name, other in ((a, b), (b, a)):
            if name in new:
                covered[name, row["task_id"]].add(other)
        opponent_counts[tuple(sorted((a, b)))] += 1
        if human_pair:
            adjacency[a].add(b)
            adjacency[b].add(a)

    prior_human_ids = {row["pair_id"] for row in prior_human}
    for row in prior:
        count_pair(row, human_pair=row["pair_id"] in prior_human_ids)
    task_targets = [dict(contestant=name, task_id=task, anchors=sorted(opponents & anchor),
                         deferred_anchors=sorted(anchor - opponents - {name}),
                         ordinary=min(5, len(opponents - anchor)))
                    for (name, task), opponents in sorted(available.items())]
    ordinary_targets = {(row["contestant"], row["task_id"]): row["ordinary"] for row in task_targets}
    targets = {name: {"unique_pairs": sum(len(row["anchors"]) + row["ordinary"] for row in task_targets
                                         if row["contestant"] == name)} for name in sorted(new)}
    artifacts = _index(manifest["artifacts"], "artifact")
    priorities = {row["pair_id"]: sha256(f"{seed}:{row['pair_id']}".encode()).digest() for row in candidates}
    priority = lambda row: priorities[row["pair_id"]]
    selected, human, rules = [], [], []
    remaining = []
    task_counts = Counter(row["task_id"] for row in prior
                          if new & {row["contestant_a"], row["contestant_b"]})

    def add(row, reason="fixed per-task anchor and five-opponent budget"):
        if policy is None and any(not artifacts[row[f"artifact_{side}"]].get("delivered", False)
                                  for side in ("a", "b")):
            raise TargetedIncrementError("父计划是 legacy；含无产物候选时不能切换 auto_no_artifact policy，也不会改写旧行目标")
        row = deepcopy(row)
        row.update(selection_reason=reason,
                   selection_seed=seed, selection_probability_conditional=None, inclusion_probability=None)
        if policy is not None:
            row["sampling_index"] = len(before["sampling_order"]) + len(selected)
        selected.append(row)
        task_counts[row["task_id"]] += 1
        try:
            rule = _rule_result(row, artifacts) if policy is not None else None
        except ValueError as exc:
            raise TargetedIncrementError(
                f"候选 {row['artifact_a']} / {row['artifact_b']}：{exc}") from exc
        (rules if rule is not None else human).append(rule if rule is not None else row)
        count_pair(row, human_pair=rule is None)

    for row in sorted(candidates, key=priority):
        if set(endpoints(row)) & anchor:
            add(row)
        else:
            remaining.append(row)

    while remaining:
        # A new×new edge must fit both budgets; no task is topped up merely to
        # match historical first-review counts or improve graph connectivity.
        remaining = [row for row in remaining if all(
            len(covered[name, row["task_id"]] - anchor) < ordinary_targets[name, row["task_id"]]
            for name in set(endpoints(row)) & new)]
        if not remaining:
            break
        reachable = reachable_from(adjacency, human_roots)

        def score(row):
            ends = set(endpoints(row))
            human_pair = all(artifacts[row[f"artifact_{side}"]].get("delivered", False)
                             for side in ("a", "b"))
            connects = human_pair and bool(ends & reachable) and bool(ends & (new - reachable))
            return (-connects, opponent_counts[tuple(sorted(ends))],
                    (task_counts[row["task_id"]] + .5) / row["task_weight"], priority(row))

        row = min(remaining, key=score)
        remaining.remove(row)
        add(row)

    shortages = []
    for target in task_targets:
        name, task = target["contestant"], target["task_id"]
        opponents = covered[name, task]
        for metric, expected, actual in (("anchor_per_task", len(target["anchors"]), len(opponents & anchor)),
                                         ("ordinary_per_task", target["ordinary"], len(opponents - anchor))):
            if actual < expected:
                shortages.append({"contestant": name, "task_id": task, "metric": metric,
                                  "target": expected, "actual": actual, "missing": expected - actual,
                                  "reason": "固定题目预算内覆盖不足；不自动增加其他题目或对手补量"})
        if batch_anchor is None or batch_anchor in anchor:
            continue
        row = batch_pairs.get((name, task))
        if row is None:
            target["deferred_anchors"].append(batch_anchor)
        else:
            if batch_anchor not in opponents:
                add(row, reason="batch-only anchor missing from ordinary selection")
            # A previously published supplement also counts on replay.
            if len(opponents) > len(target["anchors"]) + target["ordinary"]:
                targets[name]["unique_pairs"] += 1

    consensus, repeats = quality_targets(len(human))
    _choose_consensus(human, consensus, seed + 1)
    if policy is not None:
        for row in human:
            row["target_new_distinct"] = row["target_total_distinct"]
    added_metrics = information_baseline({"rows": human, "rule_results": rules},
                                         domain=domain, contestants=new)
    metrics = information_baseline({"rows": before["rows"] + human,
                                    "rule_results": before.get("rule_results", []) + rules},
                                   domain=domain, contestants=new)
    for name in new:
        metrics[name]["first"] = existing[name]["first"] + added_metrics[name]["first"]
    disconnected = new - reachable_from(adjacency, human_roots)
    shortages.extend({"contestant": name, "metric": "human_connection_to_old", "missing": 1,
                      "reason": "固定预算内的新选手人工比较分量未连接到该领域旧选手"}
                     for name in sorted(disconnected))
    for name in new:
        added_metrics[name]["direct_opponents"] = metrics[name]["direct_opponents"] - existing[name]["direct_opponents"]
    shortages.extend({"contestant": name, "metric": "eligible_tasks", "missing": 1,
                      "reason": "该选手没有可比较题目"} for name in sorted(new)
                     if not any(row["contestant"] == name for row in task_targets))
    report = {"targets": targets, "task_targets": task_targets,
              "metrics": {name: metrics[name] for name in sorted(new)},
              "existing_metrics": {name: existing[name] for name in sorted(new)},
              "added_metrics": {name: added_metrics[name] for name in sorted(new)},
              "shortages": shortages, "auto_pair_ids": [row["pair_id"] for row in rules],
              "selected_pair_ids": [row["pair_id"] for row in selected],
              "no_increment": not selected and not shortages}
    if report["no_increment"]:
        return {**report, "plan": deepcopy(parent)}
    result = deepcopy(before)
    result["rows"].extend(human)
    result["repeat_target_by_domain"][domain] = before["repeat_target_by_domain"].get(domain, 0) + repeats
    if policy is not None:
        result["rule_results"].extend(rules)
        result["sampling_order"].extend(row["pair_id"] for row in selected)
        result["unique_by_domain"][domain] = len(old_humans) + len(human)
        result["consensus_by_domain"][domain] = old_consensus + consensus
    if result.get("pool_quotas") is not None:
        for pool, count in _pool_targets(human).items():
            result["pool_quotas"][pool] = result["pool_quotas"].get(pool, _pool_targets(before["rows"])[pool]) + count
    result["graph_diagnostics"] = graph_diagnostics(frame, result["rows"] + result.get("rule_results", []))
    result["metadata"] = _metadata(manifest, frame, policy)
    if batch_anchor is not None:
        result["metadata"]["batch_anchor"] = batch_anchor
    result["metadata"].update(strategy="all declared anchors and up to five ordinary opponents per task; 2.5% consensus and repeats",
                              parent_plan_id=None if initial else parent["plan_id"],
                              update_kind="targeted_new_contestants", initial=initial,
                              domain=domain, new_contestants=sorted(new), anchors=sorted(anchor),
                              fixed_anchors_by_domain={**before.get("metadata", {}).get("fixed_anchors_by_domain", {}),
                                                       domain: sorted(anchor)},
                              deferred_anchors=[row for row in task_targets if row["deferred_anchors"]],
                              targeted_baseline=baseline, targeted_targets=targets,
                              targeted_task_targets=task_targets,
                              quality_rates={"consensus_per_unique": .025, "repeat_per_first": .025},
                              targeted_added_pair_ids=[row["pair_id"] for row in human],
                              targeted_shortages=shortages)
    result.update(seed=seed)
    for key in ("plan_id", "budget", "diagnostics"):
        result.pop(key, None)
    result = validate_plan(manifest, result)
    return {**report, "plan": result}
