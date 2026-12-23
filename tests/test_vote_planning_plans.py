"""Synthetic fixed-plan tests: no real manifests, votes, database or network."""
from collections import Counter
from copy import deepcopy
import json

import pytest

from life_arena.vote_planning.graph import graph_diagnostics
from life_arena.vote_planning.planning import (
    build_plan,
    eligible_pairs,
    extend_plan,
    pair_identity,
    validate_plan,
)


def manifest(n=6, questions=4, domains=("video_edit",)):
    tasks = [{"id": f"{domain}-q{q}", "domain": domain, "weight": 1, "active": True}
             for domain in domains for q in range(questions)]
    return {
        "schema_version": 1, "snapshot_at": "synthetic-first-frame",
        "tasks": tasks,
        "contestants": [{"id": f"c{i}", "active": True} for i in range(n)],
        "artifacts": [{"id": f"{task['id']}-c{i}", "revision": "v1", "task_id": task["id"],
                       "contestant_id": f"c{i}", "active": True, "votable": True, "delivered": True}
                      for task in tasks for i in range(n)],
    }


def initial(m=None, **kwargs):
    m = manifest() if m is None else m
    params = dict(unique_by_domain={"video_edit": 24}, consensus_by_domain={"video_edit": 8},
                  repeat_by_domain={"video_edit": 10}, round_id="synthetic-round", seed=11)
    params.update(kwargs)
    return build_plan(m, **params)


def extend(m, p, **kwargs):
    params = dict(unique_by_domain={"video_edit": 32}, added_consensus_by_domain={"video_edit": 4},
                  repeat_by_domain={"video_edit": 12}, seed=12)
    params.update(kwargs)
    return extend_plan(m, p, **params)


def add_contestant(m, name="new-contestant", *, tasks=None):
    m["contestants"].append({"id": name, "active": True})
    for task in m["tasks"] if tasks is None else tasks:
        m["artifacts"].append({"id": f"{task['id']}-{name}", "revision": "new-v1",
                               "task_id": task["id"], "contestant_id": name,
                               "active": True, "votable": True, "delivered": True})
    m["snapshot_at"] = "synthetic-expanded-frame"


def test_pair_identity_is_canonical_and_revision_sensitive():
    identity = pair_identity("q", "a", "1", "b", "2")
    assert identity == pair_identity("q", "b", "2", "a", "1")
    assert identity != pair_identity("q", "a", "new", "b", "2")
    assert identity != pair_identity("other", "a", "1", "b", "2")
    assert pair_identity(1, 2, 3, 4, 5) == pair_identity("1", "2", "3", "4", "5")


def test_eligibility_is_deterministic_and_weights_are_per_domain():
    m = manifest(4, 2, ("video_edit", "interior_3d"))
    m["tasks"][0]["weight"] = 2
    before = deepcopy(m)
    rows = eligible_pairs(m)
    assert m == before and len(rows) == 24
    for domain in ("video_edit", "interior_3d"):
        assert sum(r["target_weight"] for r in rows if r["domain"] == domain) == pytest.approx(1)
        assert eligible_pairs(m, domain) == [r for r in rows if r["domain"] == domain]
    assert sum(r["target_weight"] for r in rows if r["task_id"] == "video_edit-q0") == pytest.approx(2 / 3)
    m["artifacts"].reverse()
    assert rows == eligible_pairs(m)


@pytest.mark.parametrize("change,expected", [
    ("inactive_task", 6), ("inactive_contestant", 6), ("inactive_artifact", 9),
    ("unvotable_artifact", 9), ("both_undelivered", 11),
])
def test_eligibility_filters_without_inventing_pairs(change, expected):
    m = manifest(4, 2)
    if change == "inactive_task":
        m["tasks"][0]["active"] = False
    elif change == "inactive_contestant":
        m["contestants"][0]["active"] = False
    elif change == "inactive_artifact":
        m["artifacts"][0]["active"] = False
    elif change == "unvotable_artifact":
        m["artifacts"][0]["votable"] = False
    else:
        for row in m["artifacts"][:2]:
            row["delivered"] = False
    assert len(eligible_pairs(m)) == expected


@pytest.mark.parametrize("collection", ["tasks", "contestants", "artifacts"])
def test_duplicate_ids_rejected_including_inactive_and_filtered_records(collection):
    m = manifest()
    m[collection].append(dict(m[collection][0], active=False))
    with pytest.raises(ValueError, match="duplicate"):
        eligible_pairs(m, domain="unrelated-domain")


def test_multiple_active_revisions_rejected_even_if_one_is_not_votable():
    m = manifest()
    m["artifacts"].append(dict(m["artifacts"][0], id="revision-two", revision="v2", votable=False))
    with pytest.raises(ValueError, match="multiple active"):
        eligible_pairs(m)
    m["artifacts"][-1]["active"] = False
    assert len(eligible_pairs(m)) == 60


@pytest.mark.parametrize("field,value", [
    ("task_id", "missing"), ("contestant_id", "missing"), ("domain", "wrong"), ("revision", None),
])
def test_manifest_references_and_revisions_are_validated(field, value):
    m = manifest()
    m["artifacts"][0][field] = value
    with pytest.raises(ValueError):
        eligible_pairs(m)


@pytest.mark.parametrize("weight", [0, -1, True, float("nan"), float("inf")])
def test_manifest_weights_must_be_positive_finite_numbers(weight):
    m = manifest()
    m["tasks"][0]["weight"] = weight
    with pytest.raises(ValueError, match="weight"):
        eligible_pairs(m)


def test_validate_normalizes_reversed_rows_and_defaults_without_mutation():
    m, p = manifest(), initial()
    for row in p["rows"]:
        for field in ("artifact", "revision", "contestant"):
            row[f"{field}_a"], row[f"{field}_b"] = row[f"{field}_b"], row[f"{field}_a"]
        for key in ("pair_id", "domain", "pool", "task_weight", "target_weight", "target_new_distinct"):
            row.pop(key)
    p.pop("plan_id")
    p["budget"] = {"total_votes": -123}
    p["metadata"]["nested"] = {"notes": ["original"]}
    before = deepcopy(p)
    normalized = validate_plan(m, p)
    assert p == before
    assert normalized["budget"] == {"ordinary_total": 40, "repeat_total": 10, "total_votes": 50}
    assert all(row["artifact_a"] < row["artifact_b"] for row in normalized["rows"])
    assert normalized["plan_id"].startswith("plan-")
    normalized["metadata"]["nested"]["notes"].append("changed")
    normalized["rows"][0]["artifact_a"] = "changed"
    assert p == before


@pytest.mark.parametrize("field", ["pair_id", "task_id", "domain", "artifact_a", "artifact_b",
                                    "revision_a", "revision_b", "contestant_a", "contestant_b"])
def test_validate_never_trusts_supplied_identity_fields(field):
    m, p = manifest(), initial()
    p["rows"][0][field] = "forged"
    before = deepcopy(p)
    with pytest.raises(ValueError):
        validate_plan(m, p)
    assert p == before


def test_validate_rejects_duplicate_pairs_in_opposite_orientation():
    m, p = manifest(), initial()
    duplicate = deepcopy(p["rows"][0])
    for field in ("artifact", "revision", "contestant"):
        duplicate[f"{field}_a"], duplicate[f"{field}_b"] = duplicate[f"{field}_b"], duplicate[f"{field}_a"]
    p["rows"].append(duplicate)
    with pytest.raises(ValueError, match="duplicate pair"):
        validate_plan(m, p)


@pytest.mark.parametrize("field", ["target_total_distinct", "target_new_distinct"])
@pytest.mark.parametrize("value", [-1, 1.0, True, "1", None])
def test_validate_targets_are_explicit_nonnegative_integers(field, value):
    m, p = manifest(), initial()
    p["rows"][0][field] = value
    with pytest.raises(ValueError, match="integer"):
        validate_plan(m, p)


def test_validate_rejects_no_target_and_conflicting_legacy_alias():
    m, p = manifest(), initial()
    p["rows"][0].update(target_total_distinct=0, target_new_distinct=0)
    with pytest.raises(ValueError, match="at least one"):
        validate_plan(m, p)
    p["rows"][0].update(target_total_distinct=1, n_distinct=2)
    with pytest.raises(ValueError, match="conflicts"):
        validate_plan(m, p)
    p["rows"][0].pop("target_total_distinct")
    p["rows"][0]["n_distinct"] = 1
    assert validate_plan(m, p)["rows"][0]["target_total_distinct"] == 1


@pytest.mark.parametrize("mode", ["adaptive", "unknown", None])
def test_only_fixed_mode_is_allowed(mode):
    m, p = manifest(), initial()
    p["mode"] = mode
    with pytest.raises(ValueError, match="fixed"):
        validate_plan(m, p)
    with pytest.raises(ValueError, match="fixed"):
        extend(m, p)


@pytest.mark.parametrize("role", ["adaptive", "repeat", "unknown", None])
def test_illegal_roles_are_rejected(role):
    m, p = manifest(), initial()
    p["rows"][0]["role"] = role
    with pytest.raises(ValueError, match="role"):
        validate_plan(m, p)


def test_control_is_a_legal_fixed_role_and_fresh_target_is_not_lost():
    m, p = manifest(), initial()
    row = next(r for r in p["rows"] if r["role"] == "coverage")
    row.update(role="control", pool="video_edit:control", target_new_distinct=2)
    normalized = validate_plan(m, p)
    assert normalized["budget"]["ordinary_total"] == 41


@pytest.mark.parametrize("field,value", [
    ("repeat_target_by_domain", {"video_edit": 1.5}),
    ("repeat_target_by_domain", {"missing-domain": 0}),
    ("repeat_target_by_domain", {"video_edit": -1}),
    ("repeat_target_by_domain", {"video_edit": True}),
    ("repeat_overlap_fraction", -.1), ("repeat_overlap_fraction", 1.1),
    ("repeat_overlap_fraction", float("nan")), ("repeat_overlap_fraction", True),
    ("min_repeat_gap", -1), ("min_repeat_judgments", 1.5),
    ("repeat_source_scope", "eligible_history"),
])
def test_repeat_policy_is_checked(field, value):
    m, p = manifest(), initial()
    p[field] = value
    with pytest.raises(ValueError):
        validate_plan(m, p)


def test_repeat_capacity_checked_separately_in_both_strata():
    m, p = manifest(), initial()
    p["repeat_target_by_domain"] = {"video_edit": 40}
    # Forty originals exist, but only sixteen are outside consensus.
    with pytest.raises(ValueError, match="repeat stratum"):
        validate_plan(m, p)
    p["repeat_overlap_fraction"] = 1
    p["repeat_target_by_domain"]["video_edit"] = 25
    with pytest.raises(ValueError, match="repeat stratum"):
        validate_plan(m, p)


def test_current_1071_repeat_rounding_is_exactly_536_and_535():
    m = manifest(40, 1)
    candidates = eligible_pairs(m)[:714]
    for index, row in enumerate(candidates):
        consensus = index < 179
        row.update(role="consensus" if consensus else "coverage",
                   target_total_distinct=3 if consensus else 1)
    p = {"round_id": "rounding", "rows": candidates,
         "repeat_target_by_domain": {"video_edit": 1071}, "repeat_overlap_fraction": .5}
    assert validate_plan(m, p)["budget"]["repeat_total"] == 1071
    # 178 consensus triples supply 534, below the exact overlap target of 536.
    p["rows"][178].update(role="coverage", target_total_distinct=1)
    with pytest.raises(ValueError, match="repeat stratum"):
        validate_plan(m, p)


def test_validation_ignores_diagnostics_and_does_not_create_capacity_limits():
    m, p = manifest(), initial()
    assert "reviewer_daily_cap" not in p and "reviewer_count" not in p and "lease" not in p
    p["reviewer_count"] = 1  # An annotation, not a limit on a three-reviewer row.
    p["diagnostics"] = {"deliberately": "not recomputed"}
    normalized = validate_plan(m, p)
    assert normalized["reviewer_count"] == 1
    assert "reviewer_daily_cap" not in normalized
    # Legacy plans can contain an explicit cap; the planner never uses it.
    p["reviewer_daily_cap"] = 0
    assert validate_plan(m, p)["rows"] == normalized["rows"]


def test_build_is_reproducible_stratified_connected_and_outcome_blind():
    m = manifest(domains=("video_edit", "interior_3d"))
    before = deepcopy(m)
    kwargs = dict(unique_by_domain={"video_edit": 24, "interior_3d": 24},
                  consensus_by_domain={"video_edit": 8, "interior_3d": 8},
                  repeat_by_domain={"video_edit": 10, "interior_3d": 10})
    p = initial(m, **kwargs)
    assert p == initial(m, **kwargs) and m == before
    assert p["budget"] == {"ordinary_total": 80, "repeat_total": 20, "total_votes": 100}
    assert p["metadata"]["fixed_outcome_blind"]
    assert len({r["pair_id"] for r in p["rows"]}) == 48
    triples = Counter(r["task_id"] for r in p["rows"] if r["role"] == "consensus")
    assert set(triples.values()) == {2}
    for row in p["rows"]:
        assert row["inclusion_probability"] is None and row["target_new_distinct"] == 0
        assert row["target_total_distinct"] == (3 if row["role"] == "consensus" else 1)
        if row["role"] == "consensus":
            assert row["consensus_inclusion_probability_given_coverage"] == pytest.approx(1 / 3)
    for report in p["graph_diagnostics"].values():
        assert len(report["components"]) == 1 and not report["bridges"]
    json.dumps(p, allow_nan=False)


@pytest.mark.parametrize("overrides", [
    {"unique_by_domain": {"video_edit": 23}},
    {"unique_by_domain": {"video_edit": 61}},
    {"unique_by_domain": {"video_edit": True}},
    {"consensus_by_domain": {"video_edit": 25}},
    {"consensus_by_domain": {"video_edit": 1.5}},
    {"repeat_by_domain": {"video_edit": 40}},
    {"repeat_by_domain": {"missing": 0}},
])
def test_build_rejects_invalid_or_infeasible_targets(overrides):
    with pytest.raises(ValueError):
        initial(**overrides)


def test_content_id_changes_with_policy_or_round_not_just_pair_selection():
    p = initial()
    assert p["plan_id"] != initial(round_id="different-round")["plan_id"]
    assert p["plan_id"] != initial(min_repeat_gap=901)["plan_id"]
    assert p["plan_id"] != initial(min_repeat_judgments=16)["plan_id"]


def test_extension_preserves_old_prefix_nested_data_inputs_and_pool_commitments():
    m, p = manifest(), initial()
    p["rows"][0]["provenance"] = {"notes": ["immutable"]}
    p["pool_quotas"] = {"video_edit:coverage": 20, "video_edit:consensus": 24}
    before_m, before_p = deepcopy(m), deepcopy(p)
    q = extend(m, p)
    assert m == before_m and p == before_p
    assert q["rows"][:len(p["rows"])] == p["rows"]
    assert q["budget"]["total_votes"] == p["budget"]["total_votes"] + 8 + 2 * 4 + 2
    assert q["pool_quotas"] == {"video_edit:coverage": 24, "video_edit:consensus": 36}
    assert q["plan_id"] != p["plan_id"]
    assert q["round_id"] == p["round_id"] and q["mode"] == "fixed"
    assert q == extend(m, p)
    assert "reviewer_daily_cap" not in q and "reviewer_count" not in q
    q["rows"][0]["provenance"]["notes"].append("changed")
    assert p == before_p


def test_extension_keeps_even_pre_normalization_row_prefix_exact():
    m, p = manifest(), initial()
    for row in p["rows"]:
        row.pop("pool")
        row.pop("target_new_distinct")
    q = extend(m, p)
    assert q["rows"][:len(p["rows"])] == p["rows"]
    assert len(validate_plan(m, q)["rows"]) == 32


def test_default_coverage_context_does_not_change_legacy_extension():
    m, p = manifest(), initial()
    assert extend(m, p) == extend(m, p, coverage_context=None)
    assert "coverage_context" not in extend(m, p)["metadata"]
    with pytest.raises(ValueError, match="coverage_context requires failure_policy"):
        extend(m, p, coverage_context={"rows": [], "rule_results": [], "sources": []})


def test_repeat_only_extension_does_not_change_a_single_old_row():
    m, p = manifest(), initial()
    q = extend(m, p, unique_by_domain={"video_edit": 24}, added_consensus_by_domain={})
    assert q["rows"] == p["rows"]
    assert q["budget"]["total_votes"] == p["budget"]["total_votes"] + 2
    assert q["plan_id"] != p["plan_id"]


@pytest.mark.parametrize("overrides", [
    {"unique_by_domain": {"video_edit": 23}},
    {"unique_by_domain": {}},
    {"repeat_by_domain": {"video_edit": 9}},
    {"repeat_by_domain": {}},
    {"added_consensus_by_domain": {"video_edit": -1}},
    {"added_consensus_by_domain": {"video_edit": 9}},
    {"added_consensus_by_domain": {"video_edit": True}},
])
def test_extension_cannot_shrink_commitments_or_relabel_old_rows(overrides):
    m, p = manifest(), initial()
    before = deepcopy(p)
    with pytest.raises(ValueError):
        extend(m, p, **overrides)
    assert p == before


def test_no_new_pairs_means_no_new_consensus_and_no_pool_reduction():
    m, p = manifest(), initial()
    with pytest.raises(ValueError, match="new consensus"):
        extend(m, p, unique_by_domain={"video_edit": 24}, added_consensus_by_domain={"video_edit": 1})
    p["pool_quotas"] = {"video_edit:consensus": 23}
    with pytest.raises(ValueError, match="pool quota"):
        extend(m, p)


def test_new_contestant_connects_every_new_artifact_and_preserves_old_design_weights():
    m, p = manifest(), initial()
    before = deepcopy(p)
    add_contestant(m)
    q = extend(m, p)
    assert p == before and q["rows"][:24] == p["rows"]
    current = {r["pair_id"]: r for r in eligible_pairs(m)}
    assert all(r["target_weight"] == current[r["pair_id"]]["target_weight"] for r in q["rows"][24:])
    assert any(r["target_weight"] != current[r["pair_id"]]["target_weight"] for r in p["rows"])
    assert q["metadata"]["incremental_frame"] != p["metadata"]["incremental_frame"]
    assert q["metadata"]["parent_frame"] == p["metadata"]["incremental_frame"]
    assert "latest eligible frame" in q["metadata"]["weight_policy"]
    assert "not claimed comparable" in q["metadata"]["weight_policy"]
    for report in graph_diagnostics(eligible_pairs(m), q["rows"]).values():
        assert len(report["nodes"]) == 7 and len(report["components"]) == 1 and not report["bridges"]


def test_new_artifact_for_an_existing_contestant_is_a_new_vertex():
    m = manifest()
    delayed = m["artifacts"].pop(0)
    p = initial(m, unique_by_domain={"video_edit": 23})
    m["artifacts"].append(dict(delayed, revision="delayed-v2"))
    q = extend(m, p, unique_by_domain={"video_edit": 25}, added_consensus_by_domain={})
    assert q["rows"][:23] == p["rows"]
    fresh = q["rows"][23:]
    assert all(delayed["id"] in (r["artifact_a"], r["artifact_b"]) for r in fresh)
    for row in fresh:
        side = "a" if row["artifact_a"] == delayed["id"] else "b"
        assert row[f"revision_{side}"] == "delayed-v2"


@pytest.mark.parametrize("budget", [24, 27, 28, 31])
def test_new_vertices_cannot_hide_in_a_zero_or_insufficient_addition_budget(budget):
    m, p = manifest(), initial()
    add_contestant(m)
    before = deepcopy(p)
    with pytest.raises(ValueError):
        extend(m, p, unique_by_domain={"video_edit": budget}, added_consensus_by_domain={})
    assert p == before


def test_new_task_requires_its_own_graph_budget():
    m, p = manifest(), initial()
    new_task = {"id": "new-task", "domain": "video_edit", "weight": 1}
    m["tasks"].append(new_task)
    for contestant in m["contestants"]:
        m["artifacts"].append({"id": f"new-{contestant['id']}", "revision": "v1",
                               "task_id": new_task["id"], "contestant_id": contestant["id"], "delivered": True})
    with pytest.raises(ValueError):
        extend(m, p, unique_by_domain={"video_edit": 24}, added_consensus_by_domain={})
    q = extend(m, p, unique_by_domain={"video_edit": 30})
    assert q["rows"][:24] == p["rows"] and len(q["graph_diagnostics"]) == 5


@pytest.mark.parametrize("change", ["revision", "retired", "unvotable", "inactive_task", "inactive_contestant"])
def test_old_pair_must_remain_legal_in_the_new_manifest(change):
    m, p = manifest(), initial()
    old = p["rows"][0]
    artifact = next(a for a in m["artifacts"] if a["id"] == old["artifact_a"])
    if change == "revision":
        artifact["revision"] = "v2"
    elif change == "retired":
        artifact["active"] = False
        m["artifacts"].append(dict(artifact, id="replacement", revision="v2", active=True))
    elif change == "unvotable":
        artifact["votable"] = False
    elif change == "inactive_task":
        next(t for t in m["tasks"] if t["id"] == old["task_id"])["active"] = False
    else:
        next(c for c in m["contestants"] if c["id"] == old["contestant_a"])["active"] = False
    with pytest.raises(ValueError):
        extend(m, p)


def test_changed_task_weights_only_apply_to_new_rows():
    m, p = manifest(), initial()
    m["tasks"][0]["weight"] = 2
    q = extend(m, p)
    assert q["rows"][:24] == p["rows"]
    changed = [r for r in q["rows"][24:] if r["task_id"] == m["tasks"][0]["id"]]
    assert changed and all(r["task_weight"] == 2 for r in changed)
    assert all(r["task_weight"] == 1 for r in q["rows"][:24])


def test_empty_and_two_vertex_plans_have_explicit_structural_behavior():
    m = manifest(2, 1)
    p = initial(m, unique_by_domain={"video_edit": 1}, consensus_by_domain={}, repeat_by_domain={})
    report = next(iter(p["graph_diagnostics"].values()))
    assert len(report["components"]) == 1 and len(report["bridges"]) == 1
    assert any("two vertices" in warning for warning in report["warnings"])
    empty = build_plan(manifest(0, 0), unique_by_domain={}, consensus_by_domain={},
                       repeat_by_domain={}, round_id="empty")
    assert empty["rows"] == [] and empty["budget"]["total_votes"] == 0
