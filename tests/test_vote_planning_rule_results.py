"""Explicit no-artifact policy tests using synthetic manifests only."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256

import pytest

from life_arena.vote_planning.graph import extend_pairs, graph_diagnostics
from life_arena.vote_planning.planning import eligible_pairs, pair_identity, validate_plan
from test_vote_planning_plans import add_contestant, extend, initial, manifest


def failed_manifest(n=6, questions=4, domains=("video_edit",), failed=("c0",)):
    result = manifest(n, questions, domains)
    for artifact in result["artifacts"]:
        if artifact["contestant_id"] in failed:
            artifact.update(delivered=False, model_failure={
                "reason": "verified model failure without an artifact",
                "evidence_id": sha256(artifact["id"].encode()).hexdigest(),
            })
    return result


def automatic(m=None, **kwargs):
    return initial(failed_manifest() if m is None else m, failure_policy="auto_no_artifact", **kwargs)


def test_explicit_policy_is_deterministic_and_retains_full_graph_sampling_prefix():
    m = failed_manifest()
    before = deepcopy(m)
    p = automatic(m)
    assert p == automatic(m) and m == before
    assert validate_plan(m, p) == p
    candidates = eligible_pairs(m)
    selected = extend_pairs(candidates, [], len(p["sampling_order"]), seed=11)
    assert p["sampling_order"] == [row["pair_id"] for row in selected]
    assert p["sampling_order"][:24] == [row["pair_id"] for row in extend_pairs(candidates, [], 24, seed=11)]
    assert len(p["rows"]) == 24
    assert len(p["rule_results"]) == len(p["sampling_order"]) - 24 > 0
    assert p["budget"] == {"ordinary_total": 40, "repeat_total": 10, "total_votes": 50}
    assert sum(row["role"] == "consensus" for row in p["rows"]) == 8
    assert all(row["target_new_distinct"] == row["target_total_distinct"] in (1, 3) for row in p["rows"])
    all_sampled = p["rows"] + p["rule_results"]
    assert p["graph_diagnostics"] == graph_diagnostics(candidates, all_sampled)
    assert all(len(report["components"]) == 1 and not report["bridges"]
               for report in p["graph_diagnostics"].values())
    # Failed vertices are disconnected in the human-only graph, which is allowed.
    assert all(len(report["components"]) == 2 for report in graph_diagnostics(candidates, p["rows"]).values())
    assert p["metadata"]["fixed_outcome_blind"] is False
    assert "delivery-conditioned" in p["metadata"]["sampling_caveat"]
    assert "do not enter scoring" in p["metadata"]["rule_result_scoring"]
    assert "not scoring connectivity" in p["metadata"]["graph_scope"]
    artifacts = {a["id"]: a for a in m["artifacts"]}
    for rule in p["rule_results"]:
        assert rule["rule_version"] == "model-no-artifact-v1"
        assert artifacts[rule["winner_run_id"]]["delivered"]
        assert not artifacts[rule["loser_run_id"]]["delivered"]
        assert rule["failure"] == artifacts[rule["loser_run_id"]]["model_failure"]
        assert not {"reviewer_id", "voter", "choice", "role", "target_total_distinct", "scoring_weight"} & rule.keys()
    p["rule_results"][0]["failure"]["reason"] = "changed snapshot"
    assert m == before


def test_legacy_and_default_none_never_reinterpret_single_empty_pairs():
    m = failed_manifest()
    p = initial(m)
    assert p == initial(m, failure_policy=None)
    assert "failure_policy" not in p and "rule_results" not in p and "sampling_order" not in p
    assert all(row["target_new_distinct"] == 0 for row in p["rows"])
    for artifact in m["artifacts"]:
        artifact.pop("model_failure", None)
    assert p == initial(m)
    q = extend(m, p)
    assert q["rows"][:len(p["rows"])] == p["rows"]
    assert "failure_policy" not in q and "rule_results" not in q


@pytest.mark.parametrize("policy", ["unknown", "", False, 1, {}])
def test_unknown_failure_policy_rejected_at_every_entry(policy):
    with pytest.raises(ValueError, match="failure_policy"):
        initial(failure_policy=policy)
    p = initial()
    p["failure_policy"] = policy
    with pytest.raises(ValueError, match="failure_policy"):
        validate_plan(manifest(), p)
    with pytest.raises(ValueError, match="failure_policy"):
        extend(manifest(), p)


@pytest.mark.parametrize("evidence", [None, {}, {"reason": "failed"}, {"evidence_id": "hash"},
                                      {"reason": " ", "evidence_id": "hash"},
                                      {"reason": "failed", "evidence_id": ""},
                                      {"reason": "failed", "evidence_id": 123}])
def test_single_empty_without_complete_evidence_requires_verification(evidence):
    m = failed_manifest()
    for artifact in m["artifacts"]:
        if not artifact["delivered"]:
            artifact["model_failure"] = evidence
    with pytest.raises(ValueError, match="pending verification"):
        automatic(m)


def test_double_empty_pairs_stay_excluded_and_do_not_become_rule_results():
    m = failed_manifest(n=8, failed=("c0", "c1"))
    p = automatic(m, unique_by_domain={"video_edit": 32})
    artifacts = {a["id"]: a for a in m["artifacts"]}
    for row in [*eligible_pairs(m), *p["rule_results"]]:
        assert any(artifacts[row[f"artifact_{side}"]]["delivered"] for side in ("a", "b"))
    assert len(eligible_pairs(m)) == 4 * (28 - 1)
    empty = failed_manifest(n=2, questions=1, failed=("c0", "c1"))
    assert eligible_pairs(empty) == []
    p = automatic(empty, unique_by_domain={"video_edit": 0}, consensus_by_domain={}, repeat_by_domain={})
    assert p["rows"] == p["rule_results"] == p["sampling_order"] == []
    assert validate_plan(empty, p) == p


def test_delivered_glb_or_failed_with_artifact_remains_human():
    m = failed_manifest()
    for artifact in m["artifacts"]:
        if not artifact["delivered"]:
            artifact.update(delivered=True, status="failed", glb_only=True)
    p = automatic(m)
    assert len(p["rows"]) == 24 and p["rule_results"] == []
    assert p["sampling_order"] == [row["pair_id"] for row in initial(m)["rows"]]


def test_only_sampled_pairs_have_automatic_results():
    m = failed_manifest(n=8)
    p = automatic(m, unique_by_domain={"video_edit": 32})
    single_empty = {r["pair_id"] for r in eligible_pairs(m) if "c0" in (r["contestant_a"], r["contestant_b"])}
    rules = {r["pair_id"] for r in p["rule_results"]}
    assert rules == single_empty & set(p["sampling_order"])
    assert 0 < len(rules) < len(single_empty)


def test_insufficient_human_capacity_fails_without_lowering_quota():
    m = failed_manifest()
    assert len(eligible_pairs(m)) == 60  # Only forty are human-eligible.
    with pytest.raises(ValueError, match="human pair capacity.*41.*40"):
        automatic(m, unique_by_domain={"video_edit": 41})
    p = automatic(m)
    with pytest.raises(ValueError, match="human pair capacity"):
        extend(m, p, unique_by_domain={"video_edit": 41})
    one_empty = failed_manifest(n=2, questions=1)
    with pytest.raises(ValueError, match="human pair capacity"):
        automatic(one_empty, unique_by_domain={"video_edit": 1}, consensus_by_domain={}, repeat_by_domain={})


def test_full_human_capacity_terminates_and_keeps_all_sampled_edges():
    m = failed_manifest()
    p = automatic(m, unique_by_domain={"video_edit": 40})
    assert len(p["rows"]) == 40
    assert len(p["sampling_order"]) == 40 + len(p["rule_results"]) <= len(eligible_pairs(m))
    expected = extend_pairs(eligible_pairs(m), [], len(p["sampling_order"]), seed=11)
    assert p["sampling_order"] == [row["pair_id"] for row in expected]


def test_multidomain_quotas_order_and_extension_are_separate():
    domains = ("video_edit", "interior_3d")
    m = failed_manifest(domains=domains)
    p = automatic(m, unique_by_domain=dict.fromkeys(domains, 24), consensus_by_domain=dict.fromkeys(domains, 8),
                  repeat_by_domain=dict.fromkeys(domains, 10))
    q = extend(m, p, unique_by_domain=dict.fromkeys(domains, 32),
               added_consensus_by_domain=dict.fromkeys(domains, 4), repeat_by_domain=dict.fromkeys(domains, 12))
    assert q["rows"][:len(p["rows"])] == p["rows"]
    assert q["rule_results"][:len(p["rule_results"])] == p["rule_results"]
    assert q["sampling_order"][:len(p["sampling_order"])] == p["sampling_order"]
    assert Counter(row["domain"] for row in q["rows"]) == dict.fromkeys(domains, 32)
    assert q["budget"]["total_votes"] == 2 * (32 + 2 * 12 + 12)
    assert validate_plan(m, q) == q


def test_extension_retains_all_prefixes_and_never_reselects_automatic_pairs():
    m = failed_manifest()
    p = automatic(m)
    before = deepcopy((m, p))
    q = extend(m, p)
    assert (m, p) == before and q == extend(m, p)
    for key in ("rows", "rule_results", "sampling_order"):
        assert q[key][:len(p[key])] == p[key]
    assert q["plan_id"] != p["plan_id"]
    assert len(q["sampling_order"]) == len(set(q["sampling_order"]))
    assert {row["pair_id"] for row in q["rows"]}.isdisjoint(row["pair_id"] for row in q["rule_results"])
    assert q["budget"] == {"ordinary_total": 56, "repeat_total": 12, "total_votes": 68}
    assert all(row["target_new_distinct"] == row["target_total_distinct"] for row in q["rows"][24:])
    assert validate_plan(m, q) == q
    repeat_only = extend(m, p, unique_by_domain={"video_edit": 24}, added_consensus_by_domain={})
    for key in ("rows", "rule_results", "sampling_order"):
        assert repeat_only[key] == p[key]
    with pytest.raises(ValueError, match="new consensus"):
        extend(m, p, unique_by_domain={"video_edit": 24}, added_consensus_by_domain={"video_edit": 1})


def test_expanded_frame_preserves_rule_weights_and_evidence_as_historical_records():
    m = failed_manifest()
    p = automatic(m)
    add_contestant(m)
    m["tasks"][0]["weight"] = 2
    q = extend(m, p, unique_by_domain={"video_edit": 36})
    assert q["rule_results"][:len(p["rule_results"])] == p["rule_results"]
    assert q["rows"][:len(p["rows"])] == p["rows"]
    assert validate_plan(m, q) == q
    assert all(len(report["nodes"]) == 7 and len(report["components"]) == 1
               for report in q["graph_diagnostics"].values())


@pytest.mark.parametrize("field", ["pair_id", "task_id", "domain", "artifact_a", "artifact_b", "revision_a",
                                    "revision_b", "contestant_a", "contestant_b", "winner_run_id", "loser_run_id",
                                    "rule_version", "selection_seed", "sampling_index"])
def test_rule_identity_and_provenance_tampering_is_rejected_without_relying_on_id(field):
    m = failed_manifest()
    p = automatic(m)
    p.pop("plan_id")
    p["rule_results"][0][field] = "forged"
    with pytest.raises(ValueError):
        validate_plan(m, p)


@pytest.mark.parametrize("field", ["reason", "evidence_id"])
def test_rule_evidence_must_match_manifest_and_changed_evidence_changes_id(field):
    m = failed_manifest()
    p = automatic(m)
    bad = deepcopy(p)
    bad.pop("plan_id")
    bad["rule_results"][0]["failure"][field] = "different"
    with pytest.raises(ValueError, match="evidence"):
        validate_plan(m, bad)
    loser = p["rule_results"][0]["loser_run_id"]
    next(a for a in m["artifacts"] if a["id"] == loser)["model_failure"][field] = sha256(b"changed").hexdigest()
    with pytest.raises(ValueError, match="evidence"):
        validate_plan(m, p)
    assert automatic(m)["plan_id"] != p["plan_id"]


@pytest.mark.parametrize("field", ["voter", "reviewer_id", "choice", "target_total_distinct", "scoring_weight"])
def test_rule_results_cannot_contain_human_vote_or_scoring_fields(field):
    m = failed_manifest()
    p = automatic(m)
    p.pop("plan_id")
    p["rule_results"][0][field] = 1
    with pytest.raises(ValueError, match="no vote fields"):
        validate_plan(m, p)


@pytest.mark.parametrize("tamper", ["duplicate_rule", "overlap", "reversed_order", "missing_order",
                                     "duplicate_order", "reversed_rules", "budget", "fresh", "pool", "unique", "consensus"])
def test_policy_checks_disjoint_sets_order_and_actual_human_budget(tamper):
    m = failed_manifest()
    p = automatic(m)
    p.pop("plan_id")
    if tamper == "duplicate_rule":
        p["rule_results"].append(deepcopy(p["rule_results"][0]))
    elif tamper == "overlap":
        p["rows"].append(deepcopy(p["rule_results"][0]))
    elif tamper == "reversed_order":
        p["sampling_order"].reverse()
    elif tamper == "missing_order":
        p["sampling_order"].pop()
    elif tamper == "duplicate_order":
        p["sampling_order"].append(p["sampling_order"][0])
    elif tamper == "reversed_rules":
        p["rule_results"].reverse()
    elif tamper == "budget":
        p["budget"]["total_votes"] += 1
    elif tamper == "fresh":
        p["rows"][0]["target_new_distinct"] = 0
    elif tamper == "pool":
        p["rows"][0].pop("pool")
    elif tamper == "unique":
        p["unique_by_domain"]["video_edit"] -= 1
    else:
        p["consensus_by_domain"]["video_edit"] -= 1
    with pytest.raises(ValueError):
        validate_plan(m, p)


def test_rule_winner_cannot_be_reversed_or_delivered_status_changed():
    m = failed_manifest()
    p = automatic(m)
    bad = deepcopy(p)
    bad.pop("plan_id")
    row = bad["rule_results"][0]
    row["winner_run_id"], row["loser_run_id"] = row["loser_run_id"], row["winner_run_id"]
    with pytest.raises(ValueError, match="winner/loser"):
        validate_plan(m, bad)
    loser = p["rule_results"][0]["loser_run_id"]
    next(a for a in m["artifacts"] if a["id"] == loser)["delivered"] = True
    with pytest.raises(ValueError, match="rule result"):
        validate_plan(m, p)


@pytest.mark.parametrize("seed", [0, 11, 99])
def test_automatic_edges_can_complete_triangle_with_one_human_pair(seed):
    m = failed_manifest(n=3, questions=1)
    p = automatic(m, unique_by_domain={"video_edit": 1}, consensus_by_domain={}, repeat_by_domain={}, seed=seed)
    assert len(p["rows"]) == 1 and len(p["rule_results"]) == 2
    assert p["budget"] == {"ordinary_total": 1, "repeat_total": 0, "total_votes": 1}
    assert p["sampling_order"] == [r["pair_id"] for r in extend_pairs(eligible_pairs(m), [], 3, seed=seed)]
    assert validate_plan(m, p) == p
    assert all(len(report["components"]) == 1 and not report["bridges"]
               for report in p["graph_diagnostics"].values())
    with pytest.raises(ValueError, match="skeleton lower bound"):
        initial(m, unique_by_domain={"video_edit": 1}, consensus_by_domain={}, repeat_by_domain={}, seed=seed)
    with pytest.raises(ValueError, match="skeleton lower bound"):
        extend_pairs(eligible_pairs(m), [], 1, seed=seed)


def test_failed_vertex_extension_repairs_only_automatic_edges_at_unchanged_human_target():
    from life_arena.vote_planning.assignments import make_assignments

    m = failed_manifest(n=3, questions=1)
    p = automatic(m, unique_by_domain={"video_edit": 1}, consensus_by_domain={}, repeat_by_domain={})
    params = dict(unique_by_domain={"video_edit": 1}, added_consensus_by_domain={}, repeat_by_domain={})
    unchanged = extend(m, p, **params)
    for key in ("rows", "rule_results", "sampling_order"):
        assert unchanged[key] == p[key]
    first = make_assignments(p, ["r0"])
    add_contestant(m, "new-failed")
    m["artifacts"][-1].update(delivered=False, model_failure={
        "reason": "verified failure of the new contestant", "evidence_id": sha256(b"new-failed").hexdigest()})
    q = extend(m, p, **params)
    assert q["rows"] == p["rows"]
    assert q["rule_results"][:2] == p["rule_results"] and len(q["rule_results"]) == 4
    assert q["sampling_order"][:3] == p["sampling_order"] and len(q["sampling_order"]) == 5
    assert q["budget"] == p["budget"]
    assert validate_plan(m, q) == q
    assert all(len(report["components"]) == 1 and not report["bridges"]
               for report in q["graph_diagnostics"].values())
    assignments = make_assignments(q, ["r0"], existing_assignments=first["assignments"])
    assert assignments["assignments"] == first["assignments"]
    assert not assignments["new_assignments"] and not assignments["shortages"]
    # The default graph API must still return a zero-addition prefix unchanged.
    by_id = {r["pair_id"]: r for r in [*p["rows"], *p["rule_results"]]}
    prefix = [by_id[pair] for pair in p["sampling_order"]]
    assert extend_pairs(eligible_pairs(m), prefix, len(prefix)) == prefix
    assert any(len(report["components"]) > 1 for report in graph_diagnostics(eligible_pairs(m), prefix).values())
    repeated = extend(m, q, **params)
    for key in ("rows", "rule_results", "sampling_order"):
        assert repeated[key] == q[key]


def test_skeleton_with_too_many_human_pairs_is_rejected_without_truncation():
    with pytest.raises(ValueError, match="skeleton requires .*human pairs, exceeding target 1"):
        automatic(failed_manifest(n=4, questions=1), unique_by_domain={"video_edit": 1},
                  consensus_by_domain={}, repeat_by_domain={})


def test_no_progress_sampling_reports_human_shortage(monkeypatch):
    monkeypatch.setattr("life_arena.vote_planning.planning.extend_pairs",
                        lambda available, existing, desired, **kwargs: deepcopy(existing))
    with pytest.raises(ValueError, match="no progress; missing 1 human pairs"):
        automatic(failed_manifest(n=3, questions=1), unique_by_domain={"video_edit": 1},
                  consensus_by_domain={}, repeat_by_domain={})


@pytest.mark.parametrize("remove_policy", [True, False])
def test_removing_policy_cannot_bypass_rule_validation_or_content_id(remove_policy):
    m = failed_manifest()
    p = automatic(m)
    if remove_policy:
        p.pop("failure_policy")
    else:
        p["failure_policy"] = None
    row = p["rule_results"][0]
    row["winner_run_id"], row["loser_run_id"] = row["loser_run_id"], row["winner_run_id"]
    for call in (validate_plan, extend):
        with pytest.raises(ValueError, match="require failure_policy"):
            call(m, p)
    legacy = initial(m)
    legacy["failure_policy"] = None
    assert validate_plan(m, legacy)["rows"] == legacy["rows"]


@pytest.mark.parametrize("field", ["rule_results", "sampling_order", "unique_by_domain", "consensus_by_domain",
                                    "sampling_index"])
def test_new_policy_fields_require_an_explicit_policy_even_when_empty(field):
    m = manifest()
    p = initial(m)
    if field == "sampling_index":
        p["rows"][0][field] = 0
    else:
        p[field] = {} if field.endswith("by_domain") else []
    with pytest.raises(ValueError, match="require failure_policy"):
        validate_plan(m, p)


def test_content_id_is_verified_and_recomputed_only_when_absent():
    m = failed_manifest()
    p = automatic(m)
    p["plan_id"] = "plan-forged"
    with pytest.raises(ValueError, match="plan_id"):
        validate_plan(m, p)
    p = automatic(m)
    p["rule_results"][0]["selection_reason"] = "changed sampling provenance"
    with pytest.raises(ValueError, match="plan_id"):
        validate_plan(m, p)
    old_id = p.pop("plan_id")
    assert validate_plan(m, p)["plan_id"] != old_id


def _cross_round_fixture():
    m = failed_manifest(n=8, questions=2)
    params = dict(unique_by_domain={"video_edit": 16}, consensus_by_domain={"video_edit": 4},
                  repeat_by_domain={"video_edit": 4})
    parent = automatic(m, round_id="parent-round", **params)
    other = automatic(m, round_id="other-round", seed=29, **params)
    context = {"rows": other["rows"], "rule_results": other["rule_results"],
               "sources": [{"round_id": other["round_id"], "version": 1, "plan_id": other["plan_id"]}]}
    return m, parent, context


def test_cross_round_context_extends_only_current_round_and_preserves_every_prefix():
    m, p, context = _cross_round_fixture()
    external_human = {r["pair_id"] for r in context["rows"]} - set(p["sampling_order"])
    external_auto = {r["pair_id"] for r in context["rule_results"]} - set(p["sampling_order"])
    assert external_human and external_auto
    before = deepcopy((m, p, context))
    target = 42 - len(external_human)
    q = extend(m, p, unique_by_domain={"video_edit": target}, added_consensus_by_domain={"video_edit": 2},
               repeat_by_domain={"video_edit": 6}, coverage_context=context)
    assert (m, p, context) == before
    for key in ("rows", "rule_results", "sampling_order"):
        assert q[key][:len(p[key])] == p[key]
    assert len(q["rows"]) == target
    assert len(q["rows"]) - len(p["rows"]) == 42 - len(external_human) - 16
    assert set(q["sampling_order"]).isdisjoint(external_human | external_auto)
    assert len({r["pair_id"] for r in q["rows"]} | external_human) == 42
    assert q["unique_by_domain"] == {"video_edit": target}
    assert q["budget"] == {"ordinary_total": target + 12, "repeat_total": 6, "total_votes": target + 18}
    assert q["round_id"] == p["round_id"]
    assert q["metadata"]["parent_plan_id"] == p["plan_id"]
    assert q["metadata"]["rule_result_scoring"] == p["metadata"]["rule_result_scoring"]
    info = q["metadata"]["coverage_context"]
    assert info["sources"] == context["sources"]
    assert info["external_human_by_domain"] == {"video_edit": len(external_human)}
    assert info["external_auto_by_domain"] == {"video_edit": len(external_auto)}
    assert info["ignored_pairs"] == 0 and len(info["pair_digest"]) == 64
    for row in q["rows"] + q["rule_results"]:
        assert q["sampling_order"][row["sampling_index"]] == row["pair_id"]
    assert validate_plan(m, q) == q
    combined = {r["pair_id"]: r for r in q["rows"] + q["rule_results"] + context["rows"] + context["rule_results"]}
    assert q["graph_diagnostics"] == graph_diagnostics(eligible_pairs(m), combined.values())
    bad = deepcopy(q)
    bad["metadata"]["coverage_context"]["pair_digest"] = "forged"
    with pytest.raises(ValueError, match="plan_id"):
        validate_plan(m, bad)


def test_context_duplicates_parent_rows_and_input_order_do_not_change_the_extension():
    m, p, context = _cross_round_fixture()
    context["sources"].append({"round_id": p["round_id"], "version": 1, "plan_id": p["plan_id"]})
    external = len({r["pair_id"] for r in context["rows"]} - set(p["sampling_order"]))
    params = dict(unique_by_domain={"video_edit": 42 - external},
                  added_consensus_by_domain={}, repeat_by_domain={"video_edit": 4})
    expected = extend(m, p, coverage_context=context, **params)
    duplicate = deepcopy(context)
    for key in ("rows", "rule_results"):
        duplicate[key] = list(reversed(duplicate[key] + deepcopy(context[key]) + deepcopy(p[key])))
    duplicate["sources"] = list(reversed(duplicate["sources"] * 2))
    # Roles, weights and sampling provenance are historical records, not targets
    # or tie-breakers for the new round's structural context.
    duplicate["rows"][0].update(role="coverage", target_total_distinct=1, target_new_distinct=1,
                                task_weight=99, selection_seed=999)
    assert extend(m, p, coverage_context=duplicate, **params) == expected


def test_multidomain_context_uses_current_round_sampling_offsets_and_quotas():
    domains = ("video_edit", "interior_3d")
    m = failed_manifest(n=8, questions=2, domains=domains)
    params = dict(unique_by_domain=dict.fromkeys(domains, 16), consensus_by_domain=dict.fromkeys(domains, 4),
                  repeat_by_domain=dict.fromkeys(domains, 4))
    p = automatic(m, **params)
    other = automatic(m, round_id="other-round", seed=29, **params)
    context = {"rows": other["rows"], "rule_results": other["rule_results"],
               "sources": [{"round_id": "other-round", "version": 1, "plan_id": other["plan_id"]}]}
    external = Counter(r["domain"] for r in context["rows"] if r["pair_id"] not in p["sampling_order"])
    targets = {domain: 42 - external[domain] for domain in domains}
    q = extend(m, p, unique_by_domain=targets, added_consensus_by_domain=dict.fromkeys(domains, 2),
               repeat_by_domain=dict.fromkeys(domains, 6), coverage_context=context)
    assert Counter(r["domain"] for r in q["rows"]) == targets
    for key in ("rows", "rule_results", "sampling_order"):
        assert q[key][:len(p[key])] == p[key]
    assert q["budget"]["total_votes"] == sum(targets.values()) + 36
    assert q["metadata"]["coverage_context"]["external_human_by_domain"] == external
    assert validate_plan(m, q) == q


def test_external_human_pairs_reduce_current_round_capacity_without_lowering_target():
    m, p, context = _cross_round_fixture()
    external = len({r["pair_id"] for r in context["rows"]} - set(p["sampling_order"]))
    with pytest.raises(ValueError, match="human pair capacity: requested 43, available 42"):
        extend(m, p, unique_by_domain={"video_edit": 43 - external},
               added_consensus_by_domain={}, repeat_by_domain={"video_edit": 4}, coverage_context=context)


@pytest.mark.parametrize("field", ["pair_id", "task_id", "domain", "artifact_a", "artifact_b",
                                     "revision_a", "revision_b", "contestant_a", "contestant_b"])
def test_context_forged_identity_is_not_silently_treated_as_retired(field):
    m, p, context = _cross_round_fixture()
    context["rows"][0][field] = "forged"
    with pytest.raises(ValueError, match="coverage context.*identity"):
        extend(m, p, coverage_context=context)


@pytest.mark.parametrize("field", ["task_id", "revision_a", "revision_b"])
def test_context_rehashed_identity_cannot_hide_still_eligible_endpoints(field):
    m, p, context = _cross_round_fixture()
    row = context["rows"][0]
    row[field] = "forged"
    row["pair_id"] = pair_identity(row["task_id"], row["artifact_a"], row["revision_a"],
                                   row["artifact_b"], row["revision_b"])
    with pytest.raises(ValueError, match="coverage context.*manifest identity"):
        extend(m, p, coverage_context=context)


def test_rehashed_cross_task_context_is_invalid_not_obsolete():
    m, p, context = _cross_round_fixture()
    row = context["rows"][0]
    other_task = next(a for a in m["artifacts"] if a["task_id"] != row["task_id"])
    row.update(artifact_b=other_task["id"], revision_b=other_task["revision"],
               contestant_b=other_task["contestant_id"])
    row["pair_id"] = pair_identity(row["task_id"], row["artifact_a"], row["revision_a"],
                                   row["artifact_b"], row["revision_b"])
    with pytest.raises(ValueError, match="coverage context.*manifest identity"):
        extend(m, p, coverage_context=context)


@pytest.mark.parametrize("change", ["human_as_auto", "auto_as_human", "evidence", "winner", "rule_version",
                                      "parent_as_auto"])
def test_context_classification_and_rule_evidence_conflicts_are_rejected(change):
    m, p, context = _cross_round_fixture()
    if change == "human_as_auto":
        context["rule_results"].append(deepcopy(context["rows"][0]))
    elif change == "parent_as_auto":
        context["rule_results"].append(deepcopy(p["rows"][0]))
    elif change == "auto_as_human":
        context["rows"].append(deepcopy(context["rule_results"][0]))
    elif change == "evidence":
        context["rule_results"][0]["failure"]["evidence_id"] = "forged"
    elif change == "winner":
        row = context["rule_results"][0]
        row["winner_run_id"], row["loser_run_id"] = row["loser_run_id"], row["winner_run_id"]
    else:
        context["rule_results"][0]["rule_version"] = "forged"
    with pytest.raises(ValueError, match="coverage context.*(classification|evidence)"):
        extend(m, p, coverage_context=context)


def test_legacy_single_empty_human_context_is_rejected_before_building_a_rule_result():
    m, p, _ = _cross_round_fixture()
    legacy = initial(m, unique_by_domain={"video_edit": 16}, consensus_by_domain={"video_edit": 4},
                     repeat_by_domain={"video_edit": 4}, round_id="legacy-round")
    artifacts = {row["id"]: row for row in m["artifacts"]}
    single_empty = next(row for row in legacy["rows"]
                        if not all(artifacts[row[f"artifact_{side}"]]["delivered"] for side in ("a", "b")))
    assert "sampling_index" not in single_empty
    context = {"rows": [single_empty], "rule_results": [],
               "sources": [{"round_id": legacy["round_id"], "version": 1, "plan_id": legacy["plan_id"]}]}
    with pytest.raises(ValueError, match="coverage context human/automatic classification"):
        extend(m, p, coverage_context=context)


@pytest.mark.parametrize("retirement", ["inactive", "unvotable", "missing"])
def test_obsolete_context_pairs_are_ignored_without_validating_an_old_plan(retirement):
    m = failed_manifest()
    add_contestant(m, "retired-contestant")
    other = automatic(m, unique_by_domain={"video_edit": 28}, round_id="old-round")
    context = {"rows": other["rows"], "rule_results": other["rule_results"],
               "sources": [{"round_id": "old-round", "version": 1, "plan_id": other["plan_id"]}]}
    retired = {r["id"] for r in m["artifacts"] if r["contestant_id"] == "retired-contestant"}
    if retirement == "missing":
        m["artifacts"] = [r for r in m["artifacts"] if r["id"] not in retired]
    else:
        for row in m["artifacts"]:
            if row["id"] in retired:
                row["active" if retirement == "inactive" else "votable"] = False
    p = automatic(m)
    eligible = {r["pair_id"] for r in eligible_pairs(m)}
    all_context = context["rows"] + context["rule_results"]
    ignored = {r["pair_id"] for r in all_context} - eligible
    external = {r["pair_id"] for r in context["rows"]} & eligible - set(p["sampling_order"])
    assert ignored
    params = dict(unique_by_domain={"video_edit": 40 - len(external)},
                  added_consensus_by_domain={}, repeat_by_domain={"video_edit": 10})
    before = deepcopy((m, p, context))
    q = extend(m, p, coverage_context=context, **params)
    assert (m, p, context) == before
    assert q["metadata"]["coverage_context"]["ignored_pairs"] == len(ignored)
    assert set(q["sampling_order"]).isdisjoint(ignored | external)
    assert validate_plan(m, q) == q
    obsolete = next(r for r in context["rows"] if r["pair_id"] in ignored)
    conflicting = deepcopy(context)
    conflicting["rule_results"].append(deepcopy(obsolete))
    with pytest.raises(ValueError, match="coverage context.*classification"):
        extend(m, p, coverage_context=conflicting, **params)
    obsolete["pair_id"] = "forged-retired-pair"
    with pytest.raises(ValueError, match="coverage context pair_id"):
        extend(m, p, coverage_context=context, **params)


def test_no_context_preserves_automatic_extension_and_empty_context_only_adds_metadata():
    m = failed_manifest()
    p = automatic(m)
    expected = extend(m, p)
    assert expected == extend(m, p, coverage_context=None)
    assert "coverage_context" not in expected["metadata"]
    empty = extend(m, p, coverage_context={"rows": [], "rule_results": [], "sources": []})
    for key in ("rows", "rule_results", "sampling_order", "budget", "graph_diagnostics"):
        assert empty[key] == expected[key]
    assert validate_plan(m, empty) == empty


@pytest.mark.parametrize("bad_context", [{}, [], {"rows": [], "rule_results": []}])
def test_context_shape_is_explicit(bad_context):
    m, p, _ = _cross_round_fixture()
    with pytest.raises(ValueError, match="coverage_context requires"):
        extend(m, p, coverage_context=bad_context)


def test_conflicting_context_source_versions_are_rejected():
    m, p, context = _cross_round_fixture()
    context["sources"].append({**context["sources"][0], "plan_id": "different-plan"})
    with pytest.raises(ValueError, match="conflicting version"):
        extend(m, p, coverage_context=context)
