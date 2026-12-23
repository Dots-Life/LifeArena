from collections import Counter, defaultdict
from copy import deepcopy

import pytest

from life_arena.vote_planning.assignments import make_assignments


def plan(count=40, repeats=12, gap=2):
    rows = []
    for i in range(count):
        domain = "video_edit" if i % 2 else "interior_3d"
        triple = i % 4 < 2
        rows.append({"pair_id": f"pair-{i}", "task_id": f"task-{i}", "domain": domain,
                     "artifact_a": f"a-{i}", "artifact_b": f"b-{i}",
                     "revision_a": "1", "revision_b": "1",
                     "role": "consensus" if triple else "coverage", "pool": domain,
                     "target_total_distinct": 3 if triple else 1, "target_new_distinct": 0})
    return {"round_id": "round", "plan_id": "plan", "mode": "fixed", "rows": rows,
            "repeat_target_by_domain": {"video_edit": repeats, "interior_3d": repeats},
            "repeat_overlap_fraction": .5, "repeat_source_scope": "current_round",
            "min_repeat_gap": 900, "min_repeat_judgments": gap}


def vote(row, reviewer="r0", **fields):
    return {"id": "vote", "reviewer_id": reviewer, "task_id": row["task_id"],
            "artifact_a": row["artifact_a"], "artifact_b": row["artifact_b"],
            "choice": "a", "repeat_of": None, "completed_at": 100, **fields}


def assert_lists(result, expected):
    assert not result["shortages"]
    assignments = result["assignments"]
    assert len({a["assignment_id"] for a in assignments}) == len(assignments)
    sources = {a["assignment_id"]: a for a in assignments}
    by_reviewer = defaultdict(list)
    for a in assignments:
        by_reviewer[a["reviewer_id"]].append(a)
        assert a["shown_left"] in {a["artifact_a"], a["artifact_b"]}
        if a["kind"] == "repeat":
            source = sources[a["repeat_source_assignment_id"]]
            assert source["kind"] == "first"
            assert source["reviewer_id"] == a["reviewer_id"] and source["pair_id"] == a["pair_id"]
            assert source["sequence_no"] < a["sequence_no"]
    for personal in by_reviewer.values():
        personal.sort(key=lambda a: a["sequence_no"])
        assert [a["sequence_no"] for a in personal] == list(range(1, len(personal) + 1))
        for a in personal:
            if a["kind"] == "repeat":
                start = sources[a["repeat_source_assignment_id"]]["sequence_no"]
                middle = {b["pair_id"] for b in personal if start < b["sequence_no"] < a["sequence_no"] and b["kind"] == "first"}
                assert len(middle) >= a["min_intervening_firsts"]
    firsts = Counter(a["pair_id"] for a in assignments if a["kind"] == "first")
    assert firsts == Counter({r["pair_id"]: r["target_total_distinct"] for r in expected["rows"]})
    counts = Counter((a["domain"], a["repeat_stratum"]) for a in assignments if a["kind"] == "repeat")
    for d, n in expected["repeat_target_by_domain"].items():
        overlap = round(n * expected["repeat_overlap_fraction"])
        assert counts[d, "overlap"] == overlap and counts[d, "nonoverlap"] == n - overlap


def test_coverage_repair_only_fills_named_missing_pairs_without_quality_topups():
    p = plan(count=8, repeats=0)
    old = make_assignments(p, ['r0', 'r1', 'r2', 'r3'])['assignments']
    retained = [row for row in old if row['pair_id'] not in {'pair-0', 'pair-2', 'pair-3'}]
    p['plan_id'] = 'repair-plan'
    p['metadata'] = {'update_kind': 'coverage_repair',
                     'coverage_repair_pair_ids': ['pair-0', 'pair-2'],
                     'repeat_increment_by_domain': {'video_edit': {'overlap': 0, 'nonoverlap': 0},
                                                    'interior_3d': {'overlap': 0, 'nonoverlap': 0}}}
    result = make_assignments(p, ['r0', 'r1', 'r2', 'r3'], existing_assignments=retained,
                              assignment_history=old)
    assert not result['shortages']
    assert Counter(row['pair_id'] for row in result['new_assignments']) == {'pair-0': 1, 'pair-2': 1}
    assert all(row['kind'] == 'first' for row in result['new_assignments'])
    assert not {row['assignment_id'] for row in result['new_assignments']} & {row['assignment_id'] for row in old}
    assert result['assignments'][:len(retained)] == retained
    replay = make_assignments(p, ['r0', 'r1', 'r2', 'r3'], existing_assignments=result['assignments'], assignment_history=old)
    assert replay['new_assignments'] == []
    credited = make_assignments(p, ['r0', 'r1', 'r2', 'r3'], existing_assignments=retained,
                               assignment_history=old, prior_votes=[vote(p['rows'][0], reviewer='outside')])
    assert [row['pair_id'] for row in credited['new_assignments']] == ['pair-2']


def test_personal_lists_are_balanced_and_have_distinct_first_reviewers():
    p = plan()
    result = make_assignments(p, ["r0", "r1", "r2", "r3"])
    assert_lists(result, p)
    by_pair = defaultdict(set)
    for a in result["assignments"]:
        if a["kind"] == "first":
            by_pair[a["pair_id"]].add(a["reviewer_id"])
    assert all(len(by_pair[r["pair_id"]]) == r["target_total_distinct"] for r in p["rows"])
    sizes = [v["total"] for v in result["summary"]["by_reviewer"].values()]
    assert max(sizes) - min(sizes) <= 1
    assert all(set(v["by_domain"]) == {"video_edit", "interior_3d"} for v in result["summary"]["by_reviewer"].values())


def test_deterministic_outcome_blind_and_inputs_unchanged():
    p = plan()
    old = [vote(p["rows"][0])]
    before = deepcopy((p, old))
    first = make_assignments(p, ["r0", "r1", "r2", "r3"], prior_votes=old, seed=4)
    other = deepcopy(p)
    other["rows"].reverse()
    flipped = [dict(old[0], choice="b")]
    second = make_assignments(other, ["r3", "r2", "r1", "r0"], prior_votes=flipped, seed=4)
    assert first == second
    assert (p, old) == before


def test_history_counts_once_but_repeat_and_skip_do_not_fill_first_goals():
    p = plan(count=1, repeats=0)
    p["rows"][0]["target_total_distinct"] = 3
    original = vote(p["rows"][0])
    repeats = dict(original, id="repeat", repeat_of="vote")
    skipped = dict(original, id="skip", reviewer_id="r1", choice="skipped")
    result = make_assignments(p, ["r0", "r1", "r2", "r3"], prior_votes=[original, original, repeats, skipped])
    assert len(result["new_assignments"]) == 2
    assert {a["reviewer_id"] for a in result["new_assignments"]} == {"r2", "r3"}


def test_fresh_goals_do_not_use_historical_first_votes():
    p = plan(count=1, repeats=0)
    p["rows"][0].update(target_total_distinct=1, target_new_distinct=1)
    result = make_assignments(p, ["r0", "r1"], prior_votes=[vote(p["rows"][0])])
    assert len(result["new_assignments"]) == 1 and result["new_assignments"][0]["reviewer_id"] == "r1"


def test_inactive_history_does_not_fill_quota_or_create_another_first_for_same_person():
    p = plan(count=1, repeats=0)
    p["rows"][0]["target_total_distinct"] = 1
    result = make_assignments(p, ["r0", "r1"], prior_votes=[vote(p["rows"][0], active_for_current=False)])
    assert len(result["new_assignments"]) == 1 and result["new_assignments"][0]["reviewer_id"] == "r1"


def test_replaying_existing_lists_is_noop_even_with_another_seed():
    p = plan()
    first = make_assignments(p, ["r0", "r1", "r2", "r3"])
    retry = make_assignments(p, ["r3", "r2", "r1", "r0"], existing_assignments=first["assignments"], seed=99)
    assert retry["assignments"] == first["assignments"]
    assert not retry["new_assignments"] and not retry["shortages"]


def test_append_preserves_all_old_rows_and_positions():
    p = plan(count=20, repeats=4)
    first = make_assignments(p, ["r0", "r1", "r2", "r3"])
    next_plan = plan(count=40, repeats=12)
    next_plan["plan_id"] = "plan-next"
    updated = make_assignments(next_plan, ["r0", "r1", "r2", "r3"], existing_assignments=first["assignments"])
    assert updated["assignments"][:len(first["assignments"])] == first["assignments"]
    assert_lists(updated, next_plan)


def test_skipped_assignments_are_not_redistributed():
    p = plan(count=1, repeats=0)
    first = make_assignments(p, ["r0", "r1", "r2"])
    first["assignments"][0]["status"] = "skipped"
    retry = make_assignments(p, ["r0", "r1", "r2"], existing_assignments=first["assignments"])
    assert retry["assignments"] == first["assignments"] and not retry["new_assignments"]


def test_shortages_are_explicit_without_using_another_repeat_stratum():
    p = plan(count=1, repeats=4)
    result = make_assignments(p, ["r0", "r1"])
    assert any(s["kind"] == "first" and s["missing"] == 1 for s in result["shortages"])
    assert not any(a["kind"] == "repeat" for a in result["assignments"])
    assert sum(s["missing"] for s in result["shortages"] if s["kind"] == "repeat") == 8


def test_no_daily_limit_or_lease_fields():
    p = plan(count=340, repeats=0)
    for row in p["rows"]:
        row.update(role="coverage", target_total_distinct=1)
    result = make_assignments(p, ["r0", "r1"])
    assert {v["total"] for v in result["summary"]["by_reviewer"].values()} == {170}
    assert not any({"lease_token", "expires_at", "daily_cap"} & set(a) for a in result["assignments"])


def test_cannot_remove_existing_repeat_domain_or_pairs():
    p = plan()
    first = make_assignments(p, ["r0", "r1", "r2", "r3"])
    smaller = deepcopy(p)
    del smaller["repeat_target_by_domain"]["video_edit"]
    with pytest.raises(ValueError, match="repeat quota"):
        make_assignments(smaller, ["r0", "r1", "r2", "r3"], existing_assignments=first["assignments"])
    smaller = deepcopy(p)
    smaller["rows"].pop()
    with pytest.raises(ValueError, match="removed"):
        make_assignments(smaller, ["r0", "r1", "r2", "r3"], existing_assignments=first["assignments"])


@pytest.mark.parametrize("reviewers", [[], ["r0", "r0"], [""], [None]])
def test_invalid_reviewers_are_rejected(reviewers):
    with pytest.raises(ValueError, match="reviewer_ids"):
        make_assignments(plan(), reviewers)


def test_history_conflicts_and_revisions_are_rejected():
    p = plan(count=1, repeats=0)
    original = vote(p["rows"][0])
    with pytest.raises(ValueError, match="conflicting"):
        make_assignments(p, ["r0"], prior_votes=[original, dict(original, choice="b")])
    with pytest.raises(ValueError, match="revision"):
        make_assignments(p, ["r0"], prior_votes=[dict(original, revision_a="changed")])


def test_automatic_results_do_not_consume_fresh_human_or_repeat_budget():
    from test_vote_planning_rule_results import automatic, failed_manifest

    m = failed_manifest(questions=16)
    p = automatic(m, unique_by_domain={"video_edit": 96}, consensus_by_domain={"video_edit": 32},
                  repeat_by_domain={"video_edit": 24})
    # Historical votes, including votes on now-automatic pairs, are not new work.
    history = [vote(row, id=f"history-{i}", round_id="previous-round")
               for i, row in enumerate([*p["rows"], *p["rule_results"]])]
    before = deepcopy((p, history))
    result = make_assignments(p, ["r0", "r1", "r2", "r3"], prior_votes=history)
    assert_lists(result, p)
    assert (p, history) == before
    assert len(result["new_assignments"]) == p["budget"]["total_votes"] == 96 + 2 * 32 + 24
    automatic_ids = {row["pair_id"] for row in p["rule_results"]}
    assert automatic_ids.isdisjoint(a["pair_id"] for a in result["assignments"])
    assert all(a["reviewer_id"] != "r0" for a in result["assignments"])
    repeats = [a for a in result["assignments"] if a["kind"] == "repeat"]
    assert len(repeats) == 24
    assert all(a["min_repeat_gap_seconds"] == 900 and a["min_intervening_firsts"] == 15 for a in repeats)
    replay = make_assignments(p, ["r0", "r1", "r2", "r3"], prior_votes=history,
                              existing_assignments=result["assignments"], seed=99)
    assert not replay["shortages"] and not replay["new_assignments"]
    assert replay["assignments"] == result["assignments"]


def test_automatic_plan_extension_appends_only_human_assignments():
    from test_vote_planning_plans import extend
    from test_vote_planning_rule_results import automatic, failed_manifest

    m = failed_manifest(questions=16)
    p = automatic(m, unique_by_domain={"video_edit": 96}, consensus_by_domain={"video_edit": 32},
                  repeat_by_domain={"video_edit": 24})
    reviewers = ["r0", "r1", "r2", "r3"]
    first = make_assignments(p, reviewers)
    assert_lists(first, p)
    q = extend(m, p, unique_by_domain={"video_edit": 128}, added_consensus_by_domain={"video_edit": 16},
               repeat_by_domain={"video_edit": 32})
    result = make_assignments(q, reviewers, existing_assignments=first["assignments"])
    assert_lists(result, q)
    assert result["assignments"][:len(first["assignments"])] == first["assignments"]
    assert len(result["new_assignments"]) == q["budget"]["total_votes"] - p["budget"]["total_votes"]
    assert {row["pair_id"] for row in q["rule_results"]}.isdisjoint(a["pair_id"] for a in result["assignments"])


def _coverage_firsts(p, reviewer, rows):
    projection = {**p, "rows": rows, "repeat_target_by_domain": {}}
    return make_assignments(projection, [reviewer])["assignments"]


def test_partial_replacement_balances_remaining_not_lifetime_and_reserves_history():
    p = plan(count=12, repeats=100, gap=0)
    for row in p["rows"]:
        row.update(role="coverage", domain="video_edit", target_total_distinct=1)
    fast = _coverage_firsts(p, "fast", p["rows"][:8])
    slow = _coverage_firsts(p, "slow", p["rows"][8:10])
    removed = _coverage_firsts(p, "excluded", p["rows"][10:])
    votes = [vote(r, "fast", id=f"done-{i}", assignment_id=r["assignment_id"],
                  choice="skip" if i == 0 else "tie") for i, r in enumerate(fast)]
    retired = {**fast[0], "assignment_id": "retired", "sequence_no": 50}
    retained = fast + slow
    result = make_assignments(p, ["fast", "slow"], prior_votes=votes,
                              existing_assignments=retained, replacement_rows=removed,
                              assignment_history=retained + removed + [retired])
    assert not result["shortages"]
    assert result["assignments"][:len(retained)] == retained
    assert len(result["new_assignments"]) == len(removed) == 2
    assert {r["reviewer_id"] for r in result["new_assignments"]} == {"fast"}
    assert {r["sequence_no"] for r in result["new_assignments"]} == {51, 52}
    assert all(r["kind"] == "first" for r in result["new_assignments"]), "old repeat deficits stay pending"
    assert {r["pair_id"] for r in result["new_assignments"]} == {r["pair_id"] for r in removed}


@pytest.mark.parametrize("replacement", [False, True])
@pytest.mark.parametrize("count_other_round", [False, True])
def test_explicit_pending_load_keeps_history_and_counts_other_rounds(replacement, count_other_round):
    p = plan(count=12, repeats=0, gap=0)
    for row in p["rows"]:
        row.update(role="coverage", domain="video_edit", target_total_distinct=1)
    done = _coverage_firsts(p, "fast", p["rows"][:8])
    pending = _coverage_firsts(p, "slow", p["rows"][8:10])
    removed = _coverage_firsts(p, "original", p["rows"][10:])
    other = [{**row, "assignment_id": f"other-{i}", "pair_id": f"other-{i}",
              "round_id": "skill-round", "domain": "interior_3d", "sequence_no": 20 + i}
             for i, row in enumerate(done[:4])]
    retained = done + pending + other
    load_ids = [r["assignment_id"] for r in pending + (other if count_other_round else [])]
    options = {"replacement_rows": removed, "assignment_history": retained + removed} if replacement else {}
    before = deepcopy(retained)
    result = make_assignments(p, ["fast", "slow"], existing_assignments=retained,
                              load_assignment_ids=load_ids, **options)
    assert not result["shortages"]
    assert retained == before == result["assignments"][:len(retained)]
    assert len(result["new_assignments"]) == 2
    assert {r["reviewer_id"] for r in result["new_assignments"]} == {"slow" if count_other_round else "fast"}
    if not count_other_round:
        assert min(r["sequence_no"] for r in result["new_assignments"]) > 23


def test_pending_load_cannot_silently_reference_missing_history():
    with pytest.raises(ValueError, match="load_assignment_ids"):
        make_assignments(plan(), ["reviewer"], load_assignment_ids=["missing"])


@pytest.mark.parametrize("seed", range(16))
def test_partial_replacement_matches_overlapping_scopes_without_consuming_only_source(seed):
    p = plan(count=3, repeats=0, gap=0)
    for row, endpoint in zip(p["rows"], ["common", "only-a", "only-bc"]):
        row.update(role="coverage", domain="video_edit", target_total_distinct=1,
                   contestant_a=endpoint, contestant_b="unrelated")
    p.update(repeat_target_by_domain={"video_edit": 3}, repeat_overlap_fraction=0)
    existing = _coverage_firsts(p, "receiver", p["rows"])
    scopes = [["common", "only-a"], ["common", "only-bc"], ["common", "only-bc", "other"]]
    removed = [{**existing[0], "assignment_id": f"old-repeat-{i}", "reviewer_id": "excluded",
                "kind": "repeat", "repeat_stratum": "nonoverlap", "repeat_contestant_ids": scope}
               for i, scope in enumerate(scopes)]
    result = make_assignments(p, ["receiver"], existing_assignments=existing,
                              replacement_rows=removed, assignment_history=existing, seed=seed)
    assert not result["shortages"]
    fresh = result["new_assignments"]
    assert len(fresh) == 3 and all(r["kind"] == "repeat" for r in fresh)
    assert len({r["repeat_source_assignment_id"] for r in fresh}) == 3
    assert Counter(tuple(r["repeat_contestant_ids"]) for r in fresh) == Counter(map(tuple, scopes))
    by_pair = {r["pair_id"]: r for r in p["rows"]}
    for row in fresh:
        source = by_pair[row["pair_id"]]
        assert set(row["repeat_contestant_ids"]) & {source["contestant_a"], source["contestant_b"]}


def test_partial_replacement_reports_when_balanced_firsts_cannot_supply_repeat_gap():
    p = plan(count=31, repeats=0, gap=15)
    for i, row in enumerate(p["rows"]):
        row.update(role="coverage", domain="video_edit", target_total_distinct=1,
                   contestant_a="scoped" if i in (0, 15) else "other", contestant_b="baseline")
    p.update(repeat_target_by_domain={"video_edit": 1}, repeat_overlap_fraction=0)
    busy = _coverage_firsts(p, "busy", p["rows"][:15])
    excluded = _coverage_firsts(p, "excluded", p["rows"][15:])
    for personal in (busy, excluded):
        personal.sort(key=lambda r: int(r["pair_id"].split("-")[1]))
        for seq, row in enumerate(personal, 1):
            row["sequence_no"] = seq
    repeat = {**excluded[0], "assignment_id": "old-repeat", "kind": "repeat",
              "repeat_stratum": "nonoverlap", "repeat_contestant_ids": ["scoped"]}
    retained = busy + excluded[:-1]
    history = busy + excluded + [repeat]
    votes = [vote(r, "excluded", id=f"done-{i}", assignment_id=r["assignment_id"])
             for i, r in enumerate(excluded[:-1])]
    result = make_assignments(p, ["busy", "idle"], existing_assignments=retained,
                              replacement_rows=[excluded[-1], repeat], assignment_history=history,
                              prior_votes=votes)
    assert [(r["reviewer_id"], r["kind"]) for r in result["new_assignments"]] == [("idle", "first")]
    assert len(result["shortages"]) == 1 and result["shortages"][0]["missing"] == 1
    # This is a limit of the balanced first allocation, not proof of no capacity.
    forced = make_assignments(p, ["busy"], existing_assignments=retained,
                              replacement_rows=[excluded[-1]], assignment_history=history,
                              prior_votes=votes)["new_assignments"]
    alternative = make_assignments(p, ["busy", "idle"], existing_assignments=retained + forced,
                                   replacement_rows=[repeat], assignment_history=history + forced,
                                   prior_votes=votes)
    assert not alternative["shortages"]
    assert alternative["new_assignments"][0]["sequence_no"] == 17


@pytest.mark.parametrize("source_pending", [False, True])
@pytest.mark.parametrize("future_firsts", [0, 15])
def test_partial_repeat_uses_completion_order_and_schedules_after_future_firsts(source_pending, future_firsts):
    p = plan(count=16 + future_firsts, repeats=0, gap=15)
    for i, row in enumerate(p["rows"]):
        row.update(role="coverage", domain="video_edit", target_total_distinct=1,
                   contestant_a="scoped" if i == 0 else "other", contestant_b="baseline")
    p.update(repeat_target_by_domain={"video_edit": 1}, repeat_overlap_fraction=0)
    existing = _coverage_firsts(p, "receiver", p["rows"][:16])
    existing.sort(key=lambda r: int(r["pair_id"].split("-")[1]))
    for seq, row in enumerate(existing, 1):
        row["sequence_no"] = seq
    votes = [vote(r, "receiver", id=f"vote-{i}", assignment_id=r["assignment_id"],
                  completed_at=100 if i == 0 else 10) for i, r in enumerate(existing)
             if not (i == 0 and source_pending)]
    extra = _coverage_firsts(p, "excluded", p["rows"][16:])
    repeat = {**existing[0], "kind": "repeat", "repeat_stratum": "nonoverlap",
              "repeat_contestant_ids": ["scoped"]}
    result = make_assignments(p, ["receiver"], existing_assignments=existing,
                              replacement_rows=extra + [repeat], prior_votes=votes)
    if not future_firsts:
        assert not result["new_assignments"]
        assert result["shortages"][0]["missing"] == 1
    else:
        assert not result["shortages"]
        assert [r["kind"] for r in result["new_assignments"]] == ["first"] * 15 + ["repeat"]
        assert result["new_assignments"][-1]["sequence_no"] == 32


def test_partial_replacement_reports_scoped_shortage_without_relaxing_scope():
    p = plan(count=3, repeats=2, gap=0)
    for row in p["rows"]:
        row.update(role="coverage", target_total_distinct=1, contestant_a="old", contestant_b="other")
    existing = _coverage_firsts(p, "receiver", p["rows"])
    removed = [{**existing[0], "kind": "repeat", "repeat_stratum": "nonoverlap",
                "repeat_contestant_ids": ["new"]}]
    result = make_assignments(p, ["receiver"], existing_assignments=existing, replacement_rows=removed)
    assert not result["new_assignments"]
    assert len(result["shortages"]) == 1 and result["shortages"][0]["missing"] == 1
