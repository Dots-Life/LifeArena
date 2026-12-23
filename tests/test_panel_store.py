"""The panel's contracts: run once per combination, judge blind, rank stably."""

from __future__ import annotations

import json
import sqlite3

import pytest

from life_arena.webapp.import_sweep import run_id_for
from life_arena.webapp.panel import PanelStore


@pytest.fixture
def pstore(tmp_path) -> PanelStore:
    return PanelStore(tmp_path / "arena.sqlite3")


def add_tasks(pstore: PanelStore, n: int = 2, domain: str = "video_edit"):
    return [
        pstore.add_task(
            task_id=f"task-{domain}-{i}", domain=domain, track="bash",
            sandbox="e2b", brief=f"题目 {i}",
        )
        for i in range(n)
    ]


def finish(pstore: PanelStore, run, *, outcome: str = "completed",
           artifact: str | None = "/tmp/x.mp4", rewards: dict | None = None):
    status = "done" if artifact else "failed"
    return pstore.mark_run_finished(
        run.run_id, status=status, outcome=outcome,
        artifact_path=artifact, rewards=rewards or {},
    )


def contestant_runs(pstore: PanelStore, model: str, harness: str = "reference"):
    """Import one completed submission per active task for a test contestant."""
    runs = []
    for task in pstore.tasks():
        run_id = run_id_for("fixture", task.task_id, f"{model}__{harness}")
        pstore.insert_imported_run(
            run_id=run_id, task_id=task.task_id, model=model, harness=harness,
            sandbox=task.sandbox, status="done", outcome="completed",
            artifact_path="/tmp/x.mp4", created_at=task.created_at,
        )
        runs.append(pstore.run(run_id))
    return runs


def test_a_combination_can_only_be_imported_once(pstore):
    add_tasks(pstore, 3)
    runs = contestant_runs(pstore, "m1")
    assert len(runs) == 3
    run = runs[0]
    with pytest.raises(sqlite3.IntegrityError):
        pstore.insert_imported_run(
            run_id="another", task_id=run.task_id, model=run.model, harness=run.harness,
            sandbox=run.sandbox, status="done", outcome="completed",
            artifact_path="/tmp/other.mp4", created_at=run.created_at,
        )
    assert pstore.run(run.run_id) == run
    assert len(pstore.runs()) == 3


def test_the_same_model_under_two_harnesses_is_two_contestants(pstore):
    add_tasks(pstore, 1)
    contestant_runs(pstore, "m1", "reference")
    contestant_runs(pstore, "m1", "claude-code")
    assert {r.contestant() for r in pstore.runs()} == {("m1", "reference"), ("m1", "claude-code")}


def test_an_undecodable_deliverable_never_reaches_a_judge(pstore):
    add_tasks(pstore, 1)
    run = contestant_runs(pstore, "m1")[0]
    finish(pstore, run, outcome="completed", artifact="/tmp/truncated.mp4",
           rewards={"export_success": 1.0, "video_stream_valid": 0.0})

    stored = pstore.run(run.run_id)
    assert stored.broken_artifact
    assert not stored.votable, "播不了的成品不该进对战"


def test_delivering_nothing_still_reaches_a_judge(pstore):
    """The counterpart: no artifact at all is a result, not a broken export."""
    add_tasks(pstore, 1)
    run = contestant_runs(pstore, "m1")[0]
    finish(pstore, run, outcome="gave_up", artifact=None)
    assert not pstore.run(run.run_id).broken_artifact
    assert pstore.run(run.run_id).votable


def test_an_unmeasured_run_is_not_treated_as_broken(pstore):
    """No reward recorded means not measured -- refusing those empties the queue."""
    add_tasks(pstore, 1)
    run = contestant_runs(pstore, "m1")[0]
    finish(pstore, run, outcome="completed", artifact="/tmp/x.mp4", rewards={})
    assert not pstore.run(run.run_id).broken_artifact
    assert pstore.run(run.run_id).votable


def test_retired_task_keeps_its_imported_run(pstore):
    tasks = add_tasks(pstore, 2)
    first, _ = contestant_runs(pstore, "m1")
    pstore.retire_task(tasks[0].task_id)
    assert pstore.run(first.run_id) == first
    assert [t.task_id for t in pstore.tasks()] == [tasks[1].task_id]


# -- pairing -----------------------------------------------------------------


def seeded_pairable(pstore, models=("m1", "m2", "m3")):
    add_tasks(pstore, 1)
    return {model: contestant_runs(pstore, model)[0] for model in models}


def test_voting_twice_on_the_same_pair_is_refused_in_either_order(pstore):
    runs = seeded_pairable(pstore, ("m1", "m2"))
    pair = dict(task_id="task-video_edit-0", run_a=runs["m1"].run_id,
                run_b=runs["m2"].run_id)
    pstore.record_vote(voter_id="alice", choice="a", comment="测试用理由", **pair)
    with pytest.raises(ValueError, match="评过"):
        pstore.record_vote(voter_id="alice", task_id=pair["task_id"],
                           run_a=pair["run_b"], run_b=pair["run_a"],
                           choice="b", comment="测试用理由")


# -- fixed lists ---------------------------------------------------------------


def list_row(reviewer, seq, task_id, run_a, run_b, *, round_id="round-1",
             kind="first", source=None, gap=0):
    """One row shaped the way vote_planning hands them out."""
    run_a, run_b = sorted((run_a, run_b))
    return {
        "assignment_id": f"{round_id}:{reviewer}:{seq}", "reviewer_id": reviewer,
        "sequence_no": seq, "round_id": round_id, "plan_id": "plan-test",
        "pair_id": f"{task_id}:{run_a}:{run_b}", "task_id": task_id,
        "domain": "video_edit", "artifact_a": run_a, "artifact_b": run_b,
        "kind": kind, "repeat_source_assignment_id": source, "repeat_of": None,
        "repeat_stratum": "overlap" if kind == "repeat" else None,
        "shown_left": run_b, "min_repeat_gap_seconds": gap,
        "min_intervening_firsts": 0,
    }


def hand_out(pstore, *reviewers, round_id="round-1"):
    """Give every reviewer every votable pair, first judgements only.

    Built by hand rather than through vote_planning, so these tests pin the
    site's half -- storing, serving and closing rows -- and nothing else.
    """
    pairs = []
    for task in pstore.tasks():
        runs = sorted((r for r in pstore.runs(task_id=task.task_id) if r.votable),
                      key=lambda r: r.run_id)
        pairs += [(task.task_id, a.run_id, b.run_id)
                  for i, a in enumerate(runs) for b in runs[i + 1:]]
    rows = [list_row(reviewer, seq, *pair, round_id=round_id)
            for reviewer in reviewers for seq, pair in enumerate(pairs, 1)]
    pstore.publish_plan(round_id=round_id, plan_id="plan-test", plan={},
                        assignments=rows)
    return rows


def answer(pstore, voter, served, choice="a", comment="测试用理由"):
    return pstore.record_vote(
        voter_id=voter, task_id=served.task.task_id, run_a=served.left.run_id,
        run_b=served.right.run_id, choice=choice, comment=comment,
        assignment_id=served.assignment_id)


def test_an_evaluator_gets_only_their_own_list_in_order(pstore):
    seeded_pairable(pstore, ("m1", "m2", "m3"))
    rows = hand_out(pstore, "alice")
    assert pstore.next_assignment("bob") is None, "bob has no list"
    seen = []
    while (served := pstore.next_assignment("alice")) is not None:
        seen.append(served.assignment_id)
        answer(pstore, "alice", served)
    assert seen == [r["assignment_id"] for r in rows]
    assert pstore.list_counts("alice") == {"voted": 3, "skipped": 0, "remaining": 0}


def test_a_refresh_shows_the_same_row_the_same_way_round(pstore):
    seeded_pairable(pstore, ("m1", "m2", "m3"))
    rows = hand_out(pstore, "alice")
    first = pstore.next_assignment("alice")
    again = pstore.next_assignment("alice")
    assert again.assignment_id == first.assignment_id
    assert again.left.run_id == first.left.run_id == rows[0]["shown_left"]


def test_the_rows_after_the_one_on_screen_are_known_without_serving_them(pstore):
    """The page downloads the next pairs ahead; looking ahead must not move the list."""
    seeded_pairable(pstore, ("m1", "m2", "m3"))
    rows = hand_out(pstore, "alice")
    served = pstore.next_assignment("alice")
    ahead = pstore.upcoming_assignments("alice", served.assignment_id, 2)
    assert [u.assignment_id for u in ahead] == [r["assignment_id"] for r in rows[1:3]]
    assert ahead[0].left.run_id == rows[1]["shown_left"]
    assert pstore.next_assignment("alice").assignment_id == served.assignment_id, \
        "looking ahead is not serving: a refresh still resumes the row on screen"
    assert pstore.upcoming_assignments("bob", served.assignment_id, 2) == []
    answer(pstore, "alice", served)
    assert pstore.next_assignment("alice").assignment_id == ahead[0].assignment_id


def test_a_repeat_is_looked_ahead_only_once_its_gap_would_be_out(pstore):
    runs = seeded_pairable(pstore, ("m1", "m2"))
    pair = ("task-video_edit-0", runs["m1"].run_id, runs["m2"].run_id)
    first = list_row("alice", 1, *pair)
    waits = list_row("alice", 2, *pair, kind="repeat",
                     source=first["assignment_id"], gap=900)
    pstore.publish_plan(round_id="round-1", plan_id="plan-test", plan={},
                        assignments=[first, waits])
    served = pstore.next_assignment("alice")
    assert pstore.upcoming_assignments("alice", served.assignment_id, 2) == []


def test_a_vote_must_answer_a_row_handed_to_that_evaluator(pstore):
    seeded_pairable(pstore, ("m1", "m2", "m3"))
    hand_out(pstore, "alice")
    served = pstore.next_assignment("alice")
    with pytest.raises(KeyError, match="清单"):
        answer(pstore, "bob", served)
    other = [r for r in pstore.runs() if r.run_id not in
             (served.left.run_id, served.right.run_id)][0]
    with pytest.raises(ValueError, match="派给你"):
        pstore.record_vote(voter_id="alice", task_id=served.task.task_id,
                           run_a=served.left.run_id, run_b=other.run_id,
                           choice="a", comment="测试用理由",
                           assignment_id=served.assignment_id)
    answer(pstore, "alice", served)
    with pytest.raises(ValueError, match="交过"):
        answer(pstore, "alice", served)


def test_publishing_only_ever_adds_rows(pstore):
    seeded_pairable(pstore, ("m1", "m2", "m3"))
    rows = hand_out(pstore, "alice")
    assert pstore.publish_plan(round_id="round-1", plan_id="plan-test", plan={},
                               assignments=rows) == 2, "same rows again: a new version, nothing added"
    assert len(pstore.assignments()) == 3
    changed = [dict(rows[0], shown_left=rows[0]["artifact_a"])] + rows[1:]
    with pytest.raises(ValueError, match="已发出"):
        pstore.publish_plan(round_id="round-1", plan_id="plan-test", plan={},
                            assignments=changed)


def test_a_repeat_points_at_the_same_evaluators_first_vote(pstore):
    runs = seeded_pairable(pstore, ("m1", "m2"))
    pair = ("task-video_edit-0", runs["m1"].run_id, runs["m2"].run_id)
    first = list_row("alice", 1, *pair)
    repeat = list_row("alice", 2, *pair, kind="repeat",
                      source=first["assignment_id"])
    pstore.publish_plan(round_id="round-1", plan_id="plan-test", plan={},
                        assignments=[first, repeat])
    first_vote = answer(pstore, "alice", pstore.next_assignment("alice"), "a")
    served = pstore.next_assignment("alice")
    assert served.assignment_id == repeat["assignment_id"]
    answer(pstore, "alice", served, "b", comment="第二次改主意了")
    votes = {r["vote_id"]: r for r in pstore.export_rows()}
    assert len(votes) == 2
    second = next(v for v in votes.values() if v["vote_id"] != first_vote)
    assert second["repeat_of"] == first_vote
    assert pstore.leaderboard()["total_votes"] == 1, "a repeat is not a second ballot"


def test_a_repeat_waits_out_its_gap(pstore):
    runs = seeded_pairable(pstore, ("m1", "m2"))
    pair = ("task-video_edit-0", runs["m1"].run_id, runs["m2"].run_id)
    first = list_row("alice", 1, *pair)
    repeat = list_row("alice", 2, *pair, kind="repeat",
                      source=first["assignment_id"], gap=900)
    pstore.publish_plan(round_id="round-1", plan_id="plan-test", plan={},
                        assignments=[first, repeat])
    answer(pstore, "alice", pstore.next_assignment("alice"))
    assert pstore.next_assignment("alice") is None
    assert pstore.list_counts("alice") == {"voted": 1, "skipped": 0, "remaining": 1}


def test_a_retired_run_takes_its_rows_off_the_list(pstore):
    runs = seeded_pairable(pstore, ("m1", "m2", "m3"))
    hand_out(pstore, "alice")
    with pstore._session() as conn:
        conn.execute("INSERT INTO panel_run_retirements(run_id, retired_at)"
                     " VALUES (?, '2026-10-14T00:00:00+00:00')", (runs["m1"].run_id,))
    served = []
    while (s := pstore.next_assignment("alice")) is not None:
        served.append({s.left.model, s.right.model})
        answer(pstore, "alice", s)
    assert served == [{"m2", "m3"}]


def test_an_infra_failed_run_never_reaches_a_judge(pstore):
    add_tasks(pstore, 1)
    ok = contestant_runs(pstore, "m1")[0]
    bad = finish(pstore, contestant_runs(pstore, "m2")[0],
                 outcome="infra_failed", artifact=None)
    assert not next(a for a in pstore.manifest()["artifacts"]
                    if a["id"] == bad.run_id)["votable"]
    pstore.publish_plan(round_id="round-1", plan_id="plan-test", plan={},
                        assignments=[list_row("alice", 1, ok.task_id,
                                              ok.run_id, bad.run_id)])
    assert pstore.next_assignment("alice") is None


def test_a_model_that_delivered_nothing_is_still_judged(pstore):
    """Giving up is a result; our broken sandbox is not."""
    add_tasks(pstore, 1)
    contestant_runs(pstore, "m1")
    finish(pstore, contestant_runs(pstore, "m2")[0],
           outcome="gave_up", artifact=None)
    hand_out(pstore, "alice")
    served = pstore.next_assignment("alice")
    assert served is not None
    assert {served.left.status, served.right.status} == {"done", "failed"}


def test_blind_json_carries_no_identity(pstore):
    seeded_pairable(pstore, ("m1", "m2"))
    hand_out(pstore, "alice")
    served = pstore.next_assignment("alice")
    for side in (served.left, served.right):
        payload = str(side.blind_json())
        assert "m1" not in payload and "m2" not in payload
        assert "reference" not in payload


def test_vote_planning_lists_run_end_to_end_on_the_site(pstore):
    """The manifest the site builds is one vote_planning accepts, and its rows
    can be served and answered without either side translating."""
    from life_arena.vote_planning.assignments import make_assignments
    from life_arena.vote_planning.planning import build_plan

    seeded_pairable(pstore, ("m1", "m2", "m3", "m4"))
    plan = build_plan(pstore.manifest(), unique_by_domain={"video_edit": 6},
                      consensus_by_domain={"video_edit": 2},
                      repeat_by_domain={"video_edit": 2}, round_id="round-1",
                      min_repeat_gap=0, min_repeat_judgments=0)
    judges = ["alice", "bob", "carol"]
    result = make_assignments(plan, judges,
                              prior_votes=pstore.planning_votes())
    assert not result["shortages"]
    pstore.publish_plan(round_id="round-1", plan_id=plan["plan_id"], plan=plan,
                        assignments=result["assignments"])
    for voter in judges:
        while (served := pstore.next_assignment(voter)) is not None:
            answer(pstore, voter, served)
        assert pstore.list_counts(voter)["remaining"] == 0
    assert sum(1 for v in pstore.export_rows() if v["repeat_of"]) == 2


def test_a_voted_run_cannot_be_silently_replaced(pstore):
    runs = seeded_pairable(pstore, ("m1", "m2"))
    pstore.record_vote(voter_id="alice", task_id="task-video_edit-0",
                       run_a=runs["m1"].run_id, run_b=runs["m2"].run_id,
                       choice="a", comment="测试用理由")
    run = runs["m1"]
    with pytest.raises(sqlite3.IntegrityError):
        pstore.insert_imported_run(
            run_id=run.run_id, task_id=run.task_id, model=run.model, harness=run.harness,
            sandbox=run.sandbox, status="failed", outcome="infra_failed", created_at=run.created_at,
        )
    assert pstore.run(run.run_id) == run
    assert pstore.votes_by("alice") == 1


# -- the leaderboard ----------------------------------------------------------


def test_votes_flow_through_to_ratings(pstore):
    runs = seeded_pairable(pstore, ("m1", "m2"))
    for voter in ("v1", "v2", "v3"):
        pstore.record_vote(
            voter_id=voter, task_id="task-video_edit-0",
            run_a=runs["m1"].run_id, run_b=runs["m2"].run_id, choice="a",
        comment="测试用理由")
    board = pstore.leaderboard()
    by_model = {row["model"]: row for row in board["rows"]}
    assert by_model["m1"]["rating"] > by_model["m2"]["rating"]
    assert by_model["m1"]["wins"] == 3
    assert by_model["m2"]["losses"] == 3
    assert board["total_votes"] == 3


def test_repeats_stay_out_of_the_ranking(pstore):
    """复评是同一个人对同一对的第二次判断，量自洽用的，不是第二张票。"""
    runs = seeded_pairable(pstore, ("m1", "m2"))
    pair = dict(task_id="task-video_edit-0",
                run_a=runs["m1"].run_id, run_b=runs["m2"].run_id)
    pstore.record_vote(voter_id="v1", choice="a", comment="测试用理由", **pair)
    first = pstore.export_rows()[0]["vote_id"]
    pstore.record_vote(voter_id="v1", choice="b", comment="第二次改主意了",
                       repeat_of=first, **pair)
    board = pstore.leaderboard()
    by_model = {row["model"]: row for row in board["rows"]}
    assert board["total_votes"] == 1
    assert by_model["m1"]["wins"] == 1 and by_model["m2"]["wins"] == 0
    assert by_model["m1"]["rating"] > by_model["m2"]["rating"]


def test_display_order_at_vote_time_does_not_flip_the_winner(pstore):
    """The shuffle each judge saw must not survive into the tally."""
    runs = seeded_pairable(pstore, ("m1", "m2"))
    lo, hi = sorted([runs["m1"], runs["m2"]], key=lambda r: r.run_id)
    # Judge 1 saw (lo, hi) and picked the left; judge 2 saw (hi, lo) and
    # picked the right. Both picked lo.
    pstore.record_vote(voter_id="v1", task_id="task-video_edit-0",
                       run_a=lo.run_id, run_b=hi.run_id, choice="a", comment="测试用理由")
    pstore.record_vote(voter_id="v2", task_id="task-video_edit-0",
                       run_a=hi.run_id, run_b=lo.run_id, choice="b", comment="测试用理由")
    rows = {row["model"]: row for row in pstore.leaderboard()["rows"]}
    assert rows[lo.model]["wins"] == 2
    assert rows[hi.model]["wins"] == 0


def test_retiring_a_task_pulls_its_votes_out_of_the_ranking(pstore):
    runs = seeded_pairable(pstore, ("m1", "m2"))
    pstore.record_vote(voter_id="v1", task_id="task-video_edit-0",
                       run_a=runs["m1"].run_id, run_b=runs["m2"].run_id,
                       choice="a", comment="测试用理由")
    assert pstore.leaderboard()["total_votes"] == 1
    pstore.retire_task("task-video_edit-0")
    board = pstore.leaderboard()
    assert board["total_votes"] == 0, \
        "a badly posed question must take its votes with it"


def test_coverage_and_rewards_ride_along(pstore):
    add_tasks(pstore, 2)
    runs = contestant_runs(pstore, "m1")
    finish(pstore, runs[0], rewards={"a": 1.0, "b": 1.0})
    finish(pstore, runs[1], rewards={"a": 1.0, "b": 0.0})
    row = pstore.leaderboard()["rows"][0]
    assert row["done"] == 2
    assert row["tasks"] == 2
    assert row["avg_reward"] == 0.75


@pytest.mark.parametrize('changes,coverage,avg_reward', [
    ({'artifact_path': None, 'model3d_path': '/synthetic/scene.glb'}, (1, 0, 0), None),
    ({'rewards': {'video_stream_valid': 0}}, (1, 0, 0), 0.0),
    ({'status': 'failed', 'outcome': 'infra_failed', 'artifact_path': None}, (0, 1, 0), None),
    ({'status': 'failed', 'outcome': 'gave_up', 'artifact_path': None}, (0, 1, 0), None),
    ({'status': 'queued', 'outcome': None, 'artifact_path': None}, (0, 0, 1), None),
])
def test_historical_rankings_do_not_apply_dispatch_eligibility(pstore, monkeypatch, changes,
                                                             coverage, avg_reward):
    from life_arena.webapp.panel import PanelRun

    runs = seeded_pairable(pstore, ('m1', 'm2'))
    pstore.record_vote(voter_id='synthetic', task_id='task-video_edit-0',
                       run_a=runs['m1'].run_id, run_b=runs['m2'].run_id,
                       choice='a', comment='Synthetic historical vote')
    expected = pstore.leaderboard(domain='video_edit')
    pstore.update_run(runs['m2'].run_id, **changes)
    second = next(row for row in expected['rows'] if row['model'] == 'm2')
    second.update(zip(('done', 'failed', 'pending'), coverage))
    second['avg_reward'] = avg_reward

    def forbidden(_):
        raise AssertionError('historical rankings must not filter by current deliverability')

    for name in ('votable', 'delivered', 'broken_artifact'):
        monkeypatch.setattr(PanelRun, name, property(forbidden))
    assert PanelStore.read_only(pstore.db_path).leaderboard(domain='video_edit') == expected


def test_a_multi_file_deliverable_survives_being_stored(tmp_path):
    """Additional views and the 3D model survive a round trip through the panel."""
    store = PanelStore(tmp_path / "arena.sqlite3")
    store.add_task(task_id="t1", domain="interior_3d", track="bash",
                   sandbox="e2b", brief="测试输入-3D")
    run, = contestant_runs(store, "m1")

    saved = store.mark_run_finished(
        run.run_id, status="done", outcome="completed",
        artifact_path="/o/final.png",
        extra_artifact_paths=["/o/view_1.png", "/o/view_2.png"],
        model3d_path="/o/scene.glb",
        project_state_path="/o/scene.json",
    )

    assert saved.status == "done" and saved.outcome == "completed"
    reread = store.run(run.run_id)
    assert reread.extra_artifact_paths == ["/o/view_1.png", "/o/view_2.png"]
    assert reread.model3d_path == "/o/scene.glb"
    # And the judge is told how many there are without being told their names.
    blind = reread.blind_json()
    assert blind["extra_artifacts"] == 2
    assert blind["has_model3d"] is True
    assert "view_1.png" not in json.dumps(blind)


def test_an_unknown_field_is_refused_rather_than_interpolated(tmp_path):
    store = PanelStore(tmp_path / "arena.sqlite3")
    store.add_task(task_id="t1", domain="video_edit", track="bash",
                   sandbox="e2b", brief="测试输入-VE")
    run, = contestant_runs(store, "m1")

    with pytest.raises(KeyError, match="hologram_path"):
        store.update_run(run.run_id, hologram_path="/o/x")


def test_an_imported_run_is_votable_without_ever_being_queued(pstore):
    """Only the submitted result should appear in the panel."""
    task = add_tasks(pstore, 1, domain="interior_3d")[0]
    pstore.insert_imported_run(
        run_id="imported01", task_id=task.task_id, model="m", harness="reference",
        sandbox="docker", status="done", outcome="completed",
        artifact_path="/tmp/final.png", created_at="2026-09-16T00:00:00+00:00")
    run = pstore.run("imported01")
    assert run is not None and run.votable
    assert not pstore.runs(status="queued"), "导入不该顺手排队跑别的组合"


def test_reference_and_imported_outcomes_are_votable():
    from life_arena.webapp.panel import VOTABLE_OUTCOMES
    for outcome in ("completed", "model_finished", "delivered",
                    "gave_up", "budget_exhausted"):
        assert outcome in VOTABLE_OUTCOMES
    # 基础设施失败不是模型的表现，不该推给评委
    assert "infra_failed" not in VOTABLE_OUTCOMES


@pytest.mark.parametrize("change,confirmed", [
    ({}, True),
    ({"stats": {}}, False),
    ({"outcome": "infra_failed"}, False),
    ({"artifact_path": "/private/final.png"}, False),
    ({"model3d_path": "/private/scene.glb"}, False),
    ({"status": "running"}, False),
    ({"stats": {"import_source": {"status": "fail-model", "no_artifact": True}}}, False),
])
def test_manifest_exposes_only_confirmed_empty_failure_evidence(pstore, change, confirmed):
    task = add_tasks(pstore, 1, domain="interior_3d")[0]
    source = {"status": "fail-model", "no_artifact": True, "reason": "步数用完",
              "outcome": "budget_exhausted", "source_run": "/private/original-trial",
              "evidence_id": "e" * 64}
    fields = dict(run_id="empty-import", task_id=task.task_id, model="m",
                  harness="reference", sandbox="docker", status="failed",
                  outcome="budget_exhausted", stats={"import_source": source},
                  created_at="2026-10-18T00:00:00+00:00")
    fields.update(change)
    pstore.insert_imported_run(**fields)

    [artifact] = pstore.manifest()["artifacts"]
    assert ("model_failure" in artifact) is confirmed
    if confirmed:
        assert artifact["model_failure"] == {"reason": source["reason"],
                                              "evidence_id": source["evidence_id"]}
        assert artifact["active"] and artifact["votable"]
        assert not artifact["delivered"]
        assert pstore.run("empty-import").stats["import_source"] == source
    assert "/private/" not in json.dumps(artifact), "planning needs evidence, not private source paths"
    assert not pstore.runs(status="queued")
