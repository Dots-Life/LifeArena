"""Synthetic graph tests only; no real manifest, votes, files or network required."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
import json

import numpy as np
import pytest

from life_arena.vote_planning.graph import extend_pairs, graph_diagnostics
from life_arena.vote_planning.planning import pair_identity


def candidates(sizes=(6,), weights=None, domain="video_edit"):
    rows = []
    for task, n in enumerate(sizes):
        for a, b in combinations(range(n), 2):
            tid, ca, cb = f"task-{task}", f"c{a:02d}", f"c{b:02d}"
            aa, ab = f"{tid}-{ca}", f"{tid}-{cb}"
            rows.append({"pair_id": pair_identity(tid, aa, "r1", ab, "r1"),
                         "domain": domain, "task_id": tid, "artifact_a": aa, "artifact_b": ab,
                         "revision_a": "r1", "revision_b": "r1", "contestant_a": ca, "contestant_b": cb,
                         "task_weight": weights[task] if weights else 1, "target_weight": 1 / (n * (n - 1))})
    return rows


def edges(pool, pairs, task=0):
    selected = {(f"c{a:02d}", f"c{b:02d}") for a, b in pairs}
    return [deepcopy(r) for r in pool if r["task_id"] == f"task-{task}" and
            (r["contestant_a"], r["contestant_b"]) in selected]


def ids(rows):
    return [r["pair_id"] for r in rows]


def assert_safe_graphs(pool, rows):
    assert len(set(ids(rows))) == len(rows)
    assert set(ids(rows)) <= set(ids(pool))
    reports = graph_diagnostics(pool, rows)
    for report in reports.values():
        assert len(report["components"]) == 1
        assert report["bridges"] == []
        assert report["min_degree"] >= 2
        assert report["lambda2"] > 0
        assert report["max_effective_resistance"] > 0
    json.dumps(reports, allow_nan=False)
    return reports


@pytest.mark.parametrize("n", [3, 4, 7, 12])
def test_empty_complete_starts_with_exact_seeded_ring(n):
    pool = candidates((n,))
    rows = extend_pairs(pool, [], n, seed=19)
    assert len(rows) == n
    report = assert_safe_graphs(pool, rows)["task-0"]
    assert report["min_degree"] == 2
    assert rows == extend_pairs(list(reversed(pool)), [], n, seed=19)
    if n > 3:
        assert set(ids(rows)) != set(ids(extend_pairs(pool, [], n, seed=23)))
    assert all("role" not in r and "target_total_distinct" not in r for r in rows)
    assert all(r["selection_seed"] == 19 and r["inclusion_probability"] is None for r in rows)


def test_existing_rows_targets_nested_values_order_and_inputs_unchanged():
    pool = candidates((6,))
    old = list(reversed(edges(pool, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])))
    for i, row in enumerate(old):
        row.update(role="consensus" if i % 2 else "coverage", target_total_distinct=3 if i % 2 else 1,
                   target_new_distinct=i, frozen_provenance={"details": [i]}, selection_reason="old design")
    before_pool, before_old = deepcopy(pool), deepcopy(old)
    rows = extend_pairs(pool, old, 9, seed=4)
    assert pool == before_pool and old == before_old
    assert rows[:len(old)] == before_old
    assert_safe_graphs(pool, rows)
    rows[0]["frozen_provenance"]["details"].append("returned value mutated")
    rows[-1]["artifact_a"] = "returned value mutated"
    assert pool == before_pool and old == before_old


def test_budget_ladder_and_resumed_extension_preserve_identical_prefixes():
    pool = candidates((8, 8), weights=(1, 2))
    small = extend_pairs(pool, [], 20, seed=11)
    large = extend_pairs(pool, [], 36, seed=11)
    resumed = extend_pairs(pool, small, 36, seed=11)
    assert large[:20] == small
    assert resumed == large
    assert extend_pairs(pool, large, 36, seed=11) == large
    before = Counter(r["task_id"] for r in small)
    after = Counter(r["task_id"] for r in large)
    assert all(after[q] >= before[q] for q in before)
    assert (after["task-0"], after["task-1"]) == (12, 24)
    assert_safe_graphs(pool, large)


def test_quota_keeps_preexisting_overweight_task_and_grows_only_other_task():
    pool = candidates((8, 8), weights=(1, 2))
    first_pool = [r for r in pool if r["task_id"] == "task-0"]
    old = extend_pairs(first_pool, [], 20)
    rows = extend_pairs(pool, old, 44)
    assert rows[:20] == old
    assert Counter(r["task_id"] for r in rows) == {"task-0": 20, "task-1": 24}
    assert_safe_graphs(pool, rows)


@pytest.mark.parametrize("total", [-1, 1, 5, 16, 6.0, True])
def test_invalid_or_insufficient_budget_is_rejected(total):
    with pytest.raises(ValueError):
        extend_pairs(candidates(), [], total)


def test_duplicate_illegal_and_changed_frozen_identity_rejected():
    pool = candidates()
    old = extend_pairs(pool, [], 6)
    for bad in ([old[0], old[0]], [dict(old[0], pair_id="missing")],
                [dict(old[0], revision_a="different")]):
        with pytest.raises(ValueError):
            extend_pairs(pool, bad, 10)
    with pytest.raises(ValueError, match="unique"):
        extend_pairs(pool + [dict(pool[0], pair_id="duplicate-edge")], [], 6)
    with pytest.raises(ValueError, match="remove"):
        extend_pairs(pool, old, 5)
    assert extend_pairs([], [], 0) == []
    assert graph_diagnostics([], []) == {}


def test_zero_addition_keeps_old_deficient_graph_and_empty_start():
    pool = candidates()
    old = edges(pool, [(0, 1), (1, 2)])
    old[0].update(role="consensus", target_total_distinct=3)
    before = deepcopy(old)
    assert extend_pairs(pool, old, len(old)) == before
    assert old == before
    assert len(graph_diagnostics(pool, old)["task-0"]["components"]) > 1
    assert extend_pairs(pool, [], 0) == []


def test_two_vertices_are_connected_but_explicitly_cannot_be_bridgeless():
    pool = candidates((2,))
    rows = extend_pairs(pool, [], 1)
    report = graph_diagnostics(pool, rows)["task-0"]
    assert report["lambda2"] == pytest.approx(2)
    assert report["max_effective_resistance"] == pytest.approx(1)
    assert report["bridges"] == report["unavoidable_bridges"] == ids(pool)
    assert any("two vertices" in warning for warning in report["warnings"])


def test_retained_disconnected_triangles_need_connection_and_second_cross_edge():
    pool = candidates()
    old = edges(pool, [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)])
    diagnostic = graph_diagnostics(pool, old)["task-0"]
    assert len(diagnostic["components"]) == 2 and diagnostic["bridges"] == []
    assert diagnostic["lambda2"] == 0 and diagnostic["max_effective_resistance"] is None
    with pytest.raises(ValueError, match="greedy retained skeleton 8"):
        extend_pairs(pool, old, 7)
    repaired = extend_pairs(pool, old, 8)
    assert repaired[:6] == old
    assert repaired[6]["selection_reason"] == "connect task components"
    assert "bridges" in repaired[7]["selection_reason"]
    assert_safe_graphs(pool, repaired)


def test_path_closes_all_bridges_first_and_star_reports_needed_extra_budget():
    pool = candidates()
    path = edges(pool, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])
    repaired = extend_pairs(pool, path, 6)
    assert (repaired[-1]["contestant_a"], repaired[-1]["contestant_b"]) == ("c00", "c05")
    assert_safe_graphs(pool, repaired)
    star = edges(pool, [(0, i) for i in range(1, 6)])
    with pytest.raises(ValueError, match="greedy retained skeleton 8"):
        extend_pairs(pool, star, 7)
    assert_safe_graphs(pool, extend_pairs(pool, star, 8))


def test_information_step_minimizes_worst_resistance_not_a_global_prior():
    pool = candidates()
    old = extend_pairs(pool, [], 6, seed=2)
    nodes = sorted({r[k] for r in pool for k in ("artifact_a", "artifact_b")})
    index = {node: i for i, node in enumerate(nodes)}

    def worst(rows):
        laplacian = np.zeros((len(nodes), len(nodes)))
        for r in rows:
            contrast = np.zeros(len(nodes))
            contrast[index[r["artifact_a"]]], contrast[index[r["artifact_b"]]] = 1, -1
            laplacian += np.outer(contrast, contrast)
        inverse = np.linalg.pinv(laplacian, hermitian=True)
        return float((np.diag(inverse)[:, None] + np.diag(inverse)[None, :] - 2 * inverse).max())

    oracle = min(worst(old + [r]) for r in pool if r["pair_id"] not in ids(old))
    extended = extend_pairs(pool, old, 7, seed=2)
    assert worst(extended) == pytest.approx(oracle)
    previous = worst(old)
    for target in range(7, 16):
        rows = extend_pairs(pool, old, target, seed=2)
        assert worst(rows) <= previous + 1e-10
        previous = worst(rows)


def test_opponent_rotation_breaks_equal_local_information_ties():
    pool = candidates((4, 4))
    ring = [(0, 1), (1, 2), (2, 3), (0, 3)]
    old = edges(pool, ring + [(0, 2)], task=0) + edges(pool, ring, task=1)
    added = extend_pairs(pool, old, 10)[-1]
    assert added["task_id"] == "task-1"
    assert (added["contestant_a"], added["contestant_b"]) == ("c01", "c03")


def test_sparse_legal_cycle_and_impossible_path_never_invent_candidates():
    pool = candidates((5,))
    cycle = edges(pool, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)])
    assert_safe_graphs(cycle, extend_pairs(cycle, [], 5, seed=7))
    path = edges(pool, [(0, 1), (1, 2), (2, 3), (3, 4)])
    with pytest.raises(ValueError):
        extend_pairs(path, [], 4)
    report = graph_diagnostics(path, path)["task-0"]
    assert set(report["unavoidable_bridges"]) == set(ids(path))
    assert report["max_effective_resistance"] == pytest.approx(4)
    # A bridgeless sparse graph can still have no spanning cycle (K2,3).
    bipartite = edges(pool, [(a, b) for a in (0, 1) for b in (2, 3, 4)])
    with pytest.raises(ValueError, match="no legal cycle found.*not a proof"):
        extend_pairs(bipartite, [], 5)
    assert graph_diagnostics(bipartite, bipartite)["task-0"]["bridges"] == []
    disconnected = edges(pool, [(0, 1), (2, 3), (2, 4)])
    report = graph_diagnostics(disconnected, disconnected)["task-0"]
    assert len(report["candidate_components"]) == 2
    assert report["max_effective_resistance"] is None


def test_twelve_retained_bridges_are_repaired_without_replacing_any_old_pair():
    pool = candidates((4,) * 12)
    old = []
    for task in range(12):
        old.extend(edges(pool, [(0, 1), (1, 2), (0, 2), (2, 3)], task=task))
    for row in old:
        row.update(role="consensus", target_total_distinct=3, target_new_distinct=1)
    assert sum(len(r["bridges"]) for r in graph_diagnostics(pool, old).values()) == 12
    repaired = extend_pairs(pool, old, len(old) + 12, seed=5)
    assert repaired[:len(old)] == old
    assert_safe_graphs(pool, repaired)


@pytest.mark.parametrize("domain,sizes", [
    ("video_edit", (22,) * 25 + (23,) * 25 + (21,) * 11 + (19, 20)),
    ("interior_3d", (15,) * 14 + (14,) * 6 + (17,) * 12 + (18,) * 4 + (16,) * 14),
])
def test_synthetic_full_manifest_sizes_at_1500_and_1800_edges(domain, sizes):
    # Same graph-size histogram as the frozen frame, but entirely synthetic IDs.
    pool = candidates(sizes, domain=domain)
    low = extend_pairs(pool, [], 1500, seed=20261014)
    high = extend_pairs(pool, low, 1800, seed=20261014)
    assert len(low) == 1500 and len(high) == 1800 and high[:1500] == low
    low_reports = assert_safe_graphs(pool, low)
    high_reports = assert_safe_graphs(pool, high)
    for key in low_reports:
        assert high_reports[key]["selected_edges"] >= low_reports[key]["selected_edges"]
        assert high_reports[key]["max_effective_resistance"] <= low_reports[key]["max_effective_resistance"] + 1e-9
