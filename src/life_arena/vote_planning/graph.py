"""Append-only, outcome-blind greedy design on each task's frozen artifact graph.

Candidate endpoints define the vertex universe; artifacts absent from every
candidate cannot be diagnosed here. Unique edges have unit conductance, regardless
of old vote targets: resistance is a structural equal-information approximation,
not calibrated rating variance. No prior connects disconnected components.

Complete graphs start with a seeded random cycle (two vertices need one edge).
Sparse starts try bounded greedy cycles and explicitly fail if none is found;
that failure is not a Hamiltonian impossibility proof. Existing edges are never
replaced. Repair and minimax-resistance augmentation are heuristics, not globally
optimal designs or minimum-cardinality bridge repairs.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import math
import random

import numpy as np


class _Task:
    def __init__(self, rows):
        self.rows = sorted(rows, key=lambda r: r["pair_id"])
        self.nodes = sorted({r[k] for r in rows for k in ("artifact_a", "artifact_b")})
        index = {node: i for i, node in enumerate(self.nodes)}
        self.edges = np.array([(index[r["artifact_a"]], index[r["artifact_b"]]) for r in self.rows])
        self.selected = set()
        self.weight = float(rows[0].get("task_weight", 1))
        self.domain = rows[0]["domain"]
        if not math.isfinite(self.weight) or self.weight <= 0 or any(
                float(r.get("task_weight", 1)) != self.weight or r["domain"] != self.domain for r in rows):
            raise ValueError("Each task requires one positive finite weight and one domain")

    def structure(self, selected=None):
        selected = self.selected if selected is None else selected
        adjacency = [[] for _ in self.nodes]
        for edge in sorted(selected):
            a, b = self.edges[edge]
            adjacency[a].append((b, edge))
            adjacency[b].append((a, edge))
        discovery, low = [-1] * len(self.nodes), [0] * len(self.nodes)
        components, bridges = [], set()
        clock = 0

        def visit(node, parent, component):
            nonlocal clock
            discovery[node] = low[node] = clock
            clock += 1
            component.append(node)
            for other, edge in adjacency[node]:
                if edge == parent:
                    continue
                if discovery[other] < 0:
                    visit(other, edge, component)
                    low[node] = min(low[node], low[other])
                    if low[other] > discovery[node]:
                        bridges.add(edge)
                else:
                    low[node] = min(low[node], discovery[other])

        for node in range(len(self.nodes)):
            if discovery[node] < 0:
                component = []
                visit(node, None, component)
                components.append(sorted(component))
        return components, bridges

    def spectrum(self, weights=None):
        laplacian = np.zeros((len(self.nodes), len(self.nodes)))
        for edge in self.selected:
            a, b = self.edges[edge]
            weight = 1 if weights is None else weights[edge]
            laplacian[a, a] += weight
            laplacian[b, b] += weight
            laplacian[a, b] -= weight
            laplacian[b, a] -= weight
        return np.linalg.eigh(laplacian)


def _prepare(candidates, rows):
    grouped, identities, seen_edges = defaultdict(list), {}, set()
    for row in candidates:
        pair = row["pair_id"]
        edge = (row["task_id"], *sorted((row["artifact_a"], row["artifact_b"])))
        if pair in identities or edge in seen_edges or edge[1] == edge[2]:
            raise ValueError("Candidate IDs and undirected task edges must be unique and non-self")
        identities[pair] = row
        seen_edges.add(edge)
        grouped[row["task_id"]].append(row)
    tasks = {key: _Task(grouped[key]) for key in sorted(grouped)}
    locations = {r["pair_id"]: (key, i) for key, task in tasks.items() for i, r in enumerate(task.rows)}
    for row in rows:
        if row.get("pair_id") not in identities:
            raise ValueError("Existing row is outside the frozen candidates")
        candidate = identities[row["pair_id"]]
        for key in ("task_id", "artifact_a", "artifact_b", "revision_a", "revision_b",
                    "contestant_a", "contestant_b", "domain"):
            if key in row and row[key] != candidate.get(key):
                raise ValueError(f"Existing row changes frozen identity field {key}")
        key, edge = locations[row["pair_id"]]
        if edge in tasks[key].selected:
            raise ValueError("Duplicate existing pair")
        tasks[key].selected.add(edge)
    return tasks


def _cycle(task, seed, task_id):
    n = len(task.nodes)
    edge_ids = {tuple(sorted(edge)): i for i, edge in enumerate(task.edges)}
    if n == 2:
        return [0]
    rng = random.Random(f"{seed}:{task_id}:cycle")
    if len(task.rows) == n * (n - 1) // 2:
        order = rng.sample(range(n), n)
    else:
        neighbors = [set() for _ in range(n)]
        for a, b in task.edges:
            neighbors[a].add(b)
            neighbors[b].add(a)
        for _ in range(max(32, 2 * n)):
            order = [rng.randrange(n)]
            remaining = set(range(n)) - set(order)
            while remaining:
                choices = sorted(neighbors[order[-1]] & remaining)
                if not choices:
                    break
                order.append(rng.choice(choices))
                remaining.remove(order[-1])
            if not remaining and order[0] in neighbors[order[-1]]:
                break
        else:
            raise ValueError(f"Task {task_id}: no legal cycle found by bounded greedy search; "
                             "not a proof of impossibility; inspect graph_diagnostics")
    return [edge_ids[tuple(sorted((order[i], order[(i + 1) % n])))] for i in range(n)]


def _resistance(task, weights=None):
    values, vectors = task.spectrum(weights)
    # Planning calls this on connected unit graphs. Dispatch may pass observed
    # vote conductances; disconnected components are ranked separately before
    # this within-component information score, never connected with a prior.
    positive = values > max(1e-12, float(values.max(initial=0)) * 1e-12)
    inverse = (vectors[:, positive] / values[positive]) @ vectors[:, positive].T
    diagonal = np.diag(inverse)
    return inverse, diagonal[:, None] + diagonal[None, :] - 2 * inverse


def extend_pairs(candidates, existing_rows, desired_total, *, seed=0, allow_skeleton_growth=False):
    """Return old rows unchanged/in order, followed by newly selected candidate rows.

    Call separately per domain for per-domain budgets. Task quotas are allocated
    incrementally by (selected + .5) / task_weight, subject to the repaired skeleton
    and capacity. The sequence does not depend on the final budget: same-seed
    budget increases preserve prefixes, including when extending a previous result.

    By default a zero-addition request returns the old rows even if their graph is
    deficient, and a budget below the retained/greedily repaired skeleton is rejected.
    With allow_skeleton_growth, always repair the skeleton and retain it in full,
    even beyond desired_total; the caller must check its own classified budget.
    This heuristic's requirement is NOT the globally smallest augmentation.
    New rows do not set role or review targets. Sampling probabilities are null:
    seeded cycles and constrained tie-breaking are not claimed inclusion weights.
    """
    candidates, existing_rows = list(candidates), list(existing_rows)
    if isinstance(desired_total, bool) or not isinstance(desired_total, int):
        raise ValueError("desired_total must be an integer")
    if not len(existing_rows) <= desired_total <= len(candidates):
        raise ValueError("desired_total cannot remove old rows or exceed candidate capacity")
    tasks = _prepare(candidates, existing_rows)
    if desired_total == len(existing_rows) and not allow_skeleton_growth:
        return deepcopy(existing_rows)
    lower_bound = sum(max(len(task.selected), 1 if len(task.nodes) == 2 else len(task.nodes))
                      for task in tasks.values())
    if desired_total < lower_bound and not allow_skeleton_growth:
        raise ValueError(f"desired_total below skeleton lower bound {lower_bound}")
    result = deepcopy(existing_rows)
    opponent_counts = Counter()

    def opponents(row):
        return row["domain"], *sorted((row["contestant_a"], row["contestant_b"]))

    for task in tasks.values():
        opponent_counts.update(opponents(task.rows[i]) for i in task.selected)
    priority = lambda identity: sha256(f"{seed}:{identity}".encode()).digest()

    def next_task(keys):
        return min(keys, key=lambda key: ((len(tasks[key].selected) + .5) / tasks[key].weight,
                                         priority(key)))

    def choose(task, pool, scores=None):
        if scores is not None:
            best = float(min(scores))
            pool = [i for i, score in zip(pool, scores)
                    if math.isclose(float(score), best, rel_tol=0, abs_tol=1e-10)]
        return min(pool, key=lambda i: (opponent_counts[opponents(task.rows[i])],
                                       priority(task.rows[i]["pair_id"])))

    def add(key, edge, reason):
        task = tasks[key]
        row = deepcopy(task.rows[edge])
        row.update(selection_reason=reason, selection_seed=seed,
                   selection_probability_conditional=None, inclusion_probability=None)
        result.append(row)
        task.selected.add(edge)
        opponent_counts[opponents(row)] += 1

    cycles = {key: _cycle(task, seed, key) for key, task in tasks.items() if not task.selected}
    while cycles:
        key = next_task(cycles)
        add(key, cycles[key].pop(0), "seeded legal task cycle; two vertices use their only edge")
        if not cycles[key]:
            del cycles[key]

    structures = {key: task.structure() for key, task in tasks.items()}
    for stage in ("connect", "bridge"):
        while True:
            needed = [key for key, (components, bridges) in structures.items()
                      if (len(components) > 1 if stage == "connect" else bridges and len(tasks[key].nodes) > 2)]
            if not needed:
                break
            key = next_task(needed)
            task = tasks[key]
            pool = sorted(set(range(len(task.rows))) - task.selected)
            components, bridges = structures[key]
            if stage == "connect":
                membership = {node: i for i, group in enumerate(components) for node in group}
                pool = [i for i in pool if membership[task.edges[i, 0]] != membership[task.edges[i, 1]]]
                scores = [-len(components[membership[task.edges[i, 0]]]) *
                          len(components[membership[task.edges[i, 1]]]) for i in pool]
            else:
                gains = np.zeros(len(task.rows), dtype=int)
                for bridge in bridges:
                    groups, _ = task.structure(task.selected - {bridge})
                    side = set(groups[0])
                    gains += np.array([(a in side) != (b in side) for a, b in task.edges])
                pool = [i for i in pool if gains[i] > 0]
                scores = [-gains[i] for i in pool]
            if not pool:
                raise ValueError(f"Task {key}: frozen candidates cannot {stage} the retained graph; "
                                 "inspect graph_diagnostics")
            add(key, choose(task, pool, scores), "connect task components" if stage == "connect"
                else "remove the most task bridges before information augmentation")
            structures[key] = task.structure()
    if len(result) > desired_total and not allow_skeleton_growth:
        raise ValueError(f"desired_total below greedy retained skeleton {len(result)}; "
                         "this is not a globally minimal augmentation bound")

    while len(result) < desired_total:
        key = next_task([key for key, task in tasks.items() if len(task.selected) < len(task.rows)])
        task = tasks[key]
        pool = sorted(set(range(len(task.rows))) - task.selected)
        inverse, resistance = _resistance(task)
        a, b = task.edges[pool].T
        direction = (inverse[:, a] - inverse[:, b]).T
        updated = resistance[None, :, :] - (direction[:, :, None] - direction[:, None, :]) ** 2 / (
            1 + resistance[a, b])[:, None, None]
        scores = updated.max(axis=(1, 2))
        add(key, choose(task, pool, scores),
            "minimize task worst effective resistance; cross-task opponent balance breaks ties")
    return result


def graph_diagnostics(candidates, rows):
    """Per-task structural diagnostics; bridges are canonical pair IDs, no priors."""
    tasks = _prepare(list(candidates), list(rows))
    result = {}
    for key, task in tasks.items():
        components, bridges = task.structure()
        available_components, unavoidable = task.structure(range(len(task.rows)))
        degrees = Counter(node for edge in task.selected for node in task.edges[edge])
        warnings = []
        if len(task.nodes) == 2:
            warnings.append("two vertices: a connected simple graph necessarily has a bridge")
        if len(components) > 1:
            warnings.append("selected graph disconnected: cross-component resistance is undefined")
        if bridges:
            warnings.append("selected graph has bridges")
        if len(available_components) > 1:
            warnings.append("frozen candidate graph cannot connect all vertices")
        if unavoidable:
            warnings.append("frozen candidates contain unavoidable bridges")
        if len(task.rows) != len(task.nodes) * (len(task.nodes) - 1) // 2:
            warnings.append("sparse candidates: a legal Hamiltonian cycle is not guaranteed")
        eigenvalues, _ = task.spectrum()
        result[key] = {"domain": task.domain, "nodes": list(task.nodes),
                       "selected_edges": len(task.selected), "candidate_edges": len(task.rows),
                       "components": [[task.nodes[i] for i in group] for group in components],
                       "bridges": sorted(task.rows[i]["pair_id"] for i in bridges),
                       "min_degree": min(degrees[i] for i in range(len(task.nodes))),
                       "lambda2": max(0., float(eigenvalues[1])) if len(components) == 1 else 0.,
                       "max_effective_resistance": float(_resistance(task)[1].max()) if len(components) == 1 else None,
                       "candidate_components": [[task.nodes[i] for i in group] for group in available_components],
                       "unavoidable_bridges": sorted(task.rows[i]["pair_id"] for i in unavoidable),
                       "information_model": "unit conductance per unique edge; no rating/target-count weighting",
                       "warnings": warnings}
    return result
