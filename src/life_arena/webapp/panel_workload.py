"""Work done comes from surviving votes; work left comes from open lists.

Keep these facts separate: retiring or closing a list cannot undo a submission,
and a dangling completion marker cannot recreate a deleted vote.
"""
from __future__ import annotations

from collections import Counter
import sqlite3
from typing import Any

from life_arena.webapp import panel_pool


# A skip is a submission, but not a judgement for scoring or quality metrics.
SKIP_CHOICE = "skipped"

# Shared by the dimensional report and personal totals: every surviving vote
# counts, including repeats and votes whose assignment no longer exists.
_VOTE_TOTALS_SQL = """
    COUNT(*) AS done,
    COUNT(*) FILTER (WHERE choice=?) AS skipped,
    COUNT(*) FILTER (WHERE choice!=?) AS voted
"""

# The same outstanding-work predicate used by pending_assignment_ids. Retirement
# is applied separately so read-only databases without that table still work.
PENDING_ASSIGNMENT_SQL = (
    "r.status='open' AND a.vote_id IS NULL AND a.completed_at IS NULL"
    " AND NOT EXISTS (SELECT 1 FROM panel_votes v WHERE v.assignment_id=a.assignment_id)"
)


def vote_counts(conn: sqlite3.Connection, *, voter_id: str | None = None,
                domain: str | None = None) -> list[dict[str, Any]]:
    """Count each real vote once, attributed only through its assignment_id."""
    scope, params = [], []
    if voter_id is not None:
        scope.append("v.voter_id=?")
        params.append(voter_id)
    if domain:
        scope.append("t.domain=?")
        params.append(domain)
    where = " AND ".join(scope) or "1=1"
    # A scalar lookup keeps SQLite from evaluating the JSON expression on a
    # LEFT JOIN's null row. Even unassigned votes only read indexed metadata.
    rows = conn.execute(f"""
        WITH entries AS MATERIALIZED (
            SELECT a.round_id, v.voter_id AS reviewer_id,
                   (SELECT CASE WHEN json_type(b.row_json, '$.batch_version') IS NULL
                                THEN b.plan_version ELSE json_extract(b.row_json, '$.batch_version') END
                      FROM panel_assignments b INDEXED BY idx_panel_progress_assignments
                     WHERE b.assignment_id=v.assignment_id) AS batch_version,
                   COALESCE(t.domain, '') AS domain,
                   CASE WHEN a.assignment_id IS NOT NULL THEN a.kind
                        WHEN v.repeat_of IS NOT NULL THEN 'repeat' ELSE 'first' END AS kind,
                   COALESCE(a.repeat_stratum, '') AS repeat_stratum, v.choice
              FROM panel_votes v
              LEFT JOIN panel_assignments a INDEXED BY idx_panel_progress_assignments
                     ON a.assignment_id=v.assignment_id
              LEFT JOIN panel_tasks t ON t.task_id=v.task_id
             WHERE {where}
        )
        SELECT round_id,batch_version,reviewer_id,domain,kind,repeat_stratum,
               {_VOTE_TOTALS_SQL}
          FROM entries
         GROUP BY round_id,batch_version,reviewer_id,domain,kind,repeat_stratum
    """, (*params, SKIP_CHOICE, SKIP_CHOICE)).fetchall()
    return [dict(row, rows=row["done"], created=0, retired=0, remaining=0,
                 blocked_repeat=0, repaired=0) for row in rows]


def assignment_counts(conn: sqlite3.Connection, *, active_filter: str,
                      voter_id: str | None = None,
                      domain: str | None = None) -> list[dict[str, Any]]:
    """Physical list history and outstanding work, never inferred submissions."""
    scope, params = [], []
    if voter_id is not None:
        # The existing reviewer index finds just this person's ids. Probe the
        # progress index by those ids to read its JSON projections, not every
        # reviewer's list or this person's full row_json.
        scope.append("a.assignment_id IN (SELECT assignment_id FROM panel_assignments"
                     " WHERE reviewer_id=?)")
        params.append(voter_id)
    if domain:
        scope.append("t.domain=?")
        params.append(domain)
    where = " AND ".join(scope) or "1=1"
    # A handover retires the owner's row and inserts the receiver's copy of the
    # same published slot. Count that slot once, on the row still carrying it,
    # so a claim neither creates nor withdraws work. Without a retirement table
    # there is no pool and nothing was handed over.
    handed_over = ("EXISTS (SELECT 1 FROM panel_assignment_retirements h"
                   " WHERE h.assignment_id=a.assignment_id AND h.reason IN"
                   f" ({','.join(map(repr, panel_pool.HANDOVER_REASONS))}))"
                   if active_filter else "0")
    # The dispatch index covers pending state; the progress index covers batch
    # metadata. Scan them separately instead of fetching completed_at from every
    # wide list row. CROSS JOIN keeps assignments as the outer scan, rather than
    # a non-covering lookup by round. Rowid preserves nullable assignment IDs;
    # old read-only schemas still work. Never materialize the stored row_json.
    rows = conn.execute(f"""
        WITH pending AS MATERIALIZED (
            SELECT a.rowid AS assignment_rowid
              FROM panel_assignments a CROSS JOIN panel_rounds r
              LEFT JOIN panel_tasks t ON t.task_id=a.task_id
             WHERE r.round_id=a.round_id AND {PENDING_ASSIGNMENT_SQL} AND {where}
        ), entries AS MATERIALIZED (
            SELECT a.round_id, a.reviewer_id,
                   CASE WHEN json_type(a.row_json, '$.batch_version') IS NULL
                        THEN a.plan_version ELSE json_extract(a.row_json, '$.batch_version') END
                        AS batch_version,
                   COALESCE(t.domain, '') AS domain, a.kind,
                   COALESCE(a.repeat_stratum, '') AS repeat_stratum,
                   (1=1{active_filter}) AS active,
                   {handed_over} AS handed_over,
                   (p.assignment_rowid IS NOT NULL) AS pending,
                   sv.choice AS source_choice,
                   json_extract(a.row_json, '$.replaces_assignment_id') AS replaces_assignment_id
              FROM panel_assignments a INDEXED BY idx_panel_progress_assignments
              JOIN panel_rounds r ON r.round_id=a.round_id
              LEFT JOIN pending p ON p.assignment_rowid=a.rowid
              LEFT JOIN panel_tasks t ON t.task_id=a.task_id
              LEFT JOIN panel_assignments s INDEXED BY idx_panel_progress_assignments
                     ON s.assignment_id=a.repeat_source_assignment_id
              LEFT JOIN panel_votes sv INDEXED BY idx_panel_progress_votes ON sv.vote_id=s.vote_id
             WHERE {where}
        )
        SELECT round_id,batch_version,reviewer_id,domain,kind,repeat_stratum,
               COUNT(*) FILTER (WHERE NOT handed_over) AS created,
               COUNT(*) FILTER (WHERE NOT active AND NOT handed_over) AS retired,
               COUNT(*) FILTER (WHERE active AND pending) AS remaining,
               COUNT(*) FILTER (WHERE active AND pending AND kind='repeat'
                                AND source_choice IN (?, 'skip')) AS blocked_repeat,
               COUNT(*) FILTER (WHERE replaces_assignment_id IS NOT NULL
                                AND replaces_assignment_id NOT IN ('', 0)) AS repaired
          FROM entries
         GROUP BY round_id,batch_version,reviewer_id,domain,kind,repeat_stratum
    """, (*params, *params, SKIP_CHOICE)).fetchall()
    return [dict(row, rows=row["remaining"], done=0, skipped=0, voted=0) for row in rows]


def held_counts(conn: sqlite3.Connection, *, active_filter: str) -> list[dict[str, Any]]:
    """Count pending served tabs and durable previews, not unclaimed ownership."""
    from .panel import votable_contestants

    has_window = conn.execute("SELECT 1 FROM sqlite_master WHERE name='panel_pool_window'").fetchone()
    preview = (" OR a.assignment_id IN (SELECT assignment_id FROM panel_pool_window)"
               if has_window else "")
    # Scan the dispatch projection, then read batch metadata for held rows only.
    # Do not touch historical row_json payloads or require a new index on old sites.
    rows = conn.execute(f"""
        WITH held AS MATERIALIZED (
            SELECT a.assignment_id,a.round_id,a.reviewer_id,a.task_id,
                   json_extract(a.row_json, '$.artifact_a') AS artifact_a,
                   json_extract(a.row_json, '$.artifact_b') AS artifact_b
              FROM panel_assignments a CROSS JOIN panel_rounds r
             WHERE r.round_id=a.round_id AND {PENDING_ASSIGNMENT_SQL}{active_filter}
               AND (a.served_at IS NOT NULL{preview})
        )
        SELECT h.*, CASE WHEN json_type(b.row_json, '$.batch_version') IS NULL
                         THEN b.plan_version ELSE json_extract(b.row_json, '$.batch_version') END AS batch_version
          FROM held h JOIN panel_tasks t ON t.task_id=h.task_id AND t.retired_at IS NULL
          JOIN panel_assignments b INDEXED BY idx_panel_progress_assignments
               ON b.assignment_id=h.assignment_id
    """).fetchall()
    if not rows:
        return []
    # The dispatch eligibility rule, applied to the held runs only.
    votable = votable_contestants(
        conn, {r[k] for r in rows for k in ('artifact_a', 'artifact_b') if r[k] is not None})
    counts = Counter((r['round_id'], r['reviewer_id'], r['batch_version']) for r in rows
                     if r['artifact_a'] in votable and r['artifact_b'] in votable)
    return [dict(round_id=rnd, reviewer_id=who, batch_version=batch, in_hand=n)
            for (rnd, who, batch), n in counts.items()]


def personal_totals(conn: sqlite3.Connection, *, voter_id: str,
                    active_filter: str) -> dict[str, int]:
    """Only the three personal counters, without list/report dimensions."""
    votes = conn.execute(
        f"SELECT {_VOTE_TOTALS_SQL} FROM panel_votes WHERE voter_id=?",
        (SKIP_CHOICE, SKIP_CHOICE, voter_id),
    ).fetchone()
    remaining = conn.execute(
        "SELECT COUNT(*) FROM panel_assignments a"
        " JOIN panel_rounds r ON r.round_id=a.round_id"
        f" WHERE a.reviewer_id=? AND {PENDING_ASSIGNMENT_SQL}{active_filter}",
        (voter_id,),
    ).fetchone()[0]
    return {"voted": votes["voted"], "skipped": votes["skipped"], "remaining": remaining}


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine vote and assignment facts by domain and reviewer identity."""
    counts = {k: 0 for k in ("created", "retired", "rows", "done", "skipped",
                             "voted", "remaining", "blocked_repeat", "repaired")}
    groups, people = {}, {}
    for row in items:
        group = (row["domain"], row["kind"], row["repeat_stratum"])
        targets = [counts, groups.setdefault(group, dict.fromkeys(counts, 0))]
        if row["reviewer_id"] is not None:
            targets.append(people.setdefault(row["reviewer_id"], dict.fromkeys(counts, 0)))
        for target in targets:
            for key in counts:
                target[key] += row[key]
    return {
        **counts, "reviewers": len(people),
        "groups": [{"domain": d, "kind": k, "repeat_stratum": st or None, **g}
                   for (d, k, st), g in sorted(groups.items())],
        "lists": [{"reviewer_id": who, **p} for who, p in sorted(people.items())],
    }


def current_totals(items: list[dict[str, Any]]) -> dict[str, Any]:
    totals = summarize(items)
    # Keep anyone with real submissions or outstanding work, regardless of
    # account status. Fully withdrawn, unsubmitted lists are only history.
    totals["lists"] = [p for p in totals["lists"] if p["rows"]]
    totals["reviewers"] = len(totals["lists"])
    totals["reviewers_finished"] = sum(p["done"] == p["rows"] for p in totals["lists"])
    totals["reviewers_not_started"] = sum(p["done"] == 0 for p in totals["lists"])
    return totals
