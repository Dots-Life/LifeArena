"""Outcome-blind, on-demand dispatch of explicitly approved finite capacity.

Assignments retain immutable publication/ownership history, not personal quotas.
A claim transfers one unheld pool entry by retirement and materialization; the
current task and two previews stay durable. No lease or synthetic completion.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import uuid

from life_arena.vote_planning.dispatch import next_assignment
from life_arena.vote_planning.graph import _Task, _resistance


BOUNDARY = ("旧版预取未持久化：保护当前题及旧逻辑预测的后两份，"
            "不代表已知浏览器缓存；预测复评只有真实资格满足后才进入窗口。")
# A claim, like the earlier two-way exchange, hands one published slot to another
# reviewer; a repair replaces a repeat for the same reviewer.
HANDOVER_REASONS = ("pool_exchange", "pool_claim")
RUNTIME_REASONS = (*HANDOVER_REASONS, "pool_repeat_repair")


def installed(conn):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name='panel_pool_operations'").fetchone() is not None


def enabled(conn):
    return installed(conn) and conn.execute("SELECT 1 FROM panel_pool_operations LIMIT 1").fetchone() is not None


def participates(conn, reviewer):
    """Account provisioning approves reviewers; membership rows never grant or deny dispatch."""
    return enabled(conn) and conn.execute(
        "SELECT 1 FROM panel_users WHERE user_id=? AND active=1 AND role='evaluator'",
        (reviewer,)).fetchone() is not None


def schema(conn):
    # Explicit enable creates the pool. Startup may upgrade indexes only when
    # its tables already exist; an ordinary legacy site remains disabled.
    coverage_columns = tuple(r[2] for r in conn.execute('PRAGMA index_info(idx_pool_coverage)'))
    if coverage_columns == ('task_id', 'repeat_of', 'choice', 'run_a', 'run_b', 'voter_id'):
        conn.execute('DROP INDEX idx_pool_coverage')
    existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    for sql in (
        "CREATE TABLE IF NOT EXISTS panel_pool_operations (operation TEXT PRIMARY KEY, request_hash TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS panel_pool_members (round_id TEXT NOT NULL, reviewer_id TEXT NOT NULL, PRIMARY KEY(round_id,reviewer_id))",
        "CREATE INDEX IF NOT EXISTS idx_pool_members_reviewer ON panel_pool_members(reviewer_id,round_id)",
        "CREATE TABLE IF NOT EXISTS panel_pool_entries (assignment_id TEXT PRIMARY KEY)",
        "CREATE TABLE IF NOT EXISTS panel_pool_repeat_slots (slot_id TEXT PRIMARY KEY, round_id TEXT NOT NULL,"
        " plan_version INTEGER NOT NULL, row_json TEXT NOT NULL, assignment_id TEXT UNIQUE)",
        "CREATE INDEX IF NOT EXISTS idx_pool_repeat_slots_pending ON panel_pool_repeat_slots(round_id,slot_id)"
        " WHERE assignment_id IS NULL",
        "CREATE TABLE IF NOT EXISTS panel_pool_pins (assignment_id TEXT PRIMARY KEY, reason TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS panel_pool_window (reviewer_id TEXT NOT NULL, position INTEGER NOT NULL CHECK(position BETWEEN 0 AND 2), assignment_id TEXT NOT NULL UNIQUE, PRIMARY KEY(reviewer_id,position))",
        "CREATE INDEX IF NOT EXISTS idx_pool_first_identity ON panel_assignments(reviewer_id,kind,run_a,run_b,assignment_id)",
        "CREATE INDEX IF NOT EXISTS idx_pool_coverage ON panel_votes(task_id,repeat_of,run_a,run_b,choice)",
        "CREATE INDEX IF NOT EXISTS idx_pool_pending ON panel_assignments(assignment_id,round_id,reviewer_id,"
        "sequence_no,pair_id,task_id,run_a,run_b,shown_left,kind,served_at,vote_id,completed_at)"
        " WHERE vote_id IS NULL AND completed_at IS NULL",
    ):
        conn.execute(sql)
    for name in ('idx_pool_coverage', 'idx_pool_pending'):
        if name not in existing:
            conn.execute('ANALYZE ' + name)


def reserve_repeat_slots(conn, *, round_id, version, plan_id, slots):
    """Register only this publication's explicit finite source-less repeat budget."""
    if not slots:
        return
    schema(conn)  # Tables alone never enable dispatch; approval still requires operations.
    published = conn.execute(
        "SELECT DISTINCT plan_version FROM panel_pool_repeat_slots WHERE round_id=?"
        " AND json_extract(row_json,'$.plan_id')=?", (round_id, plan_id)).fetchall()
    if len(published) > 1:
        raise ValueError('同一批准计划已有多个复评预算批次')
    if published:
        version = published[0][0]  # Generic publication replay may create another version.
    expected = {}
    for group, spec in enumerate(slots):
        scope = spec.get('repeat_contestant_ids')
        gap, intervening = spec['min_repeat_gap_seconds'], spec['min_intervening_firsts']
        if (not isinstance(spec['domain'], str) or not spec['domain']
                or spec['repeat_stratum'] not in ('overlap', 'nonoverlap')
                or type(spec['count']) is not int or spec['count'] < 1
                or type(gap) not in (int, float) or not math.isfinite(gap) or gap < 0
                or type(intervening) is not int or intervening < 0
                or (scope is not None and (not isinstance(scope, list) or not scope
                    or any(not isinstance(value, str) or not value for value in scope)
                    or len(set(scope)) != len(scope)))):
            raise ValueError('待补复评名额的范围、数量或间隔不合法')
        frozen = json.dumps(dict(spec, plan_id=plan_id, batch_version=version), sort_keys=True)
        for number in range(spec['count']):
            identity = json.dumps([round_id, version, group, number])
            sid = 'repeat-slot-' + hashlib.sha256(identity.encode()).hexdigest()[:24]
            expected[sid] = frozen
    existing = {r[0]: r[1] for r in conn.execute(
        "SELECT slot_id,row_json FROM panel_pool_repeat_slots WHERE round_id=? AND plan_version=?",
        (round_id, version))}
    if existing:
        if existing != expected:
            raise ValueError('同一批次已登记不同的待补复评名额')
        return
    conn.executemany("INSERT INTO panel_pool_repeat_slots VALUES (?,?,?,?,NULL)",
                     [(sid, round_id, version, frozen) for sid, frozen in expected.items()])


def pending_repeat_slots(conn):
    return [dict(r, kind='repeat', reviewer_id=None, sequence_no=0, served_at=None)
            for r in conn.execute(
                "SELECT s.slot_id AS assignment_id,s.round_id,s.plan_version,s.row_json,"
                " json_extract(s.row_json,'$.repeat_stratum') AS repeat_stratum"
                " FROM panel_pool_repeat_slots s JOIN panel_rounds r ON r.round_id=s.round_id"
                " WHERE r.status='open' AND s.assignment_id IS NULL"
                " AND EXISTS (SELECT 1 FROM panel_pool_members m WHERE m.round_id=s.round_id)"
                " ORDER BY s.slot_id")]


def repeat_slot_counts(conn):
    """Unmaterialized slots count once globally, never as somebody's workload."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='panel_pool_repeat_slots'").fetchone() is None:
        return []
    rows = conn.execute(
        "SELECT s.round_id,s.plan_version AS batch_version,json_extract(s.row_json,'$.domain') AS domain,"
        " json_extract(s.row_json,'$.repeat_stratum') AS repeat_stratum,COUNT(*) AS created,"
        " COUNT(*) FILTER (WHERE r.status='open') AS remaining,"
        " COUNT(*) FILTER (WHERE r.status!='open') AS retired"
        " FROM panel_pool_repeat_slots s JOIN panel_rounds r ON r.round_id=s.round_id"
        " WHERE s.assignment_id IS NULL GROUP BY s.round_id,s.plan_version,domain,repeat_stratum")
    return [dict(r, reviewer_id=None, kind='repeat', rows=r['remaining'], done=0, voted=0,
                 skipped=0, blocked_repeat=0, repaired=0) for r in rows]


def window_ids(conn):
    if not enabled(conn):
        return set()
    return {r[0] for r in conn.execute("SELECT assignment_id FROM panel_pool_window")}


def enroll(conn, rows):
    """The existing publisher's approved new rows are also new pool capacity."""
    if not enabled(conn):
        return
    conn.executemany("INSERT OR IGNORE INTO panel_pool_members VALUES (?,?)",
                     [(r['round_id'], r['reviewer_id']) for r in rows])
    conn.executemany("INSERT OR IGNORE INTO panel_pool_entries VALUES (?)",
                     [(r['assignment_id'],) for r in rows])


def repaired(conn, old_id, row):
    if enabled(conn):
        pooled = conn.execute("SELECT 1 FROM panel_pool_entries WHERE assignment_id=?", (old_id,)).fetchone()
        withdrawn(conn, [old_id])
        if pooled:
            conn.execute("INSERT INTO panel_pool_entries VALUES (?)", (row['assignment_id'],))


def completed(conn, assignment_id):
    if enabled(conn):
        conn.execute("DELETE FROM panel_pool_entries WHERE assignment_id=?", (assignment_id,))
        conn.execute("DELETE FROM panel_pool_window WHERE assignment_id=?", (assignment_id,))
        conn.execute("DELETE FROM panel_pool_pins WHERE assignment_id=?", (assignment_id,))


def withdrawn(conn, assignment_ids):
    if enabled(conn):
        ids = json.dumps(sorted(assignment_ids))
        for table in ('panel_pool_entries', 'panel_pool_window', 'panel_pool_pins'):
            conn.execute(f"DELETE FROM {table} WHERE assignment_id IN (SELECT value FROM json_each(?))", (ids,))


def check_submission(conn, reviewer, assignment_id):
    if not participates(conn, reviewer):
        return
    # Only current is marked served in pool mode. Older implementations could
    # already have multiple outstanding served rows; migration must not revoke
    # those existing browser tabs' submission rights.
    served = conn.execute("SELECT served_at FROM panel_assignments WHERE assignment_id=?", (assignment_id,)).fetchone()
    if not served or served[0] is None:
        raise ValueError("只能提交已领取的当前题；预加载不等于领取")


def _legacy_window(store, conn, who, inputs=None):
    """Old-order current and two previews, only for a task still open on a pre-pool page.

    A reviewer with nothing claimed outside a durable window has no old page to
    protect; reserving predicted rows for them would only strand capacity.
    """
    inputs = inputs or store._dispatch_inputs(who, conn=conn)
    held = window_ids(conn)
    on_screen = [r for r in inputs.rows if r['served_at'] and not r['vote_id']
                 and r['assignment_id'] not in held]
    if not on_screen:
        return inputs, []
    current = next_assignment(inputs.rows, inputs.completions,
        now=datetime.now(timezone.utc).timestamp(),
        active_assignment_id=max(on_screen, key=lambda r: r['served_at'])['assignment_id'],
        unavailable_pair_ids=inputs.unavailable)
    predicted = [] if current is None else [current, *store._upcoming_rows(inputs, current['assignment_id'], 2)]
    return inputs, predicted


def preserve_window(store, conn, who, extra_pins=(), inputs=None):
    """Keep a still-open pre-pool page valid before its rows can move or new work arrives."""
    if not enabled(conn):
        return
    conn.executemany("INSERT OR IGNORE INTO panel_pool_pins VALUES (?,'migration_preview')",
                     [(aid,) for aid in extra_pins])
    if conn.execute("SELECT 1 FROM panel_pool_window WHERE reviewer_id=?", (who,)).fetchone():
        return
    inputs, predicted = _legacy_window(store, conn, who, inputs)
    conn.executemany("INSERT OR IGNORE INTO panel_pool_pins VALUES (?,'migration_preview')",
                     [(r['assignment_id'],) for r in predicted])
    selected = []
    for row in predicted:
        eligible = next_assignment(inputs.rows, inputs.completions,
            now=datetime.now(timezone.utc).timestamp(),
            active_assignment_id=row['assignment_id'] if row['served_at'] else None,
            unavailable_pair_ids=inputs.unavailable,
            excluded_assignment_ids={r['assignment_id'] for r in inputs.rows if r['assignment_id'] != row['assignment_id']})
        if eligible is not None:
            selected.append(row)
    conn.executemany("INSERT INTO panel_pool_window VALUES (?,?,?)",
                     [(who, i, r['assignment_id']) for i, r in enumerate(selected)])


def preview(store, request):
    """Read-only, explicit scope. Freeze identities, not a guessed browser cache."""
    with store._session() as conn:
        conn.execute("BEGIN")
        round_id, reviewers = request['round_id'], request['reviewer_ids']
        versions = request['batch_versions']
        if (not reviewers or len(set(reviewers)) != len(reviewers) or not versions
                or len(set(versions)) != len(versions) or any(type(v) is not int or v < 1 for v in versions)):
            raise ValueError("必须明确无重复的评委名单及批准批次")
        if conn.execute("SELECT 1 FROM panel_rounds WHERE round_id=? AND status='open'", (round_id,)).fetchone() is None:
            raise ValueError("目标轮次不是开放轮次")
        available = {r[0] for r in conn.execute("SELECT version FROM panel_plan_versions WHERE round_id=?", (round_id,))}
        if not set(versions) <= available:
            raise ValueError("批准批次不存在")
        rows = [dict(r) for r in conn.execute(
            "SELECT a.assignment_id,a.reviewer_id FROM panel_assignments a"
            " WHERE a.round_id=? AND a.reviewer_id IN (SELECT value FROM json_each(?))"
            " AND COALESCE(json_extract(a.row_json,'$.batch_version'),a.plan_version) IN (SELECT value FROM json_each(?))"
            " AND a.vote_id IS NULL AND a.completed_at IS NULL"
            " AND NOT EXISTS (SELECT 1 FROM panel_votes v WHERE v.assignment_id=a.assignment_id)"
            + store._active_assignment_filter(conn) + " ORDER BY a.assignment_id",
            (round_id, json.dumps(reviewers), json.dumps(versions)))]
        protected = {}
        for who in reviewers:
            _, predicted = _legacy_window(store, conn, who)
            protected[who] = [r['assignment_id'] for r in predicted]
        return {'schema_version': 1, 'request': request, 'expected_state': store._replacement_state(conn),
                'assignment_ids': [r['assignment_id'] for r in rows], 'protected': protected,
                'boundary': BOUNDARY, 'summary': {'reviewers': len(reviewers), 'pending': len(rows),
                    'protected': sum(map(len, protected.values()))}}


def activate(store, proposal):
    request = proposal['request']
    digest = store._replacement_hash(proposal)
    with store._session() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if installed(conn):
            previous = conn.execute("SELECT request_hash FROM panel_pool_operations WHERE operation=?", (request['operation'],)).fetchone()
            if previous:
                if previous[0] != digest:
                    raise ValueError("同一启用操作已有不同冻结内容")
                return {'status': 'already_enabled', **proposal['summary'], 'boundary': BOUNDARY}
        if store._replacement_state(conn) != proposal['expected_state']:
            raise ValueError("批准范围或静态输入已变化，请重新预览")
        schema(conn)
        conn.execute("INSERT INTO panel_pool_operations VALUES (?,?)", (request['operation'], digest))
        conn.executemany("INSERT OR IGNORE INTO panel_pool_members VALUES (?,?)",
                         [(request['round_id'], who) for who in request['reviewer_ids']])
        # Progress may have advanced since preview. Never restore completed work.
        conn.execute("INSERT OR IGNORE INTO panel_pool_entries SELECT a.assignment_id FROM panel_assignments a"
                     " WHERE a.assignment_id IN (SELECT value FROM json_each(?)) AND a.vote_id IS NULL"
                     " AND a.completed_at IS NULL" + store._active_assignment_filter(conn),
                     (json.dumps(proposal['assignment_ids']),))
        for who, ids in proposal['protected'].items():
            # Safety pins can grow for activity since preview, not pool capacity.
            preserve_window(store, conn, who, ids)
        return {'status': 'enabled', **proposal['summary'], 'boundary': BOUNDARY}


def publication_rows(store, conn, round_id, rows):
    """Reconcile only runtime materializations, never changed approved capacity.

    New rows keep their approved IDs/pairs/people; their sequence numbers may
    advance past runtime history. A related duplicate or moved repeat source
    rejects publication rather than silently changing the approved assignment.
    """
    if not enabled(conn):
        return rows
    archive = {r['assignment_id']: dict(r) for r in conn.execute(
        "SELECT assignment_id,row_json FROM panel_assignments WHERE round_id=?", (round_id,))}
    retired = {r[0]: r[1] for r in conn.execute(
        "SELECT assignment_id,reason FROM panel_assignment_retirements WHERE round_id=?", (round_id,))}
    incoming = {r['assignment_id']: r for r in rows}
    result, new = [], []
    for row in rows:
        aid = row['assignment_id']
        if aid in archive:
            original = json.loads(archive[aid]['row_json'])
            if any(original.get(k) != row.get(k) for k in store._ROW_IDENTITY):
                raise ValueError("已发布任务内容不能更改")
            if retired.get(aid) in RUNTIME_REASONS:
                continue
            result.append(row)
        else:
            new.append(dict(row))
    for aid, raw in archive.items():
        row = json.loads(raw['row_json'])
        if aid not in retired and aid not in incoming and row.get('pool_origin_assignment_id'):
            result.append(row)
    maximum = {}
    seen_new = set()
    for row in sorted(new, key=lambda r: (r['reviewer_id'], r['sequence_no'])):
        who = row['reviewer_id']
        if who not in maximum:
            maximum[who] = conn.execute("SELECT COALESCE(MAX(sequence_no),0) FROM panel_assignments WHERE reviewer_id=?", (who,)).fetchone()[0]
        row['sequence_no'] = max(row['sequence_no'], maximum[who] + 1)
        maximum[who] = row['sequence_no']
        pair = tuple(sorted((row['artifact_a'], row['artifact_b'])))
        if row['kind'] == 'first':
            duplicate = conn.execute(
                "SELECT 1 FROM panel_assignments a WHERE a.reviewer_id=? AND a.kind='first' AND a.run_a=? AND a.run_b=?"
                + store._active_assignment_filter(conn) + " UNION ALL SELECT 1 FROM panel_votes"
                " WHERE voter_id=? AND run_a=? AND run_b=? AND repeat_of IS NULL LIMIT 1",
                (who, *pair, who, *pair)).fetchone()
            if duplicate or (who, *pair) in seen_new:
                raise ValueError("新增首评与当前归属或真实历史票重复")
            seen_new.add((who, *pair))
        elif row['kind'] == 'repeat':
            source = next((r for r in [*result, *new] if r['assignment_id'] == row['repeat_source_assignment_id']), None)
            if source is None or source['kind'] != 'first' or any(source[k] != row[k] for k in (
                    'reviewer_id', 'pair_id', 'task_id', 'artifact_a', 'artifact_b')):
                raise ValueError("新增复评来源已变化，请重新预览相关增量")
        result.append(row)
    return result


def _pending(store, conn):
    # A tiny membership table drives primary-key lookups, not historical scans.
    return [dict(r) for r in conn.execute(
        "SELECT a.assignment_id,a.round_id,a.reviewer_id,a.sequence_no,a.pair_id,a.task_id,"
        "a.run_a AS artifact_a,a.run_b AS artifact_b,a.shown_left,a.kind,a.served_at,"
        "t.domain FROM panel_pool_entries e CROSS JOIN panel_assignments a ON a.assignment_id=e.assignment_id"
        " JOIN panel_rounds r ON r.round_id=a.round_id JOIN panel_tasks t ON t.task_id=a.task_id"
        " WHERE r.status='open' AND t.retired_at IS NULL AND a.vote_id IS NULL AND a.completed_at IS NULL"
        + store._active_assignment_filter(conn))]


def _coverage(conn, rows):
    """First votes on these tasks and every reviewer's held firsts, read once per claim.

    Neither changes while one claim fills its window, so the per-pick scoring
    below reuses them instead of repeating two wide scans under the write lock.
    """
    votes = conn.execute(
        "SELECT v.task_id,v.run_a,v.run_b,COUNT(*) AS n,"
        "COUNT(*) FILTER (WHERE v.choice IN ('a','b','tie')) AS informative FROM panel_votes v"
        " JOIN panel_tasks t ON t.task_id=v.task_id AND t.retired_at IS NULL"
        " JOIN panel_runs a ON a.run_id=v.run_a JOIN panel_runs b ON b.run_id=v.run_b"
        " WHERE v.task_id IN (SELECT value FROM json_each(?)) AND v.repeat_of IS NULL"
        " AND v.choice IN ('a','b','tie','both_bad')"
        " AND NOT EXISTS (SELECT 1 FROM panel_run_retirements x WHERE x.run_id=v.run_a)"
        " AND NOT EXISTS (SELECT 1 FROM panel_run_retirements x WHERE x.run_id=v.run_b)"
        " GROUP BY v.task_id,v.run_a,v.run_b",
        (json.dumps(sorted({r['task_id'] for r in rows})),)).fetchall()
    # The window table drives this join; the pending index it would otherwise
    # scan keeps every claimed-and-retired row.
    held = {r['assignment_id']: dict(r) for r in conn.execute(
        "SELECT a.assignment_id,a.task_id,a.kind,a.run_a AS artifact_a,a.run_b AS artifact_b"
        " FROM panel_pool_window w CROSS JOIN panel_assignments a ON a.assignment_id=w.assignment_id"
        " JOIN panel_rounds r ON r.round_id=a.round_id AND r.status='open'"
        " JOIN panel_tasks t ON t.task_id=a.task_id AND t.retired_at IS NULL"
        " WHERE a.vote_id IS NULL AND a.completed_at IS NULL AND a.kind='first'"
        " AND NOT EXISTS (SELECT 1 FROM panel_assignment_retirements x WHERE x.assignment_id=a.assignment_id)"
        " AND NOT EXISTS (SELECT 1 FROM panel_run_retirements x WHERE x.run_id=a.run_a)"
        " AND NOT EXISTS (SELECT 1 FROM panel_run_retirements x WHERE x.run_id=a.run_b)")}
    return votes, held


def _priorities(rows, votes, held, reservations=()):
    """Observed coverage plus separate scheduling reservations, never BT inputs.

    Reservations predict workload coverage only. They are neither successful
    completions for repeat gates nor observations for scoring/confidence.
    """
    by_task, domains = defaultdict(dict), {}
    for row in rows:
        domains[row['task_id']] = row['domain']
        by_task[row['task_id']][tuple(sorted((row['artifact_a'], row['artifact_b'])))] = row
    weights, task_done, domain_done = {}, Counter(), Counter()
    for vote in votes:
        task, a, b, count, informative = tuple(vote)
        if task not in by_task:  # its last candidate was picked earlier in this claim
            continue
        weights[task, a, b] = informative
        task_done[task] += count
        domain_done[domains[task]] += count
        by_task[task].setdefault((a, b), {'pair_id': f'{a}|{b}', 'task_id': task,
            'domain': domains[task], 'artifact_a': a, 'artifact_b': b})
    held = {**held, **{r['assignment_id']: r for r in reservations if r['kind'] == 'first'}}
    expected, task_reserved, domain_reserved = Counter(), Counter(), Counter()
    for row in held.values():
        task_id = row['task_id']
        if task_id not in by_task:
            continue
        pair = tuple(sorted((row['artifact_a'], row['artifact_b'])))
        expected[task_id, *pair] += 1
        task_reserved[task_id] += 1
        domain_reserved[domains[task_id]] += 1
        by_task[task_id].setdefault(pair, dict(row, pair_id='|'.join(pair), domain=domains[task_id]))
    task_pending = Counter(r['task_id'] for r in rows if r['kind'] == 'first')
    domain_pending = Counter(r['domain'] for r in rows if r['kind'] == 'first')
    graph_scores = {}
    for task_id, edges in by_task.items():
        task = _Task(list(edges.values()))
        keys = [(task_id, *sorted((r['artifact_a'], r['artifact_b']))) for r in task.rows]
        conductance = [weights.get(key, 0) + expected[key] for key in keys]
        task.selected = {i for i, n in enumerate(conductance) if n}
        components, _ = task.structure()
        membership = {node: i for i, group in enumerate(components) for node in group}
        _, resistance = _resistance(task, weights=conductance)
        for i, row in enumerate(task.rows):
            a, b = task.edges[i]
            bridge = membership[a] != membership[b]
            graph_scores[task_id, tuple(sorted((row['artifact_a'], row['artifact_b'])))] = (
                -int(bridge), -float(resistance[a, b]), conductance[i])
    return {r['assignment_id']: (
        (domain_done[r['domain']] + domain_reserved[r['domain']]) / max(1, domain_done[r['domain']] + domain_pending[r['domain']]),
        (task_done[r['task_id']] + task_reserved[r['task_id']]) / max(1, task_done[r['task_id']] + task_pending[r['task_id']]),
        *graph_scores[r['task_id'], tuple(sorted((r['artifact_a'], r['artifact_b'])))],
        r['sequence_no'], r['assignment_id']) for r in rows}


def _claim_first(store, conn, source, receiver):
    """Transfer exactly one capacity slot, leaving its published row untouched."""
    raw = conn.execute("SELECT row_json,plan_version FROM panel_assignments WHERE assignment_id=?",
                       (source['assignment_id'],)).fetchone()
    row = json.loads(raw['row_json'])
    sequence = conn.execute("SELECT COALESCE(MAX(sequence_no),0)+1 FROM panel_assignments WHERE reviewer_id=?",
                            (receiver,)).fetchone()[0]
    row.update(assignment_id='pool-' + uuid.uuid4().hex, reviewer_id=receiver, sequence_no=sequence,
               pool_origin_assignment_id=row.get('pool_origin_assignment_id', source['assignment_id']),
               pool_previous_assignment_id=source['assignment_id'],
               batch_version=row.get('batch_version', raw['plan_version']))
    store._insert_assignment(conn, row, raw['plan_version'])
    conn.execute("INSERT INTO panel_assignment_retirements VALUES (?,?,?,?,?,?)",
                 (source['assignment_id'], datetime.now(timezone.utc).isoformat(), 'pool_claim',
                  source['round_id'], 'pool-claim-' + row['assignment_id'], store._replacement_hash(row)))
    repaired(conn, source['assignment_id'], row)
    return row


def _personal_exposure(conn, reviewer, selected):
    # Twenty submitted firsts span about six 1+2 windows without turning lifetime
    # activity into a personal quota. Skips count as exposure, never repeat credit.
    rows = conn.execute(
        "WITH recent AS (SELECT task_id,run_a,run_b FROM panel_votes"
        " WHERE voter_id=? AND repeat_of IS NULL ORDER BY voted_at DESC,vote_id DESC LIMIT 20),"
        " exposure AS (SELECT 0 AS held,task_id,run_a,run_b FROM recent UNION ALL"
        " SELECT 1,task_id,run_a,run_b FROM panel_assignments"
        " WHERE assignment_id IN (SELECT value FROM json_each(?)))"
        " SELECT e.held,t.domain,e.task_id,a.model,a.harness,b.model,b.harness FROM exposure e"
        " JOIN panel_tasks t ON t.task_id=e.task_id"
        " JOIN panel_runs a ON a.run_id=e.run_a JOIN panel_runs b ON b.run_id=e.run_b",
        (reviewer, json.dumps([r['assignment_id'] for r in selected])))
    recent, held = (Counter(), Counter(), Counter()), (Counter(), Counter(), Counter())
    for in_hand, domain, task, model_a, harness_a, model_b, harness_b in rows:
        counts = held if in_hand else recent
        combination = tuple(sorted(((model_a, harness_a), (model_b, harness_b))))
        for counter, value in zip(counts, (domain, task, combination)):
            counter[value] += 1
    return recent, held


def _serve(conn, selected, inputs):
    """Only the current task is marked claimed; the two previews stay unclaimed."""
    if not selected:
        return None, [], inputs
    conn.execute("UPDATE panel_assignments SET served_at=? WHERE assignment_id=? AND served_at IS NULL",
                 (datetime.now(timezone.utc).isoformat(), selected[0]['assignment_id']))
    return selected[0], selected[1:], inputs


def claim_window(store, conn, reviewer):
    """Called under BEGIN IMMEDIATE; consume existing capacity, never a quota."""
    # Every batch is open to all active evaluators. Membership rows record only
    # approved enablement and publication, so a claim never writes them.
    inputs = store._dispatch_inputs(reviewer, conn=conn)
    preserve_window(store, conn, reviewer, inputs=inputs)
    by_id = {r['assignment_id']: r for r in inputs.rows}
    saved = [r[0] for r in conn.execute(
        "SELECT assignment_id FROM panel_pool_window WHERE reviewer_id=? ORDER BY position", (reviewer,))]
    selected = [by_id[aid] for aid in saved if aid in by_id and not by_id[aid]['vote_id']
                and by_id[aid]['pair_id'] not in inputs.unavailable]
    if len(selected) != len(saved):
        conn.execute("DELETE FROM panel_pool_window WHERE reviewer_id=?"
                     " AND assignment_id NOT IN (SELECT value FROM json_each(?))",
                     (reviewer, json.dumps([r['assignment_id'] for r in selected])))
    if len(selected) == 3:
        return _serve(conn, selected, inputs)

    rows = _pending(store, conn)
    pool_ids = {r['assignment_id'] for r in rows}
    for row in inputs.rows:
        if not row['vote_id'] and row['assignment_id'] not in pool_ids:
            task = conn.execute("SELECT domain FROM panel_tasks WHERE task_id=?", (row['task_id'],)).fetchone()
            rows.append(dict(row, domain=task[0]))
    # Old dependency pins expressed fixed personal quotas. Only real windows,
    # served tabs and migration first previews are ownership constraints now.
    locked = window_ids(conn) | {r[0] for r in conn.execute(
        "SELECT p.assignment_id FROM panel_pool_pins p JOIN panel_assignments a USING(assignment_id)"
        " WHERE p.reason='migration_preview' AND a.kind='first'")}
    # Unclaimed ownership is not a personal quota, but two first slots for the
    # same pair must not coexist under one owner. Use their own slot instead.
    # A pair already held or voted is seen; saved window rows are held too.
    owned_pairs, seen = set(), {tuple(r) for r in conn.execute(
        "SELECT run_a,run_b FROM panel_votes WHERE voter_id=? AND repeat_of IS NULL", (reviewer,))}
    for run_a, run_b, held in conn.execute(
            "SELECT a.run_a,a.run_b,a.served_at IS NOT NULL OR EXISTS"
            " (SELECT 1 FROM panel_pool_window w WHERE w.assignment_id=a.assignment_id)"
            " FROM panel_assignments a WHERE a.reviewer_id=? AND a.kind='first'"
            + store._active_assignment_filter(conn), (reviewer,)):
        owned_pairs.add((run_a, run_b))
        if held:
            seen.add((run_a, run_b))

    def movable(row):
        return (row['assignment_id'] in pool_ids and row['assignment_id'] not in locked
                and not row.get('served_at'))

    # Only load candidate run state, never wide artifacts or all historical rows.
    from life_arena.webapp.panel import votable_contestants
    contestants = votable_contestants(conn, {r[k] for r in rows for k in ('artifact_a', 'artifact_b')})
    repeat_ids = [r['assignment_id'] for r in rows if r['kind'] == 'repeat']
    repeat_rows = {r['assignment_id']: r for r in conn.execute(
        "SELECT assignment_id,round_id,plan_version,repeat_stratum,row_json"
        " FROM panel_assignments WHERE assignment_id IN (SELECT value FROM json_each(?))",
        (json.dumps(repeat_ids),))} if repeat_ids else {}
    slots = pending_repeat_slots(conn)
    slot_ids = {r['assignment_id'] for r in slots}
    repeat_rows.update((r['assignment_id'], r) for r in slots)
    pool_ids.update(slot_ids)
    if repeat_rows:
        inputs = store._dispatch_inputs(reviewer, conn=conn, repair_sources=True)
        by_id = {r['assignment_id']: r for r in inputs.rows}
    specs = {aid: json.loads(r['row_json']) for aid, r in repeat_rows.items()}
    coverage, plans = _coverage(conn, rows) if rows else None, {}

    def repeat_rule(aid):
        # Everything that decides whether this reviewer has a source for the slot.
        scope = specs[aid].get('repeat_contestant_ids')
        return (repeat_rows[aid]['round_id'], repeat_rows[aid]['repeat_stratum'], specs[aid]['domain'],
                None if scope is None else tuple(scope),
                specs[aid]['min_repeat_gap_seconds'], specs[aid]['min_intervening_firsts'])

    while len(selected) < 3:
        priorities = _priorities(rows, *coverage, selected) if rows else {}
        excluded = {r['assignment_id'] for r in selected}
        options = [r for r in [*rows, *slots] if r['assignment_id'] not in excluded and
                   (r['reviewer_id'] == reviewer or movable(r)) and
                   (r['kind'] == 'repeat' or {r['artifact_a'], r['artifact_b']} <= contestants.keys())]
        recent, held = _personal_exposure(conn, reviewer, selected)
        has_repeat = any(r['kind'] == 'repeat' for r in selected)

        def priority(row):
            if row['kind'] == 'repeat':
                original = specs[row['assignment_id']]
                # Reserve one due repeat before ordinary firsts can starve it.
                # With a repeat already held, prefer eligible firsts, but never
                # idle when only repeats remain. Keep scarce scoped sources first.
                return (2 if has_repeat else 0, 'repeat_contestant_ids' not in original,
                        held[0][original['domain']], recent[0][original['domain']],
                        row['sequence_no'], row['assignment_id'])
            combination = tuple(sorted((contestants[row['artifact_a']], contestants[row['artifact_b']])))
            return (1, held[0][row['domain']], recent[0][row['domain']],
                    held[1][row['task_id']], recent[1][row['task_id']],
                    held[2][combination], recent[2][combination],
                    *priorities[row['assignment_id']])

        pick, sourceless = None, set()
        for candidate in sorted(options, key=priority):
            aid = candidate['assignment_id']
            own = candidate['reviewer_id'] == reviewer
            if candidate['kind'] == 'repeat':
                if own and aid in by_id:
                    pick = next_assignment(inputs.rows, inputs.completions,
                        now=datetime.now(timezone.utc).timestamp(),
                        active_assignment_id=aid if candidate.get('served_at') else None,
                        unavailable_pair_ids=inputs.unavailable,
                        excluded_assignment_ids=set(by_id) - {aid})
                # Nothing changes between candidates of one pick, so a rule that
                # found no source cannot succeed for the next slot of the same rule.
                if pick is None and movable(candidate) and repeat_rule(aid) not in sourceless:
                    replacement = store._repeat_replacement(conn, repeat_rows[aid], reviewer, inputs,
                                                            due=True, plans=plans)
                    if replacement is None:
                        sourceless.add(repeat_rule(aid))
                    if replacement is not None:
                        new, version = replacement
                        store._replace_repeat(conn, repeat_rows[aid], new, version, inputs,
                                              slot_id=aid if aid in slot_ids else None)
                        pick = inputs.rows[-1]
            else:
                pair = tuple(sorted((candidate['artifact_a'], candidate['artifact_b'])))
                if own and candidate['pair_id'] in inputs.unavailable:
                    continue
                if pair in seen and not (own and candidate.get('served_at')):
                    continue
                if own:
                    pick = by_id.get(aid)
                elif movable(candidate):
                    if pair in owned_pairs:
                        continue
                    new = _claim_first(store, conn, candidate, reviewer)
                    owned_pairs.add(pair)
                    inputs = store._dispatch_inputs(reviewer, conn=conn, repair_sources=bool(repeat_rows))
                    by_id = {r['assignment_id']: r for r in inputs.rows}
                    pick = by_id[new['assignment_id']]
            if pick is not None:
                rows = [r for r in rows if r['assignment_id'] != aid]
                slots = [r for r in slots if r['assignment_id'] != aid]
                by_id = {r['assignment_id']: r for r in inputs.rows}
                break
        if pick is None:
            break
        selected.append(pick)
        if pick['kind'] == 'first':
            seen.add(tuple(sorted((pick['artifact_a'], pick['artifact_b']))))
    conn.execute("DELETE FROM panel_pool_window WHERE reviewer_id=?", (reviewer,))
    conn.executemany("INSERT INTO panel_pool_window VALUES (?,?,?)",
                     [(reviewer, i, row['assignment_id']) for i, row in enumerate(selected)])
    return _serve(conn, selected, inputs)
