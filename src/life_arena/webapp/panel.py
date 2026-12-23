"""Blind review of imported results on a fixed task set.

A contestant is a (model, harness) pair. Each task has at most one imported
run per contestant, shared by all comparisons. Retiring a task removes it
from the ranking while preserving its results and votes.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Any

from life_arena.webapp import domains, panel_pool, panel_workload, rating
from life_arena.webapp.panel_workload import SKIP_CHOICE
from life_arena.webapp.store import _LOCK

PAIR_CHOICES = ("a", "b", "tie", "both_bad")

SCORED_CHOICES = PAIR_CHOICES


class ReplacementConflict(ValueError):
    """Reviewing changed a replacement dependency; recompute within approval."""

# A run with an inspectable deliverable can remain votable after a model-side failure.
VOTABLE_OUTCOMES = (
    "completed", "gave_up", "budget_exhausted", "model_finished", "delivered",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class PanelTask:
    task_id: str
    domain: str
    track: str
    sandbox: str
    brief: str
    seq: int
    created_at: str
    retired_at: str | None = None
    #: Whatever the question set knows about itself -- capability tag, prompt
    #: length, material shape. Free-form because the analysis dimensions come
    #: from whoever wrote the set, not from this table.
    meta_json: str = "{}"

    @property
    def meta(self) -> dict[str, Any]:
        try:
            return json.loads(self.meta_json or "{}")
        except json.JSONDecodeError:
            return {}

    def to_json(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id, "domain": self.domain, "track": self.track,
            "sandbox": self.sandbox, "brief": self.brief, "seq": self.seq,
            "created_at": self.created_at, "retired": bool(self.retired_at),
        }


@dataclass
class PanelRun:
    run_id: str
    task_id: str
    model: str
    harness: str
    sandbox: str
    status: str = "queued"
    outcome: str | None = None
    detail: str = ""
    attempt: int = 1
    artifact_path: str | None = None
    #: Additional views or detail pages from the same submission.
    extra_artifact_paths: list[str] = field(default_factory=list)
    motion_path: str | None = None
    model3d_path: str | None = None
    project_state_path: str | None = None
    trajectory_path: str | None = None
    rewards: dict[str, float] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    #: Retained for compatibility with historical run records.
    proc_key: str | None = None
    created_at: str = ""
    finished_at: str | None = None

    @property
    def broken_artifact(self) -> bool:
        """Claims a deliverable that will not decode.

        A truncated mp4 -- ffmpeg killed before it wrote the moov atom -- is
        49MB of bytes at the right path, so ``artifact_path`` is set and the
        outcome is ``completed``. The verifier already caught it
        (``video_stream_valid`` is 0 with a file present); nothing downstream
        was reading that. A judge handed this sees a player that will not
        start, which is not a fact about the model.

        Only a positive 0 counts. A missing reward means "not measured", and
        refusing to show a run because we never checked it would quietly empty
        the queue.
        """
        if not self.artifact_path:
            return False
        return self.rewards.get("video_stream_valid") == 0

    @property
    def delivered(self) -> bool:
        """交出了可看的东西没有——不只是那张主图。

        装修域有一类 run 建出了场景、导出了 ``scene.glb``，却没渲出
        ``final.png``（预算用尽居多）。只看 ``artifact_path`` 会把它判成"什么
        都没交"，于是两条这样的 run 永远配不成一对，评委也只会看到一块灰
        占位符——而模型确实交了东西。前端为此有第三种状态（"交付欠缺"：直接
        进 3D，配一条说明告诉评委按交付不完整扣分）。
        """
        return bool(self.artifact_path or self.model3d_path)

    @property
    def votable(self) -> bool:
        return (
            self.status in ("done", "failed")
            and (self.outcome or "") in VOTABLE_OUTCOMES
            # Delivering nothing is a result and stays votable; delivering
            # something unplayable is an export that did not finish.
            and not self.broken_artifact
        )

    def contestant(self) -> tuple[str, str]:
        return (self.model, self.harness)

    def blind_json(self) -> dict[str, Any]:
        """What a judge may see before voting: no model, no harness."""
        return {
            "run_id": self.run_id,
            "status": self.status,
            "has_artifact": bool(self.artifact_path),
            # Counts and flags, never paths: a filename the entrant chose can
            # hint at which model made it, and this is the pre-vote payload.
            "extra_artifacts": len(self.extra_artifact_paths),
            "has_motion": bool(self.motion_path),
            "has_model3d": bool(self.model3d_path),
            "failure": (
                None if self.status == "done"
                else "这一侧没有交出成品——模型自己放弃或预算用尽。这本身就是它的表现。"
            ),
        }

    def revealed_json(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id, "model": self.model, "harness": self.harness,
            "status": self.status, "outcome": self.outcome,
            "rewards": self.rewards, "stats": self.stats,
        }


def _m3d_summary(sides: int, opened: int, ms: int, drags: int) -> dict[str, Any]:
    """评委进度里的三列 3D 数。停留和拖动只在点开过的那些侧上平均：
    没点开的已经算进了打开率，再拿 0 去摊平均，两个数就说的是同一件事。"""
    return {
        "m3d_sides": sides,
        "m3d_open_rate": round(opened / sides, 3) if sides else None,
        "m3d_avg_sec": round(ms / opened / 1000, 1) if opened else None,
        "m3d_avg_drags": round(drags / opened, 1) if opened else None,
    }


@dataclass
class ServedPair:
    """One row of an evaluator's fixed list, ready to show.

    ``left``/``right`` follow the row's ``shown_left``: the side was fixed when
    the list was drawn, so a refresh shows the same layout.
    """

    task: PanelTask
    left: PanelRun
    right: PanelRun
    assignment_id: str


@dataclass
class _DispatchInputs:
    """One request's list and eligibility facts, never stored on PanelStore."""

    rows: list[dict[str, Any]]
    completions: list[dict[str, Any]]
    unavailable: set[str]
    window: list[dict[str, Any]] | None = None


_RUN_COLUMNS = (
    "run_id, task_id, model, harness, sandbox, status, outcome, detail, "
    "attempt, artifact_path, extra_artifacts_json, motion_path, model3d_path, "
    "project_state_path, trajectory_path, "
    "rewards_json, stats_json, proc_key, created_at, finished_at"
)

#: Explicit mapping from writable run attributes to SQLite columns.
_RUN_WRITABLE: dict[str, str] = {
    "status": "status", "outcome": "outcome", "detail": "detail",
    "attempt": "attempt", "artifact_path": "artifact_path",
    "extra_artifact_paths": "extra_artifacts_json",
    "motion_path": "motion_path", "model3d_path": "model3d_path",
    "project_state_path": "project_state_path",
    "trajectory_path": "trajectory_path",
    "rewards": "rewards_json", "stats": "stats_json",
    "proc_key": "proc_key", "finished_at": "finished_at",
}
_RUN_JSON_FIELDS = frozenset(
    {"extra_artifact_paths", "rewards", "stats"}
)


def _run_from_row(row: sqlite3.Row) -> PanelRun:
    return PanelRun(
        run_id=row["run_id"], task_id=row["task_id"], model=row["model"],
        harness=row["harness"], sandbox=row["sandbox"], status=row["status"],
        outcome=row["outcome"], detail=row["detail"], attempt=row["attempt"],
        artifact_path=row["artifact_path"],
        extra_artifact_paths=json.loads(row["extra_artifacts_json"] or "[]"),
        motion_path=row["motion_path"], model3d_path=row["model3d_path"],
        project_state_path=row["project_state_path"],
        trajectory_path=row["trajectory_path"],
        rewards=json.loads(row["rewards_json"]),
        stats=json.loads(row["stats_json"]),
        proc_key=row["proc_key"],
        created_at=row["created_at"], finished_at=row["finished_at"],
    )


def votable_contestants(conn: sqlite3.Connection, run_ids) -> dict[str, tuple[str, str]]:
    """(model, harness) of each unretired run that can be judged.

    Dispatch and workload share this eligibility read; it loads PanelRun.votable's
    small fields only, never stats, details or other payload.
    """
    if not run_ids:
        return {}
    contestants = {}
    for row in conn.execute(
            "SELECT run_id,task_id,model,harness,sandbox,status,outcome,artifact_path,rewards_json"
            " FROM panel_runs WHERE run_id IN (SELECT value FROM json_each(?))"
            " AND NOT EXISTS (SELECT 1 FROM panel_run_retirements x WHERE x.run_id=panel_runs.run_id)",
            (json.dumps(sorted(run_ids)),)):
        fields = dict(row)
        fields["rewards"] = json.loads(fields.pop("rewards_json"))
        if PanelRun(**fields).votable:
            contestants[fields["run_id"]] = (fields["model"], fields["harness"])
    return contestants


class PanelStore:
    """Panel tables, sharing the arena's database file and write lock."""

    #: Set by ``read_only``: nothing is created and every write fails.
    _read_only = False

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._init_db()

    @classmethod
    def read_only(cls, db_path: Path) -> PanelStore:
        """An existing database, opened so that nothing can be written.

        For previews of an operation that writes later: the constructor
        creates and migrates tables, which on a live site is already a change.
        A missing file, or a table this code expects and the file lacks, fails
        instead of being made.
        """
        store = cls.__new__(cls)
        store.db_path = Path(db_path)
        store._read_only = True
        return store

    @cached_property
    def domains(self) -> dict[str, domains.DomainSpec]:
        with self._session() as conn:
            legacy = conn.execute(
                "SELECT 1 FROM panel_tasks WHERE domain=? LIMIT 1",
                (domains.LEGACY_INTERIOR.key,),
            ).fetchone()
        return domains.load(self.db_path.parent, include_legacy=legacy is not None)

    def _connect(self) -> sqlite3.Connection:
        if self._read_only:
            conn = sqlite3.connect(self.db_path.resolve().as_uri() + "?mode=ro",
                                   uri=True, timeout=30)
        else:
            conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        # SQLite owns cache invalidation through WAL; this is not a cached
        # dispatch snapshot. Avoid tiny random reads on shared filesystems.
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA cache_size=-65536")
        conn.execute("PRAGMA mmap_size=1073741824")
        return conn

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        """One connection, committed on the way out and then closed.

        Same contract as ``Store._session``; the panel shares the file and the
        write lock, so it must not differ in how it holds the handle.
        """
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with _LOCK, self._session() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS panel_tasks (
                    task_id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    track TEXT NOT NULL DEFAULT 'bash',
                    sandbox TEXT NOT NULL,
                    brief TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    retired_at TEXT,
                    meta_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS panel_runs (
                    run_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL REFERENCES panel_tasks(task_id),
                    model TEXT NOT NULL,
                    harness TEXT NOT NULL,
                    sandbox TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    outcome TEXT,
                    detail TEXT NOT NULL DEFAULT '',
                    attempt INTEGER NOT NULL DEFAULT 1,
                    artifact_path TEXT,
                    extra_artifacts_json TEXT NOT NULL DEFAULT '[]',
                    motion_path TEXT,
                    model3d_path TEXT,
                    project_state_path TEXT,
                    trajectory_path TEXT,
                    rewards_json TEXT NOT NULL DEFAULT '{}',
                    stats_json TEXT NOT NULL DEFAULT '{}',
                    proc_key TEXT,
                    created_at TEXT NOT NULL,
                    finished_at TEXT,
                    UNIQUE(task_id, model, harness)
                );
                CREATE INDEX IF NOT EXISTS idx_panel_runs_task
                    ON panel_runs(task_id, status);
                CREATE TABLE IF NOT EXISTS panel_votes (
                    vote_id TEXT PRIMARY KEY,
                    voter_id TEXT NOT NULL,
                    task_id TEXT NOT NULL REFERENCES panel_tasks(task_id),
                    run_a TEXT NOT NULL REFERENCES panel_runs(run_id),
                    run_b TEXT NOT NULL REFERENCES panel_runs(run_id),
                    choice TEXT NOT NULL,
                    comment TEXT NOT NULL DEFAULT '',
                    task_flagged INTEGER NOT NULL DEFAULT 0,
                    shown_left TEXT NOT NULL DEFAULT '',
                    dwell_ms INTEGER NOT NULL DEFAULT 0,
                    repeat_of TEXT,
                    voted_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS panel_review_checks (
                    assignment_id TEXT PRIMARY KEY REFERENCES panel_assignments(assignment_id),
                    voter_id TEXT NOT NULL,
                    marks_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_panel_votes_pair
                    ON panel_votes(run_a, run_b);
                -- 派票按轮次。一轮一份固定计划，计划只追加新版本：新运行进站
                -- 时追加清单行，已发出的行不改。计划和清单由 vote_planning
                -- 生成，这里只存。
                CREATE TABLE IF NOT EXISTS panel_rounds (
                    round_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'open',
                    created_at TEXT NOT NULL,
                    closed_at TEXT
                );
                CREATE TABLE IF NOT EXISTS panel_plan_versions (
                    round_id TEXT NOT NULL REFERENCES panel_rounds(round_id),
                    version INTEGER NOT NULL,
                    plan_id TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    PRIMARY KEY (round_id, version)
                );
                -- 每个评委的固定清单，一行一张票，按 sequence_no 做。不抢、
                -- 不占名额：一对要几个人，发布时就分给了几个不同的人。
                -- 复评行指向本人的首评行，首评交了票才知道 repeat_of。
                CREATE TABLE IF NOT EXISTS panel_assignments (
                    assignment_id TEXT PRIMARY KEY,
                    round_id TEXT NOT NULL REFERENCES panel_rounds(round_id),
                    plan_version INTEGER NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    sequence_no INTEGER NOT NULL,
                    pair_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    run_a TEXT NOT NULL,
                    run_b TEXT NOT NULL,
                    shown_left TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    repeat_source_assignment_id TEXT,
                    repeat_stratum TEXT,
                    -- 评委第一次看到这一行的时间。刷新页面还给他同一行。
                    served_at TEXT,
                    vote_id TEXT,
                    completed_at TEXT,
                    -- vote_planning 给出的原行，别的字段都从这里抄出来。
                    row_json TEXT NOT NULL,
                    UNIQUE (round_id, reviewer_id, sequence_no)
                );
                CREATE INDEX IF NOT EXISTS idx_panel_assignments_reviewer
                    ON panel_assignments(reviewer_id, round_id);
                -- 撤回只记在旁表，原清单和已有票不删、不改。
                CREATE TABLE IF NOT EXISTS panel_assignment_retirements (
                    assignment_id TEXT PRIMARY KEY REFERENCES panel_assignments(assignment_id),
                    retired_at TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    round_id TEXT NOT NULL,
                    plan_id TEXT NOT NULL,
                    request_hash TEXT NOT NULL
                );
                -- 下架某几条 run，而不是删掉它们。删掉会销毁「这个模型当时
                -- 交不出东西」这个事实，而那恰恰是要记住的；下架只让它不再
                -- 进榜单。做成独立表而不是给 panel_runs 加列：加列要同时改
                -- _RUN_COLUMNS、_run_from_row、PanelRun 三处，而除了榜单，
                -- 没有任何地方需要知道这件事。
                CREATE TABLE IF NOT EXISTS panel_run_retirements (
                    run_id TEXT PRIMARY KEY,
                    retired_at TEXT NOT NULL,
                    reason TEXT
                );
                """
            )
            # Added by ALTER rather than a rebuild: an existing panel already
            # holds votes, and a vote is the one thing here that cannot be
            # regenerated. Defaults match what a run written before these
            # columns existed actually had -- no extra files, no live process.
            existing = {
                row[1] for row in conn.execute(
                    "PRAGMA table_info(panel_runs)"
                ).fetchall()
            }
            for column, ddl in (
                ("extra_artifacts_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("motion_path", "TEXT"),
                ("model3d_path", "TEXT"),
                ("proc_key", "TEXT"),
            ):
                if column not in existing:
                    conn.execute(
                        f"ALTER TABLE panel_runs ADD COLUMN {column} {ddl}"
                    )
            # Same reasoning for votes: a judgement already cast is the one
            # row here that cannot be regenerated, so the reason and the
            # question-is-broken flag arrive by ALTER, defaulting to what a
            # vote written before them actually carried -- nothing.
            task_columns = {
                row[1] for row in conn.execute(
                    "PRAGMA table_info(panel_tasks)"
                ).fetchall()
            }
            if "meta_json" not in task_columns:
                # Capability tag, prompt style, material shape: the dimensions
                # an analysis asks about ("is the roster weaker at colour
                # grading?") and which a brief alone cannot answer.
                conn.execute(
                    "ALTER TABLE panel_tasks ADD COLUMN meta_json TEXT "
                    "NOT NULL DEFAULT '{}'"
                )

            # SQLite cannot drop a table-level constraint, and the old
            # UNIQUE(voter, pair) makes a repeat impossible to store at all.
            # Rebuild once, carrying every existing vote: they are the one
            # thing here that cannot be regenerated.
            existing_sql = (conn.execute(
                "SELECT sql FROM sqlite_master WHERE name='panel_votes'"
            ).fetchone() or [""])[0] or ""
            if "UNIQUE(voter_id" in existing_sql.replace(" ", "").replace(
                    "UNIQUE(voter_id,run_a,run_b)", "UNIQUE(voter_id"):
                cols = [r[1] for r in conn.execute(
                    "PRAGMA table_info(panel_votes)").fetchall()]
                for column, ddl in (
                    ("comment", "TEXT NOT NULL DEFAULT ''"),
                    ("task_flagged", "INTEGER NOT NULL DEFAULT 0"),
                    ("shown_left", "TEXT NOT NULL DEFAULT ''"),
                    ("dwell_ms", "INTEGER NOT NULL DEFAULT 0"),
                    ("repeat_of", "TEXT"),
                ):
                    if column not in cols:
                        conn.execute(
                            f"ALTER TABLE panel_votes ADD COLUMN {column} {ddl}")
                conn.executescript(
                    """
                    ALTER TABLE panel_votes RENAME TO panel_votes_old;
                    CREATE TABLE panel_votes (
                        vote_id TEXT PRIMARY KEY,
                        voter_id TEXT NOT NULL,
                        task_id TEXT NOT NULL REFERENCES panel_tasks(task_id),
                        run_a TEXT NOT NULL REFERENCES panel_runs(run_id),
                        run_b TEXT NOT NULL REFERENCES panel_runs(run_id),
                        choice TEXT NOT NULL,
                        comment TEXT NOT NULL DEFAULT '',
                        task_flagged INTEGER NOT NULL DEFAULT 0,
                        shown_left TEXT NOT NULL DEFAULT '',
                        dwell_ms INTEGER NOT NULL DEFAULT 0,
                        repeat_of TEXT,
                        voted_at TEXT NOT NULL
                    );
                    INSERT INTO panel_votes
                        SELECT vote_id, voter_id, task_id, run_a, run_b, choice,
                               comment, task_flagged, shown_left, dwell_ms,
                               repeat_of, voted_at
                          FROM panel_votes_old;
                    DROP TABLE panel_votes_old;
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_panel_votes_once
                        ON panel_votes(voter_id, run_a, run_b)
                        WHERE repeat_of IS NULL;
                    CREATE INDEX IF NOT EXISTS idx_panel_votes_pair
                        ON panel_votes(run_a, run_b);
                    """
                )

            vote_columns = {
                row[1] for row in conn.execute(
                    "PRAGMA table_info(panel_votes)"
                ).fetchall()
            }
            for column, ddl in (
                ("comment", "TEXT NOT NULL DEFAULT ''"),
                ("task_flagged", "INTEGER NOT NULL DEFAULT 0"),
                # Which run was on the left as the judge saw it. The pair is
                # stored in sorted order so a pair has one identity whatever
                # the shuffle showed -- which also erases the display side,
                # and with it any way to measure position bias. Recorded
                # separately because it cannot be reconstructed afterwards.
                ("shown_left", "TEXT NOT NULL DEFAULT ''"),
                # How long the pair was on screen. A three-second judgement
                # and a three-minute one are not the same evidence, and
                # without this there is no way to tell them apart later.
                ("dwell_ms", "INTEGER NOT NULL DEFAULT 0"),
                # Set when this pair was deliberately served twice to the same
                # evaluator: self-consistency is the cheapest calibration
                # signal there is, and it needs the two votes linked.
                ("repeat_of", "TEXT"),
                # Which list row this vote answered. Empty on votes cast before
                # fixed lists existed -- those are history, not this round's.
                ("assignment_id", "TEXT"),
                # Track viewing time and camera interaction by run ID. Older votes may lack these optional fields.
                ("m3d_json", "TEXT"),
            ):
                if column not in vote_columns:
                    conn.execute(
                        f"ALTER TABLE panel_votes ADD COLUMN {column} {ddl}"
                    )

            # Created last, and only here: the index is partial on
            # ``repeat_of``, so it cannot exist before the migrations above
            # have put that column on an older database. Uniqueness applies
            # to first judgements only -- a repeat is a second, deliberate
            # ask of the same pair, and a blanket UNIQUE would make the
            # consistency check impossible to store.
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_panel_votes_once"
                " ON panel_votes(voter_id, run_a, run_b)"
                " WHERE repeat_of IS NULL"
            )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_panel_votes_assignment"
                " ON panel_votes(assignment_id) WHERE assignment_id IS NOT NULL"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_panel_votes_voted_at ON panel_votes(voted_at)")
            # Cover progress reads without loading historical plans or list JSON.
            # SQLite maintains these projections on publication, voting and repair.
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_panel_progress_plans
                ON panel_plan_versions(round_id, version, plan_id, published_at,
                    json_extract(plan_json, '$.metadata.batch_name'))
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_panel_progress_assignments
                ON panel_assignments(assignment_id, round_id,
                    CASE WHEN json_type(row_json, '$.batch_version') IS NULL
                         THEN plan_version ELSE json_extract(row_json, '$.batch_version') END,
                    reviewer_id, task_id, kind, repeat_stratum, vote_id,
                    repeat_source_assignment_id, json_extract(row_json, '$.replaces_assignment_id'))
            """)
            # A new name is intentional: CREATE IF NOT EXISTS cannot update an
            # already deployed progress index. This covers personal pending work
            # and the dispatch list without fetching its large historical JSON.
            # Queries do not force it, so read-only older files still work.
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_panel_dispatch_assignments
                ON panel_assignments(reviewer_id, round_id, sequence_no, assignment_id,
                    pair_id, task_id, shown_left, kind, repeat_source_assignment_id,
                    repeat_stratum, served_at, vote_id, completed_at,
                    json_extract(row_json, '$.artifact_a'),
                    json_extract(row_json, '$.artifact_b'),
                    json_extract(row_json, '$.min_repeat_gap_seconds'),
                    json_extract(row_json, '$.min_intervening_firsts'))
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_panel_progress_votes
                ON panel_votes(vote_id, choice)
            """)
            # Include repeats as well as first votes in personal workload reads.
            # Do not force this index in queries: read-only older files lack it.
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_panel_workload_votes
                ON panel_votes(voter_id, task_id, assignment_id, repeat_of, choice)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_panel_leaderboard_votes
                ON panel_votes(task_id, run_a, run_b, choice)
                WHERE repeat_of IS NULL
            """)
            # Window quality reads by identity without sorting comments or 3D JSON.
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_panel_quality_votes
                ON panel_votes(voter_id, voted_at DESC, vote_id DESC, task_id)
                WHERE choice != 'skipped'
            """)
            # Keep creation and its planner statistics atomic. The connection
            # context alone does not begin a transaction for schema statements.
            conn.execute("BEGIN IMMEDIATE")
            new_run_index = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='index'"
                " AND name='idx_panel_dispatch_run_state'",
            ).fetchone() is None
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_panel_dispatch_run_state
                ON panel_runs(run_id, task_id, model, harness, sandbox,
                    status, outcome, artifact_path, rewards_json)
            """)
            if new_run_index:
                # Without these statistics SQLite can prefer the primary key
                # and fetch run payload pages instead of the covering index.
                conn.execute("ANALYZE idx_panel_dispatch_run_state")
            if panel_pool.installed(conn):
                panel_pool.schema(conn)

    # -- tasks -----------------------------------------------------------

    def add_task(self, *, task_id: str, domain: str, track: str, sandbox: str,
                 brief: str, meta: dict[str, Any] | None = None) -> PanelTask:
        with _LOCK, self._session() as conn:
            seq = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM panel_tasks WHERE domain=?",
                (domain,),
            ).fetchone()[0]
            task = PanelTask(
                task_id=task_id, domain=domain, track=track, sandbox=sandbox,
                brief=brief, seq=seq, created_at=_now(),
            )
            conn.execute(
                "INSERT INTO panel_tasks(task_id, domain, track, sandbox, brief,"
                " seq, created_at, meta_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (task.task_id, task.domain, task.track, task.sandbox,
                 task.brief, task.seq, task.created_at,
                 json.dumps(meta or {}, ensure_ascii=False)),
            )
        return task

    def retire_task(self, task_id: str) -> bool:
        """Hide a task and its votes from the ranking; destroy nothing.

        Retire, never delete: the runs cost sandboxes and the votes cost
        evaluator time, and a question that turned out to be badly posed is
        still part of the record of how the set evolved.
        """
        with _LOCK, self._session() as conn:
            cursor = conn.execute(
                "UPDATE panel_tasks SET retired_at=? "
                "WHERE task_id=? AND retired_at IS NULL",
                (_now(), task_id),
            )
            return cursor.rowcount > 0

    def task(self, task_id: str) -> PanelTask | None:
        with self._session() as conn:
            row = conn.execute(
                "SELECT * FROM panel_tasks WHERE task_id=?", (task_id,)
            ).fetchone()
        return PanelTask(**dict(row)) if row else None

    def tasks(self, *, domain: str | None = None,
              include_retired: bool = False) -> list[PanelTask]:
        query = "SELECT * FROM panel_tasks WHERE 1=1"
        params: list[Any] = []
        if domain:
            query += " AND domain=?"
            params.append(domain)
        if not include_retired:
            query += " AND retired_at IS NULL"
        query += " ORDER BY domain, seq"
        with self._session() as conn:
            rows = conn.execute(query, params).fetchall()
        return [PanelTask(**dict(row)) for row in rows]

    # -- imported runs ------------------------------------------------------

    def insert_imported_run(
        self, *, run_id: str, task_id: str, model: str, harness: str,
        sandbox: str, status: str, outcome: str | None, detail: str = "",
        stats: dict[str, Any] | None = None, created_at: str,
        artifact_path: str | None = None, model3d_path: str | None = None,
        project_state_path: str | None = None,
        trajectory_path: str | None = None,
        extra_artifacts_json: str = "[]",
    ) -> None:
        """Register a completed external run without starting an agent or allocating a sandbox."""
        with _LOCK, self._session() as conn:
            conn.execute(
                "INSERT INTO panel_runs(run_id, task_id, model, harness,"
                " sandbox, status, outcome, detail, artifact_path,"
                " model3d_path, project_state_path, trajectory_path,"
                " extra_artifacts_json, stats_json, created_at, finished_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, task_id, model, harness, sandbox, status, outcome,
                 detail, artifact_path, model3d_path, project_state_path,
                 trajectory_path, extra_artifacts_json,
                 json.dumps(stats or {}, ensure_ascii=False),
                 created_at, created_at),
            )

    def run(self, run_id: str) -> PanelRun | None:
        with self._session() as conn:
            row = conn.execute(
                f"SELECT {_RUN_COLUMNS} FROM panel_runs WHERE run_id=?", (run_id,)
            ).fetchone()
        return _run_from_row(row) if row else None

    def runs(self, *, task_id: str | None = None,
             status: str | None = None, domain: str | None = None) -> list[PanelRun]:
        query = f"SELECT {_RUN_COLUMNS} FROM panel_runs WHERE 1=1"
        params: list[Any] = []
        if task_id:
            query += " AND task_id=?"
            params.append(task_id)
        if domain:
            query += " AND task_id IN (SELECT task_id FROM panel_tasks WHERE domain=?)"
            params.append(domain)
        if status:
            query += " AND status=?"
            params.append(status)
        query += " ORDER BY created_at"
        with self._session() as conn:
            rows = conn.execute(query, params).fetchall()
        return [_run_from_row(row) for row in rows]

    def update_run(self, run_id: str, **fields: Any) -> PanelRun | None:
        assignments, params = [], []
        for key, value in fields.items():
            column = _RUN_WRITABLE.get(key)
            if column is None:
                raise KeyError(
                    f"panel_runs has no writable field {key!r}; "
                    f"known: {sorted(_RUN_WRITABLE)}"
                )
            if key in _RUN_JSON_FIELDS:
                value = json.dumps(value, ensure_ascii=False)
            assignments.append(f"{column}=?")
            params.append(value)
        if not assignments:
            return self.run(run_id)
        with _LOCK, self._session() as conn:
            row = conn.execute(
                f"UPDATE panel_runs SET {', '.join(assignments)} "
                f"WHERE run_id=? RETURNING {_RUN_COLUMNS}",
                (*params, run_id),
            ).fetchone()
        return _run_from_row(row) if row else None

    def mark_run_finished(self, run_id: str, *, status: str, outcome: str,
                          detail: str = "", **found: Any) -> PanelRun | None:
        return self.update_run(
            run_id, status=status, outcome=outcome, detail=detail,
            proc_key=None, finished_at=_now(), **found,
        )

    def contestants(self) -> list[dict[str, Any]]:
        """The roster, derived from runs rather than declared anywhere."""
        with self._session() as conn:
            rows = conn.execute(
                """SELECT r.model, r.harness, r.status, COUNT(*) AS n
                   FROM panel_runs r JOIN panel_tasks t ON t.task_id=r.task_id
                   WHERE t.retired_at IS NULL
                   GROUP BY r.model, r.harness, r.status"""
            ).fetchall()
        by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            entry = by_key.setdefault(
                (row["model"], row["harness"]),
                {"model": row["model"], "harness": row["harness"],
                 "queued": 0, "running": 0, "done": 0, "failed": 0},
            )
            entry[row["status"]] = row["n"]
        return sorted(by_key.values(), key=lambda e: (e["model"], e["harness"]))

    # -- fixed lists -----------------------------------------------------------
    #
    # Who judges what is decided before anyone starts: vote_planning draws each
    # evaluator a fixed list, a pair that needs three people goes to three
    # different lists, and the panel serves each list in order. Nothing is
    # grabbed or reserved, so two people can never land on the same slot and
    # nobody can vote on a pair that was not handed to them.

    def manifest(self, *, conn: sqlite3.Connection | None = None) -> dict[str, Any]:
        """The roster as vote_planning reads it: tasks, contestants, runs.

        A run id never changes and a stored run is never overwritten, so the
        id doubles as the artifact's revision. Retired runs and tasks stay in,
        marked inactive: a plan must not quietly lose rows that hold votes.
        """
        with (self._session() if conn is None else nullcontext(conn)) as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN")
            tasks = [PanelTask(**dict(r)) for r in conn.execute(
                "SELECT * FROM panel_tasks ORDER BY domain, seq")]
            retired = {r[0] for r in conn.execute("SELECT run_id FROM panel_run_retirements")}
            runs = [_run_from_row(r) for r in conn.execute(
                f"SELECT {_RUN_COLUMNS} FROM panel_runs ORDER BY created_at")]
        live = {t.task_id for t in tasks if not t.retired_at}
        contestants: dict[str, dict[str, Any]] = {}
        artifacts = []
        for run in runs:
            cid = "|".join(run.contestant())
            active = run.task_id in live and run.run_id not in retired
            entry = contestants.setdefault(cid, {
                "id": cid, "model": run.model, "harness": run.harness,
                "active": False})
            entry["active"] = entry["active"] or active
            artifact = {
                "id": run.run_id, "task_id": run.task_id, "contestant_id": cid,
                "revision": run.run_id, "votable": run.votable,
                "delivered": run.delivered, "active": active,
            }
            source = run.stats.get("import_source") or {}
            # Only an audited empty model result is eligible for rule adjudication.
            # A missing file or a legacy null path is not evidence of model failure.
            if (run.status == "failed" and run.votable and not run.delivered
                    and source.get("status") == "fail-model"
                    and source.get("no_artifact") is True
                    and source.get("reason") and source.get("evidence_id")):
                artifact["model_failure"] = {
                    "reason": source["reason"], "evidence_id": source["evidence_id"],
                }
            artifacts.append(artifact)
        return {
            "schema_version": 1, "snapshot_at": _now(),
            "tasks": [{"id": t.task_id, "domain": t.domain, "weight": 1.0,
                       "active": not t.retired_at} for t in tasks],
            "contestants": sorted(contestants.values(), key=lambda c: c["id"]),
            "artifacts": artifacts,
        }

    def rename_contestants(self, *, domain: str, renames: list[tuple[str, str, str]],
                           apply: bool = False) -> dict[str, Any]:
        """Correct model identities in one domain, never artifacts or issued work.

        Preview and apply validate the same snapshot. Publication adds only an
        identity-corrected parent plan; old plans, lists and votes remain frozen.
        """
        from life_arena.vote_planning.planning import validate_plan

        def name(value):
            return isinstance(value, str) and bool(value.strip()) and "|" not in value

        if not name(domain) or not isinstance(renames, list) or not renames:
            raise ValueError("更名必须指定有效 domain 和非空选手列表，名称不能含管道符")
        if type(apply) is not bool:
            raise ValueError("apply 必须是布尔值")
        if apply and self._read_only:
            raise ValueError("只读预览不能执行更名")
        sources, targets, identities = set(), set(), {}
        for entry in renames:
            if (not isinstance(entry, (tuple, list)) or len(entry) != 3
                    or not all(name(value) for value in entry)):
                raise ValueError("更名须为 (old_model, harness, new_model)，名称不能为空或含管道符")
            old, harness, new = entry
            if old == new:
                raise ValueError("新旧名称相同，不能更名")
            if (old, harness) in sources or (new, harness) in targets:
                raise ValueError("不能重复更名同一选手或把多个选手改为同一身份")
            sources.add((old, harness))
            targets.add((new, harness))
            identities[f"{old}|{harness}"] = f"{new}|{harness}"

        with _LOCK, self._session() as conn:
            conn.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
            manifest = self.manifest(conn=conn)
            if domain not in {t["domain"] for t in manifest["tasks"]}:
                raise ValueError(f"domain 不存在：{domain}")
            runs = conn.execute(
                "SELECT r.run_id,r.model,r.harness,r.status FROM panel_runs r"
                " JOIN panel_tasks t USING(task_id) WHERE t.domain=?", (domain,)).fetchall()
            by_contestant = {}
            for run in runs:
                by_contestant.setdefault((run["model"], run["harness"]), []).append(run)
            updates, summary = {}, []
            for old, harness, new in renames:
                matched = by_contestant.get((old, harness))
                if not matched:
                    raise ValueError(f"源名不存在：{old}|{harness}（{domain}）")
                if (new, harness) in by_contestant:
                    raise ValueError(f"目标身份已存在，不能合并选手：{new}|{harness}（{domain}）")
                if any(r["status"] in ("queued", "running") for r in matched):
                    raise ValueError(f"选手仍有 queued/running run，不能更名：{old}|{harness}")
                updates.update((r["run_id"], new) for r in matched)
                summary.append({"old_model": old, "new_model": new, "harness": harness,
                                "run_count": len(matched)})

            # Issued scopes are immutable too, even when their current source
            # pair does not contain the renamed contestant (runtime repair can).
            for row in conn.execute(
                    "SELECT a.row_json FROM panel_assignments a JOIN panel_tasks t USING(task_id)"
                    " WHERE t.domain=? AND a.kind='repeat'", (domain,)):
                if set(json.loads(row[0]).get("repeat_contestant_ids", [])) & identities.keys():
                    raise ValueError("限定复评仍引用旧选手身份，当前不能更名")

            projected = deepcopy(manifest)
            roster = {c["id"]: c for c in manifest["contestants"]}
            for old, harness, new in renames:
                roster[f"{new}|{harness}"] = {"id": f"{new}|{harness}", "model": new, "harness": harness}
            contestants, renamed_ids = {}, {}
            for artifact in projected["artifacts"]:
                if artifact["id"] in updates:
                    artifact["contestant_id"] = identities[artifact["contestant_id"]]
                    renamed_ids[artifact["id"]] = artifact["contestant_id"]
                cid = artifact["contestant_id"]
                contestant = contestants.setdefault(cid, {**roster[cid], "active": False})
                contestant["active"] |= artifact["active"]
            projected["contestants"] = sorted(contestants.values(), key=lambda c: c["id"])
            artifact_ids = {a["id"] for a in manifest["artifacts"]}
            labels = {old: new for old, new in identities.items() if old not in artifact_ids}

            plans, versions = [], []
            operation = "rename-contestants-" + uuid.uuid4().hex
            latest = conn.execute(
                "SELECT p.*,r.status FROM panel_plan_versions p JOIN panel_rounds r USING(round_id)"
                " WHERE p.version=(SELECT MAX(v.version) FROM panel_plan_versions v"
                " WHERE v.round_id=p.round_id) ORDER BY p.round_id").fetchall()
            for version in latest:
                parent = json.loads(version["plan_json"])
                rows = parent.get("rows", []) + parent.get("rule_results", [])
                if not any(row.get(f"artifact_{side}") in updates for row in rows for side in ("a", "b")):
                    continue
                round_id = version["round_id"]
                if version["status"] != "open":
                    raise ValueError(f"轮次 {round_id} 已关闭，当前不能更名")
                if parent.get("round_id") != round_id or parent.get("plan_id") != version["plan_id"]:
                    raise ValueError(f"轮次 {round_id} 最新计划身份与存储记录不符，不能更名")
                metadata = parent.get("metadata", {})
                if (metadata.get("update_kind") == "targeted_new_contestants"
                        and any(parent.get("repeat_target_by_domain", {}).values())):
                    raise ValueError(f"轮次 {round_id} 有限定复评目标（包括尚未派发的目标），当前不能更名")
                try:
                    validate_plan(manifest, parent)
                except ValueError as exc:
                    raise ValueError(f"轮次 {round_id} 最新计划校验失败，不能更名：{exc}") from exc
                plan = deepcopy(parent)
                for row in plan["rows"] + plan.get("rule_results", []):
                    for side in ("a", "b"):
                        if row[f"artifact_{side}"] in renamed_ids:
                            row[f"contestant_{side}"] = renamed_ids[row[f"artifact_{side}"]]
                # Current diagnostics use run IDs; legacy contestant labels may
                # also occur here. Correct labels only, never recalculate a graph.
                for report in plan.get("graph_diagnostics", {}).values():
                    if report.get("domain") == domain:
                        if "nodes" in report:
                            report["nodes"] = [labels.get(n, n) for n in report["nodes"]]
                        for key in ("components", "candidate_components"):
                            if key in report:
                                report[key] = [[labels.get(n, n) for n in group] for group in report[key]]
                metadata = plan.setdefault("metadata", {})
                if metadata.get("domain") == domain:
                    for key in ("new_contestants", "anchors"):
                        if key in metadata:
                            metadata[key] = [identities.get(n, n) for n in metadata[key]]
                    for key in ("targeted_baseline", "targeted_targets"):
                        if key in metadata:
                            metadata[key] = {identities.get(n, n): value for n, value in metadata[key].items()}
                    for shortage in metadata.get("targeted_shortages", []) + metadata.get("targeted_task_targets", []):
                        if "contestant" in shortage:
                            shortage["contestant"] = identities.get(shortage["contestant"], shortage["contestant"])
                        if "opponents" in shortage:
                            shortage["opponents"] = [identities.get(n, n) for n in shortage["opponents"]]
                metadata.update(update_kind="rename_contestants", operation=operation,
                                parent_plan_id=parent["plan_id"], parent_plan_hash=self._replacement_hash(parent))
                plan.pop("plan_id", None)
                plans.append(validate_plan(projected, plan))
                versions.append({"round_id": round_id, "old_version": version["version"],
                                 "new_version": version["version"] + 1})

            if apply:
                conn.executemany("UPDATE panel_runs SET model=? WHERE run_id=?",
                                 [(model, run_id) for run_id, model in updates.items()])
                for plan in plans:
                    self._publish_plan(conn, plan["round_id"], plan["plan_id"], plan, assignments=[])
            return {"domain": domain, "renames": summary, "plans": versions,
                    "renamed_runs": len(updates), "applied": apply}

    #: Identity of a list row: once published, none of this may change.
    _ROW_IDENTITY = ("reviewer_id", "sequence_no", "round_id", "pair_id",
                     "task_id", "artifact_a", "artifact_b", "shown_left",
                     "kind", "repeat_source_assignment_id")

    @staticmethod
    def _retired_assignments(conn: sqlite3.Connection) -> set[str]:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table'"
                        " AND name='panel_assignment_retirements'").fetchone() is None:
            return set()
        return {r[0] for r in conn.execute(
            "SELECT assignment_id FROM panel_assignment_retirements")}

    @staticmethod
    def _active_assignment_filter(conn: sqlite3.Connection) -> str:
        # A read-only preview of an old database must not migrate it.
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table'"
                        " AND name='panel_assignment_retirements'").fetchone() is None:
            return ""
        return (" AND NOT EXISTS (SELECT 1 FROM panel_assignment_retirements ar"
                " WHERE ar.assignment_id=a.assignment_id)")

    @staticmethod
    def _replacement_hash(value: Any) -> str:
        return hashlib.sha256(json.dumps(
            value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":")).encode("utf-8")).hexdigest()

    def _replacement_state(self, conn: sqlite3.Connection, *,
                           keys: set[str] | None = None) -> dict[str, str]:
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        queries = {
            "accounts": ("SELECT user_id,username,role,active FROM panel_users"
                         " ORDER BY user_id" if "panel_users" in tables else None),
            "tasks": "SELECT * FROM panel_tasks ORDER BY task_id",
            "runs": "SELECT * FROM panel_runs ORDER BY run_id",
            "run_retirements": "SELECT * FROM panel_run_retirements ORDER BY run_id",
            "rounds": "SELECT * FROM panel_rounds ORDER BY round_id",
            "plans": "SELECT * FROM panel_plan_versions ORDER BY round_id,version",
            "assignments": (
                "SELECT assignment_id,round_id,plan_version,reviewer_id,sequence_no,"
                "pair_id,task_id,run_a,run_b,shown_left,kind,repeat_source_assignment_id,"
                "repeat_stratum,row_json FROM panel_assignments"
                " WHERE json_extract(row_json,'$.pool_origin_assignment_id') IS NULL ORDER BY assignment_id"),
            "assignment_retirements": (
                "SELECT * FROM panel_assignment_retirements"
                f" WHERE reason NOT IN ({','.join(map(repr, panel_pool.RUNTIME_REASONS))}) ORDER BY assignment_id"
                if "panel_assignment_retirements" in tables else None),
        }
        if "panel_pool_members" in tables:
            # Which rounds are approved for the pool is publication input; who is
            # recorded under a round is not, and claims never write that table.
            queries["pool_approval"] = "SELECT DISTINCT round_id FROM panel_pool_members ORDER BY round_id"
            queries["pool_operations"] = "SELECT operation,request_hash FROM panel_pool_operations ORDER BY operation"
        return {key: self._replacement_hash(
            [tuple(r) for r in conn.execute(sql)] if sql else [])
            for key, sql in queries.items() if keys is None or key in keys}

    def replacement_state(self) -> dict[str, str]:
        """Publication inputs, excluding normal reviewing and login progress."""
        with self._session() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN")
            return self._replacement_state(conn)

    def _replacement_progress(self, conn: sqlite3.Connection, round_id: str) -> str:
        assignments = [tuple(r) for r in conn.execute(
            "SELECT assignment_id,served_at,vote_id,completed_at FROM panel_assignments"
            " WHERE round_id=? ORDER BY assignment_id", (round_id,))]
        votes = [tuple(r) for r in conn.execute(
            "SELECT * FROM panel_votes WHERE assignment_id IN"
            " (SELECT assignment_id FROM panel_assignments WHERE round_id=?)"
            " OR vote_id IN (SELECT vote_id FROM panel_assignments WHERE round_id=?)"
            " ORDER BY vote_id", (round_id, round_id))]
        return self._replacement_hash({"assignments": assignments, "votes": votes})

    def replacement_progress(self, round_id: str) -> str:
        """Freeze this round's reviewing progress, including detached vote records."""
        with self._session() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN")
            return self._replacement_progress(conn, round_id)

    def pending_assignment_ids(self, reviewer_ids: list[str], *,
                               conn: sqlite3.Connection | None = None) -> list[str]:
        """Outstanding work across open rounds, including leased but unsubmitted rows."""
        if not reviewer_ids:
            raise ValueError("待办统计必须指定接收人")
        with (self._session() if conn is None else nullcontext(conn)) as conn:
            return [r[0] for r in conn.execute(
                "SELECT a.assignment_id FROM panel_assignments a"
                " JOIN panel_rounds r ON r.round_id=a.round_id"
                f" WHERE {panel_workload.PENDING_ASSIGNMENT_SQL}"
                + self._active_assignment_filter(conn)
                + f" AND a.reviewer_id IN ({','.join('?' for _ in reviewer_ids)})"
                " ORDER BY a.assignment_id", reviewer_ids)]

    def unstarted_batch_assignments(self, round_id: str, batch_versions: list[int], *,
                                    candidate_ids: list[str] | None = None,
                                    conn: sqlite3.Connection | None = None) -> list[str]:
        """Select movable batch rows without stranding retained repeats."""
        if (not batch_versions or len(set(batch_versions)) != len(batch_versions)
                or any(type(v) is not int or v < 1 for v in batch_versions)):
            raise ValueError("重分批次必须是无重复的正整数版本")
        with (self._session() if conn is None else nullcontext(conn)) as conn:
            versions = {r[0] for r in conn.execute(
                "SELECT version FROM panel_plan_versions WHERE round_id=?", (round_id,))}
            if not set(batch_versions) <= versions:
                raise ValueError("重分批次不存在")
            active_filter = self._active_assignment_filter(conn)
            raw = {r["assignment_id"]: dict(r) for r in conn.execute(
                "SELECT a.assignment_id,a.round_id,a.reviewer_id,a.sequence_no,a.kind,"
                "a.repeat_source_assignment_id,a.served_at,a.vote_id,a.completed_at,"
                "COALESCE(json_extract(a.row_json, '$.batch_version'),a.plan_version) AS batch_version,"
                "COALESCE(json_extract(a.row_json, '$.min_intervening_firsts'),0) AS min_intervening_firsts"
                " FROM panel_assignments a WHERE 1=1" + active_filter)}
            voted = {r[0] for r in conn.execute(
                "SELECT assignment_id FROM panel_votes WHERE assignment_id IS NOT NULL")}
            selected = {r["assignment_id"] for r in raw.values()
                        if r["round_id"] == round_id
                        and r["batch_version"] in batch_versions
                        and all(r[k] is None for k in ("served_at", "vote_id", "completed_at"))
                        and r["assignment_id"] not in voted}
            if candidate_ids is not None:
                selected.intersection_update(candidate_ids)
            protected = {r["repeat_source_assignment_id"] for r in raw.values()
                         if r["kind"] == "repeat" and r["assignment_id"] not in selected}
            open_rounds = {r[0] for r in conn.execute(
                "SELECT round_id FROM panel_rounds WHERE status='open'")}
            firsts_by_reviewer: dict[str, list[dict[str, Any]]] = {}
            for first in raw.values():
                if (first["kind"] == "first" and first["round_id"] in open_rounds
                        and first["assignment_id"] in selected):
                    firsts_by_reviewer.setdefault(first["reviewer_id"], []).append(first)
            # A retained repeat can only use firsts before it in the reviewer's
            # fixed list as its required intervening judgments. Keep selected
            # firsts in that interval, otherwise an old repeat may become
            # permanently unclaimable after the move.
            for repeat in raw.values():
                if (repeat["kind"] != "repeat" or repeat["assignment_id"] in selected
                        or repeat["round_id"] not in open_rounds):
                    continue
                required = repeat["min_intervening_firsts"]
                if not required:
                    continue
                source_id = repeat["repeat_source_assignment_id"]
                source = raw.get(source_id)
                if source is None or source["reviewer_id"] != repeat["reviewer_id"]:
                    continue
                protected.update(
                    first["assignment_id"] for first in firsts_by_reviewer.get(repeat["reviewer_id"], [])
                    if source["sequence_no"] < first["sequence_no"] < repeat["sequence_no"]
                )
            return sorted(selected - protected - panel_pool.window_ids(conn))

    def preview_pool_enable(self, *, round_id: str, reviewer_ids: list[str],
                            batch_versions: list[int], operation: str) -> dict[str, Any]:
        """Freeze an explicitly approved unfinished range without writing."""
        if not operation.strip():
            raise ValueError("必须提供启用操作名称")
        return panel_pool.preview(self, {
            "round_id": round_id, "reviewer_ids": sorted(reviewer_ids),
            "batch_versions": sorted(batch_versions), "operation": operation})

    def enable_pool(self, proposal: dict[str, Any]) -> dict[str, Any]:
        """Apply the frozen preview explicitly; application startup never enables it."""
        if self._read_only:
            raise ValueError("只读预览不能启用共享池")
        with _LOCK:
            return panel_pool.activate(self, proposal)

    def dispatch_roster(self, round_id: str) -> list[str] | None:
        """Names allowed new work in a round; None keeps legacy publishers unchanged."""
        path = self.db_path.parent / "dispatch_roster.json"
        if not path.exists():
            return None
        names = json.loads(path.read_text()).get(round_id)
        if names is not None and (not isinstance(names, list)
                or any(not isinstance(n, str) or not n for n in names)
                or len(set(names)) != len(names)):
            raise ValueError("派票名单必须是无重复的账号列表")
        return sorted(names) if names is not None else None

    def set_dispatch_roster(self, round_id: str, usernames: list[str]) -> list[str]:
        """Only change eligibility for future allocation, never account or list state."""
        if self._read_only:
            raise ValueError("只读预览不能修改名单")
        if len(set(usernames)) != len(usernames):
            raise ValueError("派票名单不能重复")
        path = self.db_path.parent / "dispatch_roster.json"
        with _LOCK, self._session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if not isinstance(round_id, str) or not round_id.strip():
                raise ValueError("轮次不能为空")
            eligible = {r[0] for r in conn.execute(
                "SELECT username FROM panel_users WHERE role='evaluator'")}
            if not set(usernames) <= eligible:
                raise ValueError("名单只能包含已有评委账号")
            rosters = json.loads(path.read_text()) if path.exists() else {}
            rosters[round_id] = sorted(usernames)
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
                json.dump(rosters, stream, ensure_ascii=False, indent=2)
            Path(stream.name).replace(path)
        return sorted(usernames)

    def publish_assignment_append(
        self, *, round_id: str, plan_id: str, plan: dict[str, Any],
        assignments: list[dict[str, Any]], reviewer_ids: list[str],
        expected_version: int, expected_state: dict[str, str],
        expected_roster: list[str], requested_count: int,
        expected_workload: list[str] | None = None,
    ) -> dict[str, Any]:
        """Publish one frozen increment; normal voting does not replace any old row.

        ``expected_workload`` records the snapshot used to balance the preview;
        normal reviewing progress may change it before apply.
        """
        metadata = plan.get("metadata", {})
        operation = metadata.get("operation")
        receivers = set(reviewer_ids)
        incoming = {r["assignment_id"]: r for r in assignments}
        if (not operation or type(requested_count) is not int or requested_count <= 0
                or not receivers or len(receivers) != len(reviewer_ids)
                or len(incoming) != len(assignments) or plan.get("plan_id") != plan_id
                or plan.get("round_id") != round_id):
            raise ValueError("批次、接收名单和新增量必须明确且有效")
        with _LOCK, self._session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            versions = conn.execute(
                "SELECT * FROM panel_plan_versions WHERE round_id=? ORDER BY version", (round_id,)
            ).fetchall()
            raw = {r["assignment_id"]: dict(r) for r in conn.execute("SELECT * FROM panel_assignments")}
            previous = [v for v in versions if v["plan_id"] == plan_id
                        or json.loads(v["plan_json"]).get("metadata", {}).get("operation") == operation]
            if previous:
                published_ids = {aid for aid, r in raw.items() if r["round_id"] == round_id
                                 and r["plan_version"] == previous[0]["version"]
                                 and not json.loads(r["row_json"]).get("replaces_assignment_id")
                                 and not json.loads(r["row_json"]).get("pool_origin_assignment_id")}
                def same_published_row(aid, row):
                    if aid not in raw:
                        return False
                    stored = json.loads(raw[aid]["row_json"])
                    if panel_pool.enabled(conn):
                        return {k: v for k, v in stored.items() if k != "sequence_no"} == {
                            k: v for k, v in row.items() if k != "sequence_no"}
                    return stored == row
                if (len(previous) != 1 or json.loads(previous[0]["plan_json"]) != plan
                        or len(published_ids) != requested_count or not published_ids <= incoming.keys()
                        or any(not same_published_row(aid, row) for aid, row in incoming.items())):
                    raise ValueError("同一批次已有不同发布内容")
                return {"status": "already_published", "version": previous[0]["version"], "added": 0}
            if (versions[-1]["version"] if versions else 0) != expected_version:
                raise ValueError("父计划版本已变化，请重新预览")
            if self._replacement_state(conn) != expected_state:
                raise ValueError("发布输入已变化，请重新预览")
            if (metadata.get("allocation_policy") == "open_rounds_remaining_work"
                    and expected_workload is None):
                raise ValueError("按总待办均衡的预览必须记录待办快照")
            # Reviewers may finish work between preview and apply. The frozen
            # assignment list remains authoritative; structural state checks
            # below still reject a competing publication or roster change.
            roster = self.dispatch_roster(round_id)
            if roster is None or roster != sorted(expected_roster):
                raise ValueError("派票名单未配置或已改变，请重新预览")
            users = {r["user_id"]: r for r in conn.execute(
                "SELECT user_id,username,role,active FROM panel_users")}
            if any(who not in users or users[who]["username"] not in roster
                   or users[who]["role"] != "evaluator" or not users[who]["active"] for who in receivers):
                raise ValueError("接收者不在启用的派票名单内")
            if versions:
                parent = json.loads(versions[-1]["plan_json"])
                if (metadata.get("parent_plan_id") != parent["plan_id"]
                        or plan["rows"][:len(parent["rows"])] != parent["rows"]):
                    raise ValueError("追加不能修改原计划对子")
                for key in ("min_repeat_gap", "min_repeat_judgments", "repeat_overlap_fraction", "repeat_source_scope"):
                    if plan.get(key) != parent.get(key):
                        raise ValueError("追加不能改变复评规则")
            elif metadata.get("parent_plan_id") is not None:
                raise ValueError("首次发布不能引用不存在的父计划")
            assignments = panel_pool.publication_rows(self, conn, round_id, assignments)
            incoming = {r["assignment_id"]: r for r in assignments}
            retired = self._retired_assignments(conn)
            kept = {aid: json.loads(r["row_json"]) for aid, r in raw.items()
                    if r["round_id"] == round_id and aid not in retired}
            if any(incoming.get(aid) != row for aid, row in kept.items()):
                raise ValueError("旧清单必须原样保留")
            new = [row for aid, row in incoming.items() if aid not in kept]
            if len(new) != requested_count:
                raise ValueError("实际新增任务数与请求量不符")
            if metadata.get("update_kind") == "coverage_repair":
                requested_pairs = set(metadata["coverage_repair_pair_ids"])
                keys = {(row["task_id"], *sorted((row["artifact_a"], row["artifact_b"]))) for row in new}
                if (len(keys) != len(new) or any(row["kind"] != "first"
                        or row["pair_id"] not in requested_pairs for row in new)):
                    raise ValueError("覆盖修复只能为批准对局各补一份普通首评")
                covered = {(r["task_id"], *sorted((r["run_a"], r["run_b"])))
                           for aid, r in raw.items() if aid not in retired and r["kind"] == "first"}
                covered.update((r["task_id"], *sorted((r["run_a"], r["run_b"]))) for r in conn.execute(
                    "SELECT task_id,run_a,run_b FROM panel_votes WHERE repeat_of IS NULL"
                    " AND choice IN ('a','b','tie','both_bad')"))
                if keys & covered:
                    raise ValueError("待修复对局已有有效首评或活跃任务，请重新预览")
            seen = {(r["reviewer_id"], r["task_id"], *sorted((r["run_a"], r["run_b"])))
                    for aid, r in raw.items() if aid not in retired and r["kind"] == "first"}
            seen.update((r["voter_id"], r["task_id"], *sorted((r["run_a"], r["run_b"])))
                        for r in conn.execute("SELECT * FROM panel_votes WHERE repeat_of IS NULL"))
            repeated = {r["repeat_source_assignment_id"] for aid, r in raw.items()
                        if aid not in retired and r["round_id"] == round_id and r["kind"] == "repeat"}
            skipped = {r[0] for r in conn.execute(
                "SELECT assignment_id FROM panel_votes WHERE choice=?", (SKIP_CHOICE,))}
            maxima = {}
            for r in raw.values():
                maxima[r["reviewer_id"]] = max(maxima.get(r["reviewer_id"], 0), r["sequence_no"])
            positions = set()
            for row in new:
                aid, who, seq = row["assignment_id"], row["reviewer_id"], row["sequence_no"]
                if (aid in raw or who not in receivers or row["round_id"] != round_id
                        or row.get("plan_id") != plan_id or type(seq) is not int
                        or seq <= maxima.get(who, 0) or (who, seq) in positions
                        or row["shown_left"] not in (row["artifact_a"], row["artifact_b"])):
                    raise ValueError("新增任务身份、归属或顺序不符")
                positions.add((who, seq))
                if row["kind"] == "first":
                    key = (who, row["task_id"], *sorted((row["artifact_a"], row["artifact_b"])))
                    if key in seen:
                        raise ValueError("新首评与已有任务或历史票重复")
                    seen.add(key)
                elif row["kind"] == "repeat":
                    source_id = row.get("repeat_source_assignment_id")
                    source = incoming.get(source_id)
                    if (not source or source["kind"] != "first" or source_id in skipped
                            or source_id in repeated or any(source[k] != row[k] for k in (
                                "reviewer_id", "round_id", "pair_id", "task_id", "artifact_a", "artifact_b"))
                            or row.get("min_repeat_gap_seconds") != plan.get("min_repeat_gap", 900)
                            or row.get("min_intervening_firsts") != plan.get("min_repeat_judgments", 15)):
                        raise ValueError("新增复评来源或间隔不符")
                    repeated.add(source_id)
                else:
                    raise ValueError("未知任务类型")
            version = self._publish_plan(conn, round_id, plan_id, plan, assignments)
            if panel_pool.enabled(conn):
                conn.executemany("INSERT OR IGNORE INTO panel_pool_members VALUES (?,?)",
                                 [(round_id, who) for who in sorted(receivers)])
            slots = metadata.get("repeat_pending", [])
            if slots:
                panel_pool.reserve_repeat_slots(conn, round_id=round_id, version=version,
                                                plan_id=plan_id, slots=slots)
            return {"status": "published", "version": version, "added": len(new),
                    "deferred_repeats": sum(row["count"] for row in slots)}

    def publish_plan(self, *, round_id: str, plan_id: str, plan: dict[str, Any],
                     assignments: list[dict[str, Any]]) -> int:
        """Store a plan version and the list rows it adds; returns the version.

        Append-only. A row already stored may come back (vote_planning hands
        back the whole list on an incremental run) but not changed: someone
        may be looking at it. Any changed row refuses the whole publish.
        """
        with _LOCK, self._session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            return self._publish_plan(conn, round_id, plan_id, plan, assignments)

    def _publish_plan(self, conn: sqlite3.Connection, round_id: str, plan_id: str,
                      plan: dict[str, Any], assignments: list[dict[str, Any]], *,
                      insert_only: bool = False) -> int:
        if not insert_only:
            assignments = panel_pool.publication_rows(self, conn, round_id, assignments)
        now = _now()
        existing = conn.execute(
            "SELECT status FROM panel_rounds WHERE round_id=?", (round_id,)
        ).fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO panel_rounds(round_id, created_at) VALUES (?, ?)",
                (round_id, now))
        elif existing["status"] != "open":
            raise ValueError(f"轮次 {round_id} 已关闭，不能再发布")
        version = conn.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM panel_plan_versions"
            " WHERE round_id=?", (round_id,)).fetchone()[0]
        conn.execute(
            "INSERT INTO panel_plan_versions(round_id, version, plan_id,"
            " plan_json, published_at) VALUES (?, ?, ?, ?, ?)",
            (round_id, version, plan_id,
             json.dumps(plan, ensure_ascii=False), now))
        # Replacement has already checked its read set under this write lock.
        # INSERT (never UPSERT) makes an unexpected existing ID fail atomically.
        prepared = set()
        if insert_only:
            for row in assignments:
                if row["reviewer_id"] not in prepared:
                    panel_pool.preserve_window(self, conn, row["reviewer_id"])
                    prepared.add(row["reviewer_id"])
                self._insert_assignment(conn, row, version)
            panel_pool.enroll(conn, assignments)
            return version
        retired = self._retired_assignments(conn)
        added = []
        for row in assignments:
            if row["round_id"] != round_id:
                raise ValueError(f"清单行 {row['assignment_id']} 不属于轮次 {round_id}")
            if row["assignment_id"] in retired:
                raise ValueError("撤回的清单行不能重新发布")
            old = conn.execute(
                "SELECT row_json FROM panel_assignments WHERE assignment_id=?",
                (row["assignment_id"],)).fetchone()
            if old is not None:
                before = json.loads(old["row_json"])
                if any(before.get(k) != row.get(k) for k in self._ROW_IDENTITY):
                    raise ValueError(
                        f"清单行 {row['assignment_id']} 已发出，不能改")
                continue
            if row.get("repeat_source_assignment_id") in retired:
                raise ValueError("新增复评不能使用已撤回的来源")
            if row["reviewer_id"] not in prepared:
                panel_pool.preserve_window(self, conn, row["reviewer_id"])
                prepared.add(row["reviewer_id"])
            self._insert_assignment(conn, row, version)
            added.append(row)
        panel_pool.enroll(conn, added)
        return version

    @staticmethod
    def _insert_assignment(conn: sqlite3.Connection, row: dict[str, Any], version: int) -> None:
        run_a, run_b = sorted((row["artifact_a"], row["artifact_b"]))
        conn.execute(
            "INSERT INTO panel_assignments(assignment_id, round_id,"
            " plan_version, reviewer_id, sequence_no, pair_id, task_id,"
            " run_a, run_b, shown_left, kind,"
            " repeat_source_assignment_id, repeat_stratum, row_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (row["assignment_id"], row["round_id"], version, row["reviewer_id"],
             row["sequence_no"], row["pair_id"], row["task_id"], run_a,
             run_b, row["shown_left"], row["kind"],
             row.get("repeat_source_assignment_id"),
             row.get("repeat_stratum"),
             json.dumps(row, ensure_ascii=False, sort_keys=True)))

    def _live_replacement_checks(
        self, round_id: str, raw: dict[str, dict[str, Any]],
        active: dict[str, dict[str, Any]], additions: list[dict[str, Any]],
        incoming: dict[str, dict[str, Any]], retire_ids: set[str], receivers: set[str],
    ) -> list[tuple[str, tuple[Any, ...], str]]:
        """Indexed read predicates, including absence checks for new IDs/votes.

        Keep original row JSON only for this round's retained/retired rows.
        Cross-round histories use scalar identity fields, never old vote payloads
        or old plan JSON. Ordinary leases/votes enter only the dependency set.
        """
        people = sorted(receivers | {raw[aid]["reviewer_id"] for aid in retire_ids})
        people_json = json.dumps(people)
        ids_json = json.dumps(sorted(active))
        progress_ids = set(retire_ids)
        for repeat in additions:
            if repeat["kind"] != "repeat":
                continue
            source = incoming[repeat["repeat_source_assignment_id"]]
            progress_ids.add(source["assignment_id"])
            if repeat["min_intervening_firsts"]:
                progress_ids.update(r["assignment_id"] for r in incoming.values()
                                    if r["kind"] == "first" and r["round_id"] == round_id
                                    and r["reviewer_id"] == repeat["reviewer_id"]
                                    and r["pair_id"] != source["pair_id"]
                                    and source["sequence_no"] < r["sequence_no"] < repeat["sequence_no"])
        progress_json = json.dumps(sorted(progress_ids))
        task_json = json.dumps(sorted({r["task_id"] for r in incoming.values()}))
        run_json = json.dumps(sorted({r[k] for r in incoming.values() for k in ("artifact_a", "artifact_b")}))
        checks = [
            ("SELECT version,plan_id,plan_json FROM panel_plan_versions WHERE round_id=?"
             " ORDER BY version DESC LIMIT 1", (round_id,), "identity"),
            ("SELECT user_id,username,role,active FROM panel_users"
             " WHERE user_id IN (SELECT value FROM json_each(?)) ORDER BY user_id",
             (people_json,), "identity"),
            ("SELECT * FROM panel_tasks WHERE task_id IN (SELECT value FROM json_each(?)) ORDER BY task_id",
             (task_json,), "identity"),
            ("SELECT * FROM panel_runs WHERE run_id IN (SELECT value FROM json_each(?)) ORDER BY run_id",
             (run_json,), "identity"),
            ("SELECT * FROM panel_run_retirements WHERE run_id IN (SELECT value FROM json_each(?)) ORDER BY run_id",
             (run_json,), "identity"),
            ("SELECT assignment_id,round_id,plan_version,reviewer_id,sequence_no,pair_id,task_id,"
             "run_a,run_b,shown_left,kind,repeat_source_assignment_id,repeat_stratum,row_json"
             " FROM panel_assignments WHERE assignment_id IN (SELECT value FROM json_each(?))"
             " ORDER BY assignment_id", (ids_json,), "identity"),
            # Also detect phantom rows, including runtime repeat repairs which
            # do not publish another plan version, without reading their JSON.
            ("SELECT a.assignment_id,a.reviewer_id,a.round_id,a.sequence_no,a.pair_id,a.task_id,"
             "a.run_a,a.run_b,a.kind,a.repeat_source_assignment_id,"
             "CASE WHEN a.kind='repeat' THEN json_extract(a.row_json, '$.min_intervening_firsts') END,"
             "json_extract(a.row_json, '$.replaces_assignment_id'),ar.assignment_id,ar.reason"
             " FROM panel_assignments a LEFT JOIN panel_assignment_retirements ar USING(assignment_id)"
             " WHERE a.reviewer_id IN (SELECT value FROM json_each(?))"
             " ORDER BY a.assignment_id", (people_json,), "history"),
            ("SELECT round_id,status FROM panel_rounds WHERE round_id=? OR round_id IN"
             " (SELECT round_id FROM panel_assignments WHERE reviewer_id IN"
             " (SELECT value FROM json_each(?))) ORDER BY round_id", (round_id, people_json), "identity"),
            ("SELECT assignment_id,served_at FROM panel_assignments"
             " WHERE assignment_id IN (SELECT value FROM json_each(?)) ORDER BY assignment_id",
             (json.dumps(sorted(retire_ids)),), "progress"),
            ("SELECT assignment_id,vote_id,completed_at FROM panel_assignments"
             " WHERE assignment_id IN (SELECT value FROM json_each(?)) ORDER BY assignment_id",
             (progress_json,), "progress"),
            ("SELECT vote_id,assignment_id,choice,voted_at FROM panel_votes WHERE assignment_id IN"
             " (SELECT value FROM json_each(?)) OR vote_id IN"
             " (SELECT vote_id FROM panel_assignments WHERE assignment_id IN"
             " (SELECT value FROM json_each(?))) ORDER BY vote_id",
             (progress_json, progress_json), "progress"),
        ]
        # Only a first vote for one of the proposed recipient/pair identities
        # changes deduplication. Other votes by these recipients are irrelevant.
        first_keys = json.dumps(sorted({(r["reviewer_id"], r["task_id"],
                                        *sorted((r["artifact_a"], r["artifact_b"])))
                                       for r in additions if r["kind"] == "first"}))
        checks.append((
            "SELECT v.vote_id FROM json_each(?) k JOIN panel_votes v"
            " ON v.voter_id=json_extract(k.value,'$[0]') AND v.task_id=json_extract(k.value,'$[1]')"
            " AND v.run_a=json_extract(k.value,'$[2]') AND v.run_b=json_extract(k.value,'$[3]')"
            " WHERE v.repeat_of IS NULL ORDER BY v.vote_id", (first_keys,), "progress"))
        return checks

    @staticmethod
    def _only_repeat_repairs(conn: sqlite3.Connection, before: list[tuple], after: list[tuple]) -> bool:
        """Recognize paired runtime repairs, never arbitrary history edits."""
        old, current = ({r[0]: r for r in rows} for rows in (before, after))
        if not old.keys() <= current.keys():
            return False
        added = current.keys() - old.keys()
        changed = {aid for aid in old if old[aid] != current[aid]}
        if not added or not changed:
            return False
        retired = set(changed)
        for aid in changed:
            if (old[aid][:-2] != current[aid][:-2] or old[aid][-2:] != (None, None)
                    or current[aid][-2:] != (aid, "repeat_source_skipped")):
                return False
        replaced = set()
        for aid in added:
            row = current[aid]
            source = current.get(row[-3])
            if (source is None or source[0] in replaced or row[1:3] != source[1:3]
                    or row[8] != "repeat" or source[8] != "repeat"
                    or row[3] <= source[3] or row[10] != source[10]
                    or source[-2:] != (source[0], "repeat_source_skipped")):
                return False
            first = current.get(row[9])
            if (first is None or first[8] != "first" or first[1:3] != row[1:3]
                    or first[4:8] != row[4:8] or first[-2:] != (None, None)
                    or conn.execute(
                        "SELECT 1 FROM panel_assignments s JOIN panel_votes v ON v.vote_id=s.vote_id"
                        " WHERE s.assignment_id=? AND v.choice IN (?, 'skip')",
                        (source[9], SKIP_CHOICE)).fetchone() is None):
                return False
            receipt = conn.execute(
                "SELECT ar.plan_id,ar.request_hash,a.row_json FROM panel_assignment_retirements ar"
                " JOIN panel_assignments a ON a.assignment_id=? WHERE ar.assignment_id=?",
                (aid, source[0])).fetchone()
            if (receipt is None or receipt["plan_id"] != "repeat-repair-" + source[0]
                    or receipt["request_hash"] != PanelStore._replacement_hash(json.loads(receipt["row_json"]))):
                return False
            replaced.add(source[0])
            if row[-2:] == (aid, "repeat_source_skipped"):
                retired.add(aid)
            elif row[-2:] != (None, None):
                return False
        return replaced == retired

    @staticmethod
    def _replacement_read_set(conn: sqlite3.Connection, checks) -> list[list[tuple]]:
        return [[tuple(r) for r in conn.execute(sql, args)] for sql, args, _ in checks]

    def publish_assignment_replacement(
        self, *, round_id: str, plan_id: str, plan: dict[str, Any],
        assignments: list[dict[str, Any]], retire_assignment_ids: list[str],
        reviewer_ids: list[str], excluded_reviewer_ids: list[str],
        expected_version: int, expected_state: dict[str, str],
        pending_only: bool = False, expected_progress: str | None = None,
        expected_roster: list[str] | None = None,
        batch_versions: list[int] | None = None, expected_workload: list[str] | None = None,
        include_claimed_inactive: bool = False,
        approved_retire_assignment_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Retire never-started lists (or pending rows) and append replacements.

        Partial transfers freeze progress and the dispatch roster as well as
        publication inputs. The pair quotas stay fixed; published rows and
        accounts are never edited.
        """
        retire_ids = set(retire_assignment_ids)
        receivers, excluded = set(reviewer_ids), set(excluded_reviewer_ids)
        rebalance = batch_versions is not None
        online = approved_retire_assignment_ids is not None
        approved = set(approved_retire_assignment_ids or [])
        if online and (not pending_only or not batch_versions or excluded or include_claimed_inactive
                       or plan.get("round_id") != round_id or plan.get("plan_id") != plan_id
                       or not approved or len(approved) != len(approved_retire_assignment_ids)
                       or not retire_ids <= approved):
            raise ValueError("在线重分只能移动批准范围内的未开始批次，不能排除或停用评委")
        if include_claimed_inactive and (not pending_only or rebalance or not excluded):
            raise ValueError("转出已领取任务必须显式指定已停用的转出人，并使用部分转派")
        progress_fields = ("vote_id", "completed_at") if include_claimed_inactive else ("served_at", "vote_id", "completed_at")
        if rebalance and (not pending_only or excluded or expected_workload is None):
            raise ValueError("批次重分必须冻结跨轮次待办，不排除或停用评委")
        if (not retire_ids or len(retire_ids) != len(retire_assignment_ids)
                or not receivers or (not rebalance and (not excluded or receivers & excluded))
                or len(receivers) != len(reviewer_ids)
                or len(excluded) != len(excluded_reviewer_ids)):
            raise ValueError("接收人、排除人和撤回清单必须明确、互不冲突且无重复")
        incoming = {r["assignment_id"]: r for r in assignments}
        if len(incoming) != len(assignments):
            raise ValueError("新清单有重复ID")
        request = {
            "round_id": round_id, "plan_id": plan_id, "plan": plan,
            "assignments": sorted(assignments, key=lambda r: r["assignment_id"]),
            "retire_assignment_ids": sorted(retire_ids),
            "reviewer_ids": sorted(receivers), "excluded_reviewer_ids": sorted(excluded),
            "expected_version": expected_version,
        }
        if pending_only:
            request.update(pending_only=True, expected_progress=expected_progress,
                           expected_roster=sorted(expected_roster) if expected_roster is not None else None)
        if rebalance:
            request.update(batch_versions=sorted(batch_versions), expected_workload=expected_workload)
        if include_claimed_inactive:
            request["include_claimed_inactive"] = True
        if online:
            # Approval identity is independent of the safe subset left at apply
            # time and of the allocator's recomputed rows/workload snapshot.
            request = {
                "round_id": round_id, "plan_id": plan_id, "plan": plan,
                "approved_retire_assignment_ids": sorted(approved),
                "reviewer_ids": sorted(receivers), "expected_version": expected_version,
                "expected_roster": sorted(expected_roster) if expected_roster is not None else None,
                "batch_versions": sorted(batch_versions), "pending_only": True,
            }
        request_hash = self._replacement_hash(request)

        def published(conn):
            previous = conn.execute(
                "SELECT version,plan_json FROM panel_plan_versions"
                " WHERE round_id=? AND plan_id=? ORDER BY version",
                (round_id, plan_id)).fetchall()
            if previous:
                receipt = conn.execute(
                    "SELECT assignment_id,request_hash FROM panel_assignment_retirements"
                    " WHERE round_id=? AND plan_id=?", (round_id, plan_id)).fetchall()
                if online:
                    if (len(previous) != 1 or json.loads(previous[0]["plan_json"]) != plan or not receipt
                            or not {r["assignment_id"] for r in receipt} <= approved
                            or any(r["request_hash"] != request_hash for r in receipt)):
                        raise ValueError("同一重分计划已有不同的发布内容")
                    return {"status": "already_published", "version": previous[0]["version"],
                            "added": 0, "retired": 0, "skipped": len(approved) - len(receipt)}
                stored = {r["assignment_id"]: json.loads(r["row_json"]) for r in conn.execute(
                    "SELECT assignment_id,row_json FROM panel_assignments WHERE round_id=?",
                    (round_id,))}
                if (len(previous) != 1 or json.loads(previous[0]["plan_json"]) != plan
                        or {r["assignment_id"] for r in receipt} != retire_ids
                        or any(r["request_hash"] != request_hash for r in receipt)
                        or any(stored.get(aid) != row for aid, row in incoming.items())):
                    raise ValueError("同一重分计划已有不同的发布内容")
                return {"status": "already_published", "version": previous[0]["version"],
                        "added": 0, "retired": 0}
            return None

        with (nullcontext() if online else _LOCK), self._session() as conn:
            conn.execute("BEGIN" if online else "BEGIN IMMEDIATE")
            replay = published(conn)
            if replay is not None:
                return replay
            latest = conn.execute(
                "SELECT version,plan_id,plan_json FROM panel_plan_versions"
                " WHERE round_id=? ORDER BY version DESC LIMIT 1", (round_id,)
            ).fetchone()
            if latest is None or latest["version"] != expected_version:
                raise ValueError("父计划版本已变化，请重新预览")
            identity_keys = {"accounts", "tasks", "runs", "run_retirements"} if online else None
            state = self._replacement_state(conn, keys=identity_keys)
            if state != ({key: expected_state.get(key) for key in state} if online else expected_state):
                raise ValueError("发布输入已变化，请重新预览")
            # Normal reviewing progress may change the allocation snapshot;
            # the frozen replacement rows and structural checks remain fixed.
            if pending_only:
                if not online and (expected_progress is None
                                   or self._replacement_progress(conn, round_id) != expected_progress):
                    raise ValueError("本轮领取或提交进度已变化，请重新预览")
                roster = self.dispatch_roster(round_id)
                if expected_roster is None or roster is None or roster != sorted(expected_roster):
                    raise ValueError("派票名单未配置或已改变，请重新预览")
            has_users = conn.execute("SELECT 1 FROM sqlite_master WHERE name='panel_users'").fetchone()
            if has_users or pending_only:
                users = {r["user_id"]: r for r in conn.execute(
                    "SELECT user_id,username,role,active FROM panel_users")} if has_users else {}
                if any(who not in users or users[who]["role"] != "evaluator"
                       or not users[who]["active"] for who in receivers):
                    raise ValueError("接收名单必须是仍启用的评委账号")
                if pending_only and any(users[who]["username"] not in roster for who in receivers):
                    raise ValueError("接收者不在启用的派票名单内")
                if any(who not in users or users[who]["role"] != "evaluator" for who in excluded):
                    raise ValueError("排除名单必须是已有评委账号")
                if include_claimed_inactive and any(users[who]["active"] for who in excluded):
                    raise ValueError("转出已领取任务前，转出账号必须已停用")
            before_plan = json.loads(latest["plan_json"])
            for key in (set(before_plan) | set(plan)) - {"metadata", "plan_id", "reviewer_count"}:
                if before_plan.get(key) != plan.get(key):
                    raise ValueError("重分不能改变原比较集合、预算或复评规则")
            meta = plan.get("metadata", {})
            if rebalance and (meta.get("rebalance_batch_versions") != sorted(batch_versions)
                              or meta.get("allocation_policy") != "open_rounds_remaining_work"):
                raise ValueError("重分计划的批次范围或待办口径不一致")
            if (meta.get("parent_plan_id", latest["plan_id"]) != latest["plan_id"]
                    or meta.get("parent_plan_hash", self._replacement_hash(before_plan))
                    != self._replacement_hash(before_plan)):
                raise ValueError("重分计划的父计划身份不一致")
            raw = {r["assignment_id"]: dict(r) for r in conn.execute(
                "SELECT * FROM panel_assignments")}
            retired = self._retired_assignments(conn)
            active = {k: v for k, v in raw.items()
                      if v["round_id"] == round_id and k not in retired}

            def was_repaired(aid, replacement_id=None):
                if not online or aid not in retired or aid not in raw or raw[aid]["kind"] != "repeat":
                    return False
                receipt = conn.execute(
                    "SELECT reason,plan_id,request_hash FROM panel_assignment_retirements WHERE assignment_id=?", (aid,)).fetchone()
                if (receipt["reason"] != "repeat_source_skipped" or receipt["plan_id"] != "repeat-repair-" + aid
                        or conn.execute(
                        "SELECT 1 FROM panel_assignments s JOIN panel_votes v ON v.vote_id=s.vote_id"
                        " WHERE s.assignment_id=? AND v.choice IN (?, 'skip')",
                        (raw[aid]["repeat_source_assignment_id"], SKIP_CHOICE)).fetchone() is None):
                    return False
                old = json.loads(raw[aid]["row_json"])
                for stored in raw.values():
                    if (stored["kind"] != "repeat" or stored["reviewer_id"] != old["reviewer_id"]
                            or stored["round_id"] != old["round_id"]
                            or (replacement_id is not None and stored["assignment_id"] != replacement_id)):
                        continue
                    row = json.loads(stored["row_json"])
                    if (row.get("replaces_assignment_id") == aid and row["sequence_no"] > old["sequence_no"]
                            and receipt["request_hash"] == self._replacement_hash(row)
                            and all(row.get(key) == old.get(key) for key in (
                                "domain", "repeat_stratum", "repeat_contestant_ids",
                                "min_repeat_gap_seconds", "min_intervening_firsts"))):
                        return True
                return False

            def newly_protected_by_repair(aid):
                # Classification only: the selector still refuses to move this
                # first. A kept repeat repaired after allocation can move past
                # it and extend the interval which must remain with its owner.
                first = active.get(aid)
                if not online or first is None or first["kind"] != "first":
                    return False
                for stored in active.values():
                    if (stored["kind"] != "repeat" or stored["assignment_id"] in retire_ids
                            or stored["assignment_id"] in incoming or stored["reviewer_id"] != first["reviewer_id"]):
                        continue
                    repeat = json.loads(stored["row_json"])
                    old_id = repeat.get("replaces_assignment_id")
                    old = incoming.get(old_id)
                    source = active.get(repeat["repeat_source_assignment_id"])
                    if (old is None or source is None or source["reviewer_id"] != first["reviewer_id"]
                            or not repeat["min_intervening_firsts"]
                            or not source["sequence_no"] < first["sequence_no"] < repeat["sequence_no"]
                            or not was_repaired(old_id, repeat["assignment_id"])
                            or old != json.loads(raw[old_id]["row_json"])):
                        continue
                    old_source = raw.get(old["repeat_source_assignment_id"])
                    if (old_source is not None and old.get("min_intervening_firsts", 0)
                            and old_source["sequence_no"] < first["sequence_no"] < old["sequence_no"]):
                        continue
                    return True
                return False

            voted_assignments = {r[0] for r in conn.execute(
                "SELECT assignment_id FROM panel_votes WHERE assignment_id IS NOT NULL")}
            expected_retire = (set(self.unstarted_batch_assignments(
                                   round_id, batch_versions, conn=conn,
                                   candidate_ids=sorted(retire_ids) if online else None))
                               if rebalance else {k for k, v in active.items() if v["reviewer_id"] in excluded
                               and (not pending_only or (
                                   all(v[field] is None for field in progress_fields)
                                   and k not in voted_assignments))})
            if retire_ids != expected_retire:
                if online and any(aid in voted_assignments or was_repaired(aid) or newly_protected_by_repair(aid)
                        or (aid in active and any(active[aid][field] is not None for field in progress_fields))
                        for aid in retire_ids - expected_retire):
                    raise ReplacementConflict("本批来源的领取、提交或复评依赖已变化，请在批准范围内重新计算")
                raise ValueError("必须准确撤回指定批次可移动的未开始任务" if rebalance else
                                 "必须撤回排除者本轮的完整未开始清单")
            if not pending_only and any(active[aid]["kind"] == "repeat"
                   and "repeat_contestant_ids" in json.loads(active[aid]["row_json"]) for aid in retire_ids):
                raise ValueError("当前名单替换尚不支持这些限定对手范围的复评，未发布")
            open_rounds = {r[0] for r in conn.execute(
                "SELECT round_id FROM panel_rounds WHERE status='open'")}
            if any(r["reviewer_id"] in excluded and r["round_id"] != round_id
                   and r["round_id"] in open_rounds and k not in retired
                   for k, r in raw.items()):
                raise ValueError("排除者还有其他开放轮次清单，无法排除跨轮预加载")
            before_votes = ({r["vote_id"]: tuple(r) for r in conn.execute(
                "SELECT * FROM panel_votes")} if not online else None)
            for aid in retire_ids:
                row = active[aid]
                if (any(row[k] is not None for k in progress_fields)
                        or aid in voted_assignments):
                    raise ValueError("排除者已有领取或提交，不能撤回本批清单")
            if any(k not in retire_ids and k not in retired and r["repeat_source_assignment_id"] in retire_ids
                   for k, r in raw.items()):
                raise ValueError("撤回首评会留下仍有效的复评依赖")
            kept = {k: json.loads(r["row_json"]) for k, r in active.items() if k not in retire_ids}
            affected_reviewers = receivers | {active[aid]["reviewer_id"] for aid in retire_ids}
            # An unrelated runtime repair may land after allocation but before
            # this read snapshot. Its original row is still immutable; neither
            # that old row nor its replacement is an insertion in this batch.
            if online:
                for aid in incoming.keys() & retired:
                    if was_repaired(aid) and raw[aid]["reviewer_id"] not in affected_reviewers:
                        kept[aid] = json.loads(raw[aid]["row_json"])
            for aid, row in kept.items():
                if aid not in incoming and was_repaired(row.get("replaces_assignment_id")):
                    if row["reviewer_id"] not in affected_reviewers:
                        continue
                    raise ReplacementConflict("本批评委发生复评补位，请在批准范围内重新计算")
                if (incoming.get(aid) != row or (not pending_only and row["reviewer_id"] not in receivers)
                        or row.get("repeat_source_assignment_id") in retire_ids):
                    raise ValueError("保留者的清单或复评依赖不能改变")
            additions = [r for k, r in incoming.items() if k not in kept]
            max_sequence: dict[str, int] = {}
            for row in raw.values():
                if rebalance or row["round_id"] == round_id:
                    who = row["reviewer_id"]
                    max_sequence[who] = max(max_sequence.get(who, 0), row["sequence_no"])
            seen = {(r["reviewer_id"], r["task_id"], *sorted((r["artifact_a"], r["artifact_b"])))
                    for r in kept.values() if r["kind"] == "first"}
            if online:
                seen.update((r["reviewer_id"], r["task_id"], *sorted((r["run_a"], r["run_b"])))
                            for aid, r in raw.items() if aid not in retired and aid not in retire_ids
                            and r["kind"] == "first" and r["reviewer_id"] in receivers)
            seen_votes = {tuple(r) for r in conn.execute(
                "SELECT voter_id,task_id,run_a,run_b FROM panel_votes WHERE repeat_of IS NULL")}
            skipped_sources = {r[0] for r in conn.execute(
                "SELECT assignment_id FROM panel_votes WHERE choice=?", (SKIP_CHOICE,))}
            if online:
                skipped_sources.update(r[0] for r in conn.execute(
                    "SELECT a.assignment_id FROM panel_assignments a JOIN panel_votes v ON v.vote_id=a.vote_id"
                    " WHERE a.round_id=? AND v.choice IN (?, 'skip')", (round_id, SKIP_CHOICE)))
            repeat_sources = {r["repeat_source_assignment_id"] for r in kept.values()
                              if r["kind"] == "repeat"}

            def repeat_scope(row):
                if "repeat_contestant_ids" not in row:
                    return None
                scope = row["repeat_contestant_ids"]
                if (not isinstance(scope, list) or not scope
                        or any(not isinstance(name, str) or not name for name in scope)
                        or len(set(scope)) != len(scope)):
                    raise ValueError("限定复评范围必须是非空且无重复的对手ID列表")
                return tuple(sorted(scope))

            pairs = {row["pair_id"]: row for row in plan.get("rows", [])} if pending_only else {}
            completion_times = {}
            if pending_only:
                completion_times = {aid: datetime.fromisoformat(row["completed_at"]).timestamp()
                                    for aid, row in active.items() if row["completed_at"] is not None}
                completion_times.update({vote["assignment_id"]: datetime.fromisoformat(vote["voted_at"]).timestamp()
                                         for vote in conn.execute(
                                             "SELECT assignment_id,voted_at FROM panel_votes"
                                             " WHERE assignment_id IN (SELECT assignment_id FROM panel_assignments"
                                             " WHERE round_id=?)", (round_id,))})
                if online:
                    completion_times.update({vote["assignment_id"]: datetime.fromisoformat(vote["voted_at"]).timestamp()
                                             for vote in conn.execute(
                                                 "SELECT a.assignment_id,v.voted_at FROM panel_assignments a"
                                                 " JOIN panel_votes v ON v.vote_id=a.vote_id WHERE a.round_id=?",
                                                 (round_id,))})
            positions = set()
            for row in additions:
                if online and (row.get("plan_id") != plan_id
                               or row["shown_left"] not in (row["artifact_a"], row["artifact_b"])
                               or (row["reviewer_id"], row["sequence_no"]) in positions):
                    raise ValueError("新增任务身份、展示顺序或序号不符")
                positions.add((row["reviewer_id"], row["sequence_no"]))
                if (row["assignment_id"] in raw or row["reviewer_id"] not in receivers
                        or row["round_id"] != round_id or row["kind"] not in {"first", "repeat"}
                        or type(row["sequence_no"]) is not int
                        or row["sequence_no"] <= max_sequence.get(row["reviewer_id"], 0)):
                    raise ValueError("新增任务必须以新ID追加到接收者清单尾部")
                identity = (row["reviewer_id"], row["task_id"],
                            *sorted((row["artifact_a"], row["artifact_b"])))
                if row["kind"] == "first":
                    if online and identity in seen_votes:
                        raise ReplacementConflict("接收者已有这个pair的历史票，请在批准范围内重新计算")
                    if identity in seen or identity in seen_votes:
                        raise ValueError("接收者已有这个pair的首评或历史票")
                    seen.add(identity)
                else:
                    source_id = row.get("repeat_source_assignment_id")
                    source = incoming.get(source_id)
                    if online and source_id in skipped_sources:
                        raise ReplacementConflict("新增复评来源已被跳过，请在批准范围内重新计算")
                    if (source is None or source["kind"] != "first"
                            or source_id in retired | retire_ids | skipped_sources | repeat_sources
                            or any(source[k] != row[k] for k in (
                                "reviewer_id", "task_id", "pair_id", "artifact_a", "artifact_b"))):
                        raise ValueError("新增复评必须引用接收者本人的有效首评来源")
                    if pending_only:
                        if (source["domain"] != row["domain"]
                                or row.get("min_repeat_gap_seconds") != plan.get("min_repeat_gap", 900)
                                or row.get("min_intervening_firsts") != plan.get("min_repeat_judgments", 15)
                                or source["sequence_no"] >= row["sequence_no"]):
                            raise ValueError("新增复评来源或间隔不符")
                        intervening = [first for first in incoming.values()
                                       if first["kind"] == "first" and first["round_id"] == round_id
                                       and first["reviewer_id"] == row["reviewer_id"]
                                       and first["pair_id"] != source["pair_id"]
                                       and source["sequence_no"] < first["sequence_no"] < row["sequence_no"]]
                        if len({first["pair_id"] for first in intervening}) < row["min_intervening_firsts"]:
                            raise ValueError("新增复评之间的有效首评数量不足")
                        intervening = [first for first in intervening
                                       if first["assignment_id"] not in skipped_sources]
                        if len({first["pair_id"] for first in intervening}) < row["min_intervening_firsts"]:
                            raise (ReplacementConflict if online else ValueError)("新增复评之间的有效首评数量不足")
                        source_completed = completion_times.get(source_id)
                        potential = {first["pair_id"] for first in intervening
                                     if first["assignment_id"] not in completion_times
                                     or (source_completed is not None
                                         and completion_times[first["assignment_id"]] > source_completed)}
                        if len(potential) < row["min_intervening_firsts"]:
                            raise (ReplacementConflict if online else ValueError)(
                                "新增复评在来源完成后可用的首评数量不足")
                        pair = pairs.get(source["pair_id"])
                        if (pair is None or any(pair[k] != source[k] for k in (
                                "task_id", "domain", "artifact_a", "artifact_b"))
                                or pair.get("role") not in {"consensus", "coverage", "control"}
                                or row["repeat_stratum"] != (
                                    "overlap" if pair["role"] == "consensus" else "nonoverlap")):
                            raise ValueError("新增复评来源与原计划的分层不符")
                        scope = repeat_scope(row)
                        if scope is not None and not set(scope) & {pair["contestant_a"], pair["contestant_b"]}:
                            raise ValueError("新增限定复评的首评来源不在原对手范围内")
                    repeat_sources.add(source_id)
            replaced = [json.loads(active[aid]["row_json"]) for aid in retire_ids]

            def quotas(rows):
                firsts = Counter((r["pair_id"], r["task_id"], r["domain"],
                                  *sorted((r["artifact_a"], r["artifact_b"])))
                                 for r in rows if r["kind"] == "first")
                repeats = Counter((r["domain"], r["repeat_stratum"],
                                   repeat_scope(r) if pending_only else None)
                                  for r in rows if r["kind"] == "repeat")
                return firsts, repeats

            if quotas(additions) != quotas(replaced):
                raise ValueError("替代任务须保留每个pair的首评名额和各层复评数")
            if online:
                identities = {aid: raw[aid] for aid in kept.keys() | active.keys()}
                checks = self._live_replacement_checks(round_id, raw, identities, additions,
                                                       incoming, retire_ids, receivers)
                read_set = self._replacement_read_set(conn, checks)
                # End the read snapshot before acquiring a write transaction;
                # otherwise WAL snapshot upgrades can fail with SQLITE_BUSY.
                conn.commit()
            else:
                before_versions = {tuple(r) for r in conn.execute("SELECT * FROM panel_plan_versions")}
            with (_LOCK if online else nullcontext()):
                if online:
                    conn.execute("BEGIN IMMEDIATE")
                    replay = published(conn)
                    if replay is not None:
                        return replay
                    if self.dispatch_roster(round_id) != roster:
                        raise ValueError("派票名单已改变，请重新预览")
                    current = self._replacement_read_set(conn, checks)
                    progress_changed = False
                    for (_, _, kind), before, after in zip(checks, read_set, current):
                        if before == after:
                            continue
                        if kind == "progress" or (kind == "history" and self._only_repeat_repairs(conn, before, after)):
                            progress_changed = True
                        else:
                            raise ValueError("本批改派身份或计划已变化，请重新预览")
                    if progress_changed:
                        raise ReplacementConflict("本批改派依赖已变化，请在批准范围内重新计算")
                if retire_ids & panel_pool.window_ids(conn):
                    raise ReplacementConflict("当前及预加载窗口不可改派，请在批准范围内重新计算")
                conn.executemany(
                    "INSERT INTO panel_assignment_retirements"
                    " (assignment_id,retired_at,reason,round_id,plan_id,request_hash)"
                    " VALUES (?,?,?,?,?,?)",
                    [(aid, _now(), str(meta.get("operation", "assignment replacement")),
                      round_id, plan_id, request_hash) for aid in sorted(retire_ids)])
                panel_pool.withdrawn(conn, retire_ids)
                version = self._publish_plan(conn, round_id, plan_id, plan,
                                             additions if online else assignments, insert_only=online)
                if not online:
                    after = {r["assignment_id"]: dict(r) for r in conn.execute("SELECT * FROM panel_assignments")}
                    after_votes = {r["vote_id"]: tuple(r) for r in conn.execute("SELECT * FROM panel_votes")}
                    after_versions = {tuple(r) for r in conn.execute("SELECT * FROM panel_plan_versions")}
                    if (any(after.get(k) != row for k, row in raw.items())
                            or set(after) != set(raw) | {r["assignment_id"] for r in additions}
                            or any(json.loads(after[r["assignment_id"]]["row_json"]) != r for r in additions)
                            or before_votes != after_votes or not before_versions <= after_versions):
                        raise ValueError("重分清单与预览不一致或改变了历史，已回滚")
                result = {"status": "published", "version": version,
                          "added": len(additions), "retired": len(retire_ids)}
                if online:
                    result["skipped"] = len(approved) - len(retire_ids)
                    conn.commit()
                return result

    def assignments(self, *, round_id: str | None = None,
                    reviewer_id: str | None = None,
                    include_retired: bool = False) -> list[dict[str, Any]]:
        """Active list rows, or their complete history when explicitly asked."""
        query = "SELECT a.row_json FROM panel_assignments a WHERE 1=1"
        args: list[Any] = []
        if round_id is not None:
            query += " AND round_id=?"
            args.append(round_id)
        if reviewer_id is not None:
            query += " AND reviewer_id=?"
            args.append(reviewer_id)
        with self._session() as conn:
            if not include_retired:
                query += self._active_assignment_filter(conn)
            rows = conn.execute(
                query + " ORDER BY round_id, reviewer_id, sequence_no", args
            ).fetchall()
        return [json.loads(r["row_json"]) for r in rows]

    def _dispatch_inputs(self, voter_id: str, *, conn: sqlite3.Connection | None = None,
                         repair: bool = False, repair_sources: bool = False) -> _DispatchInputs:
        """Read only this evaluator's dispatch fields and run eligibility.

        Repair, when needed, reads and updates this same snapshot under the
        write transaction. The usual no-repair path never takes a write lock.
        """
        if repair and self._read_only:
            raise ValueError("只读预览不能补位")
        with (self._session() if conn is None else nullcontext(conn)) as conn:
            needs_repair = repair and bool(self._blocked_repeat_rows(conn, voter_id, exists_only=True))
            with (_LOCK if needs_repair else nullcontext()), (conn if needs_repair else nullcontext()):
                if needs_repair:
                    conn.execute("BEGIN IMMEDIATE")
                # Equal bounds preserve TEXT/NULL equality while letting SQLite
                # choose the covering vote index instead of a primary-key table
                # lookup. No index name is required on read-only older files.
                rows = [dict(r) for r in conn.execute(
                    """SELECT a.assignment_id,a.round_id,a.reviewer_id,a.sequence_no,
                              a.pair_id,a.task_id,a.shown_left,a.kind,
                              a.repeat_source_assignment_id,a.repeat_stratum,
                              a.served_at,a.vote_id,a.completed_at,v.choice AS vote_choice,
                              json_extract(a.row_json, '$.artifact_a') AS artifact_a,
                              json_extract(a.row_json, '$.artifact_b') AS artifact_b,
                              json_extract(a.row_json, '$.min_repeat_gap_seconds') AS min_repeat_gap_seconds,
                              json_extract(a.row_json, '$.min_intervening_firsts') AS min_intervening_firsts
                         FROM panel_assignments a
                         JOIN panel_rounds r ON r.round_id=a.round_id
                         LEFT JOIN panel_votes v ON v.vote_id BETWEEN a.vote_id AND a.vote_id
                        WHERE a.reviewer_id=? AND r.status='open'"""
                    + self._active_assignment_filter(conn)
                    + " ORDER BY a.round_id,a.sequence_no", (voter_id,))]
                if panel_pool.enabled(conn):
                    # A movable source can leave its original owner's ledger.
                    # Its unclaimed repeat remains pool capacity, not a valid
                    # personal dispatch row until it receives a new own source.
                    ids = {r["assignment_id"] for r in rows}
                    rows = [r for r in rows if r["kind"] != "repeat"
                            or r["repeat_source_assignment_id"] in ids]
                # Completed work still supplies repeat spacing, but its runs
                # are not displayed again unless a pending repeat references
                # them. Repair additionally needs successful firsts as sources.
                showable_rows = [r for r in rows if not r["vote_id"] or (
                    (needs_repair or repair_sources) and r["kind"] == "first"
                    and r["vote_choice"] in PAIR_CHOICES)]
                # Full run payloads wait until the current/preview rows have been chosen.
                votable = votable_contestants(
                    conn, {r[k] for r in showable_rows for k in ("artifact_a", "artifact_b")})
                live = {r[0] for r in conn.execute(
                    "SELECT task_id FROM panel_tasks WHERE retired_at IS NULL"
                    " AND task_id IN (SELECT value FROM json_each(?))",
                    (json.dumps(sorted({r["task_id"] for r in showable_rows})),))} if showable_rows else set()
                inputs = _DispatchInputs(rows, [{
                    "assignment_id": r["assignment_id"],
                    "choice": "skip" if r["vote_choice"] == SKIP_CHOICE else r["vote_choice"],
                    "completed_at": datetime.fromisoformat(r["completed_at"]).timestamp(),
                    "vote_id": r["vote_id"],
                } for r in rows if r["vote_id"]], {
                    r["pair_id"] for r in showable_rows if r["task_id"] not in live
                    or r["artifact_a"] not in votable or r["artifact_b"] not in votable
                })
                if needs_repair:
                    # Recheck candidates after BEGIN IMMEDIATE, including a
                    # concurrent closure, withdrawal or completed submission.
                    self._repair_blocked_repeats(conn, voter_id, inputs=inputs)
                return inputs

    @staticmethod
    def _after_time_gaps(rows: list[dict[str, Any]], completions: list[dict[str, Any]]) -> float:
        latest = max((c["completed_at"] for c in completions), default=0)
        gap = max((r["min_repeat_gap_seconds"] for r in rows if r["kind"] == "repeat"), default=0)
        return max(datetime.now(timezone.utc).timestamp(), latest + gap) + 1

    def _blocked_repeat_rows(self, conn: sqlite3.Connection, voter_id: str, *,
                             round_id: str | None = None,
                             exists_only: bool = False) -> list[sqlite3.Row]:
        return conn.execute(
            ("SELECT 1" if exists_only else "SELECT a.*") + " FROM panel_assignments a"
            " JOIN panel_rounds r ON r.round_id=a.round_id"
            " JOIN panel_assignments s INDEXED BY idx_panel_progress_assignments"
            " ON s.assignment_id=a.repeat_source_assignment_id"
            " JOIN panel_votes v INDEXED BY idx_panel_progress_votes ON v.vote_id=s.vote_id"
            " WHERE a.reviewer_id=? AND r.status='open' AND a.kind='repeat'"
            " AND a.vote_id IS NULL AND a.served_at IS NULL AND v.choice IN (?, ?)"
            + self._active_assignment_filter(conn)
            + (" AND a.round_id=?" if round_id is not None else "")
            + (" LIMIT 1" if exists_only else " ORDER BY a.sequence_no,a.assignment_id"),
            (voter_id, SKIP_CHOICE, "skip") + ((round_id,) if round_id is not None else ()),
        ).fetchall()

    def repair_blocked_repeats(self, voter_id: str, *, round_id: str | None = None) -> int:
        """Replace skipped-source slots without changing the evaluator's workload."""
        if self._read_only:
            raise ValueError("只读预览不能补位")
        with self._session() as conn:
            if not self._blocked_repeat_rows(conn, voter_id, round_id=round_id, exists_only=True):
                return 0
            with _LOCK:
                conn.execute("BEGIN IMMEDIATE")
                return self._repair_blocked_repeats(conn, voter_id, round_id=round_id)

    def _repeat_replacement(self, conn: sqlite3.Connection, old: sqlite3.Row,
                            voter_id: str, inputs: _DispatchInputs, *, due: bool = False,
                            plans: dict[str, tuple] | None = None):
        """One shared source selector for skipped-source repair and pool claims.

        ``plans`` lets one request try many candidates of a round against a
        single read of its multi-megabyte plan; it never outlives the request.
        """
        from life_arena.vote_planning.assignments import _key
        from life_arena.vote_planning.dispatch import next_assignment

        sources = [r for r in inputs.rows if r["kind"] == "first" and r["vote_choice"] in PAIR_CHOICES
                   and r["round_id"] == old["round_id"] and r["pair_id"] not in inputs.unavailable]
        if not sources:
            return None
        history = conn.execute(
            "SELECT sequence_no,repeat_source_assignment_id FROM panel_assignments WHERE reviewer_id=?",
            (voter_id,)).fetchall()
        used = {r["repeat_source_assignment_id"] for r in history}
        sequence = max((r["sequence_no"] for r in history), default=0) + 1
        sources = sorted((r for r in sources if r["assignment_id"] not in used),
                         key=lambda r: (r["completed_at"], r["sequence_no"], r["assignment_id"]))
        if not sources:
            return None
        plans = {} if plans is None else plans
        if old["round_id"] not in plans:
            latest = conn.execute(
                "SELECT version,plan_id,plan_json FROM panel_plan_versions"
                " WHERE round_id=? ORDER BY version DESC LIMIT 1", (old["round_id"],)).fetchone()
            plan = json.loads(latest["plan_json"])
            plans[old["round_id"]] = (latest["version"], latest["plan_id"], plan.get("seed", 0),
                                      {r["pair_id"]: r for r in plan.get("rows", [])})
        version, plan_id, seed, pairs = plans[old["round_id"]]
        original = json.loads(old["row_json"])
        scope = original.get("repeat_contestant_ids")
        pooled = panel_pool.enabled(conn)
        for source in sources:
            pair = pairs.get(source["pair_id"])
            if not pair or not pair.get("role") or pair["domain"] != original["domain"]:
                continue
            if scope is not None and not set(scope) & {pair["contestant_a"], pair["contestant_b"]}:
                continue
            stratum = "overlap" if pair["role"] == "consensus" else "nonoverlap"
            if stratum != old["repeat_stratum"]:
                continue
            aid = "assignment-" + _key(old["round_id"], source["pair_id"], voter_id, "repeat")[:24]
            if conn.execute("SELECT 1 FROM panel_assignments WHERE assignment_id=?", (aid,)).fetchone():
                continue
            source_json = conn.execute("SELECT row_json FROM panel_assignments WHERE assignment_id=?",
                                       (source["assignment_id"],)).fetchone()[0]
            row = {
                **json.loads(source_json), "assignment_id": aid, "plan_id": plan_id,
                "sequence_no": sequence, "kind": "repeat",
                "repeat_source_assignment_id": source["assignment_id"],
                "repeat_of": source["vote_id"], "repeat_stratum": stratum,
                "min_repeat_gap_seconds": original["min_repeat_gap_seconds"],
                "min_intervening_firsts": original["min_intervening_firsts"],
                "replaces_assignment_id": old["assignment_id"],
                "batch_version": original.get("batch_version", old["plan_version"]),
            }
            if pooled:
                row["pool_origin_assignment_id"] = original.get("pool_origin_assignment_id", old["assignment_id"])
                row.pop("pool_previous_assignment_id", None)
            if scope is not None:
                row["repeat_contestant_ids"] = list(scope)
            row["shown_left"] = row["artifact_a"] if int(
                _key(seed, aid, "left"), 16) % 2 else row["artifact_b"]
            probe = [r for r in inputs.rows if r["vote_id"]] + [row]
            now = datetime.now(timezone.utc).timestamp() if due else self._after_time_gaps(probe, inputs.completions)
            if next_assignment(probe, inputs.completions, now=now,
                               unavailable_pair_ids=inputs.unavailable) is not None:
                return row, version
        return None

    def _replace_repeat(self, conn: sqlite3.Connection, old: sqlite3.Row, row: dict,
                        version: int, inputs: _DispatchInputs, *, slot_id: str | None = None) -> None:
        if slot_id is not None:
            row.pop("replaces_assignment_id")
            row["pool_repeat_slot_id"] = slot_id
            row["pool_origin_assignment_id"] = row["assignment_id"]
        self._insert_assignment(conn, row, version)
        if slot_id is None:
            conn.execute(
                "INSERT INTO panel_assignment_retirements"
                " (assignment_id,retired_at,reason,round_id,plan_id,request_hash) VALUES (?, ?, ?, ?, ?, ?)",
                (old["assignment_id"], _now(),
                 "pool_repeat_repair" if panel_pool.enabled(conn) else "repeat_source_skipped", old["round_id"],
                 "repeat-repair-" + old["assignment_id"], self._replacement_hash(row)))
            panel_pool.repaired(conn, old["assignment_id"], row)
        else:
            consumed = conn.execute(
                "UPDATE panel_pool_repeat_slots SET assignment_id=? WHERE slot_id=? AND assignment_id IS NULL",
                (row["assignment_id"], slot_id))
            if consumed.rowcount != 1:
                raise ValueError("待补复评名额已被领取")
            conn.execute("INSERT INTO panel_pool_entries VALUES (?)", (row["assignment_id"],))
        inputs.rows = [r for r in inputs.rows if r["assignment_id"] != old["assignment_id"]]
        inputs.rows.append(dict(row, served_at=None, vote_id=None, completed_at=None, vote_choice=None))

    def _repair_blocked_repeats(self, conn: sqlite3.Connection, voter_id: str, *,
                                round_id: str | None = None,
                                inputs: _DispatchInputs | None = None) -> int:
        pending = self._blocked_repeat_rows(conn, voter_id, round_id=round_id)
        if not pending:
            return 0
        pending.sort(key=lambda row: ("repeat_contestant_ids" not in json.loads(row["row_json"]),
                                      row["sequence_no"], row["assignment_id"]))
        if inputs is None:
            inputs = self._dispatch_inputs(voter_id, conn=conn, repair_sources=True)
        held = panel_pool.window_ids(conn)
        repaired, plans = 0, {}
        for old in pending:
            if old["assignment_id"] in held:
                continue
            replacement = self._repeat_replacement(conn, old, voter_id, inputs, plans=plans)
            if replacement is not None:
                self._replace_repeat(conn, old, *replacement, inputs)
                repaired += 1
        return repaired

    def waiting_for_assignment(self, voter_id: str) -> bool:
        """After dispatch finds no row, can elapsed time alone make one available?"""
        return self._waiting_for_assignment(self._dispatch_inputs(voter_id))

    def _waiting_for_assignment(self, inputs: _DispatchInputs) -> bool:
        from life_arena.vote_planning.dispatch import next_assignment

        return next_assignment(
            inputs.rows, inputs.completions,
            now=self._after_time_gaps(inputs.rows, inputs.completions),
            unavailable_pair_ids=inputs.unavailable,
        ) is not None

    def _served_pairs(self, rows: list[dict[str, Any]], *,
                      conn: sqlite3.Connection | None = None) -> list[ServedPair]:
        """Load full run/task payloads only for the pairs actually returned."""
        if not rows:
            return []
        run_ids = sorted({r[k] for r in rows for k in ("artifact_a", "artifact_b")})
        task_ids = sorted({r["task_id"] for r in rows})
        with (self._session() if conn is None else nullcontext(conn)) as conn:
            runs = {r["run_id"]: _run_from_row(r) for r in conn.execute(
                f"SELECT {_RUN_COLUMNS} FROM panel_runs WHERE run_id IN (SELECT value FROM json_each(?))",
                (json.dumps(run_ids),))}
            tasks = {r["task_id"]: PanelTask(**dict(r)) for r in conn.execute(
                "SELECT * FROM panel_tasks WHERE task_id IN (SELECT value FROM json_each(?))",
                (json.dumps(task_ids),))}
        return [ServedPair(
            task=tasks[row["task_id"]], left=runs[row["shown_left"]],
            right=runs[row["artifact_b"] if row["shown_left"] == row["artifact_a"] else row["artifact_a"]],
            assignment_id=row["assignment_id"],
        ) for row in rows]

    def next_assignment(self, voter_id: str) -> ServedPair | None:
        """Claim or resume the next eligible task, or None if none is due."""
        row, _ = self._next_assignment(voter_id)
        return self._served_pairs([row])[0] if row is not None else None

    def next_assignment_page(self, voter_id: str, upcoming_count: int) -> tuple[
        ServedPair | None, list[ServedPair], bool, dict[str, int],
    ]:
        """One request's pairs, waiting status and counts on one connection.

        Reuse SQLite's page reads, not a long transaction: each write commits
        before payload/count reads, and nothing survives this request.
        """
        with self._session() as conn:
            row, inputs = self._next_assignment(voter_id, conn=conn)
            waiting = row is None and self._waiting_for_assignment(inputs)
            selected = [] if row is None else [
                row, *self._upcoming_rows(inputs, row["assignment_id"], upcoming_count)]
            pairs = self._served_pairs(selected, conn=conn)
            counts = self.list_counts(voter_id, conn=conn)
            # The public page describes held work, not unclaimed ownership in
            # the publication ledger. Legacy sites still use their own queue.
            if inputs.window is not None:
                counts.pop("remaining")
                held = {r["assignment_id"] for r in inputs.window}
                counts["in_hand"] = sum(
                    not r["vote_id"] and not r["completed_at"] and r["pair_id"] not in inputs.unavailable
                    and bool(r["served_at"] or r["assignment_id"] in held) for r in inputs.rows)
            return pairs[0] if pairs else None, pairs[1:], waiting, counts

    def _next_assignment(
        self, voter_id: str, *, conn: sqlite3.Connection | None = None,
    ) -> tuple[dict[str, Any] | None, _DispatchInputs]:
        """Keep vote_planning's order, repeat gaps and on-screen-row priority."""
        from life_arena.vote_planning.dispatch import next_assignment

        with (self._session() if conn is None else nullcontext(conn)) as conn:
            if panel_pool.participates(conn, voter_id):
                with _LOCK, conn:
                    conn.execute("BEGIN IMMEDIATE")
                    current, upcoming, inputs = panel_pool.claim_window(self, conn, voter_id)
                    inputs.window = ([current] if current is not None else []) + upcoming
                return current, inputs
            inputs = self._dispatch_inputs(voter_id, conn=conn, repair=True)
            while True:
                on_screen = [r for r in inputs.rows if r["served_at"] and not r["vote_id"]]
                pick = next_assignment(
                    inputs.rows, inputs.completions,
                    now=datetime.now(timezone.utc).timestamp(),
                    active_assignment_id=max(
                        on_screen, key=lambda r: r["served_at"])["assignment_id"]
                    if on_screen else None,
                    unavailable_pair_ids=inputs.unavailable,
                )
                if pick is None:
                    return None, inputs
                with _LOCK, conn:
                    conn.execute("BEGIN IMMEDIATE")
                    current = conn.execute(
                        "SELECT a.assignment_id FROM panel_assignments a"
                        " JOIN panel_rounds r ON r.round_id=a.round_id"
                        " WHERE a.assignment_id=? AND a.vote_id IS NULL AND r.status='open'"
                        + self._active_assignment_filter(conn),
                        (pick["assignment_id"],)).fetchone()
                    if current is not None:
                        conn.execute(
                            "UPDATE panel_assignments SET served_at=?"
                            " WHERE assignment_id=? AND served_at IS NULL",
                            (_now(), pick["assignment_id"]))
                if current is not None:
                    return pick, inputs
                # A real concurrent completion, withdrawal or round closure requires
                # fresh inputs; normal current/preview/waiting paths read only once.
                inputs = self._dispatch_inputs(voter_id, conn=conn)

    def upcoming_assignments(
        self, voter_id: str, after_assignment_id: str, count: int,
    ) -> list[ServedPair]:
        """Read-only previews, assuming each preceding row is voted right now.

        Nothing is marked served. A repeat becoming due may still cut in; a
        wrong guess costs only a wasted download, not a changed assignment.
        """
        with self._session() as conn:
            if panel_pool.participates(conn, voter_id):
                rows = [dict(r) for r in conn.execute(
                    "SELECT a.row_json FROM panel_pool_window w JOIN panel_assignments a"
                    " ON a.assignment_id=w.assignment_id WHERE w.reviewer_id=? ORDER BY w.position",
                    (voter_id,))]
                window = [json.loads(r["row_json"]) for r in rows]
                if not window or window[0]["assignment_id"] != after_assignment_id:
                    return []
                return self._served_pairs(window[1:1 + max(0, count)], conn=conn)
        return self._served_pairs(self._upcoming_rows(
            self._dispatch_inputs(voter_id), after_assignment_id, count))

    @staticmethod
    def _upcoming_rows(inputs: _DispatchInputs, after_assignment_id: str,
                       count: int) -> list[dict[str, Any]]:
        from life_arena.vote_planning.dispatch import next_assignment

        if inputs.window is not None:
            if not inputs.window or inputs.window[0]["assignment_id"] != after_assignment_id:
                return []
            return inputs.window[1:1 + max(0, count)]
        if not any(r["assignment_id"] == after_assignment_id for r in inputs.rows):
            return []
        completions = list(inputs.completions)
        now = datetime.now(timezone.utc).timestamp()
        done = {c["assignment_id"] for c in completions}
        upcoming = []
        last = after_assignment_id
        for _ in range(count):
            if last not in done:
                completions.append({"assignment_id": last, "choice": "tie",
                                    "completed_at": now, "vote_id": None})
                done.add(last)
            pick = next_assignment(inputs.rows, completions, now=now,
                                   unavailable_pair_ids=inputs.unavailable)
            if pick is None:
                break
            last = pick["assignment_id"]
            upcoming.append(pick)
        return upcoming

    def planning_votes(self) -> list[dict[str, Any]]:
        """Every stored vote in the shape vote_planning takes as history.

        Pairs are stored sorted by run id, which is the artifact order
        vote_planning expects; the preference itself is passed but not used.
        """
        with self._session() as conn:
            rows = conn.execute(
                "SELECT vote_id, voter_id, task_id, run_a, run_b, choice,"
                " repeat_of, assignment_id, voted_at FROM panel_votes ORDER BY voted_at"
            ).fetchall()
        return [{
            "id": r["vote_id"], "reviewer_id": r["voter_id"],
            "task_id": r["task_id"], "artifact_a": r["run_a"],
            "artifact_b": r["run_b"],
            "choice": "skip" if r["choice"] == SKIP_CHOICE else r["choice"],
            "repeat_of": r["repeat_of"], "assignment_id": r["assignment_id"],
            "completed_at": datetime.fromisoformat(r["voted_at"]).timestamp(),
        } for r in rows]

    def latest_plan_id(self, round_id: str) -> str | None:
        with self._session() as conn:
            row = conn.execute(
                "SELECT plan_id FROM panel_plan_versions WHERE round_id=?"
                " ORDER BY version DESC LIMIT 1", (round_id,)).fetchone()
        return row["plan_id"] if row else None

    def close_round(self, *, round_id: str, domain: str, expected_plan_id: str,
                    apply: bool = False) -> dict[str, Any]:
        """Withdraw this single-domain round's unsubmitted work, including leases.

        A vote committed before the write lock is retained; after withdrawal the
        existing retirement filter rejects stale submissions. No issued row is edited.
        """
        if any(not isinstance(value, str) or not value.strip()
               for value in (round_id, domain, expected_plan_id)):
            raise ValueError("关闭轮次必须指定轮次、领域和最新计划 ID")
        if apply and self._read_only:
            raise ValueError("只读预览不能关闭轮次")
        with _LOCK, self._session() as conn:
            conn.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
            current = conn.execute(
                "SELECT status FROM panel_rounds WHERE round_id=?", (round_id,)).fetchone()
            if current is None:
                raise ValueError("轮次不存在，未关闭")
            if current["status"] not in ("open", "closed"):
                raise ValueError("轮次状态不支持关闭")
            latest = conn.execute(
                "SELECT plan_id,plan_json FROM panel_plan_versions WHERE round_id=?"
                " ORDER BY version DESC LIMIT 1", (round_id,)).fetchone()
            if latest is None or latest["plan_id"] != expected_plan_id:
                raise ValueError("最新计划 ID 不符，请重新预览，未关闭")
            plan = json.loads(latest["plan_json"])
            if plan["round_id"] != round_id or plan["plan_id"] != expected_plan_id:
                raise ValueError("计划身份与存储记录不符，未关闭")
            domains = {row["domain"] for row in plan["rows"] + plan.get("rule_results", [])}
            domains.update(row[0] for row in conn.execute(
                "SELECT DISTINCT t.domain FROM panel_assignments a"
                " LEFT JOIN panel_tasks t USING(task_id) WHERE a.round_id=?", (round_id,)))
            if domains != {domain}:
                raise ValueError("轮次不只属于指定领域，不能关闭整个轮次")
            pending = conn.execute(
                "SELECT a.assignment_id,a.served_at FROM panel_assignments a"
                " WHERE a.round_id=? AND a.vote_id IS NULL AND a.completed_at IS NULL"
                " AND NOT EXISTS (SELECT 1 FROM panel_votes v WHERE v.assignment_id=a.assignment_id)"
                + self._active_assignment_filter(conn) + " ORDER BY a.assignment_id",
                (round_id,)).fetchall()
            if apply:
                now = _now()
                request_hash = self._replacement_hash({
                    "action": "close_round", "round_id": round_id,
                    "domain": domain, "plan_id": expected_plan_id})
                conn.executemany(
                    "INSERT INTO panel_assignment_retirements"
                    " (assignment_id,retired_at,reason,round_id,plan_id,request_hash)"
                    " VALUES (?,?,?,?,?,?)",
                    [(row["assignment_id"], now, "round_closed", round_id,
                      expected_plan_id, request_hash) for row in pending])
                panel_pool.withdrawn(conn, [row["assignment_id"] for row in pending])
                if current["status"] == "open":
                    conn.execute("UPDATE panel_rounds SET status='closed',closed_at=? WHERE round_id=?",
                                 (now, round_id))
            return {"round_id": round_id, "domain": domain, "plan_id": expected_plan_id,
                    "status": "closed" if apply else current["status"],
                    "unfinished": len(pending),
                    "served_unfinished": sum(row["served_at"] is not None for row in pending),
                    "retired": len(pending) if apply else 0, "applied": apply}

    def list_counts(self, voter_id: str, *, conn: sqlite3.Connection | None = None) -> dict[str, int]:
        """This evaluator's cumulative submissions and outstanding open work."""
        with (self._session() if conn is None else nullcontext(conn)) as conn:
            conn.execute("BEGIN")
            return panel_workload.personal_totals(
                conn, voter_id=voter_id, active_filter=self._active_assignment_filter(conn))

    def assignment(self, assignment_id: str, *,
                   include_retired: bool = False) -> dict[str, Any] | None:
        with self._session() as conn:
            query = "SELECT a.* FROM panel_assignments a WHERE a.assignment_id=?"
            if not include_retired:
                query += self._active_assignment_filter(conn)
            row = conn.execute(query, (assignment_id,)).fetchone()
        return dict(row) if row else None

    def review_checks(self, assignment_id: str, voter_id: str, marks=None):
        """Optional reviewer notes, bound to the assigned runs; never rating inputs."""
        with _LOCK, self._session() as conn:
            row = conn.execute(
                "SELECT a.* FROM panel_assignments a WHERE a.assignment_id=?"
                + self._active_assignment_filter(conn), (assignment_id,)).fetchone()
            if row is None or row["reviewer_id"] != voter_id:
                raise KeyError("你的清单里没有这一张")
            if marks is not None:
                if row["vote_id"]:
                    raise ValueError("已提交的核查记录不能修改")
                if (not isinstance(marks, dict) or len(marks) > 2
                        or set(marks) - {row["run_a"], row["run_b"]}):
                    raise ValueError("核查记录与当前作品不符")
                for values in marks.values():
                    if not isinstance(values, dict) or len(values) > 80:
                        raise ValueError("核查记录格式不正确")
                    if any(not isinstance(k, str) or len(k) > 80
                           or v not in ("pass", "fail", "unknown")
                           for k, v in values.items()):
                        raise ValueError("核查状态不正确")
                conn.execute(
                    "INSERT INTO panel_review_checks VALUES(?,?,?,?) "
                    "ON CONFLICT(assignment_id) DO UPDATE SET "
                    "marks_json=excluded.marks_json,updated_at=excluded.updated_at",
                    (assignment_id, voter_id, json.dumps(marks, ensure_ascii=False), _now()))
            saved = conn.execute(
                "SELECT marks_json,updated_at FROM panel_review_checks WHERE assignment_id=?",
                (assignment_id,)).fetchone()
            return {"marks": json.loads(saved["marks_json"]) if saved else {},
                    "updated_at": saved["updated_at"] if saved else None}

    def review_check_summary(self):
        """Submitted first reviews only; unmarked is never counted as pass."""
        with self._session() as conn:
            rows = conn.execute(
                "SELECT c.marks_json,a.task_id FROM panel_review_checks c "
                "JOIN panel_assignments a ON a.assignment_id=c.assignment_id "
                "JOIN panel_votes v ON v.vote_id=a.vote_id "
                "WHERE v.repeat_of IS NULL AND v.choice!='skip'").fetchall()
        counts = {}
        for row in rows:
            for run_id, marks in json.loads(row["marks_json"]).items():
                run = self.run(run_id)
                if run is None:
                    continue
                for item, status in marks.items():
                    key = (row["task_id"], run.model, run.harness, item)
                    values = counts.setdefault(key, {"pass": 0, "fail": 0, "unknown": 0})
                    values[status] += 1
        return [{"task_id": k[0], "model": k[1], "harness": k[2], "item_id": k[3],
                 **v, "checked": sum(v.values())} for k, v in sorted(counts.items())]

    def round_progress(self) -> list[dict[str, Any]]:
        return self.assignment_progress()["rounds"]

    def assignment_progress(self) -> dict[str, Any]:
        """Cumulative submissions and open work from one vote/list snapshot."""
        with self._session() as conn:
            conn.execute("BEGIN")
            rounds = conn.execute(
                "SELECT round_id,status FROM panel_rounds ORDER BY created_at").fetchall()
            versions = conn.execute("""
                SELECT round_id,version,plan_id,published_at,
                       json_extract(plan_json, '$.metadata.batch_name') AS batch_name
                  FROM panel_plan_versions INDEXED BY idx_panel_progress_plans
                 ORDER BY round_id,version
            """).fetchall()
            rows = panel_workload.vote_counts(conn)
            rows += panel_workload.assignment_counts(
                conn, active_filter=self._active_assignment_filter(conn))
            rows += panel_pool.repeat_slot_counts(conn)
            held = panel_workload.held_counts(conn, active_filter=self._active_assignment_filter(conn))

        def with_held(totals, *, round_id=None, batch_version=None, historical=False):
            counts = Counter()
            if not historical:
                for row in held:
                    if ((round_id is None or row["round_id"] == round_id)
                            and (batch_version is None or row["batch_version"] == batch_version)):
                        counts[row["reviewer_id"]] += row["in_hand"]
            for person in totals["lists"]:
                person["in_hand"] = counts[person["reviewer_id"]]
            return totals

        out = []
        for rnd in rounds:
            mine = [r for r in rows if r["round_id"] == rnd["round_id"]]
            plans = [p for p in versions if p["round_id"] == rnd["round_id"]]
            totals = with_held(panel_workload.current_totals(mine), round_id=rnd["round_id"])
            batches = []
            for plan in plans:
                created = [r for r in mine if r["batch_version"] == plan["version"]]
                if not created:
                    continue
                batches.append({
                    "version": plan["version"], "plan_id": plan["plan_id"],
                    "name": plan["batch_name"] or f"第{plan['version']}次发布",
                    "published_at": plan["published_at"],
                    **with_held(panel_workload.summarize(created), round_id=rnd["round_id"], batch_version=plan["version"]),
                })
            out.append({
                "round_id": rnd["round_id"], "status": rnd["status"],
                "plan_versions": len(plans), **totals, "batches": batches,
            })
        return {
            "total": with_held(panel_workload.current_totals(rows)), "rounds": out,
            "unassigned": with_held(panel_workload.current_totals([r for r in rows if r["round_id"] is None]),
                                    historical=True),
        }

    #: A judgement without a reason is unreviewable: the score says which
    #: side won and nothing about why, and the whole point of a human panel
    #: is the part a number cannot carry. Short enough that one honest
    #: sentence clears it.
    MIN_COMMENT_CHARS = 4

    def record_vote(self, *, voter_id: str, task_id: str, run_a: str,
                    run_b: str, choice: str, comment: str = "",
                    task_flagged: bool = False, dwell_ms: int = 0,
                    repeat_of: str | None = None,
                    assignment_id: str | None = None,
                    m3d: dict[str, dict[str, int]] | None = None) -> str:
        """Store one judgement, normalized so pair identity ignores order.

        With ``assignment_id`` the vote answers one row of the voter's fixed
        list: the row must be theirs, still open, and for exactly this pair,
        and ``repeat_of`` comes from the row (the vote on its first-judgement
        row), not from the caller. The row is closed in the same transaction
        as the vote is written. Returns the new vote id.

        ``run_a``/``run_b`` arrive in display order with ``choice`` naming a
        side; they are stored sorted by run id with the choice translated, so
        the (voter, pair) uniqueness holds no matter which shuffle each
        evaluator was shown.

        ``comment`` is required -- the evaluation brief asks for a reason, and
        a reason collected later is a reason invented later. ``task_flagged``
        is the separate question of whether the *question* is broken, which a
        preference between two answers cannot express.
        """
        if choice not in PAIR_CHOICES and choice != SKIP_CHOICE:
            raise ValueError(
                f"choice must be one of {PAIR_CHOICES} or {SKIP_CHOICE!r}"
            )
        comment = (comment or "").strip()
        if len(comment) < self.MIN_COMMENT_CHARS:
            raise ValueError(f"请写一句理由（至少 {self.MIN_COMMENT_CHARS} 个字）")
        if run_a == run_b:
            raise ValueError("两侧是同一个结果")
        first = self.run(run_a)
        second = self.run(run_b)
        if first is None or second is None:
            raise KeyError("找不到这对结果")
        if first.task_id != task_id or second.task_id != task_id:
            raise ValueError("这两个结果不属于这道题")
        if not (first.votable and second.votable):
            raise ValueError("有一侧不可评（环境故障的结果不进评审）")
        if first.contestant() == second.contestant():
            raise ValueError("两侧是同一个选手")
        # Captured before the sort below erases it: the pair is stored in one
        # canonical order so its identity does not depend on the shuffle, and
        # that is exactly what makes the display side unrecoverable later.
        shown_left = run_a
        if run_b < run_a:
            run_a, run_b = run_b, run_a
            choice = {"a": "b", "b": "a"}.get(choice, choice)
        with _LOCK, self._session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if assignment_id is not None:
                row = conn.execute(
                    "SELECT a.* FROM panel_assignments a WHERE a.assignment_id=?"
                    + self._active_assignment_filter(conn),
                    (assignment_id,)).fetchone()
                if row is None or row["reviewer_id"] != voter_id:
                    raise KeyError("你的清单里没有这一张")
                if row["vote_id"]:
                    raise ValueError("这一张已经交过了")
                panel_pool.check_submission(conn, voter_id, assignment_id)
                if (row["task_id"], row["run_a"], row["run_b"]) != (
                        task_id, run_a, run_b):
                    raise ValueError("交的不是派给你的那一对")
                repeat_of = None
                if row["kind"] == "repeat":
                    source = conn.execute(
                        "SELECT s.vote_id,v.choice FROM panel_assignments s"
                        " LEFT JOIN panel_votes v ON v.vote_id=s.vote_id"
                        " WHERE s.assignment_id=?",
                        (row["repeat_source_assignment_id"],)).fetchone()
                    if source is None or source["choice"] not in PAIR_CHOICES:
                        raise ValueError("这张题暂时无法提交，请刷新领取下一题")
                    repeat_of = source["vote_id"]
            if repeat_of is None:
                already = conn.execute(
                    "SELECT 1 FROM panel_votes WHERE voter_id=? AND run_a=?"
                    " AND run_b=? AND repeat_of IS NULL LIMIT 1",
                    (voter_id, run_a, run_b),
                ).fetchone()
                if already:
                    raise ValueError("你已经评过这一对了")
            vote_id, voted_at = uuid.uuid4().hex, _now()
            try:
                conn.execute(
                    "INSERT INTO panel_votes(vote_id, voter_id, task_id, run_a,"
                    " run_b, choice, comment, task_flagged, shown_left,"
                    " dwell_ms, repeat_of, voted_at, assignment_id, m3d_json)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (vote_id, voter_id, task_id, run_a, run_b,
                     choice, comment[:1000], 1 if task_flagged else 0,
                     shown_left, max(0, int(dwell_ms or 0)), repeat_of,
                     voted_at, assignment_id,
                     json.dumps(m3d, sort_keys=True) if m3d else None),
                )
            except sqlite3.IntegrityError:
                raise ValueError("你已经评过这一对了") from None
            if assignment_id is not None:
                conn.execute(
                    "UPDATE panel_assignments SET vote_id=?, completed_at=?"
                    " WHERE assignment_id=?", (vote_id, voted_at, assignment_id))
                panel_pool.completed(conn, assignment_id)
                if row["kind"] == "first":
                    self._repair_blocked_repeats(conn, voter_id, round_id=row["round_id"])
        return vote_id

    def votes_by(self, voter_id: str) -> int:
        """How many judgements this evaluator has cast.

        Shown to them because a queue that only counts what is left reads as
        bottomless: an evaluator who had done twenty could not tell whether
        that was a lot, and read the finished state as a broken page.
        """
        with self._session() as conn:
            rows = panel_workload.vote_counts(conn, voter_id=voter_id)
        return panel_workload.summarize(rows)["voted"]

    def export_rows(self) -> list[dict[str, Any]]:
        """Every vote joined to everything an analysis needs about it.

        One flat table on purpose: the questions people actually ask ("does
        anyone favour the left panel", "do these two agree", "is the roster
        weaker at colour grading") are all group-bys over this, and asking
        them should not require knowing the schema.
        """
        with self._session() as conn:
            rows = conn.execute(
                """SELECT v.vote_id, v.voted_at, v.choice, v.comment,
                          v.task_flagged, v.shown_left, v.dwell_ms,
                          v.repeat_of, v.voter_id, v.m3d_json,
                          v.voter_id AS voter_fallback,
                          v.task_id, t.seq AS task_seq, t.domain, t.brief,
                          t.meta_json, t.retired_at,
                          v.run_a, ra.model AS model_a, ra.harness AS harness_a,
                          ra.outcome AS outcome_a, ra.artifact_path AS art_a,
                          v.run_b, rb.model AS model_b, rb.harness AS harness_b,
                          rb.outcome AS outcome_b, rb.artifact_path AS art_b
                     FROM panel_votes v
                     LEFT JOIN panel_tasks t ON t.task_id = v.task_id
                     LEFT JOIN panel_runs ra ON ra.run_id = v.run_a
                     LEFT JOIN panel_runs rb ON rb.run_id = v.run_b
                    ORDER BY v.voted_at"""
            ).fetchall()
        # Usernames live in panel_auth's own table, which this store does not
        # own and a test rig may not have created. Resolved best-effort so the
        # export never depends on the other half being present.
        names: dict[str, str] = {}
        with self._session() as conn:
            try:
                names = {
                    r[0]: r[1] for r in conn.execute(
                        "SELECT user_id, username FROM panel_users"
                    ).fetchall()
                }
            except sqlite3.OperationalError:
                pass
        out = []
        for r in rows:
            d = dict(r)
            d["voter"] = names.get(d["voter_id"], d.pop("voter_fallback", ""))
            d.pop("voter_fallback", None)
            try:
                d["task_meta"] = json.loads(d.pop("meta_json") or "{}")
            except json.JSONDecodeError:
                d["task_meta"] = {}
            d["delivered_a"] = bool(d.pop("art_a"))
            d["delivered_b"] = bool(d.pop("art_b"))
            # Empty for non-3D entries or votes without viewer telemetry.
            m3d = json.loads(d.pop("m3d_json") or "{}")
            for key in ("a", "b"):
                usage = m3d.get(d[f"run_{key}"])
                d[f"m3d_sec_{key}"] = round(usage["ms"] / 1000, 1) if usage else None
                d[f"m3d_drags_{key}"] = usage["drags"] if usage else None
                d[f"m3d_moves_{key}"] = usage.get("moves") if usage else None
            d["task_flagged"] = bool(d["task_flagged"])
            # Which contestant the judge actually saw on the left, by name --
            # the run ids mean nothing to whoever reads the export.
            d["left_model"] = (
                f"{d['model_a']}·{d['harness_a']}"
                if d["shown_left"] == d["run_a"]
                else f"{d['model_b']}·{d['harness_b']}"
            ) if d["shown_left"] else ""
            out.append(d)
        return out

    def feedback(self, *, limit: int = 300) -> list[dict[str, Any]]:
        """Every judgement's reason, newest first, flagged ones first.

        The panel's numbers say which side won; this is where an evaluator
        gets to say the question itself was the problem. Sorted so those come
        off the top of the page rather than being hunted for.

        Carries the two contestants by name. The question number alone cannot
        identify a judgement -- one task holds dozens of pairs -- and reading
        "不相上下" without knowing who was being compared tells you nothing.

        The winner is named rather than called 左/右 on purpose. ``choice``
        is stored against the canonical pair order (see ``record_vote``), not
        against what the evaluator saw; ``shown_left`` is what remembers the
        screen. Printing the canonical choice as "左更好" is wrong for half
        the rows, and naming the contestant sidesteps the question.
        """
        with self._session() as conn:
            rows = conn.execute(
                """SELECT v.vote_id, v.task_id, v.choice, v.comment,
                          v.task_flagged, v.voted_at, v.voter_id,
                          v.run_a, v.run_b, v.shown_left, v.dwell_ms,
                          v.repeat_of,
                          t.seq, t.brief,
                          ra.model AS model_a, ra.harness AS harness_a,
                          rb.model AS model_b, rb.harness AS harness_b
                     FROM panel_votes v
                     LEFT JOIN panel_tasks t ON t.task_id = v.task_id
                     LEFT JOIN panel_runs ra ON ra.run_id = v.run_a
                     LEFT JOIN panel_runs rb ON rb.run_id = v.run_b
                    ORDER BY v.task_flagged DESC, v.voted_at DESC
                    LIMIT ?""",
                (limit,),
            ).fetchall()

        def name(model: str | None, harness: str | None) -> str:
            if not model:
                return "（结果已删除）"
            return f"{model.split('/')[-1]}·{harness or '?'}"

        out = []
        for r in rows:
            a = name(r["model_a"], r["harness_a"])
            b = name(r["model_b"], r["harness_b"])
            winner = {"a": a, "b": b}.get(r["choice"])
            out.append({
                "vote_id": r["vote_id"], "task_id": r["task_id"],
                "seq": r["seq"], "brief": (r["brief"] or "")[:80],
                "choice": r["choice"], "comment": r["comment"],
                "flagged": bool(r["task_flagged"]),
                "voted_at": r["voted_at"], "voter_id": r["voter_id"],
                "contestant_a": a, "contestant_b": b,
                "winner": winner,
                # Which one was physically on the left. Useful when a comment
                # says "左边那个" and you need to know who that was.
                "left": a if r["shown_left"] == r["run_a"] else (
                    b if r["shown_left"] else ""),
                "dwell_sec": round((r["dwell_ms"] or 0) / 1000, 1),
                "is_repeat": r["repeat_of"] is not None,
            })
        return out

    def voter_stats(self, *, domain: str | None = None,
                    window: str = "all") -> list[dict[str, Any]]:
        """Per-evaluator throughput and self-consistency, for the admin page.

        Two questions get asked of every annotation round and neither can be
        answered from the leaderboard: who has actually done the work, and how
        much any one person's votes are worth. The first is a count. The second
        is what the buried repeats are for -- the same pair served twice,
        unmarked, to the same evaluator. Because pairs are stored in a
        canonical order with the choice translated (see ``record_vote``), the
        repeat's choice and the original's are directly comparable no matter
        which side each was shown on.

        Throughput shares the workload core and remains cumulative. ``recent``
        limits quality metrics to each evaluator's latest 300 non-skip votes
        after filtering the domain; ``all`` keeps the full history. A repeat's
        original can lie outside that window. Equal timestamps use vote_id as
        a stable tie-breaker.

        ``domain`` narrows every number to one domain's questions. 视频剪辑
        和装修是两种活：一个人在视频域评了两百对、在装修域一对没评，合起来
        看是「进度很好」，分开看才知道装修还没开始。一致率同理——两个域的
        题难度不同，混在一起的那个比例不对任何一个域负责。

        ``equal_rate`` folds 不相上下 and 都不行 together: both are an
        evaluator declining to pick between the two, and a pile of them is
        the failure mode worth watching -- votes that cost time and move no
        rating. Kept separate in ``ties``/``both_bad`` for when the split
        matters ("everything is equally good" and "everything is garbage"
        are different complaints).
        """
        if window not in ("recent", "all"):
            raise ValueError("统计窗口只能是 recent 或 all")
        with self._session() as conn:
            conn.execute("BEGIN")
            workload = {r["reviewer_id"]: r for r in panel_workload.summarize(
                panel_workload.vote_counts(conn, domain=domain))["lists"]}
            scope = ""
            scope_params: tuple[Any, ...] = ()
            if domain:
                scope = (" AND task_id IN (SELECT task_id FROM panel_tasks"
                         " WHERE domain=?)")
                scope_params = (domain,)
            rows = conn.execute(
                f"""SELECT voter_id, SUM(task_flagged != 0) AS flagged,
                           MAX(voted_at) AS last_at
                      FROM panel_votes WHERE 1=1{scope}
                     GROUP BY voter_id""", scope_params,
            ).fetchall()
            # Rank narrow vote identities before reading selected quality data.
            # Only the repeat is windowed; its original remains in full history.
            quality_rows = conn.execute(
                f"""WITH ranked AS (
                        SELECT vote_id, ROW_NUMBER() OVER (
                            PARTITION BY voter_id ORDER BY voted_at DESC, vote_id DESC
                        ) AS position
                          FROM panel_votes WHERE choice != ?{scope}
                    )
                    SELECT v.voter_id, v.choice, v.repeat_of, v.dwell_ms, v.m3d_json,
                           o.choice AS original_choice
                      FROM ranked q JOIN panel_votes v ON v.vote_id=q.vote_id
                      LEFT JOIN panel_votes o ON o.vote_id=v.repeat_of
                     WHERE ?='all' OR q.position <= 300""",
                (SKIP_CHOICE, *scope_params, window),
            ).fetchall()
        quality: dict[str, Counter] = {}
        m3d: dict[str, list[int]] = {}
        for vote in quality_rows:
            counts = quality.setdefault(vote["voter_id"], Counter())
            counts["judged"] += 1
            counts["ties"] += vote["choice"] == "tie"
            counts["both_bad"] += vote["choice"] == "both_bad"
            if vote["dwell_ms"] is not None:
                counts["dwell_sum"] += vote["dwell_ms"]
                counts["dwell_count"] += 1
            if vote["repeat_of"] is not None:
                counts["repeats"] += 1
                if vote["original_choice"] is not None and vote["original_choice"] != SKIP_CHOICE:
                    counts["repeat_scored"] += 1
                    counts["repeat_agree"] += vote["choice"] == vote["original_choice"]
            if vote["m3d_json"] is not None:
                acc = m3d.setdefault(vote["voter_id"], [0, 0, 0, 0])
                for usage in json.loads(vote["m3d_json"]).values():
                    acc[0] += 1
                    if usage["ms"] > 0:
                        acc[1] += 1
                        acc[2] += usage["ms"]
                        acc[3] += usage["drags"]
        out = []
        for row in rows:
            who = row["voter_id"]
            completed = workload[who]
            counts = quality.get(who, Counter())
            judged = counts["judged"]
            hit, total = counts["repeat_agree"], counts["repeat_scored"]
            equal = counts["ties"] + counts["both_bad"]
            dwell = counts["dwell_sum"] / counts["dwell_count"] if counts["dwell_count"] else 0
            out.append({
                "voter_id": who,
                "judged": completed["voted"],
                "skipped": completed["skipped"],
                "flagged": row["flagged"] or 0,
                "quality_judged": judged,
                "ties": counts["ties"],
                "both_bad": counts["both_bad"],
                "equal": equal,
                "equal_rate": round(equal / judged, 3) if judged else None,
                "repeats": counts["repeats"],
                "repeat_scored": total,
                "repeat_agree": hit,
                "consistency": round(hit / total, 3) if total else None,
                "dwell_sec": round(dwell / 1000, 1),
                "last_at": row["last_at"],
                **_m3d_summary(*m3d.get(who, [0, 0, 0, 0])),
            })
        out.sort(key=lambda d: -d["judged"])
        return out

    # -- the leaderboard -----------------------------------------------------

    def leaderboard(self, *, domain: str | None = None) -> dict[str, Any]:
        """Return Bradley–Terry ratings with coverage statistics for the selected domain and harness. The prior keeps sparse estimates near the center."""
        tasks_query = "SELECT task_id,domain FROM panel_tasks WHERE retired_at IS NULL"
        runs_query = (
            "SELECT run_id,task_id,model,harness,sandbox,status,rewards_json"
            " FROM panel_runs WHERE 1=1"
        )
        votes_query = (
            "SELECT task_id, run_a, run_b, choice FROM panel_votes WHERE choice != ?"
            " AND repeat_of IS NULL"
        )
        domain_params = [domain] if domain else []
        votes_params = [SKIP_CHOICE]
        if domain:
            tasks_query += " AND domain=?"
            task_filter = " AND task_id IN (SELECT task_id FROM panel_tasks WHERE domain=?)"
            runs_query += task_filter
            votes_query += task_filter
            votes_params.append(domain)
        # One snapshot of just the rating/coverage inputs, not briefs, stats or
        # artifact payloads. Close it before constructing runs and fitting scores.
        with self._session() as conn:
            conn.execute("BEGIN")
            active_tasks = conn.execute(
                tasks_query + " ORDER BY domain,seq", domain_params).fetchall()
            if len({t["domain"] for t in active_tasks}) > 1:
                raise ValueError("请选择单个领域查看榜单，不合算不同领域或版本的评分")
            run_rows = conn.execute(
                runs_query + " ORDER BY created_at", domain_params).fetchall()
            votes = conn.execute(votes_query, votes_params).fetchall()
            retired = {
                row["run_id"]
                for row in conn.execute(
                    "SELECT run_id FROM panel_run_retirements"
                ).fetchall()
            }
        active_ids = {t["task_id"] for t in active_tasks}
        runs = {
            row["run_id"]: PanelRun(
                run_id=row["run_id"], task_id=row["task_id"], model=row["model"],
                harness=row["harness"], sandbox=row["sandbox"], status=row["status"],
                rewards=json.loads(row["rewards_json"]),
            ) for row in run_rows
        }
        runs = {k: v for k, v in runs.items() if k not in retired}

        outcomes = []
        tallies: dict[tuple[str, str], dict[str, int]] = {}

        def tally(contestant: tuple[str, str]) -> dict[str, int]:
            return tallies.setdefault(
                contestant,
                {"wins": 0, "losses": 0, "ties": 0, "both_bad": 0, "votes": 0},
            )

        for vote in votes:
            if vote["task_id"] not in active_ids:
                continue
            one, two = runs.get(vote["run_a"]), runs.get(vote["run_b"])
            if one is None or two is None:
                continue
            first, second = one.contestant(), two.contestant()
            tally(first)["votes"] += 1
            tally(second)["votes"] += 1
            if vote["choice"] == "a":
                outcomes.append((first, second, 1.0))
                tally(first)["wins"] += 1
                tally(second)["losses"] += 1
            elif vote["choice"] == "b":
                outcomes.append((first, second, 0.0))
                tally(first)["losses"] += 1
                tally(second)["wins"] += 1
            elif vote["choice"] == "tie":
                outcomes.append((first, second, 0.5))
                tally(first)["ties"] += 1
                tally(second)["ties"] += 1
            else:
                tally(first)["both_bad"] += 1
                tally(second)["both_bad"] += 1

        ci = rating.bradley_terry_ci(outcomes)
        ratings = {player: rated[0] for player, rated in ci.items()}
        total = len(active_tasks)
        coverage: dict[tuple[str, str], dict[str, int]] = {}
        reward_sums: dict[tuple[str, str], list[float]] = {}
        for run in runs.values():
            if run.task_id not in active_ids:
                continue
            entry = coverage.setdefault(
                run.contestant(), {"done": 0, "failed": 0, "pending": 0}
            )
            if run.status == "done":
                entry["done"] += 1
                if run.rewards:
                    reward_sums.setdefault(run.contestant(), []).append(
                        sum(run.rewards.values()) / len(run.rewards)
                    )
            elif run.status == "failed":
                entry["failed"] += 1
            else:
                entry["pending"] += 1

        rows = []
        for contestant in set(tallies) | set(coverage):
            model, harness = contestant
            cover = coverage.get(
                contestant, {"done": 0, "failed": 0, "pending": 0}
            )
            scores = reward_sums.get(contestant, [])
            rows.append({
                "model": model, "harness": harness,
                "rating": ratings.get(contestant),
                # The 95% half-width, printed after +-. Confidence is part of
                # the score, not a footnote: 1532+-140 and 1532+-20 are
                # different claims.
                "ci95": (ci.get(contestant) or (None, None))[1],
                **tallies.setdefault(
                    contestant,
                    {"wins": 0, "losses": 0, "ties": 0, "both_bad": 0, "votes": 0},
                ),
                **cover, "tasks": total,
                "avg_reward": round(sum(scores) / len(scores), 3) if scores else None,
            })
        rows.sort(key=lambda row: (
            row["rating"] is None, -(row["rating"] or 0), -row["votes"],
        ))
        return {
            "domain": domain, "tasks": total,
            "total_votes": sum(r["votes"] for r in rows) // 2,
            "rows": rows,
        }
