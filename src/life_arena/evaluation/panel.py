"""``life-arena panel import``：把一批评测结果放上人评站。

评测跑完，每个「题 × 模型 × harness」格子可能有好几次尝试（失败重试、续跑），
人评站每格只要一条。这里做三件事：

1. 选 trial。读评测工作区 ``jobs/trials/*/``，按 ``trial_outcome.pick`` 每格取一次：
   最早一次 success 或 fail-model，不挑最好的。交付与否用 ``evaluation.delivery.judge`` 判，
   和已发布榜单的规则一致。
2. 打包。按 ``import_sweep`` 的包格式建目录，产物、素材、轨迹都是符号链接，
   每次整个重建，不留指向旧 trial 的链接。
3. 导入。先用 ``import_sweep`` 预览，条数和这里算的一致才继续；加 ``--apply`` 才写库。

进站规则：

- success 必须有主产物，没有就停下：多半是产物没收回来，导进去评委会看到空白。
- fail-model 有产物（主产物，或 3D 只有 glb）照常进站，失败原因写进 detail。
- fail-model 什么都没留下的，要能从 trial 自己的结束记录说清它怎么停的，
  才以「没交出成品」进站；说不清的停下，不拿猜测当结论。
- fail-infra、fail-unknown、fail-platform 和没跑完的格子不进站：它们不是模型的结果。
- 站上已有的格子也进包，只用来凑对子（``import_sweep`` 只收至少两条 run 的题），导入时按编号跳过，
  不会被替换。

导入结果不会自动分配评审任务。
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import io
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from life_arena.harness.cc_context import final_result_event
from life_arena.runtime import trial_outcome
from life_arena.runtime.budget import BUDGET_EXCEPTIONS, CC_BUDGET_REASONS
from life_arena.webapp import domains
from life_arena.webapp import import_sweep
from life_arena.webapp.panel import PanelStore

from life_arena.evaluation import delivery
from life_arena.evaluation.tasks import task_domain

#: 用完预算的原因标识：有产物时 outcome 记 budget_exhausted，其余记 completed。
BUDGET_REASONS = frozenset({*BUDGET_EXCEPTIONS.values(), *CC_BUDGET_REASONS.values()})

#: 原因标识 → 站上显示的文案；{} 处填 trial_outcome 给的 detail。
REASON_TEXT = {
    "timeout": "超过时限",
    "output_tokens": "单轮输出超长",
    "context_window": "上下文超长",
    "max_turns": "步数用完",
    "blocking_limit": "上下文超长（压缩失败）",
    "agent_killed_itself": "agent 自己把进程 kill 掉",
    "single_frame_video": "成片默认画面只有一帧",
    "not_delivered": "{}",
}

#: agent/outcome.json 的 outcome → 站上的 outcome（没产物的 fail-model 用）。
RAW_OUTCOME = {"completed": "completed", "gave_up": "gave_up",
               "model_finished": "gave_up", "delivered": "delivered"}
INFRA_OUTCOMES = {"infra_failed", "fail-infra", "fail-platform", "fail-unknown"}


@dataclass(frozen=True)
class Cell:
    task_id: str
    model: str
    harness: str
    domain: str
    task_path: Path
    outcome: trial_outcome.Outcome | None
    trial: Path | None

    @property
    def contestant(self) -> str:
        return f"{self.model}__{self.harness}"


def reason_text(outcome: trial_outcome.Outcome) -> str:
    template = REASON_TEXT.get(outcome.reason)
    if template is None:
        return outcome.reason + (f"：{outcome.detail}" if outcome.detail else "")
    return template.format(outcome.detail)


def collect(workspaces: list[Path], *, repeat: int = 0) -> list[Cell]:
    """每格选一次 trial。没有任何已结束尝试的格子 outcome 为 None。"""
    attempts = collections.defaultdict(list)
    meta = {}
    for workspace in workspaces:
        trials = Path(workspace) / "jobs" / "trials"
        if not trials.is_dir():
            raise FileNotFoundError(f"不是评测工作区（没有 jobs/trials）：{workspace}")
        for path in sorted(trials.glob("*/execution-manifest.json")):
            manifest = json.loads(path.read_text("utf-8"))
            if manifest.get("repeat_index", 0) != repeat:
                continue
            identity = manifest["identity"]
            key = (identity["task_id"], identity["model"]["name"], identity["harness"])
            attempts[key].append((manifest.get("created_at") or "", path.parent))
            directory = Path(manifest["task_path"])
            domain = task_domain(directory, manifest.get("domain") or "")
            if key in meta and meta[key][0] != domain:
                raise ValueError(f"{key[0]} 的执行记录属于不同赛道")
            meta.setdefault(key, (domain, directory))
    cells = []
    for key in sorted(attempts):
        found = trial_outcome.pick(attempts[key], delivery.judge)
        outcome, trial = found if found else (None, None)
        domain, task_path = meta[key]
        cells.append(Cell(*key, domain=domain, task_path=task_path, outcome=outcome, trial=trial))
    return cells


def _nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _native_end(trial: Path) -> dict | None:
    """agent 自己的日志里有没有正常结束的记录；只取状态字段，不取回复正文。"""
    cc = trial / "agent/claude-code.txt"
    if cc.is_file():
        event = final_result_event(cc)
        if (event and event.get("is_error") is False
                and event.get("subtype") in (None, "success")
                and event.get("terminal_reason") not in ("api_error", "blocking_limit", "max_turns")):
            return {"source": "agent/claude-code.txt", **{
                key: event[key] for key in ("type", "subtype", "terminal_reason", "is_error") if key in event}}
        return None
    codex = trial / "agent/codex.txt"
    if not codex.is_file():
        return None
    with codex.open("rb") as handle:
        handle.seek(max(0, codex.stat().st_size - 400000))
        text = handle.read().decode("utf-8", "replace")
    last = {}
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            last = event
    if last.get("type") == "turn.completed":
        return {"source": "agent/codex.txt", "type": "turn.completed"}
    return None


def failure_evidence(cell: Cell) -> tuple[str, dict]:
    """没留下产物的 fail-model：从 trial 自己的结束记录定 outcome，定不了就报错。"""
    trial, verdict = cell.trial, cell.outcome
    agent_path = trial / "agent/outcome.json"
    raw = json.loads(agent_path.read_text("utf-8")).get("outcome") if agent_path.is_file() else None
    if raw in INFRA_OUTCOMES:
        raise ValueError(f"agent 记的结局是 {raw}，与 fail-model 矛盾")
    result_path = trial / "result.json"
    result = json.loads(result_path.read_text("utf-8")) if result_path.is_file() else {}
    budget = verdict.reason if verdict.reason in BUDGET_REASONS else None
    native = None
    if budget or raw == "budget_exhausted":
        outcome = "budget_exhausted"
    else:
        outcome = RAW_OUTCOME.get(raw)
        if raw is None and "exception_info" in result and result["exception_info"] is None:
            native = _native_end(trial)
            if native:
                outcome = "gave_up"
    if not outcome:
        raise ValueError(f"说不清怎么结束的（agent outcome {raw!r}）")
    evidence = {"status": "fail-model", "no_artifact": True, "reason": reason_text(verdict),
                "source_run": str(trial), "outcome": raw,
                "outcome_source": "agent/outcome.json" if agent_path.is_file() else None}
    if native:
        evidence["native_end"] = native
    if budget:
        evidence["budget_reason"] = budget
        evidence["budget_source"] = "life_arena.runtime.trial_outcome.classify"
    evidence["evidence_id"] = hashlib.sha256(json.dumps(
        evidence, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return outcome, evidence


def _link(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(src.resolve())


def _write_task(tdir: Path, task_path: Path, spec: domains.DomainSpec) -> None:
    """题面和素材；素材是指向冻结题目目录的链接。"""
    declared = json.loads((task_path / "arena_task.json").read_text("utf-8"))
    if (spec.preserve_asset_paths and spec.key != "interior_3d") or not declared.get("brief"):
        brief = (task_path / "instruction.md").read_text("utf-8")
    else:
        brief = declared["brief"].strip() + "\n"
    tdir.mkdir(parents=True)
    (tdir / "brief.txt").write_text(brief, encoding="utf-8")
    assets = task_path / "environment" / "assets"
    (tdir / "assets").mkdir()
    if not assets.is_dir():
        return
    sources = sorted(assets.rglob("*")) if spec.preserve_asset_paths else sorted(assets.iterdir())
    for src in sources:
        if src.is_file() and not src.name.startswith("."):
            _link(src, tdir / "assets" / src.relative_to(assets))


@dataclass
class Report:
    tally: collections.Counter = field(default_factory=collections.Counter)
    new_runs: int = 0
    new_tasks: int = 0
    skipped: int = 0
    thin: list[str] = field(default_factory=list)
    blocking: list[str] = field(default_factory=list)


def build_package(cells: list[Cell], package: Path, *, batch: str, domain: str,
                  spec: domains.DomainSpec, panel: PanelStore | None) -> Report:
    """按 import_sweep 的格式重建 ``package``。"""
    by_task = collections.defaultdict(list)
    for cell in cells:
        if cell.domain != spec.task_template:
            raise ValueError(f"{cell.task_id} 是 {cell.domain} 题，不能导入评审分组 {domain}"
                             f"（它的题型是 {spec.task_template}）")
        by_task[cell.task_id].append(cell)

    if package.exists():
        if not (package / "manifest.json").is_file():
            raise FileExistsError(f"{package} 已存在且不像是打出来的包，不删")
        shutil.rmtree(package)
    package.mkdir(parents=True)

    existing_runs = {(r.task_id, r.model, r.harness): r.run_id for r in panel.runs()} if panel else {}
    on_site = {r.run_id for r in panel.runs()} if panel else set()
    tasks_on_site = {t.task_id for t in panel.tasks(include_retired=True)} if panel else set()
    glb = spec.artifact.model3d.filename if spec.artifact.model3d else None
    report = Report()

    manifest_tasks = []
    for task_id, task_cells in sorted(by_task.items()):
        tdir = package / "tasks" / task_id
        _write_task(tdir, task_cells[0].task_path, spec)
        included, fresh = [], []
        for cell in task_cells:
            run_id = (existing_runs.get((task_id, cell.model, cell.harness))
                      or import_sweep.run_id_for(batch, task_id, cell.contestant))
            rd = tdir / "runs" / cell.contestant.replace("/", "_")
            if run_id in on_site:
                rd.mkdir(parents=True)
                included.append(cell.contestant)
                continue
            if cell.outcome is None:
                report.tally["没有跑完的尝试，不导"] += 1
                continue
            if cell.outcome.status not in trial_outcome.COUNTED:
                report.tally[f"{cell.outcome.status}，不导"] += 1
                continue
            out = cell.trial / "artifacts" / "output"
            primary = domains.primary_artifact(spec, out)
            has_primary = _nonempty(primary)
            if cell.outcome.status == "success" and not has_primary:
                report.blocking.append(f"{cell.contestant} {task_id}：判为交付却没有 {primary.name}（{cell.trial}）")
                continue
            has_artifact = has_primary or bool(glb and _nonempty(out / glb))
            stats = {}
            traj = cell.trial / "agent" / "trajectory.json"
            if traj.is_file():
                from life_arena.webapp.runner import _stats
                stats.update(_stats(traj))
            if cell.outcome.status == "success":
                outcome, detail = "completed", ""
            else:
                detail = f"未交付：{reason_text(cell.outcome)}"
                if has_artifact:
                    outcome = "budget_exhausted" if cell.outcome.reason in BUDGET_REASONS else "completed"
                else:
                    try:
                        outcome, evidence = failure_evidence(cell)
                    except (OSError, ValueError) as exc:
                        report.blocking.append(f"{cell.contestant} {task_id}：{exc}（{cell.trial}）")
                        continue
                    stats["import_source"] = {**evidence, "batch": batch, "task": task_id}
            report.tally["进包有产物" if has_artifact else "进包无产物（模型失败）"] += 1
            rd.mkdir(parents=True)
            (rd / "outcome.json").write_text(json.dumps(
                {"outcome": outcome, "detail": detail, "stats": stats}, ensure_ascii=False) + "\n",
                encoding="utf-8")
            if has_artifact:
                (rd / "output").symlink_to(out.resolve())
            if traj.is_file():
                (rd / "trajectory.json").symlink_to(traj.resolve())
            included.append(cell.contestant)
            fresh.append(cell.contestant)
        manifest_tasks.append({"task_key": task_id, "runs_included": included})
        if len(included) < 2:
            report.thin += [f"{c} {task_id}" for c in fresh]
            continue
        report.skipped += len(included) - len(fresh)
        report.new_runs += len(fresh)
        report.new_tasks += bool(fresh) and task_id not in tasks_on_site
    (package / "manifest.json").write_text(json.dumps(
        {"batch": batch, "domain": domain, "author": "life-arena panel import", "tasks": manifest_tasks,
         "notes": "由 life-arena panel import 从评测工作区打包"},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report


def _sweep(package: Path, data: Path, domain: str, *, apply: bool) -> str:
    argv = ["--package", str(package), "--data", str(data), "--domain", domain, "--link"]
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = import_sweep.main(argv + (["--apply"] if apply else []))
    if code:
        raise RuntimeError(f"import_sweep 返回 {code}：\n{buffer.getvalue()}")
    return "\n".join(line for line in buffer.getvalue().splitlines() if "已在，跳过建题" not in line)


def import_results(args) -> int:
    data = Path(args.data)
    registry = domains.load(data, include_legacy=True)
    if args.domain not in registry:
        raise SystemExit(f"未知评审分组 {args.domain!r}；内置分组或先用 "
                         f"scripts/panel/panel_domains.py --data {data} register 登记")
    spec = registry[args.domain]
    workspaces = [Path(w) for w in args.workspace]
    package = Path(args.package) if args.package else workspaces[0] / "panel" / args.batch
    db = data / "arena.sqlite3"
    panel = PanelStore.read_only(db) if db.is_file() else None

    cells = collect(workspaces, repeat=args.repeat)
    report = build_package(cells, package, batch=args.batch, domain=args.domain,
                           spec=spec, panel=panel)

    print(f"{args.domain}（批次 {args.batch}）：{len({c.task_id for c in cells})} 题，"
          f"{len(cells)} 格；包在 {package}")
    for key, value in report.tally.items():
        print(f"  {key}：{value}")
    if report.thin:
        print(f"  题里只有这一条 run、凑不成对子不导的 {len(report.thin)} 格：{', '.join(report.thin)}")
    if report.blocking:
        print(f"!! 下面 {len(report.blocking)} 格要先查清，停下：")
        for line in report.blocking:
            print("   ", line)
        return 1
    if not report.new_runs:
        print("  没有要导的新 run")
        return 0

    want = f"将导入：题 {report.new_tasks}，run {report.new_runs}；已存在跳过 {report.skipped}"
    preview = _sweep(package, data, args.domain, apply=False)
    print(preview)
    if want not in preview:
        print(f"!! 预览和预计（{want}）不符，停下")
        return 1
    if not args.apply:
        print("（只预览，加 --apply 才导）")
        return 0
    print(_sweep(package, data, args.domain, apply=True))
    print("导入完成，尚未分配评审任务")
    return 0
