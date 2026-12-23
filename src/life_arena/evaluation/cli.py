"""``life-arena eval``: list questions and run evaluation batches.
``life-arena panel import``: put a batch's results on the human panel."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from life_arena.core.execution_profile import SchedulerProfile
from life_arena.runtime.defaults import default_backend

from life_arena.evaluation.cells import HARNESSES
from life_arena.evaluation.config import SANDBOXES
from life_arena.evaluation.tasks import load_all, unique_questions


def cmd_list(args) -> int:
    store = Path(args.asset_store) if args.asset_store else None
    for task in unique_questions(load_all(*map(Path, args.tasks), asset_store=store)).values():
        if args.domain and task.domain != args.domain:
            continue
        missing = len(task.missing_assets())
        flag = "ok " if not missing else ".. "
        print(f"{flag}{task.task_id}  {task.domain:12s} assets={len(task.assets)}"
              f"{f' missing={missing}' if missing else ''}  {task.brief[:60]}")
    return 0


def cmd_run(args) -> int:
    from life_arena.evaluation.config import apply_run_options, read_config, resolve
    from life_arena.evaluation.run import run

    document = read_config(args.config)
    apply_run_options(args, document, args.config.resolve().parent)
    runtime = resolve(args.config, document, args)
    return run(args, runtime)


def cmd_panel_import(args) -> int:
    from life_arena.evaluation.panel import import_results

    return import_results(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="life-arena")
    top = parser.add_subparsers(dest="area", required=True)
    evaluation = top.add_parser("eval", help="run evaluation batches")
    sub = evaluation.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="show runnable questions in task libraries")
    p.add_argument("--tasks", action="append", required=True,
                   help="task library directory (children hold arena_task.json); repeatable")
    p.add_argument("--asset-store", help="content-addressed asset store for hash-only libraries")
    p.add_argument("--domain")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("run", help="run, resume or dry-run one evaluation batch")
    p.add_argument("--config", type=Path, required=True,
                   help="schema 2 run config; command-line options override its run block")
    p.add_argument("--tasks", action="append",
                   help="task library directory; repeatable")
    p.add_argument("--asset-store")
    p.add_argument("--select", action="append",
                   help="task id or substring of the brief; repeatable")
    p.add_argument("--plan", metavar="FILE",
                   help="run exactly the questions listed in FILE, one 'task_id [harness]' per line")
    p.add_argument("--limit", type=int, help="only the first N selected questions")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--harness", action="append", choices=HARNESSES)
    p.add_argument("--model", action="append", help="alias of the model declared in the config")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--concurrency", type=int,
                   default=SchedulerProfile.model_fields["trials_per_worker"].default)
    p.add_argument("--max-attempts", type=int,
                   default=SchedulerProfile.model_fields["max_attempts"].default,
                   help="total tries per question; only execution failures are retried")
    p.add_argument("--sandbox", default=default_backend(), choices=sorted(SANDBOXES))
    p.add_argument("--image", help="override the selected tasks' runtime image")
    p.add_argument("--timeout", type=int,
                   help="explicit per-trial process deadline; derived from stage budgets by default")
    p.add_argument("--workspace", default="out/workspace")
    p.add_argument("--out", default="out/results.jsonl",
                   help="new path linked to the published results.jsonl")
    p.add_argument("--dry-run", action="store_true",
                   help="compile and check the plan without starting sandboxes or models")
    p.add_argument("--resume", action="store_true",
                   help="continue a stopped run from its frozen plan")
    p.add_argument("--source-stopped", action="store_true",
                   help="confirm the original run's process has stopped before resuming")
    p.set_defaults(func=cmd_run)

    panel = top.add_parser("panel", help="human panel")
    sub = panel.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("import", help="pick one trial per cell, package it and import it into the panel")
    p.add_argument("--workspace", action="append", required=True,
                   help="evaluation workspace (holds jobs/trials); repeatable for top-up runs")
    p.add_argument("--data", type=Path, required=True, help="panel data directory")
    p.add_argument("--domain", required=True,
                   help="built-in panel domain or one registered in --data")
    p.add_argument("--batch", required=True,
                   help="stable batch name; part of every run id, keep it when importing again")
    p.add_argument("--package", type=Path,
                   help="where to build the import package (default <workspace>/panel/<batch>)")
    p.add_argument("--repeat", type=int, default=0, help="which repeat index to import")
    p.add_argument("--apply", action="store_true", help="write to the panel; without it only preview")
    p.set_defaults(func=cmd_panel_import)
    return parser


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    args.provided_options = {arg.split("=", 1)[0] for arg in argv if arg.startswith("--")}
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
