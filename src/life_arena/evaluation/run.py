"""Compile a run config into one RunPlan, then execute or resume it."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from life_arena.core.execution_profile import SchedulerProfile
from life_arena.runtime.plan import RunPlan, compile_trial_plan

from life_arena.evaluation.cells import check_concurrency, select_cells
from life_arena.evaluation.config import RUN_FIELDS
from life_arena.evaluation.preparation import prepare_tasks
from life_arena.evaluation.workspace import Workspace

EXTENSION = "life_arena.evaluation.results:EvaluationResults"


def dependency_versions() -> dict:
    """The code a run used, so its results can be traced to commits."""
    from importlib import import_module, metadata
    from urllib.parse import unquote, urlparse

    found = {}
    for name in ("life-arena", "litellm", "harbor"):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        entry = {"version": dist.version}
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
        checkout = None
        if "vcs_info" in origin:
            entry["commit"] = origin["vcs_info"].get("commit_id")
        elif origin.get("dir_info", {}).get("editable"):
            checkout = unquote(urlparse(origin["url"]).path)
        module = import_module(name.replace("-", "_"))
        entry["module_file"] = getattr(module, "__file__", None)
        if name == "life-arena" and entry["module_file"]:
            checkout = str(Path(entry["module_file"]).resolve().parent)
        if checkout:
            git = lambda *a: subprocess.run(["git", "-C", checkout, *a],
                                            capture_output=True, text=True).stdout.strip()
            entry["commit"] = git("rev-parse", "HEAD") or None
            entry["dirty"] = bool(git("status", "--porcelain"))
        found[name] = entry
    return found


def scheduler_for(args, settings=None):
    values = dict(settings or {})
    slots = values.get(
        "trials_per_worker", SchedulerProfile.model_fields["trials_per_worker"].default
    )
    values.update(
        concurrency=args.concurrency,
        workers=math.ceil(args.concurrency / slots),
        max_attempts=args.max_attempts,
    )
    return SchedulerProfile.model_validate(values)


def validate_selection(args):
    if args.plan and args.provided_options & {"--select", "--limit", "--offset"}:
        raise ValueError("--plan names exact tasks; --select/--limit/--offset cannot also apply")


def build_plan(args, runtime, workspace: Workspace, *, resume_preparation=False):
    validate_selection(args)
    cells = select_cells(args, runtime.model_identity)
    if not cells:
        raise ValueError("run selects no executable tasks")
    scheduler = scheduler_for(args, runtime.scheduler)
    print(f"{len(cells)} cells, concurrency {scheduler.concurrency}", file=sys.stderr)
    runtime.validate_environment(args.sandbox)
    for harness in {cell.harness for cell in cells}:
        runtime.validate_harness(harness)
    prompt = runtime.harness.get("kwargs", {}).get("prompt_template_path")
    if behavior := runtime.harness.get("kwargs", {}).get("behavior"):
        prompt = behavior["harness"].get("prompt_template_path")
    prepared = prepare_tasks(
        cells,
        workspace,
        scheduler,
        args.sandbox,
        args.image,
        runtime,
        resume=resume_preparation,
        prompt_template_path=prompt,
    )
    unique = list({cell.label: cell for cell in cells}.values())
    plans = []
    for cell, task in zip(unique, prepared, strict=True):
        directory = Path(task["path"])
        template = task["overrides"]["harness"]["overrides"]["prompt_template_path"]
        job = runtime.compile_job(
            directory,
            cell.model,
            cell.label,
            workspace.jobs_dir,
            harness=cell.harness,
            sandbox=args.sandbox,
            track=cell.task.track,
            prompt_template_path=template,
        )
        plan = compile_trial_plan(
            directory,
            task_id=cell.task.task_id,
            harness=cell.harness,
            model=cell.model_identity,
            agent=job.agents[0],
            environment=job.environment,
            verifier=job.verifier,
            trials_dir=workspace.jobs_dir / "trials",
            repeats=task["repeats"],
            timeout_sec=args.timeout,
            runtime_source=runtime.source,
            prompt_template_path=template,
        )
        plan.manifest.update(
            domain=cell.task.domain,
            track=cell.task.track,
            cell_label=cell.label,
        )
        plans.append(plan)
    metadata = {
        "run_options": {key: getattr(args, key) for key in RUN_FIELDS},
        "mode": "ordinary",
        "capture": {"enabled": False},
        "dependencies": dependency_versions(),
        "runtime": _runtime_value(runtime),
    }
    return RunPlan(
        output_dir=str(workspace.jobs_dir),
        trials=plans,
        scheduler=scheduler,
        extension=EXTENSION,
        metadata=metadata,
    )


def _runtime_value(runtime):
    value = asdict(runtime)
    if runtime.model_identity:
        value["model_identity"] = runtime.model_identity.model_dump(mode="json")
    return value


def resume_plan(args, runtime, original):
    frozen = original.metadata.get("run_options", {})
    mutable = {"concurrency", "max_attempts", "resume", "workspace", "out"}
    for key in RUN_FIELDS - mutable:
        if (
            "--" + key.replace("_", "-") in args.provided_options
            and key in frozen
            and getattr(args, key) != frozen[key]
        ):
            raise ValueError(f"recovery changes frozen selection/behavior option: {key}")
    if "--concurrency" not in args.provided_options:
        args.concurrency = (
            original.scheduler.concurrency
            or original.scheduler.workers * original.scheduler.trials_per_worker
        )
    if "--max-attempts" not in args.provided_options:
        args.max_attempts = original.scheduler.max_attempts
    scheduler = scheduler_for(args, original.scheduler.model_dump())
    trials = []
    for item in original.trials:
        path = Path(item.trial.task.path)
        model = runtime.model_identity or item.model
        job = runtime.compile_job(
            path,
            model.name,
            item.manifest["cell_label"],
            Path(original.output_dir),
            harness=item.harness,
            sandbox=args.sandbox,
            track=item.manifest.get("track", "bash"),
        )
        rebuilt = compile_trial_plan(
            path,
            task_id=item.task_id,
            harness=item.harness,
            model=model,
            agent=job.agents[0],
            environment=job.environment,
            verifier=job.verifier,
            trial_id=item.trial.trial_name,
            trials_dir=item.trial.trials_dir,
            repeats=item.repeats,
            timeout_sec=item.timeout_sec,
            runtime_source=runtime.source,
        )
        rebuilt.manifest.update(
            {k: item.manifest[k] for k in ("domain", "track", "cell_label") if k in item.manifest}
        )
        trials.append(rebuilt)
    metadata = {**original.metadata, "runtime": _runtime_value(runtime)}
    return original.model_copy(
        update={"scheduler": scheduler, "trials": trials, "metadata": metadata}
    )


def _view(plan):
    result = {
        "mode": "ordinary",
        "config_sha256": plan.sha256,
        "execution_plan": plan.document(),
        "plans": [],
        "dependencies": plan.metadata["dependencies"],
    }
    runtime = plan.metadata.get("runtime") or {}
    result["transport"] = "host_relay"
    if runtime.get("model_policy") is not None:
        result["model_policy"] = runtime["model_policy"]
    for item in plan.trials:
        result["plans"].append(
            {
                "cell": item.manifest["cell_label"],
                "identity": item.identity,
                "process_timeout_sec": item.timeout_sec,
                "runtime": item.manifest["effective_runtime"],
                "trial_config": item.trial.model_dump(
                    mode="json", context={"redact_sensitive_env": False}
                ),
                "harness": runtime.get("harness", {}),
                "environment": runtime.get("environment", {}),
            }
        )
    return result


def run(args, runtime):
    from life_arena.core.config_io import write_yaml
    from life_arena.runtime.execution import atomic_json, execute, preflight
    from life_arena.runtime.recovery import frozen_plan, resume

    check_concurrency(args.concurrency)
    workspace = Workspace(Path(args.workspace).resolve())
    if args.resume and (workspace.jobs_dir / "run-manifest.json").is_file():
        original = frozen_plan(workspace.jobs_dir)
        plan = resume_plan(args, runtime, original)
        result = resume(
            workspace.jobs_dir,
            current=plan,
            dry_run=args.dry_run,
            source_stopped=args.source_stopped,
        )
    else:
        resume_preparation = (
            args.resume
            and (workspace.root / "preparation-plan.json").is_file()
            and not workspace.jobs_dir.exists()
        )
        if args.resume and not resume_preparation:
            raise ValueError("resume requires a frozen shared execution plan")
        if workspace.root.exists() and not args.dry_run and not resume_preparation:
            raise FileExistsError(
                "a run requires a new workspace, or --resume with its frozen plan"
            )
        if args.dry_run:
            with tempfile.TemporaryDirectory(prefix="life-arena-plan-") as staging:
                plan = build_plan(args, runtime, Workspace(Path(staging)))
                preflight(plan)
                result = _view(plan)
        else:
            alias = Path(args.out).absolute()
            if alias.exists() or alias.is_symlink():
                raise FileExistsError("--out must be a new path; existing data is preserved")
            workspace.root.mkdir(parents=True, exist_ok=resume_preparation)
            plan = build_plan(args, runtime, workspace, resume_preparation=resume_preparation)
            preflight(plan)
            write_yaml(workspace.root / "execution-plan.yaml", plan.document())
            atomic_json(workspace.root / "runtime-plan.json", _view(plan))
            result = execute(plan)
    if not args.dry_run and result.get("dataset", {}).get("state") == "published":
        alias = Path(args.out).absolute()
        target = Path(result["dataset"]["primary_output"]).resolve()
        if alias.exists() or alias.is_symlink():
            if not alias.is_symlink() or alias.resolve() != target:
                raise FileExistsError("--out names existing data from another run")
        else:
            alias.parent.mkdir(parents=True, exist_ok=True)
            alias.symlink_to(target)
    print(json.dumps(result, ensure_ascii=False))
    if args.dry_run:
        return 0
    accepted = result.get("all_tasks_accepted", result.get("all_attempts_accepted", True))
    return (
        0
        if result.get("completed")
        and accepted
        and result.get("dataset", {}).get("state") == "published"
        else 1
    )
