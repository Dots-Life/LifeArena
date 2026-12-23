"""Resume a frozen execution plan without rerunning completed model work."""

from __future__ import annotations
from life_arena.runtime.completion import archive_incomplete, model_completed

import copy
import fcntl
import hashlib
import json
import multiprocessing
import socket
import uuid
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

from life_arena.runtime.budget import budget_exhausted
from life_arena.runtime.execution import atomic_json, execute, now, preflight, process_identity
from life_arena.runtime.extensions import load_extension
from life_arena.runtime.plan import RunPlan
from life_arena.runtime import recovery_links


def read(path):
    return json.loads(Path(path).read_text())


def run_dirs(root):
    root = Path(root).resolve()
    # A subset retry may live outside the original tree. Resolve and dedupe
    # both physical recoveries and evidence-bound external associations.
    pending = [root, recovery_links.recovery_root(root)]
    sources, seen = [], set()
    while pending:
        current = pending.pop(0).resolve()
        if current in seen:
            continue
        seen.add(current)
        sources.append(current)
        pending.extend(sorted(p.parent for p in (current / "recoveries").glob("*/run-manifest.json")))
        pending.extend(recovery_links.linked_run(current, p)
                       for p in sorted((current / "recovery-links").glob("*.json")))
    return sources


def _owner_stopped(value, directory, *, source_stopped):
    if value.get("hostname") == socket.gethostname():
        stat = Path(f"/proc/{value['pid']}/stat")
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except FileNotFoundError:
            return
        # A finished/zombie process cannot mutate this run. PID reuse is distinct ownership.
        if fields[0] == "Z" or fields[19] != value.get("process_start_ticks"):
            return
        if value.get("state") not in {"completed", "paused", "failed", "stopped"}:
            raise ValueError(f"execution process is still alive: {directory}")
    elif (
        value.get("state") not in {"completed", "paused", "failed", "stopped"}
        and not source_stopped
    ):
        raise ValueError(
            "source run has no verifiable terminal state; verify its process or scheduler job has stopped and use --source-stopped"
        )


def ensure_stopped(directory, *, source_stopped=False):
    directory = Path(directory)
    # A killed controller may leave children finishing Harbor cleanup. Check them too.
    for receipt in (directory / "worker-processes").glob("*.json"):
        _owner_stopped(read(receipt), directory, source_stopped=source_stopped)
    owner = directory / "controller.json"
    if owner.exists():
        _owner_stopped(read(owner), directory, source_stopped=source_stopped)
        return
    if not (directory / "result.json").exists() and not source_stopped:
        raise ValueError(
            "source run has no verifiable terminal state; verify its process or scheduler job has stopped and use --source-stopped"
        )


@contextmanager
def recovery_lock(root):
    # All generations, including external retries, share the original lock.
    root = recovery_links.recovery_root(root)
    with (root / ".recovery.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another recovery is already running") from error
        yield


def frozen_plan(root):
    return plan_from_manifest(read(Path(root) / "run-manifest.json"))


def plan_from_manifest(value):
    if "execution_plan" not in value:
        raise ValueError(
            "this run predates the shared execution plan; use its legacy recovery adapter"
        )
    plan = RunPlan.model_validate(value["execution_plan"])
    if value.get("config_sha256") is not None and plan.sha256 != value["config_sha256"]:
        raise ValueError("frozen execution plan hash differs from its manifest")
    return plan


def _read_optional(path, *, strict=True):
    try:
        return read(path) if path.is_file() else None
    except (OSError, ValueError):
        if strict:
            raise
        return (
            None  # The live viewer may observe a native file while it is being written.
        )


def ledger(root, *, original=None, strict=True):
    root = Path(root).resolve()
    original = original or frozen_plan(root)
    tasks = original.trials
    scope = recovery_links.selected_jobs(read(root / "run-manifest.json"), original)
    legacy_indices = {}
    for index, item in enumerate(tasks):
        legacy_indices.setdefault(item.task_id, []).append(index)
    sources = run_dirs(root)
    attempts = {}
    for run in sources:
        for trial in (
            sorted((run / "trials").iterdir()) if (run / "trials").is_dir() else []
        ):
            if not trial.is_dir():
                continue
            manifest_path = trial / "execution-manifest.json"
            if not manifest_path.exists():
                if not strict:
                    continue
                raise ValueError(f"trial without ownership manifest: {trial}")
            manifest = read(manifest_path)
            index = manifest.get("plan_index")
            if index is None:
                candidates = legacy_indices.get(manifest["task_id"], [])
                if len(candidates) != 1:
                    raise ValueError("legacy trial has ambiguous model/task identity")
                index = candidates[0]
            repeat = manifest.get("repeat_index")
            if (
                type(index) is not int
                or not 0 <= index < len(tasks)
                or type(repeat) is not int
                or not 0 <= repeat < tasks[index].repeats
                or manifest.get("trial_id") != trial.name
                or manifest["task_id"] != tasks[index].task_id
                or (
                    manifest.get("identity") is not None
                    and manifest["identity"] != tasks[index].identity
                )
            ):
                raise ValueError(
                    f"foreign task/repeat/trial in recovery source: {trial}"
                )
            execution = _read_optional(trial / "execution-result.json", strict=strict)
            native = _read_optional(trial / "result.json", strict=strict)
            export = _read_optional(trial / "postprocess-result.json")
            run_error = _read_optional(
                trial / "execution-run-error.json", strict=strict
            )
            failure = (execution or {}).get("exception_info") or (native or {}).get(
                "exception_info"
            )
            if not failure and run_error:
                # Older workers recorded outer exceptions only in this file,
                # without a Harbor result or structured execution failure.
                failure = {"exception_type": run_error.get("type")}
            failure_type = (failure or {}).get("exception_type")
            needs_native_evidence = not (
                (export or {}).get("state") == "passed"
                or (execution or {}).get("state") == "completed"
                or (native and native.get("finished_at") and not native.get("exception_info"))
            )
            attempts.setdefault((index, repeat), []).append(
                {
                    "trial_id": trial.name,
                    "path": str(trial),
                    "created_at": manifest.get("created_at", ""),
                    "execution": execution,
                    "native": native,
                    "export": export,
                    "run_error": bool(run_error),
                    # Native completion/budget evidence survives outer errors
                    # and cancellation even without result.json/exception_info.
                    "budget": needs_native_evidence and budget_exhausted(trial, failure_type),
                    "model_completed": needs_native_evidence and model_completed(trial),
                    "archive_incomplete": archive_incomplete(failure_type),
                }
            )
    items, jobs, postprocess, verification, archives = [], [], [], [], []
    for index, task in enumerate(tasks):
        for repeat in range(task.repeats):
            if (index, repeat) not in scope:
                continue
            history = attempts.get((index, repeat), [])
            normal = [
                a
                for a in history
                if (a["execution"] and a["execution"].get("state") == "completed")
                or (
                    a["native"]
                    and a["native"].get("finished_at")
                    and not a["native"].get("exception_info")
                )
            ]
            accepted = [
                a
                for a in history
                if a["export"] and a["export"].get("state") == "passed"
            ]
            finished_models = [a for a in history if a["model_completed"]]
            budget = [a for a in history if a["budget"]]
            incomplete_archives = [a for a in history if a["archive_incomplete"]]
            chosen = max(
                accepted or normal or finished_models or budget or incomplete_archives or history,
                key=lambda a: (a["created_at"], a["trial_id"]),
                default=None,
            )
            if accepted:
                state = "accepted"
            elif normal:
                state = (
                    "export_pending"
                    if not chosen["export"]
                    or chosen["export"].get("state") == "cancelled"
                    else "acceptance_rejected"
                )
                if state == "export_pending":
                    postprocess.append(chosen["path"])
            elif finished_models:
                state = "verification_pending"
                verification.append(chosen["path"])
            elif budget:
                state = "budget_exhausted"
            elif incomplete_archives:
                state = "archive_pending"
                archives.append(chosen["path"])
            elif not history:
                state = "unstarted"
            elif any(
                a["run_error"]
                or (a["native"] and a["native"].get("exception_info"))
                or (a["execution"] and a["execution"].get("state") == "failed")
                for a in history
            ):
                state = "execution_error"
            else:
                state = "interrupted"
            if state in {"unstarted", "interrupted", "execution_error"}:
                jobs.append((index, repeat))
            items.append(
                {
                    "plan_index": index,
                    "task_id": task.task_id,
                    "identity": task.identity,
                    "repeat_index": repeat,
                    "state": state,
                    "path": chosen["path"] if chosen else None,
                    "retry_of": chosen["trial_id"]
                    if chosen
                    else task.manifest.get("retry_of"),
                }
            )
    return {
        "source_run": str(root),
        "source_runs": list(map(str, sources)),
        "source_manifest_sha256": hashlib.sha256(
            (root / "run-manifest.json").read_bytes()
        ).hexdigest(),
        "counts": dict(Counter(i["state"] for i in items)),
        "items": items,
        "jobs": jobs,
        "postprocess_pending": postprocess,
        "verification_pending": verification,
        "archive_pending": archives,
    }


def _behavior(plan):
    document = copy.deepcopy(plan.document())
    document.pop("output_dir")
    document.pop("scheduler")
    metadata = document.pop("metadata")
    options = metadata.get("run_options") or metadata.get("config", {}).get("run", {})
    document["routing"] = {"direct_workers": bool(options.get("direct_workers"))}
    if runtime := metadata.get("runtime"):
        document["input_behavior"] = {
            k: v
            for k, v in runtime.items()
            if k not in {"source", "sha256", "scheduler"}
        }
        if profile := document["input_behavior"].get("runtime_profile"):
            profile.get("gateway", {}).pop("drain_timeout_sec", None)
    for item in document["trials"]:
        item["trial"].pop("trials_dir", None)
        item["trial"].pop("trial_name", None)
        manifest = item["manifest"]
        for key in ("trial_id", "run_config_sha256", "config_sha256", "retry_of"):
            manifest.pop(key, None)
        candidates = [
            manifest.get("components"),
            item["trial"]["agent"]["kwargs"].get("runtime_config"),
        ]
        item["trial"]["agent"]["kwargs"].pop("trial_id", None)
        for value in candidates:
            if value:
                value.pop("scheduler", None)
                value["gateway"].pop("drain_timeout_sec", None)
    return _without_transport(document)


#: Where a model is reached and with which key is transport, not behavior:
#: a recovery may move the remaining work to another gateway or key.
TRANSPORT_KEYS = {"endpoint", "credential", "credential_env"}


def _without_transport(value):
    if isinstance(value, dict):
        return {
            k: _without_transport(v)
            for k, v in value.items()
            if k not in TRANSPORT_KEYS
        }
    if isinstance(value, list):
        return [_without_transport(v) for v in value]
    return value


def validate_behavior(current, original):
    if _behavior(current) != _behavior(original):
        raise ValueError(
            "recovery changes frozen task/model/agent/environment behavior"
        )
    preflight(current)


def _recovery_dir(root):
    return (
        root
        / "recoveries"
        / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8])
    )


def regrade_pending(root, plan, trials):
    """Verifier-only recovery of model-completed trials into a new recovery run.

    A trial that cannot be regraded stays pending; the reason is in result.json.
    """
    from life_arena.runtime.regrade import recover_verification

    destination = _recovery_dir(root)
    extension = load_extension(plan.extension)
    atomic_json(
        destination / "run-manifest.json",
        {
            **extension.run_metadata(plan),
            "execution_plan": plan.model_copy(update={"output_dir": str(destination)}).document(),
            "config_sha256": plan.sha256,
            "selected_jobs": [],
            "mode": "verifier_recovery",
            "created_at": now(),
        },
    )
    owner = process_identity()
    atomic_json(destination / "controller.json", owner)
    recovered, failures = [], []
    for source in trials:
        try:
            trial = recover_verification(source, destination)
        except Exception as error:
            failures.append(f"{source}: {type(error).__name__}: {error}")
            continue
        atomic_json(trial / "postprocess-result.json", extension.after_trial(trial))
        recovered.append({"source": str(source), "trial": str(trial)})
    # The same terminal records as execute(): later resumes and the dashboard read them.
    finished = now()
    atomic_json(
        destination / "result.json",
        {
            "mode": "verifier_recovery",
            "completed": not failures,
            "recovered": recovered,
            "failures": failures,
            "finished_at": finished,
        },
    )
    atomic_json(
        destination / "controller.json",
        {**owner, "state": "failed" if failures else "completed", "finished_at": finished},
    )
    return destination


def resume(root, *, current=None, original=None, dry_run=False, source_stopped=False):
    root = Path(root).resolve()
    original = original or frozen_plan(root)
    current = current or original
    with nullcontext() if dry_run else recovery_lock(root):
        for directory in run_dirs(root):
            ensure_stopped(directory, source_stopped=source_stopped)
        validate_behavior(current, original)
        work = ledger(root, original=original)
        extension = load_extension(current.extension)
        if work["verification_pending"] and not dry_run and extension.regrades_on_resume:
            regrade_pending(root, current, work["verification_pending"])
            work = ledger(root, original=original)
        # Evaluation leaves these trials pending, without calling the model again,
        # so one unrecoverable trial does not stop the rest of the run.
        if (work["verification_pending"] or work["archive_pending"]) and not dry_run \
                and not extension.regrades_on_resume:
            raise ValueError(
                "restore-records required: recover the verifier or archive outputs before retrying model work"
            )
        destination = _recovery_dir(root)
        plan = current.model_copy(update={"output_dir": str(destination)})
        work.update(
            mode="execution_recovery",
            output_dir=str(destination),
            concurrency=plan.scheduler.concurrency
            or plan.scheduler.workers * plan.scheduler.trials_per_worker,
        )
        if dry_run:
            return work
        atomic_json(root / "recovery-plans" / (destination.name + ".json"), work)
        retries = {
            (i["plan_index"], i["repeat_index"]): i["retry_of"] for i in work["items"]
        }
        # Offline exports do not occupy model execution slots or delay new work.
        with ProcessPoolExecutor(
            max_workers=plan.scheduler.export_concurrency,
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            pending = [
                pool.submit(extension.after_trial, d)
                for d in work["postprocess_pending"]
            ]
            outcome = (
                execute(plan, selected_jobs=work["jobs"], retry_sources=retries)
                if work["jobs"]
                else None
            )
            exports = []
            for directory, future in zip(
                work["postprocess_pending"], pending, strict=True
            ):
                value = future.result()
                atomic_json(Path(directory) / "postprocess-result.json", value)
                exports.append(value)
        runs = [Path(p) for p in work["source_runs"]] + (
            [destination] if outcome else []
        )
        publication = extension.publish(runs, root / "dataset")
        final = ledger(root, original=original)
        result = {
            "all_tasks_accepted": all(i["state"] == "accepted" for i in final["items"]),
            "tasks": final["counts"],
            "suspended": final["verification_pending"] + final["archive_pending"],
            "mode": "execution_recovery",
            "plan": str(root / "recovery-plans" / (destination.name + ".json")),
            "exports": exports,
            "execution": outcome,
            "dataset": publication,
            "completed": outcome is None or outcome["completed"],
        }
        atomic_json(root / "recovery-results" / (destination.name + ".json"), result)
        return result
