"""Harbor execution lifecycle for evaluation jobs."""

from __future__ import annotations
from life_arena.runtime.completion import archive_incomplete, model_completed

import asyncio
import json
import multiprocessing
import os
import signal
import socket
import tempfile
import threading
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from life_arena.runtime.budget import budget_exhausted
from life_arena.runtime.context import finish_agent_end, trial_scope, worker_scope
from life_arena.runtime.extensions import load_extension
from life_arena.runtime.metrics import measure_worker
from life_arena.runtime.plan import RunPlan, instantiate_trial_plan


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        with temporary.open("x") as output:
            output.write(canonical(value) + "\n")
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


async def run_worker(
    plan: RunPlan,
    indices: list[tuple[int, int]],
    worker_id: int,
    *,
    stop_requested=None,
    retry_sources=None,
    control=None,
    parent_alive=None,
) -> dict:
    from harbor.models.job.config import RetryConfig
    from harbor.trial.hooks import TrialEvent
    from harbor.trial.queue import TrialQueue

    settings = plan.scheduler
    settings = settings.model_copy(
        update={"trials_per_worker": settings.worker_slots(worker_id)}
    )
    output = Path(plan.output_dir)
    tasks = plan.trials
    plan_hash = plan.sha256
    extension = load_extension(plan.extension)
    pending = asyncio.Queue()
    for index, repeat in indices:
        pending.put_nowait((index, repeat))
    postprocess = asyncio.Queue(maxsize=2 * settings.export_concurrency)
    counts = {"attempts": 0, "passed": 0, "rejected": 0, "cancelled": 0}
    started_jobs = set()
    stopped = asyncio.Event()
    generators = []
    loop = asyncio.get_running_loop()
    phases = {}
    metrics_finished = asyncio.Event()
    metrics_task = asyncio.create_task(
        measure_worker(
            output / "workers" / f"{worker_id}-metrics.jsonl", phases, metrics_finished
        )
    )

    def cancel():
        if stopped.is_set():
            return  # A second signal must not interrupt Harbor cleanup.
        stopped.set()
        for task in generators:
            task.cancel()

    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, cancel)

    with (
        worker_scope(settings) as resources,
        ProcessPoolExecutor(
            max_workers=settings.export_concurrency,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor,
    ):
        held = set()

        async def hook(event):
            if event.event in (TrialEvent.END, TrialEvent.CANCEL):
                phases.pop(event.trial_name, None)
            else:
                phases[event.trial_name] = event.event.value
            if event.event == TrialEvent.START:
                await resources.prepare.acquire()
                held.add(event.trial_name)
            if event.event in (
                TrialEvent.AGENT_START,
                TrialEvent.END,
                TrialEvent.CANCEL,
            ):
                if event.trial_name in held:
                    held.remove(event.trial_name)
                    resources.prepare.release()
            value = {
                "event": event.event.value,
                "timestamp": event.timestamp.isoformat(),
                "trial_id": event.trial_name,
                "harbor_execution_id": str(event.trial_id),
            }
            path = (
                output
                / "trials"
                / event.trial_name
                / "events"
                / f"{event.event.value}.json"
            )
            await asyncio.to_thread(atomic_json, path, value)
            if event.event == TrialEvent.AGENT_END:
                # Outside Harbor agent deadline, before environment stop.
                await finish_agent_end()

        queue = TrialQueue(
            settings.trials_per_worker,
            RetryConfig(max_retries=0),
            hooks={event: [hook] for event in TrialEvent},
        )

        async def consume():
            while not stopped.is_set():
                try:
                    index, repeat = pending.get_nowait()
                except asyncio.QueueEmpty:
                    return
                task = tasks[index]
                previous = (retry_sources or {}).get(
                    (index, repeat),
                    (retry_sources or {}).get(
                        (task.task_id, repeat), task.manifest.get("retry_of")
                    ),
                )
                for attempt in range(settings.max_attempts):
                    trial_id = uuid.uuid4().hex
                    if stopped.is_set():
                        break
                    config = task.trial.model_copy(
                        deep=True,
                        update={
                            "trial_name": trial_id,
                            "trials_dir": output / "trials",
                        },
                    )
                    if "trial_id" in config.agent.kwargs:
                        config.agent.kwargs["trial_id"] = trial_id
                    manifest = {
                        **task.manifest,
                        "trial_id": trial_id,
                        "retry_of": previous,
                        "run_config_sha256": plan_hash,
                    }
                    attempt_plan = task.model_copy(
                        update={"trial": config, "manifest": manifest}
                    )
                    config, manifest = attempt_plan.trial, attempt_plan.manifest
                    if stopped.is_set() or (
                        stop_requested is not None and stop_requested.is_set()
                    ):
                        cancel()
                        break
                    directory = output / "trials" / trial_id
                    directory.mkdir(parents=True, exist_ok=False)
                    manifest.update(
                        worker_id=worker_id,
                        plan_index=index,
                        repeat_index=repeat,
                        attempt=attempt,
                        created_at=now(),
                    )
                    counts["attempts"] += 1
                    started_jobs.add((index, repeat))
                    admitted = False
                    outer_failure = None
                    try:
                        await asyncio.to_thread(
                            atomic_json, directory / "execution-manifest.json", manifest
                        )
                        await asyncio.to_thread(
                            extension.trial_created, attempt_plan, directory
                        )
                        if control is not None:
                            await control.acquire()
                            admitted = True
                        if control is not None:
                            from life_arena.runtime.inputs import bind_endpoint

                            endpoint = await asyncio.to_thread(
                                control.endpoint, task.model.api_model
                            )
                            if endpoint:
                                attempt_plan = bind_endpoint(attempt_plan, endpoint)
                        attempt_plan = extension.prepare_attempt(attempt_plan)
                        config, manifest = attempt_plan.trial, attempt_plan.manifest
                        await asyncio.to_thread(
                            atomic_json, directory / "execution-manifest.json", manifest
                        )
                        with trial_scope(directory):
                            async with asyncio.timeout(task.timeout_sec):
                                outcome = await queue.submit(config)
                    except asyncio.CancelledError:
                        counts["cancelled"] += 1
                        await asyncio.to_thread(
                            atomic_json,
                            directory / "execution-result.json",
                            {
                                "trial_id": trial_id,
                                "task_id": task.task_id,
                                "state": "cancelled",
                                "finished_at": now(),
                            },
                        )
                        raise
                    except Exception as error:
                        outer_failure = {
                            "exception_type": type(error).__name__,
                            "exception_message": str(error),
                            "exception_traceback": traceback.format_exc(),
                            "occurred_at": now(),
                        }
                        await asyncio.to_thread(
                            atomic_json,
                            directory / "execution-run-error.json",
                            {
                                "type": type(error).__name__,
                                "message": str(error),
                                "finished_at": now(),
                            },
                        )
                        outcome = None
                    finally:
                        if admitted:
                            control.release()
                    failure = (
                        outcome.exception_info.model_dump(mode="json")
                        if outcome is not None and outcome.exception_info
                        else outer_failure
                    )
                    await asyncio.to_thread(
                        atomic_json,
                        directory / "execution-result.json",
                        {
                            "trial_id": trial_id,
                            "task_id": task.task_id,
                            "identity": task.identity,
                            "state": "completed"
                            if outcome is not None and outcome.exception_info is None
                            else "failed",
                            "exception_info": failure,
                            "finished_at": now(),
                        },
                    )
                    await postprocess.put(str(directory))
                    # Explicit whole-trial retries are only for execution exceptions.
                    # A data/gate rejection is retained for investigation, not silently rerolled,
                    # and so is an attempt that ran out of its budget (runtime/budget.py).
                    # A parent deadline or queue/finalization exception can
                    # leave no Harbor outcome even after native completion.
                    # Native/archival evidence is authoritative independently
                    # of whether a TrialResult was returned.
                    failure_type = (failure or {}).get("exception_type")
                    if (
                        stopped.is_set()
                        or outcome is not None and outcome.exception_info is None
                        or archive_incomplete(failure_type)
                        or await asyncio.to_thread(model_completed, directory)
                        or await asyncio.to_thread(budget_exhausted, directory, failure_type)
                    ):
                        break
                    previous = trial_id
                pending.task_done()

        async def publish():
            while True:
                directory = await postprocess.get()
                if directory is None:
                    postprocess.task_done()
                    return
                try:
                    result = await loop.run_in_executor(
                        executor, extension.after_trial, directory
                    )
                    counts["passed" if result["state"] == "passed" else "rejected"] += 1
                    await asyncio.to_thread(
                        atomic_json, Path(directory) / "postprocess-result.json", result
                    )
                except Exception as error:
                    counts["rejected"] += 1
                    await asyncio.to_thread(
                        atomic_json,
                        Path(directory) / "postprocess-result.json",
                        {
                            "trial_id": Path(directory).name,
                            "state": "rejected",
                            "reason": f"postprocess worker failed: {type(error).__name__}",
                            "finished_at": now(),
                        },
                    )
                finally:
                    postprocess.task_done()

        async def watch_stop():
            while not stopped.is_set():
                if (stop_requested is not None and stop_requested.is_set()) or (
                    parent_alive is not None and not parent_alive()
                ):
                    cancel()
                    return
                await asyncio.sleep(0.1)

        monitor = (
            asyncio.create_task(watch_stop())
            if stop_requested is not None or parent_alive is not None
            else None
        )
        if stop_requested is not None and stop_requested.is_set():
            stopped.set()
        publishers = [
            asyncio.create_task(publish()) for _ in range(settings.export_concurrency)
        ]
        generators.extend(
            asyncio.create_task(consume()) for _ in range(settings.trials_per_worker)
        )
        errors = await asyncio.gather(*generators, return_exceptions=True)
        for _ in publishers:
            await postprocess.put(None)
        publication_results = await asyncio.gather(*publishers, return_exceptions=True)
        errors += publication_results
        if monitor is not None:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.remove_signal_handler(signum)
    metrics_finished.set()
    await metrics_task
    summary = {
        "worker_id": worker_id,
        "state": "cancelled" if stopped.is_set() else "completed",
        "counts": counts,
        "unstarted": len(indices) - len(started_jobs),
        "finished_at": now(),
        "errors": [
            f"{type(error).__name__}: {error}"
            for error in errors
            if isinstance(error, Exception)
        ],
    }
    await asyncio.to_thread(
        atomic_json, output / "workers" / f"{worker_id}.json", summary
    )
    return summary


def preflight(plan: RunPlan, *, live=False):
    extension = load_extension(plan.extension)
    extension.validate(plan, live=live)
    identities = set()
    for trial in plan.trials:
        key = (trial.task_id, trial.harness, trial.model.alias)
        if key in identities:
            raise ValueError(f"duplicate trial identity: {key}; use repeats instead")
        identities.add(key)
        with tempfile.TemporaryDirectory(prefix="life-plan-") as staging:
            agent, environment = instantiate_trial_plan(trial, Path(staging))
            if live and (validate := getattr(agent, "validate_live_start", None)):
                validate()
    return plan


def process_identity(pid=None):
    pid = pid or os.getpid()
    return {
        "pid": pid,
        "hostname": socket.gethostname(),
        "state": "running",
        "started_at": now(),
        "process_start_ticks": Path(f"/proc/{pid}/stat")
        .read_text()
        .rsplit(")", 1)[1]
        .split()[19],
    }


def _worker(
    document,
    indices,
    worker_id,
    *,
    stop_requested=None,
    retry_sources=None,
    control=None,
):
    plan = RunPlan.model_validate_json(document)
    receipt = Path(plan.output_dir) / "worker-processes" / f"{worker_id}.json"
    owner = process_identity()
    atomic_json(receipt, owner)
    parent = multiprocessing.parent_process()
    try:
        result = asyncio.run(
            run_worker(
                plan,
                indices,
                worker_id,
                stop_requested=stop_requested,
                retry_sources=retry_sources,
                control=control,
                parent_alive=parent.is_alive if parent is not None else None,
            )
        )
        if result["errors"]:
            raise SystemExit(1)
    finally:
        atomic_json(receipt, {**owner, "state": "stopped", "finished_at": now()})


def execute(plan: RunPlan, *, selected_jobs=None, retry_sources=None):
    preflight(plan, live=True)
    extension = load_extension(plan.extension)
    output = Path(plan.output_dir)
    context = multiprocessing.get_context("spawn")
    jobs = [
        (i, repeat)
        for i, task in enumerate(plan.trials)
        for repeat in range(task.repeats)
    ]
    if selected_jobs is not None:
        if len(set(selected_jobs)) != len(selected_jobs) or not set(
            selected_jobs
        ) <= set(jobs):
            raise ValueError("recovery jobs must be unique original task/repeat pairs")
        jobs = list(selected_jobs)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(
        output / "run-manifest.json",
        {
            **extension.run_metadata(plan),
            "execution_plan": plan.document(),
            "config_sha256": plan.sha256,
            "selected_jobs": jobs,
            "created_at": now(),
        },
    )
    active = sum(
        plan.scheduler.worker_slots(i) > 0 for i in range(plan.scheduler.workers)
    )
    workers = min(active, len(jobs))
    stop_requested = context.Event()
    control_stop = threading.Event()
    control_thread = None
    processes = []
    previous = {}

    def stop(signum, frame):
        stop_requested.set()

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous[signum] = signal.signal(signum, stop)
    owner = process_identity()
    atomic_json(output / "controller.json", owner)
    try:
        controls = extension.controls(plan)
        control = None
        if controls is not None:
            from life_arena.runtime.control import ExecutionControl

            control = ExecutionControl(
                context, output / "control.json", controls["capacity"]
            )
            atomic_json(output / "control.json", controls)

            def refresh_controls():
                while not control_stop.wait(2):
                    try:
                        state = extension.controls(plan)
                        if control_stop.is_set():
                            return
                        control.limit.value = state["capacity"]
                        atomic_json(output / "control.json", state)
                    except Exception as error:
                        atomic_json(
                            output / "control-error.json",
                            {
                                "type": type(error).__name__,
                                "message": str(error),
                                "at": now(),
                            },
                        )

            control_thread = threading.Thread(target=refresh_controls, daemon=True)
            control_thread.start()
        for worker in range(workers):
            if stop_requested.is_set():
                break
            process = context.Process(
                target=_worker,
                kwargs={
                    "stop_requested": stop_requested,
                    "retry_sources": retry_sources,
                    "control": control,
                },
                args=(canonical(plan.document()), jobs[worker::workers], worker),
                name=f"life-execution-{worker}",
            )
            process.start()
            processes.append(process)
            try:
                receipt = process_identity(process.pid)
            except FileNotFoundError:
                process.join()
                receipt = {
                    "pid": process.pid,
                    "hostname": socket.gethostname(),
                    "state": "stopped",
                }
            atomic_json(output / "worker-processes" / f"{worker}.json", receipt)
        for process in processes:
            process.join()
    except BaseException as error:
        stop_requested.set()
        for process in processes:
            process.join()
        atomic_json(
            output / "controller.json",
            {
                **owner,
                "state": "failed",
                "finished_at": now(),
                "reason": type(error).__name__,
            },
        )
        raise
    finally:
        control_stop.set()
        if control_thread is not None:
            control_thread.join(timeout=5)
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    reports = [
        json.loads(p.read_text()) for p in sorted((output / "workers").glob("*.json"))
    ]
    result = {
        "finished_at": now(),
        "worker_exit_codes": [p.exitcode for p in processes],
        "workers": reports,
        "completed": not stop_requested.is_set()
        and len(reports) == workers
        and len(processes) == workers
        and all(p.exitcode == 0 for p in processes)
        and all(r["state"] == "completed" for r in reports),
    }
    result["counts"] = {
        key: sum(r["counts"].get(key, 0) for r in reports)
        for key in ("attempts", "passed", "rejected", "cancelled")
    }
    result["all_attempts_accepted"] = (
        result["completed"]
        and result["counts"]["attempts"] > 0
        and result["counts"]["passed"] == result["counts"]["attempts"]
    )
    from life_arena.runtime.recovery import ledger

    audit = ledger(output, original=plan)
    selected = set(jobs)
    task_states = [
        item
        for item in audit["items"]
        if (item["plan_index"], item["repeat_index"]) in selected
    ]
    result["tasks"] = {
        state: sum(item["state"] == state for item in task_states)
        for state in {item["state"] for item in task_states}
    }
    result["all_tasks_accepted"] = (
        result["completed"]
        and bool(task_states)
        and all(item["state"] == "accepted" for item in task_states)
    )
    try:
        if (publication := extension.publish([output], output / "dataset")) is not None:
            result["dataset"] = publication
    except Exception as error:
        result["dataset"] = {
            "state": "failed",
            "reason": f"{type(error).__name__}: {error}",
        }
    result["finished_at"] = now()
    atomic_json(output / "result.json", result)
    atomic_json(
        output / "controller.json",
        {
            **owner,
            "state": "paused"
            if stop_requested.is_set()
            else "completed"
            if result["completed"]
            else "failed",
            "finished_at": now(),
        },
    )
    return result


def main(argv=None):
    import argparse

    from life_arena.core.config_io import read_mapping

    parser = argparse.ArgumentParser(
        description="Run a frozen common Harbor execution plan"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    plan = RunPlan.model_validate(read_mapping(args.config))
    if args.dry_run:
        preflight(plan)
        print(canonical({"validated": True, "plan": plan.document()}))
        return 0
    result = execute(plan)
    print(canonical(result))
    return (
        0
        if result["completed"]
        and result.get("all_tasks_accepted", result["all_attempts_accepted"])
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
