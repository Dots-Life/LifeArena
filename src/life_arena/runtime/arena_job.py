"""A tiny, inspectable supervisor for long Bash work.

`nohup ... &` has backend-dependent semantics: an E2B command request can time
out while the detached process keeps running, leaving the entrant unable to
tell whether it was killed. This CLI keeps the action space as Bash while
making process identity, logs, completion and cancellation explicit.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(os.environ.get("ARENA_JOB_DIR", "/work/.arena-jobs"))


def _emit(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def _job_dir(job_id: str) -> Path:
    if not job_id or any(c not in "0123456789abcdef" for c in job_id):
        raise SystemExit("invalid job id")
    return ROOT / job_id


def _read(job_id: str) -> tuple[Path, dict]:
    directory = _job_dir(job_id)
    path = directory / "job.json"
    if not path.exists():
        raise SystemExit(f"unknown job {job_id}")
    return directory, json.loads(path.read_text(encoding="utf-8"))


def _state(job_id: str) -> dict:
    directory, meta = _read(job_id)
    result_path = directory / "result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        status = result["status"]
    else:
        try:
            os.kill(meta["pid"], 0)
            status, result = "running", {}
        except ProcessLookupError:
            status, result = "lost", {}
        except PermissionError:
            status, result = "running", {}
    def tail(path: Path, limit: int = 2000) -> str:
        if not path.exists():
            return ""
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - limit))
            return stream.read().decode("utf-8", "replace")

    stdout_path, stderr_path = directory / "stdout.log", directory / "stderr.log"
    return {
        **meta,
        **result,
        "status": status,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "stdout_bytes": stdout_path.stat().st_size if stdout_path.exists() else 0,
        "stderr_bytes": stderr_path.stat().st_size if stderr_path.exists() else 0,
        "stdout_tail": tail(stdout_path),
        "stderr_tail": tail(stderr_path),
    }


def start(command: list[str], name: str | None) -> int:
    if not command:
        raise SystemExit("arena-job start requires a command after --")
    ROOT.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    directory = ROOT / job_id
    directory.mkdir(mode=0o700)
    stdout = (directory / "stdout.log").open("ab", buffering=0)
    stderr = (directory / "stderr.log").open("ab", buffering=0)
    process = subprocess.Popen(
        [sys.executable, __file__, "_supervise", job_id, *command],
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=stderr,
        start_new_session=True,
        close_fds=True,
        env={**os.environ, "ARENA_JOB_DIR": str(ROOT)},
    )
    stdout.close()
    stderr.close()
    meta = {
        "job_id": job_id,
        "name": name,
        "pid": process.pid,
        "command": command,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    (directory / "job.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    _emit(_state(job_id))
    return 0


def supervise(job_id: str, command: list[str]) -> int:
    directory = _job_dir(job_id)
    started = time.monotonic()
    try:
        child = subprocess.Popen(command)
        return_code = child.wait()
        status = "completed" if return_code == 0 else "failed"
    except Exception as exc:  # noqa: BLE001 - persisted for the entrant
        return_code = 127
        status = "failed"
        print(
            f"arena-job could not start command: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
    result = {
        "status": status,
        "return_code": return_code,
        "elapsed_sec": round(time.monotonic() - started, 3),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    temporary = directory / "result.json.tmp"
    temporary.write_text(json.dumps(result), encoding="utf-8")
    os.replace(temporary, directory / "result.json")
    return return_code


def wait_for(job_id: str, timeout: float) -> int:
    deadline = time.monotonic() + max(0, timeout)
    while True:
        state = _state(job_id)
        if state["status"] != "running" or time.monotonic() >= deadline:
            _emit(state)
            return 0 if state["status"] in ("running", "completed") else 1
        time.sleep(0.25)


def cancel(job_id: str) -> int:
    directory, meta = _read(job_id)
    state = _state(job_id)
    if state["status"] == "running":
        try:
            os.killpg(meta["pid"], signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                os.kill(meta["pid"], 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            try:
                os.killpg(meta["pid"], signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        result = {
            "status": "cancelled",
            "return_code": -signal.SIGTERM,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        (directory / "result.json").write_text(json.dumps(result), encoding="utf-8")
    _emit(_state(job_id))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="arena-job")
    sub = parser.add_subparsers(dest="action", required=True)
    start_parser = sub.add_parser("start")
    start_parser.add_argument("--name")
    start_parser.add_argument("command", nargs=argparse.REMAINDER)
    for action in ("status", "cancel"):
        child = sub.add_parser(action)
        child.add_argument("job_id")
    waiter = sub.add_parser("wait")
    waiter.add_argument("job_id")
    waiter.add_argument("--timeout", type=float, default=60)
    supervisor = sub.add_parser("_supervise")
    supervisor.add_argument("job_id")
    supervisor.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.action == "start":
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        return start(command, args.name)
    if args.action == "_supervise":
        return supervise(args.job_id, args.command)
    if args.action == "status":
        _emit(_state(args.job_id))
        return 0
    if args.action == "wait":
        return wait_for(args.job_id, args.timeout)
    return cancel(args.job_id)


if __name__ == "__main__":
    raise SystemExit(main())
