"""Resource observations from the actual execution worker."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import resource
import time
from pathlib import Path


def process_metrics() -> dict:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result = {
        "pid": os.getpid(),
        "cpu_sec": usage.ru_utime + usage.ru_stime,
        "max_rss_bytes": int(
            usage.ru_maxrss * (1 if platform.system() == "Darwin" else 1024)
        ),
    }
    try:
        result["rss_bytes"] = int(
            Path("/proc/self/statm").read_text().split()[1]
        ) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        pass
    for key, candidates in {
        "cgroup_memory_bytes": (
            "/sys/fs/cgroup/memory.current",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
        "cgroup_memory_limit_bytes": (
            "/sys/fs/cgroup/memory.max",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        ),
    }.items():
        for name in candidates:
            try:
                value = Path(name).read_text().strip()
                result[key] = int(value) if value != "max" else None
                break
            except (OSError, ValueError):
                continue
    return result


async def measure_worker(
    path: Path, phases: dict[str, str], finished: asyncio.Event, interval: float = 2.0
) -> None:
    """Measure this exact event loop; file I/O runs in a thread, one writer per file."""

    def append(record):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    while not finished.is_set():
        deadline = asyncio.get_running_loop().time() + interval
        try:
            await asyncio.wait_for(finished.wait(), timeout=interval)
            return
        except TimeoutError:
            pass
        lag = max(0.0, asyncio.get_running_loop().time() - deadline)
        phase_counts = {
            phase: list(phases.values()).count(phase) for phase in set(phases.values())
        }
        metrics = await asyncio.to_thread(process_metrics)
        await asyncio.to_thread(
            append,
            {
                "timestamp": time.time(),
                "event_loop_lag_sec": lag,
                "harbor_phases": phase_counts,
                **metrics,
            },
        )
