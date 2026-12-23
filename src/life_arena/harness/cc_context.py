"""保留 CC 原生日志中的上下文压缩边界和响应归属，用于核对执行轨迹。"""
from __future__ import annotations

import json
from pathlib import Path

from harbor.models.trajectories.step import Step


def preserve_context(trajectory, session_dir: Path):
    if trajectory is None:
        return None
    files = sorted(session_dir.glob("*.jsonl")) + sorted(
        session_dir.rglob("subagents/*.jsonl"))
    boundaries, summaries, responses = [], set(), {}
    seen = set()
    for path in files:
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # Harbor reports malformed lines independently.
                uid = event.get("uuid")
                if uid and uid in seen:
                    continue
                if uid:
                    seen.add(uid)
                chain = str(event.get("agentId") or (
                    path.stem if event.get("isSidechain") or "subagents" in path.parts
                    else "root"))
                stamp = event.get("timestamp")
                message = event.get("message") or {}
                if (event.get("type") == "assistant" and message.get("id")
                        and message.get("model") != "<synthetic>"):
                    responses[message["id"]] = chain
                if event.get("isCompactSummary"):
                    summaries.add((stamp, bool(event.get("isSidechain"))))
                if event.get("subtype") == "compact_boundary":
                    boundaries.append({
                        "uuid": uid, "timestamp": stamp, "agent_id": chain,
                        "metadata": event.get("compactMetadata"),
                        "source_file": str(path.relative_to(session_dir)),
                    })
    for step in trajectory.steps:
        if (step.timestamp, bool((step.extra or {}).get("is_sidechain"))) in summaries:
            step.is_copied_context = True
            step.extra = {**(step.extra or {}), "is_compact_summary": True}
    # Markers remain explicit, even when a compact fails before its summary.
    for boundary in boundaries:
        trajectory.steps.append(Step(
            step_id=1, source="system", message="",
            timestamp=boundary["timestamp"],
            extra={"compact_boundary": boundary,
                   "is_sidechain": boundary["agent_id"] != "root"}))
    trajectory.steps.sort(key=lambda step: (
        step.timestamp or "", 0 if (step.extra or {}).get("compact_boundary") else 1))
    for index, step in enumerate(trajectory.steps, 1):
        step.step_id = index
    if trajectory.final_metrics:
        trajectory.final_metrics.total_steps = len(trajectory.steps)
    trajectory.extra = {**(trajectory.extra or {}), "cc_context": {
        "version": 1, "boundaries": boundaries, "response_agents": responses,
    }}
    return trajectory


class ClaudeCodeApiError(RuntimeError):
    """CC 自己说这一轮死在模型调用上（``terminal_reason == "api_error"``）。

    单独一个类，好让上层的统计和重试按**结构化字段**分流，而不是按上游正文
    里碰巧出现的那句话。
    """


def final_result_event(log_path: Path) -> dict | None:
    """从 CC 的 stream-json 输出里取最后一个 ``type=result`` 事件。

    只读尾部。拿不到就返回 None——**「读不出来」不等于「这一轮没出错」**，
    调用方必须把 None 当成「不知道」，不能当成「正常」。
    """
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as handle:
            handle.seek(max(0, size - 256 * 1024))
            tail = handle.read().decode("utf-8", "replace")
    except OSError:
        return None
    marker = tail.rfind('"type":"result"')
    if marker == -1:
        return None
    end = tail.find("\n", marker)
    end = len(tail) if end == -1 else end
    start = tail.rfind("{", 0, marker)
    while start != -1:
        try:
            event = json.loads(tail[start:end])
        except ValueError:
            start = tail.rfind("{", 0, start)
            continue
        return event if isinstance(event, dict) else None
    return None


def output_limit_event(log_path: Path) -> dict | None:
    """Last root model response hit max_tokens, even if CC reports success.

    A previous exhausted response followed by normal continuation is not a
    terminal exhaustion. Do not turn reasoning/signatures into answer text.
    """
    try:
        with log_path.open("rb") as handle:
            handle.seek(max(0, log_path.stat().st_size - 256 * 1024))
            lines = handle.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("type") != "assistant":
            continue
        if event.get("parent_tool_use_id"):
            continue
        message = event.get("message") or {}
        if message.get("model") == "<synthetic>":
            continue
        return event if message.get("stop_reason") == "max_tokens" else None
    return None
