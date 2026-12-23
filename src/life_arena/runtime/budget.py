"""一次尝试是不是用完预算停下的。用完预算是被测模型自己的结果，续跑和重试都不再重跑它。

时限、单轮输出、上下文用完
都算选手自己的结果，当成 infra 重跑，慢的选手会被一直重跑下去。另外认 Claude Code 自己报的
步数用完（``max_turns``）和上下文压缩失败（``blocking_limit``）：这两种 harbor 只记成
``NonZeroAgentExitCodeError``，要读 CC 的结果事件才分得出来。

原因名单只在这里维护。榜单侧（评测看板、出榜脚本）经 ``budget_reason`` 拿原因标识、
自己配显示文案，不另抄一份名单。
"""

from __future__ import annotations

from pathlib import Path

from life_arena.harness.cc_context import final_result_event, output_limit_event

#: 预算用完的原因 → 稳定标识。键是异常类名或 CC 的 terminal_reason，值给榜单侧取文案用。
BUDGET_EXCEPTIONS = {
    "AgentTimeoutError": "timeout",
    "OutputTokenExceededError": "output_tokens",
    "ContextWindowExceededError": "context_window",
}
CC_BUDGET_REASONS = {"max_turns": "max_turns", "blocking_limit": "blocking_limit"}


def budget_reason(trial_dir, exception_type: str | None) -> str | None:
    """用完预算的原因标识；不是用完预算（infra，或认不出）就返回 None。

    CC 自己报的停止原因排在异常类名前面：对真值没影响（两者都算用完预算），
    但榜单显示的原因以 CC 的自述为准。
    """
    event = final_result_event(Path(trial_dir) / "agent" / "claude-code.txt")
    reason = (event or {}).get("terminal_reason")
    if reason == "api_error":  # CC 自己说死在模型调用上，是 infra
        return None
    if (exception_type in (None, "OutputTokenExceededError")
            and output_limit_event(Path(trial_dir) / "agent" / "claude-code.txt") is not None):
        return "output_tokens"
    return CC_BUDGET_REASONS.get(reason) or BUDGET_EXCEPTIONS.get(exception_type)


def budget_exhausted(trial_dir, exception_type: str | None) -> bool:
    return budget_reason(trial_dir, exception_type) is not None
