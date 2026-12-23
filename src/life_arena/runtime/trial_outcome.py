"""一次跑完的 trial 落在哪一类、原因是什么，以及一道题取哪次尝试。

- success       交付
- fail-model    模型原因没交付，不重跑；榜单里对方交付了就判它输
- fail-infra    被 infra 打断，要重跑；榜单先不计这道题，重跑出结果后补
- fail-unknown  规则认不出原因，要人看；榜单先不计，出榜时列出来，认出后补进这里的规则
- fail-platform 撞上平台限制（模型网关的请求体上限），换一次尝试多半能绕过；一道题最后一次还是它，算重试用完、有了结论，
                不再续跑；榜单不计、不判负

被 infra 打断或原因认不出的 trial，即使验收打了分也不算：打的是半截产物。
一道题取最早一次 success 或 fail-model 的 trial（首跑、续跑、补测都算，不挑最好的）；
一次都没有的：最后一次是 fail-platform 就算 fail-platform；否则有 fail-unknown 算 fail-unknown，再否则算 fail-infra，原因取最后一次的。

状态、原因标识和判定规则只在这里维护。榜单侧（评测看板、出榜脚本）按原因标识配显示文案，不另抄一份规则。
预算用完的名单在 ``runtime/budget.py``，这里经 ``budget_reason`` 取。
由调用方提供的 judge 判断作品是否满足交付要求。
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Callable, NamedTuple, Protocol

from life_arena.runtime.budget import budget_reason

COUNTED = ("success", "fail-model")
SETTLED = COUNTED + ("fail-platform",)  # 有了结论、不再续跑的

# 调用模型出错时按报错文字归类，从上往下先匹配先算。
# relay 把上游的 400、429 包成 502 报出来，所以 400、限流要排在 5xx 前面。
API_RULES = (
    ("fail-model", "output_tokens", r"output token maximum"),
    ("fail-infra", "request_too_large", r"\b413\b|length limit exceeded|[Tt]oo [Ll]arge"),
    # Some providers report oversized requests as HTTP 400.
    ("fail-platform", "gateway_body_limit", r"Error when parsing request"),
    ("fail-infra", "rate_limited", r"\b429\b|RateLimitError|[Rr]ate limit|no_available_credential|No usable API key"),
    ("fail-infra", "connection_lost", r"timed out|Connection refused|peer closed|stream disconnected|stream closed|"
                                      r"APIConnectionError|ECONNRESET"),
    ("fail-unknown", "upstream_rejected", r"BadRequest|Bad Request|\b400\b|云厂商请求参数错误"),
    ("fail-infra", "server_error", r"\b50[0-9]\b|InternalServerError|Server error|Bad Gateway|Service Unavailable"),
)
# harbor 认出是调用模型出错、但 agent 日志没写出报错原文时，按异常类型兜底。
# 不拿 exception_message 去匹配：里面是整条启动命令和截断的 agent 输出，会误中。
API_EXC = {"ApiUsageLimitError": ("fail-infra", "rate_limited"), "ApiRateLimitError": ("fail-infra", "rate_limited"),
           "NetworkConnectionError": ("fail-infra", "connection_lost"),
           "UnknownApiError": ("fail-unknown", "api_error_unlogged")}


class Outcome(NamedTuple):
    """``reason`` 是原因标识（success 为空串）；``detail`` 是要原样显示的那段文字，只有几个标识带它。"""

    status: str
    reason: str = ""
    detail: str = ""


class Verdict(Protocol):
    keep: bool
    reason: str


Judge = Callable[[Path, str], Verdict]


def _read(p: Path, tail: int = 0) -> str:
    try:
        with open(p, "rb") as f:
            if tail:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - tail))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def _last_json(text: str, kind: str = "") -> dict:
    """最后一条 JSON 事件；给了 kind 就取最后一条这种 type 的。"""
    last = {}
    for line in text.splitlines():
        try:
            x = json.loads(line)
        except ValueError:
            continue  # codex 偶尔混进非 JSON 的报错行
        if isinstance(x, dict) and (not kind or x.get("type") == kind):
            last = x
    return last


def _api(msg: str) -> Outcome:
    for status, reason, pat in API_RULES:
        if re.search(pat, msg):
            return Outcome(status, reason)
    return Outcome("fail-unknown", "api_error", re.sub(r"\s+", " ", msg)[:80])


def one_frame(video: Path) -> bool:
    """Check whether the default video stream contains just one frame."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                          "stream=nb_frames,duration:stream_disposition=default", "-of", "json", str(video)],
                         capture_output=True, text=True).stdout
    streams = json.loads(out or "{}").get("streams") or []
    if not streams:
        return False
    s = next((x for x in streams if (x.get("disposition") or {}).get("default")), streams[0])
    return s.get("nb_frames") == "1" or float(s.get("duration") or 1) < 0.1


def ended(d: Path) -> bool:
    return (d / "events/end.json").exists()


def classify(d: Path, judge: Judge) -> Outcome:
    """一次已结束 trial 的结论。"""
    m = json.loads(_read(d / "execution-manifest.json"))
    exc = (json.loads(_read(d / "result.json") or "{}").get("exception_info") or {})
    etype, emsg = exc.get("exception_type") or "", exc.get("exception_message") or ""
    etext = _read(d / "exception.txt") + emsg
    if "(exit 137)" in etext:
        return Outcome("fail-infra", "oom_killed")
    if etype == "CancelledError":
        return Outcome("fail-infra", "cancelled")
    if etype == "SandboxReadyTimeoutException":
        return Outcome("fail-infra", "sandbox_not_started")
    # A sandbox quota failure before the agent starts is an infrastructure failure.
    if etype == "SandboxApiException" and "Create sandbox failed" in etext:
        return Outcome("fail-infra", "sandbox_not_created")
    # A missing sandbox during execution can also prevent the verifier from running.
    if etype == "SandboxApiException" and "404" in etext:
        return Outcome("fail-infra", "sandbox_deleted_mid_run")

    agent, finished = "", False  # agent 自己停下的原因标识；agent 有没有正常写完结果
    if (d / "agent/claude-code.txt").exists():
        # 取结果行，不取最后一行：结果行后面还可能跟着后台任务收尾的 system 事件
        last = _last_json(_read(d / "agent/claude-code.txt", tail=400000), "result")
        if last.get("terminal_reason") == "api_error":
            return _api(str(last.get("result")))
        finished = bool(last)
    elif (d / "agent/codex.txt").exists():
        text = _read(d / "agent/codex.txt", tail=400000)
        last = _last_json(text)
        if last.get("type") == "turn.failed":
            return _api(str((last.get("error") or {}).get("message")))
        if "(exit 143)" in etext and re.search(r"\bkill\b|pkill|killall", "\n".join(text.splitlines()[-5:]), re.I):
            agent = "agent_killed_itself"  # 刚说要 kill 就收到 SIGTERM：codex 命令行带着整段题面，pkill -f 会误杀它自己
        finished = last.get("type") == "turn.completed"
    if not finished and etype in API_EXC:
        return Outcome(*API_EXC[etype])
    agent = agent or budget_reason(d, etype) or ""

    if (d / "verifier/reward.json").exists():
        v = judge(d, m["domain"])
        if v.keep and m["domain"] in ("video_edit", "animation") and one_frame(d / "artifacts/output/final.mp4"):
            return Outcome("fail-model", "single_frame_video")  # 用户 10-12 定：按播放器打开看到的算
        if v.keep:
            return Outcome("success")
        if agent:
            return Outcome("fail-model", agent)
        if finished:
            return Outcome("fail-model", "not_delivered", v.reason)
    elif agent:
        return Outcome("fail-model", agent)
    return Outcome("fail-unknown", "agent_exited_early", etype)


def pick(items: list[tuple[str, Path]], judge: Judge) -> tuple[Outcome, Path] | None:
    """一道题的（结论，trial 目录）。items 是 [(created_at, trial 目录)]，没结束的不看。"""
    last = unknown = None
    for _, d in sorted(items, key=lambda x: x[0]):
        if not ended(d):
            continue
        outcome = classify(d, judge)
        if outcome.status in COUNTED:
            return outcome, d
        last = (outcome, d)
        if outcome.status == "fail-unknown":
            unknown = last
    if last and last[0].status == "fail-platform":
        return last
    return unknown or last
