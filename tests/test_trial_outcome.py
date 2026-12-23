"""每一类失败都落到它该在的状态和原因标识上；一道题按规则取它的那次尝试。"""

import json
from types import SimpleNamespace

import pytest

from life_arena.runtime import trial_outcome
from life_arena.runtime.trial_outcome import Outcome


def _trial(root, name="t", *, domain="interior_3d", etype=None, emsg="", exception_txt="",
           cc=None, codex=None, reward=False, ended=True):
    d = root / name
    (d / "agent").mkdir(parents=True)
    (d / "execution-manifest.json").write_text(json.dumps({"domain": domain}))
    info = {"exception_type": etype, "exception_message": emsg} if etype else None
    (d / "result.json").write_text(json.dumps({"exception_info": info}))
    if exception_txt:
        (d / "exception.txt").write_text(exception_txt)
    if cc is not None:
        (d / "agent/claude-code.txt").write_text("\n".join(json.dumps(e) for e in cc) + "\n")
    if codex is not None:
        (d / "agent/codex.txt").write_text("\n".join(codex) + "\n")
    if reward:
        (d / "verifier").mkdir()
        (d / "verifier/reward.json").write_text("{}")
    if ended:
        (d / "events").mkdir()
        (d / "events/end.json").write_text("{}")
    return d


def _judge(keep, reason=""):
    return lambda d, domain: SimpleNamespace(keep=keep, reason=reason)


def _cc_result(**fields):
    return [{"type": "assistant"}, {"type": "result", **fields}]


@pytest.mark.parametrize("kwargs,expected", [
    (dict(exception_txt="Command failed (exit 137)"), Outcome("fail-infra", "oom_killed")),
    (dict(etype="CancelledError"), Outcome("fail-infra", "cancelled")),
    (dict(etype="SandboxReadyTimeoutException"), Outcome("fail-infra", "sandbox_not_started")),
    # 建沙箱就失败的，哪怕平台回的也是 404，也不是「跑一半被删掉」
    (dict(etype="SandboxApiException", exception_txt="Create sandbox failed: 404 template not found"),
     Outcome("fail-infra", "sandbox_not_created")),
    (dict(etype="SandboxApiException", emsg="GET /files/download -> 404"), Outcome("fail-infra", "sandbox_deleted_mid_run")),
])
def test_infra_shapes_win_before_anything_else(tmp_path, kwargs, expected):
    d = _trial(tmp_path, reward=True, **kwargs)
    assert trial_outcome.classify(d, _judge(True)) == expected


@pytest.mark.parametrize("message,expected", [
    ("API Error: Claude's response exceeded the 16384 output token maximum.", Outcome("fail-model", "output_tokens")),
    ("API Error: 502 Error when parsing request", Outcome("fail-platform", "gateway_body_limit")),
    ("API Error: 502 upstream 429 Too Many Requests", Outcome("fail-infra", "rate_limited")),
    ("API Error: 413 Payload Too Large", Outcome("fail-infra", "request_too_large")),
    ("API Error: Server error mid-response.", Outcome("fail-infra", "server_error")),
    ("API Error: something\n  new", Outcome("fail-unknown", "api_error", "API Error: something new")),
])
def test_claude_code_api_errors_are_sorted_by_their_text(tmp_path, message, expected):
    d = _trial(tmp_path, etype="NonZeroAgentExitCodeError",
               cc=_cc_result(terminal_reason="api_error", result=message))
    assert trial_outcome.classify(d, _judge(True)) == expected


def test_codex_turn_failure_uses_the_same_rules(tmp_path):
    d = _trial(tmp_path, codex=[json.dumps({"type": "turn.failed", "error": {"message": "stream disconnected"}})])
    assert trial_outcome.classify(d, _judge(True)) == Outcome("fail-infra", "connection_lost")


def test_codex_that_killed_itself_is_the_model_s_result(tmp_path):
    d = _trial(tmp_path, etype="NonZeroAgentExitCodeError", exception_txt="Command failed (exit 143)",
               codex=[json.dumps({"type": "item.completed"}), "pkill -f blender"])
    assert trial_outcome.classify(d, _judge(False)) == Outcome("fail-model", "agent_killed_itself")


def test_api_exception_type_is_only_a_fallback_for_unfinished_agents(tmp_path):
    unfinished = _trial(tmp_path, "a", etype="UnknownApiError", cc=[{"type": "assistant"}])
    assert trial_outcome.classify(unfinished, _judge(True)) == Outcome("fail-unknown", "api_error_unlogged")
    finished = _trial(tmp_path, "b", etype="UnknownApiError", cc=_cc_result(terminal_reason="completed"), reward=True)
    assert trial_outcome.classify(finished, _judge(True)) == Outcome("success")


def test_budget_reason_comes_from_the_budget_list(tmp_path):
    d = _trial(tmp_path, etype="AgentTimeoutError")
    assert trial_outcome.classify(d, _judge(True)) == Outcome("fail-model", "timeout")


def test_verifier_verdict_decides_between_success_and_model_failure(tmp_path):
    kept = _trial(tmp_path, "a", cc=_cc_result(terminal_reason="completed"), reward=True)
    assert trial_outcome.classify(kept, _judge(True)) == Outcome("success")
    rejected = _trial(tmp_path, "b", cc=_cc_result(terminal_reason="completed"), reward=True)
    assert trial_outcome.classify(rejected, _judge(False, "missing glb")) == Outcome("fail-model", "not_delivered", "missing glb")


@pytest.mark.parametrize("domain", ["video_edit", "animation"])
def test_a_single_frame_video_is_not_a_delivery(tmp_path, monkeypatch, domain):
    monkeypatch.setattr(trial_outcome, "one_frame", lambda video: True)
    d = _trial(tmp_path, domain=domain, cc=_cc_result(terminal_reason="completed"), reward=True)
    assert trial_outcome.classify(d, _judge(True)) == Outcome("fail-model", "single_frame_video")


def test_an_agent_that_left_nothing_to_judge_is_unknown(tmp_path):
    d = _trial(tmp_path, etype="NonZeroAgentExitCodeError", cc=[{"type": "assistant"}])
    assert trial_outcome.classify(d, _judge(True)) == Outcome("fail-unknown", "agent_exited_early", "NonZeroAgentExitCodeError")


def test_pick_takes_the_earliest_counted_attempt(tmp_path):
    infra = _trial(tmp_path, "a", etype="CancelledError")
    model = _trial(tmp_path, "b", etype="AgentTimeoutError")
    later_success = _trial(tmp_path, "c", cc=_cc_result(terminal_reason="completed"), reward=True)
    running = _trial(tmp_path, "d", ended=False)
    items = [("4", running), ("3", later_success), ("1", infra), ("2", model)]
    assert trial_outcome.pick(items, _judge(True)) == (Outcome("fail-model", "timeout"), model)


def test_pick_without_a_counted_attempt(tmp_path):
    unknown = _trial(tmp_path, "a", etype="NonZeroAgentExitCodeError", cc=[{"type": "assistant"}])
    infra = _trial(tmp_path, "b", etype="CancelledError")
    platform = _trial(tmp_path, "c", etype="NonZeroAgentExitCodeError",
                      cc=_cc_result(terminal_reason="api_error", result="Error when parsing request"))
    judge = _judge(True)
    assert trial_outcome.pick([("1", unknown), ("2", infra)], judge)[1] == unknown
    assert trial_outcome.pick([("1", unknown), ("2", platform)], judge)[1] == platform
    assert trial_outcome.pick([("1", infra)], judge)[1] == infra
    assert trial_outcome.pick([], judge) is None
