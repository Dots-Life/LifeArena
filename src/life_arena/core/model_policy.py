# HTTP request policy for model calls.
from __future__ import annotations
import copy
from life_arena.core.model_profile import ModelProfile


def apply_model_policy(body: dict, policy: dict) -> dict:
    model = ModelProfile.model_validate(policy["profile"])
    if (model.protocol == "openai_responses") != ("input" in body):
        raise ValueError(
            f"model {model.name} declares {model.protocol}; the outbound request does not match it"
        )
    if model.protocol == "openai_responses":
        return _apply_responses_policy(body, model, policy)
    if model.protocol == "anthropic_messages":
        return _apply_anthropic_policy(body, model, policy)
    result = {
        key: copy.deepcopy(value)
        for key, value in body.items()
        if key
        in {
            "model",
            "messages",
            "tools",
            "tool_choice",
            "max_tokens",
            "max_completion_tokens",
            "stream",
            "stream_options",
        }
    }
    parameters = model.request_parameters(policy.get("effort"))
    limit = policy["max_output_tokens"]
    limits = [
        result.pop(name)
        for name in ("max_tokens", "max_completion_tokens")
        if result.get(name) is not None
    ]
    requested = min(limits or [limit])
    if type(requested) is not int or requested <= 0:
        raise ValueError("model output token ceiling must be positive")
    result[model.output_token_parameter] = min(requested, limit)
    result.update(parameters)
    result["model"] = model.api_model
    return result


def _apply_responses_policy(body: dict, model: ModelProfile, policy: dict) -> dict:
    result = {
        key: copy.deepcopy(value)
        for key, value in body.items()
        if key in {"model", "input", "instructions", "tools", "tool_choice", "include", "stream"}
    }
    result["max_output_tokens"] = _output_ceiling(body, "max_output_tokens", policy)
    # 这条协议就是为了带回加密思考，不能靠适配器自己判断要不要它。
    include = list(result.get("include") or [])
    if "reasoning.encrypted_content" not in include:
        include.append("reasoning.encrypted_content")
    result["include"] = include
    result.update(model.request_parameters(policy.get("effort")))
    result["model"] = model.api_model
    return result


def _apply_anthropic_policy(body: dict, model: ModelProfile, policy: dict) -> dict:
    result = {
        key: copy.deepcopy(value)
        for key, value in body.items()
        if key in {"model", "messages", "system", "tools", "tool_choice", "stream"}
    }
    result["max_tokens"] = _output_ceiling(body, "max_tokens", policy)
    result.update(model.request_parameters(policy.get("effort")))
    result["model"] = model.api_model
    return result


def apply_native_model_policy(body: dict, policy: dict) -> dict:
    """原样转发时用：只改模型名、输出上限和 effort，其余字段保持 harness 发来的样子。

    harness 自己说这个协议，它发的每个字段上游都认；签名思考、缓存标记这类字段
    一旦被筛掉，下一轮就续不上。
    """
    model = ModelProfile.model_validate(policy["profile"])
    ceiling = "max_output_tokens" if model.protocol == "openai_responses" else "max_tokens"
    result = copy.deepcopy(body)
    result[ceiling] = _output_ceiling(body, ceiling, policy)
    # 和翻译路一样，配置里写到的字段整个替换 harness 发的同名字段；
    # codex 要思考摘要就在配置的 reasoning 里写上 summary。
    result.update(model.request_parameters(policy.get("effort")))
    result["model"] = model.api_model
    return result


def _output_ceiling(body: dict, key: str, policy: dict) -> int:
    limit = policy["max_output_tokens"]
    requested = body[key] if body.get(key) is not None else limit
    if type(requested) is not int or requested <= 0:
        raise ValueError("model output token ceiling must be positive")
    return min(requested, limit)
