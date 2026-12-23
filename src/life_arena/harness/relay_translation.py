"""Adapt Claude Code Messages and Codex Responses to a chat-completions endpoint.

Keep tool definitions, arguments, reasoning settings and token accounting intact during conversion. Reject tools with no equivalent rather than silently dropping them. Native protocol routes bypass this conversion."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
# ``_dump`` 用 ``json`` 做自定义序列化；改写出站请求体的那段要的是朴素的
# loads/dumps，分开命名免得以后有人把两者混用。
import json as jsonlib
import os
from typing import Any

# litellm fetches a remote cost map at import time. The relay does not price
# requests, and on a restricted host that call costs a multi-second timeout
# before falling back to the bundled copy.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import httpx  # noqa: E402
import litellm  # noqa: E402

from life_arena.harness import budget, registry  # noqa: E402

# Route Anthropic Messages through the chat-completions adapter.
litellm.use_chat_completions_url_for_anthropic_messages = True

# Never let an unsupported parameter be discarded quietly; failure mode 1.
litellm.drop_params = False

ANTHROPIC_MESSAGES = "v1/messages"
OPENAI_RESPONSES = "v1/responses"

#: Opt into litellm's chat/completions lowering for the Responses API. The
#: prefix is upstream's documented switch and is stripped before the call.
_CHAT_COMPLETIONS_PREFIX = "openai/chat_completions/"

#: Params litellm refuses for an ``openai``-provider model it does not
#: recognise, and which we forward anyway; failure mode 3.
_ALLOWED_OPENAI_PARAMS = ("reasoning_effort",)

#: Keys the gateway accepts inside the Responses API's ``reasoning`` object.
#: It takes exactly one -- ``{"effort": "medium"}`` is served, and adding
#: ``summary`` is rejected outright with "invalid value: map, expected map with
#: a single key". litellm forwards the object untouched, so the whole thing
#: lands on the gateway as Codex wrote it; failure mode 4.
_REASONING_KEYS_THE_GATEWAY_TAKES = ("effort",)

#: Fields Codex puts in the Responses body for OpenAI's own telemetry rather
#: than for the model: installation id, session / thread / turn / window ids,
#: and a duplicate of the ``x-codex-turn-metadata`` header. The gateway answers
#: "Unsupported parameter(s): `client_metadata`" and refuses the request, which
#: is what actually killed battles e197b46dccb9 and 9cb691c22aad; failure mode 6.
_CLIENT_TELEMETRY_FIELDS = ("client_metadata",)

#: What the gateway allows a reply when the caller names no ceiling: measured at
#: exactly 2048 output tokens with ``finish_reason: "length"``. Codex names none
#: -- the Responses API does not require one, and Codex takes its per-model
#: ceiling from a static catalog with no entry for anything on this gateway
#: ("Model metadata for `X` not found. Defaulting to fallback metadata").
_GATEWAY_DEFAULT_OUTPUT_CEILING = 2048

#: What we send instead, and deliberately the reference harness's number rather
#: than a second one invented here: a cap that differs by harness makes a
#: cross-harness comparison meaningless, and ``Budget.max_output_tokens`` already
#: carries the reasoning for why 4096 was too small; failure mode 7.
_OUTPUT_CEILING = budget.Budget.max_output_tokens

# Built-in Responses tools without a chat-completions equivalent.
_UNTRANSLATABLE_TOOL_TYPES = frozenset({
    "local_shell", "computer_use_preview", "code_interpreter", "mcp",
})


def bare_model(model: str) -> str:
    return model.split("/", 1)[-1]


def _declared_tool_names(entry: Any) -> list[str]:
    """Names inside one ``additional_tools`` entry, flattening namespaces."""
    if not isinstance(entry, dict):
        return []
    if entry.get("type") == "namespace":
        names: list[str] = []
        for nested in entry.get("tools") or []:
            names.extend(_declared_tool_names(nested))
        return names
    name = entry.get("name")
    return [str(name)] if name else []


_log = logging.getLogger(__name__)

# Limit retries of truncated turns that did not produce a tool call.
_MAX_TRUNCATION_RETRIES = 2

#: 请求体 hash -> 已经为它转过几次 502。codex 重试时发的是**逐字相同**的请求，
#: 所以 hash 能把重试认出来。有界，免得长跑进程里无限长。
_TRUNCATION_RETRIES: dict[str, int] = {}
_TRUNCATION_MEMORY = 4096


def _final_response(body: bytes) -> dict[str, Any] | None:
    """取出翻译后 Responses 结果的最终 response 对象。

    非流式是整个对象；流式取最后一个 ``response.completed`` /
    ``response.incomplete`` / ``response.failed`` 事件里的 ``response``。

    ⚠️ **不要按事件类型判成败。** 真实样本里截断那一轮的事件类型写的是
    ``response.completed``，而 ``response.status`` 是 ``incomplete``——
    和 CC 的 ``subtype: "success"`` 配 ``terminal_reason: "api_error"``
    是同一类会说谎的字段。
    """
    text = body.decode("utf-8", "replace")
    if text.lstrip().startswith("{"):
        try:
            obj = json.loads(text)
        except ValueError:
            return None
        return obj if isinstance(obj, dict) else None
    last = None
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        try:
            event = json.loads(line[5:])
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") in (
                "response.completed", "response.incomplete", "response.failed"):
            last = event.get("response")
    return last if isinstance(last, dict) else None


def _is_action(item: Any) -> bool:
    """Recognize both function and custom tool calls."""
    return isinstance(item, dict) and str(item.get("type") or "").endswith("_call")


def _truncated_without_action(response: dict[str, Any], ceiling: int) -> bool:
    """Detect a turn cut off by the output ceiling without an actionable tool call."""
    output = response.get("output") or []
    if any(_is_action(o) for o in output):
        return False
    status = response.get("status")
    if status == "incomplete":
        reason = (response.get("incomplete_details") or {}).get("reason")
        return reason in (None, "", "max_output_tokens")
    if status:
        return False
    usage = response.get("usage") or {}
    spent = max(int(usage.get("output_tokens") or 0),
                int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0))
    return ceiling > 0 and spent >= ceiling


def _retry_if_truncated(body: bytes, payload: dict[str, Any],
                        ceiling: int) -> tuple[int, str, bytes] | None:
    """截断且没有工具调用时，回 502 让 codex 重试；次数用完就放行。

    返回 None 表示照常放行。
    """
    response = _final_response(body)
    if response is None or not _truncated_without_action(response, ceiling):
        return None
    key = hashlib.sha1(json.dumps(payload, sort_keys=True, default=str)
                       .encode("utf-8", "replace")).hexdigest()
    used = _TRUNCATION_RETRIES.get(key, 0)
    if used >= _MAX_TRUNCATION_RETRIES:
        _TRUNCATION_RETRIES.pop(key, None)
        _log.warning(
            "输出上限截断且没有工具调用，已重试 %s 次，放行让 codex 收这一轮 "
            "(model=%s, ceiling=%s)", used, payload.get("model"), ceiling)
        return None
    if len(_TRUNCATION_RETRIES) >= _TRUNCATION_MEMORY:
        _TRUNCATION_RETRIES.clear()
    _TRUNCATION_RETRIES[key] = used + 1
    _log.warning(
        "输出上限截断且没有工具调用，回 502 让 codex 重试 (%s/%s, model=%s, ceiling=%s)",
        used + 1, _MAX_TRUNCATION_RETRIES, payload.get("model"), ceiling)
    message = (f"model relay: reply truncated at the output ceiling ({ceiling} tokens) "
               f"with no tool call; retry {used + 1}/{_MAX_TRUNCATION_RETRIES}")
    return 502, "application/json", json.dumps({"error": {"message": message}}).encode()


def _reject_tools_the_lowering_cannot_see(request: dict[str, Any]) -> None:
    """Refuse when the tool surface is declared somewhere lowering cannot reach.

    Codex 0.149 sends no top-level ``tools`` array. The whole surface moves
    into ``input`` as an ``additional_tools`` developer item, namespaced, with
    the command runner expressed as a ``custom`` tool constrained by a lark
    grammar. No feature flag changes this -- ``code_mode`` and
    ``unified_exec`` are the only ones Codex accepts here, and disabling
    either or both leaves the surface identical.

    None of that survives lowering to chat/completions: the item is not a tool
    array, so litellm carries no tools at all and the gateway answers 200 with
    prose. Measured on a captured turn -- zero ``function_call`` events, the
    model replying that it cannot do the task. That is failure mode 1 in its
    purest form, and it is worse than the 400 it replaced, because a battle
    that produces nothing still looks like a battle.

    Refusing by name is the same choice as ``_reject_untranslatable_tools``:
    there is no honest half-translation here, so say what is missing.
    """
    declared: list[str] = []
    for item in request.get("input") or []:
        if isinstance(item, dict) and item.get("type") == "additional_tools":
            for entry in item.get("tools") or []:
                declared.extend(_declared_tool_names(entry))
    if declared:
        raise TranslationError(
            "the harness declares its tools inside `input` as `additional_tools` "
            f"({', '.join(sorted(set(declared)))}), which cannot be lowered to "
            "chat/completions -- the model would be handed no tools at all. This "
            "pairing is lowered instead of forwarded to /v1/responses, so it "
            "has no working path. Run the reference harness, or point the pairing "
            "at a gateway that serves /v1/responses for this model."
        )


def _reject_untranslatable_tools(request: dict[str, Any]) -> None:
    """Refuse a built-in tool we cannot lower, and say which one.

    Deliberately not dropped. ``local_shell`` is how Codex runs commands, so a
    request stripped of it leaves the agent with no way to touch the footage --
    it would spin to ``max_turns`` and file a trajectory full of nothing, which
    is failure mode 1 with extra steps. Deliberately not forwarded either: the
    gateway's own refusal is an "unknown variant" buried in a litellm exception,
    which says neither what happened nor what to do about it.

    Translating it properly means rewriting the model's ``function_call`` back
    into a ``local_shell_call`` item mid-stream, and Codex's
    ``local_shell_call_output`` back into a tool message. That is a real option
    and a bidirectional one; until someone needs it, saying so beats a
    half-translation that fails silently.
    """
    offenders = sorted({
        tool.get("type") for tool in request.get("tools") or []
        if isinstance(tool, dict) and tool.get("type") in _UNTRANSLATABLE_TOOL_TYPES
    })
    if offenders:
        raise TranslationError(
            f"the harness asked for the built-in {', '.join(offenders)} tool(s), which "
            "only the native Responses route can carry -- and this pairing is lowered "
            "instead of forwarded to /v1/responses, so they cannot be carried. "
            "Run the reference harness, or point the pairing at a gateway that serves "
            "/v1/responses for this model."
        )


def _drop_client_telemetry(request: dict[str, Any]) -> None:
    """Remove the CLI's own bookkeeping, which the gateway refuses outright.

    ``client_metadata`` identifies the Codex install and the current turn to
    OpenAI's backend. It cannot change the answer, and once the request is
    lowered to chat/completions there is nothing left that would read it -- but
    its mere presence makes the gateway refuse the request, so every translated
    Codex battle died on its first turn.

    Dropped rather than refused, unlike ``local_shell``: losing it costs the
    harness nothing it can observe. Dropped rather than forwarded for a second
    reason -- this is a third-party gateway, and the field carries an
    installation id and session ids that it has no business collecting.
    """
    for field in _CLIENT_TELEMETRY_FIELDS:
        request.pop(field, None)


def _ensure_output_ceiling(request: dict[str, Any]) -> None:
    """Apply the configured output ceiling to translated requests."""
    request.setdefault("max_output_tokens", _OUTPUT_CEILING)


def _drop_tool_flags_without_tools(request: dict[str, Any]) -> None:
    """Remove tool-shaped switches when the lowered request carries no tools.

    Codex 0.149 stops sending a top-level ``tools`` array and puts the tool
    namespace inside ``input`` as an ``additional_tools`` developer item -- but
    it still sends ``parallel_tool_calls`` and ``tool_choice`` alongside. The
    gateway checks the pair and answers 400: "``parallel_tool_calls`` is only
    allowed when ``tools`` are specified". Both switches only mean anything
    next to a tool list, so with no list they are noise that fails the call.
    """
    if request.get("tools"):
        return
    for field in ("parallel_tool_calls", "tool_choice"):
        request.pop(field, None)



def _drop_empty_text_items(request: dict[str, Any]) -> None:
    """Remove empty text segments and messages left with no content."""
    items = request.get("input")
    if not isinstance(items, list):
        return
    kept: list[Any] = []
    for item in items:
        if isinstance(item, dict) and item.get("type") == "message":
            content = item.get("content")
            if isinstance(content, list):
                parts = [
                    part for part in content
                    if not (isinstance(part, dict)
                            and part.get("type") in ("input_text", "output_text")
                            and not (part.get("text") or "").strip())
                ]
                if not parts:
                    continue
                item = {**item, "content": parts}
            elif isinstance(content, str) and not content.strip():
                continue
        kept.append(item)
    request["input"] = kept


def _narrow_reasoning(request: dict[str, Any]) -> None:
    """Keep the part of ``reasoning`` that changes the answer, drop the rest.

    ``summary`` asks the Responses API to render a prose summary of the model's
    reasoning. Once the request is lowered to chat/completions there is nothing
    to render it into, so it carries no meaning here -- while its mere presence
    fails the request. ``effort`` is kept because it does change the answer, and
    a harness that asked for medium effort should get medium effort.
    """
    reasoning = request.get("reasoning")
    if not isinstance(reasoning, dict):
        return
    kept = {
        key: value for key, value in reasoning.items()
        if key in _REASONING_KEYS_THE_GATEWAY_TAKES
    }
    if kept:
        request["reasoning"] = kept
    else:
        request.pop("reasoning")


def _request_kwargs(payload: dict[str, Any], client: Any | None) -> dict[str, Any]:
    """Everything from the CLI's payload that litellm takes as keyword args.

    ``allowed_openai_params`` is upstream's per-request escape hatch from the
    static capability map.  It is deliberately narrower than ``drop_params``:
    the param is forwarded to the gateway rather than discarded, so a model
    that does honour reasoning effort still gets it, and anything *not* on this
    list still fails loudly instead of vanishing.
    """
    request = {k: v for k, v in payload.items() if k not in ("model", "stream")}
    request.setdefault("allowed_openai_params", list(_ALLOWED_OPENAI_PARAMS))
    if client is not None:
        request["client"] = client
    return request


def speaks_natively(path: str, model: str) -> bool:
    """Whether ``model``'s provider owns the CLI's protocol.

    A native pairing is forwarded verbatim by the caller, preserving provider
    fields (Claude's signed ``reasoning_details``) an adapter would drop.

    The families live on the harness spec rather than here. The launch
    preflight has to answer the same question -- which endpoint will this
    pairing hit -- and two copies of "claude- is native on messages" would
    eventually disagree, with the relay translating a pairing the preflight had
    just cleared as native.

    Necessary, not sufficient: it answers "could any gateway serve this pairing
    natively", and the deployment in front of us may still not expose the
    endpoint. ``sandbox_model_bridge.gateway_exposes`` asks that second
    question against the live gateway, and the launch preflight asks it again
    before a battle pays for two sandboxes.

    """
    for spec in registry.HARNESSES.values():
        if spec.native_protocol == path:
            return spec.speaks_natively(model)
    return False


class TranslationError(RuntimeError):
    """The request could not be served through the translation path."""


async def translate_and_call(
    path: str,
    payload: dict[str, Any],
    *,
    api_base: str,
    api_key: str,
    timeout_sec: int,
    client: Any | None = None,
    upstream_protocol: str = "openai_chat",
) -> tuple[int, str, bytes]:
    """Serve one native-protocol request through a chat/completions gateway.

    ``upstream_protocol="openai_responses"`` sends Claude Code's request to the
    Responses API instead, so a GPT model's sealed reasoning rides back in the
    thinking block's signature. ``upstream_protocol="anthropic_messages"`` sends
    Codex's request to Claude, whose signed thinking rides back in the reasoning
    item's ``encrypted_content``. Either way ``client`` must be litellm's HTTP
    handler.

    Returns ``(status, content_type, body)`` so the caller can hand it back to
    the sandbox exactly like a forwarded upstream response.  ``client`` injects
    a transport for tests; production leaves it unset so litellm builds its own.
    """
    stream = bool(payload.get("stream"))
    try:
        if path in (ANTHROPIC_MESSAGES, OPENAI_RESPONSES):
            _midturn_system_policy(api_base)
        if path == ANTHROPIC_MESSAGES:
            return await _call_anthropic_messages(
                payload, api_base=api_base, api_key=api_key,
                timeout_sec=timeout_sec, stream=stream, client=client,
                upstream_protocol=upstream_protocol,
            )
        if path == OPENAI_RESPONSES and upstream_protocol == "openai_responses":
            raise TranslationError(
                "codex reaches a Responses upstream by forwarding, not translation")
        if path == OPENAI_RESPONSES:
            return await _call_responses(
                payload, api_base=api_base, api_key=api_key,
                timeout_sec=timeout_sec, stream=stream, client=client,
                upstream_protocol=upstream_protocol,
            )
    except TranslationError:
        raise
    except Exception as exc:  # noqa: BLE001 -- litellm raises a wide family
        raise TranslationError(f"{type(exc).__name__}: {exc}") from exc
    raise TranslationError(f"cannot translate {path!r}")


async def _collect_stream(result, timeout_sec: int) -> list[bytes]:
    """Collect SSE events, bounding the wait for each event to detect stalled streams."""
    chunks: list[bytes] = []
    iterator = result.__aiter__()
    while True:
        try:
            event = await asyncio.wait_for(
                iterator.__anext__(), timeout=timeout_sec
            )
        except StopAsyncIteration:
            break
        chunks.append(event if isinstance(event, bytes) else _sse(event))
    return chunks


def _midturn_system_policy(api_base: str, model: str = "") -> str:
    """One lossless policy for every endpoint; api_base keeps callers compatible.

    Gemini is the one exception: its ``contents`` only holds user and model
    turns, so a system turn after a tool result is refused with "Requests ending
    with a model turn are not supported".
    """
    policy = os.environ.get("LIFE_ARENA_MIDTURN_SYSTEM_POLICY", "preserve")
    if policy != "preserve":
        raise TranslationError(
            "LIFE_ARENA_MIDTURN_SYSTEM_POLICY only supports 'preserve': "
            "system messages must keep their original position and role. "
            "Unset this variable or set it to 'preserve'; incompatible endpoints "
            "must be fixed instead of rewriting the conversation."
        )
    return "inplace_user" if bare_model(model).startswith("gemini-") else "preserve"


def _reasoning_roundtrip_enabled(api_base: str) -> bool:
    from urllib.parse import urlparse
    default = '1' if (urlparse(api_base).hostname or '').lower() == 'api.deepseek.com' else '0'
    return os.environ.get(_REASONING_ROUNDTRIP, default) == '1'


def _retune_reasoning_effort(request: dict[str, Any]) -> None:
    """Send the effort word the deployment actually takes, or none at all.

    litellm derives ``reasoning_effort`` from the CLI's ``thinking`` budget,
    and the word it picks is Anthropic's vocabulary. A self-served deployment
    has its own: one of ours answers "Unexpected reasoning effort high.
    Supported types are xhigh (default), medium, and low" and refuses the
    request -- every turn, ten retries deep, with the sandbox recording only
    ``error: server_error``. ``LIFE_ARENA_REASONING_EFFORT`` names the word to
    send instead; setting it empty drops the request's ``thinking`` block so
    no effort is derived at all. Unset, nothing changes.
    """
    want = os.environ.get("LIFE_ARENA_REASONING_EFFORT")
    if want is None:
        return
    if want.strip().lower() == _EFFORT_THAT_SILENTLY_DISABLES_THINKING:
        raise TranslationError(
            f"LIFE_ARENA_REASONING_EFFORT={want!r} 会让端点静默关掉思考；"
            "如需省略此参数，请将环境变量设为空字符串")
    request.pop("thinking", None)
    request.pop("reasoning_effort", None)
    # The allowlist is what makes litellm forward a derived effort at all: with
    # ``reasoning_effort`` on it the lowering passes "high" through even when
    # the payload never asked for thinking, and a deployment that does not
    # know that word refuses every turn. Taking it off the list is what
    # actually stops the parameter; popping the key alone does not.
    allowed = [p for p in (request.get("allowed_openai_params") or [])
               if p != "reasoning_effort"]
    if want:
        request["reasoning_effort"] = want
        allowed.append("reasoning_effort")
    request["allowed_openai_params"] = allowed


def _declare_reasoning_effort_support(model: str) -> None:
    """Preserve the requested effort tier even when the model is absent from the LiteLLM capability map."""
    want = (os.environ.get("LIFE_ARENA_REASONING_EFFORT") or "").strip().lower()
    if not want:
        return
    _register_model_flags(model, {
        "supports_reasoning": True, f"supports_{want}_reasoning_effort": True,
    })


def _declare_midturn_system_support(model: str) -> None:
    """Keep a mid-conversation system message in place, as a system message.

    Upstream litellm rewrites a system turn after the leading block into a user
    turn ("Operator note") unless the target model is flagged
    ``supports_mid_conversation_system`` in its model map. The relay's policy
    is lossless preservation (see ``_midturn_system_policy``), and the
    deployments we route to are mostly not in that map, so the flag is
    registered here -- the map's own per-model switch, no patched litellm.
    """
    _register_model_flags(model, {"supports_mid_conversation_system": True})


def _register_model_flags(model: str, flags: dict[str, Any]) -> None:
    """Add capability flags to litellm's entry for ``openai/<model>``.

    ``register_model`` rebuilds an unmapped model's entry from defaults rather
    than merging into what an earlier registration wrote, so the current entry
    is carried over explicitly; otherwise registering one flag would erase the
    other. Idempotent.
    """
    import litellm
    key = f"openai/{bare_model(model)}"
    current = dict(litellm.model_cost.get(key) or {})
    if all(current.get(name) == value for name, value in flags.items()):
        return
    litellm.register_model({key: {
        **current, "litellm_provider": "openai", "mode": "chat", **flags,
    }})


#: 出站时把思考装进 ``reasoning_content``，而不是 litellm 自己的
#: ``thinking_blocks``。只对**自建端点**开，默认关——见 _ReasoningContentTransport。
_REASONING_ROUNDTRIP = "LIFE_ARENA_REASONING_ROUNDTRIP"

# An explicit none value disables thinking on some compatible endpoints. Omit it where necessary.
_EFFORT_THAT_SILENTLY_DISABLES_THINKING = "none"


def _thinking_blocks_to_reasoning_content(body: dict[str, Any]) -> None:
    """Convert visible thinking blocks to reasoning_content and remove the source blocks."""
    for message in body.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        blocks = message.pop("thinking_blocks", None)
        if not blocks:
            continue
        # Skip redacted blocks and cache metadata.
        text = "".join(
            str(b.get("thinking") or "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "thinking"
        )
        # 新版 LiteLLM 对 DeepSeek 已同时设置标准字段；保留已出站的标准内容。
        if not message.get('reasoning_content'):
            message["reasoning_content"] = text


class _ReasoningContentTransport(httpx.AsyncBaseTransport):
    """litellm 出站前改写请求体的唯一钩子。

    litellm 没有开关能让 anthropic→chat 的下沉写 ``reasoning_content``
    （``adapters/transformation.py`` 第 566-571 行只写 ``thinking_blocks``），
    而那一步在 litellm 内部，我们看不到也改不了它构造的 body。注入 client 是
    仓库既有的口子（见 ``_request_kwargs`` 和 test_relay_translation 的
    ``_client``），在它的 transport 上改是唯一能碰到最终字节的地方。

    第一版写成 ``AsyncHTTPHandler`` 的子类，litellm 直接报
    ``'_ReasoningContentTransport' object has no attribute 'chat'``——
    这条路上的 ``client`` 要的是 OpenAI SDK 客户端，不是 HTTP handler。

    **默认关**：对其他网关没有回归过，把一个它们没见过的字段塞过去
    可能换来 400。自建端点用 ``LIFE_ARENA_REASONING_ROUNDTRIP=1`` 打开。
    """

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner

    async def handle_async_request(
        self, request: httpx.Request,
    ) -> httpx.Response:
        body: Any = None
        if request.content:
            try:
                body = jsonlib.loads(request.content)
            except ValueError:
                body = None
        if isinstance(body, dict):
            # ``reasoning_effort`` 是 litellm 从 CLI 的 thinking 预算**推导**出来
            # 的，不在我们收到的 payload 里——只有这里能看到最终发出去的值。
            if str(body.get("reasoning_effort") or "").strip().lower() == \
                    _EFFORT_THAT_SILENTLY_DISABLES_THINKING:
                raise TranslationError(
                    "出站请求带着 reasoning_effort=none，端点会静默关掉思考；"
                    "置空 LIFE_ARENA_REASONING_EFFORT 把这个参数整个摘掉")
            before = jsonlib.dumps(body, sort_keys=True)
            _thinking_blocks_to_reasoning_content(body)
            after = jsonlib.dumps(body)
            if jsonlib.dumps(body, sort_keys=True) != before:
                # content-length 交给 httpx 按新 body 重算，别把旧的带过去。
                headers = [(k, v) for k, v in request.headers.raw
                           if k.lower() != b"content-length"]
                request = httpx.Request(
                    request.method, request.url, headers=headers,
                    content=after.encode(),
                    extensions=request.extensions,
                )
        return await self._inner.handle_async_request(request)


def _reasoning_roundtrip_client(api_base: str, api_key: str,
                                timeout_sec: int) -> Any:
    from openai import AsyncOpenAI

    return AsyncOpenAI(
        api_key=api_key, base_url=api_base,
        http_client=httpx.AsyncClient(
            transport=_ReasoningContentTransport(httpx.AsyncHTTPTransport()),
            timeout=timeout_sec,
        ),
    )


def _server_side_tools(request: dict[str, Any]) -> list[str]:
    """Anthropic 托管的工具，这条路载不动它们。

    判据是 **没有 ``input_schema``**，不是名字。一个普通 function tool 必须带
    schema，litellm 才能把它降成 chat/completions 的 ``functions`` 条目；
    Anthropic 的托管工具长这样——

        {"type": "web_search_20250305", "name": "web_search", "max_uses": 8}

    ——没有 schema，因为执行它的是 Anthropic 自己的后端。按机制判而不是按名字判，
    以后新增的托管工具（code_execution / computer / text_editor …）自动覆盖。
    """
    return [
        str(t.get("name") or t.get("type"))
        for t in request.get("tools") or []
        if isinstance(t, dict) and not t.get("input_schema")
    ]


# Explain an unavailable hosted tool to the agent so it can choose a local alternative.
_TOOL_UNAVAILABLE = (
    "This deployment cannot run {tools}: the evaluation harness reaches the model "
    "through an OpenAI-compatible gateway, and Anthropic's server-side tools have "
    "no form there. Nothing was searched or fetched. Continue without it."
)


def _refusal_response(tools: list[str], model: str, stream: bool
                      ) -> tuple[int, str, bytes]:
    """Return a tool refusal to the agent. A transport error would retry the same unsupported request."""
    text = _TOOL_UNAVAILABLE.format(tools=", ".join(tools))
    if not stream:
        return 200, "application/json", _dump({
            "id": "msg_relay_tool_unavailable", "type": "message",
            "role": "assistant", "model": model,
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        })
    events = [
        {"type": "message_start", "message": {
            "id": "msg_relay_tool_unavailable", "type": "message",
            "role": "assistant", "model": model, "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn",
                                            "stop_sequence": None},
         "usage": {"output_tokens": 0}},
        {"type": "message_stop"},
    ]
    return 200, "text/event-stream", b"".join(_sse(e) for e in events)


async def _call_anthropic_messages(
    payload: dict[str, Any],
    *,
    api_base: str,
    api_key: str,
    timeout_sec: int,
    stream: bool,
    client: Any | None = None,
    upstream_protocol: str = "openai_chat",
) -> tuple[int, str, bytes]:
    if client is None and _reasoning_roundtrip_enabled(api_base):
        client = _reasoning_roundtrip_client(api_base, api_key, timeout_sec)
    request = _request_kwargs(payload, client)
    if _midturn_system_policy(api_base, str(payload["model"])) == "inplace_user":
        request["messages"] = [dict(m, role="user") if m.get("role") == "system" else m
                               for m in request["messages"]]
    # Remove client metadata unsupported by strict chat-completions endpoints.
    request.pop("metadata", None)
    _declare_reasoning_effort_support(str(payload["model"]))
    if _midturn_system_policy(api_base, str(payload["model"])) == "preserve":
        _declare_midturn_system_support(str(payload["model"]))
    _retune_reasoning_effort(request)
    # Detect hosted tools before dropping orphaned tool flags. Hosted tools can make the original tool list appear nonempty.
    hosted = _server_side_tools(request)
    if hosted:
        usable = [t for t in request.get("tools") or []
                  if isinstance(t, dict) and t.get("input_schema")]
        if not usable:
            return _refusal_response(hosted, str(payload["model"]), stream)
        # 混着来的情况：留下能翻译的，把托管的摘掉，请求照常走。
        request["tools"] = usable
    _drop_tool_flags_without_tools(request)
    call = litellm.anthropic_messages
    if upstream_protocol == "openai_responses":
        # 直接调 litellm 的 Responses 适配器，不去翻上面那个全进程开关：同一个进程里
        # 别的模型还在走 chat/completions。
        from litellm.llms.anthropic.experimental_pass_through.responses_adapters.handler import (
            LiteLLMMessagesToResponsesAPIHandler)
        call = LiteLLMMessagesToResponsesAPIHandler.async_anthropic_messages_handler
    result = await call(
        model=f"openai/{bare_model(str(payload['model']))}",
        custom_llm_provider="openai",
        api_base=api_base,
        api_key=api_key,
        timeout=timeout_sec,
        stream=stream,
        **request,
    )
    if not stream:
        return 200, "application/json", _dump(result)

    # ``anthropic_sse_wrapper`` already frames each event; the CLI reads a
    # normal Anthropic SSE stream and cannot tell this was translated.
    # 事件间超时 + usage 回填,两个都要:前者防流中途卡死,后者让 CLI 的
    # 自动压缩能工作。分支那版只有前者,照搬会把回填整段删掉。
    chunks = await _collect_stream(result, timeout_sec)
    return 200, "text/event-stream", _backfill_usage(b"".join(chunks), request)


async def _call_responses(
    payload: dict[str, Any],
    *,
    api_base: str,
    api_key: str,
    timeout_sec: int,
    stream: bool,
    client: Any | None = None,
    upstream_protocol: str = "openai_chat",
) -> tuple[int, str, bytes]:
    request = _request_kwargs(payload, client)
    _drop_client_telemetry(request)
    _ensure_output_ceiling(request)
    _reject_tools_the_lowering_cannot_see(request)
    _drop_tool_flags_without_tools(request)
    _drop_empty_text_items(request)
    _narrow_reasoning(request)
    _reject_untranslatable_tools(request)
    model = f"{_CHAT_COMPLETIONS_PREFIX}{bare_model(str(payload['model']))}"
    if upstream_protocol == "anthropic_messages":
        # Claude 没有 Responses 接口，litellm 经 chat 中间形态翻成 Messages。
        model = f"anthropic/{bare_model(str(payload['model']))}"
    result = await litellm.aresponses(
        model=model,
        api_base=api_base,
        api_key=api_key,
        timeout=timeout_sec,
        stream=stream,
        **request,
    )
    ceiling = int(request.get("max_output_tokens") or 0)
    if not stream:
        body = _dump(result)
        return (_retry_if_truncated(body, payload, ceiling)
                or (200, "application/json", body))

    # Unlike the Anthropic wrapper, the Responses iterator yields typed events
    # rather than pre-framed bytes, so the SSE envelope is added here.
    chunks = await _collect_stream(result, timeout_sec)
    body = _backfill_usage_responses(b"".join(chunks), request)
    body = _complete_streamed_reasoning(body)
    if upstream_protocol == "anthropic_messages":
        body = _seal_streamed_reasoning(body)
    return (_retry_if_truncated(body, payload, ceiling)
            or (200, "text/event-stream", body))


_REASONING_DELTA = "response.reasoning_summary_text.delta"
_TERMINAL_RESPONSE_EVENTS = frozenset(
    {"response.completed", "response.incomplete", "response.failed"})


def _sse_data(block: bytes) -> dict[str, Any] | None:
    """取出一帧 SSE 里 ``data:`` 行的事件，解析不了就返回 None。"""
    for line in block.split(b"\n"):
        if line.startswith(b"data: "):
            try:
                event = json.loads(line[6:])
            except (ValueError, UnicodeDecodeError):
                return None
            return event if isinstance(event, dict) else None
    return None


def _reasoning_item_events(item_id: str, index: int,
                           deltas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 OpenAI Responses 流的顺序，把一条思考的全部事件排出来。"""
    text = "".join(str(delta.get("delta") or "") for delta in deltas)
    where = {"item_id": item_id, "output_index": index, "summary_index": 0}
    return [
        {"type": "response.output_item.added", "output_index": index,
         "item": {"id": item_id, "type": "reasoning", "status": "in_progress", "summary": []}},
        {"type": "response.reasoning_summary_part.added", **where,
         "part": {"type": "summary_text", "text": ""}},
        *({**delta, **where} for delta in deltas),
        {"type": "response.reasoning_summary_text.done", **where, "text": text},
        {"type": "response.reasoning_summary_part.done", **where,
         "part": {"type": "summary_text", "text": text}},
        {"type": "response.output_item.done", "output_index": index,
         "item": {"id": item_id, "type": "reasoning", "status": "completed",
                  "summary": [{"type": "summary_text", "text": text}]}},
    ]


def _complete_streamed_reasoning(stream: bytes) -> bytes:
    """把 litellm 只发了增量的思考补成一条完整的思考条目。

    PyPI 上的 litellm 1.104.0 把 chat/completions 的 ``reasoning_content`` 翻成
    Responses 流时，只发 ``reasoning_summary_text.delta``：这条思考没有
    ``output_item.added`` 和 ``output_item.done``，增量的 ``output_index`` 还和
    正文消息撞在一起。codex 只把 ``output_item.done`` 里的条目记进历史，于是
    思考既不显示，下一轮也带不回去。这里按 OpenAI 的事件顺序把思考补齐，放在
    其他条目前面（和 ``response.completed`` 快照里的顺序一致），其他条目的
    ``output_index`` 顺延。已经声明过的思考条目只把 null 的 ``summary`` 换成
    ``[]``，codex 解析不了 null。litellm 自己发全了的流原样返回。
    """
    blocks = [block for block in stream.split(b"\n\n") if block.strip()]
    events = [_sse_data(block) for block in blocks]
    announced = {
        event["item"].get("id") for event in events
        if event and event.get("type") == "response.output_item.added"
        and isinstance(event.get("item"), dict)
    }
    orphans: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        if (event and event.get("type") == _REASONING_DELTA
                and event.get("item_id") not in announced):
            orphans.setdefault(str(event.get("item_id")), []).append(event)
    null_summary = [
        event for event in events
        if event and event.get("type") == "response.output_item.added"
        and isinstance(event.get("item"), dict)
        and event["item"].get("type") == "reasoning"
        and not isinstance(event["item"].get("summary"), list)
    ]
    if not orphans and not null_summary:
        return stream

    for event in null_summary:
        event["item"]["summary"] = []
    reasoning = [
        _sse(e) for index, (item_id, deltas) in enumerate(orphans.items())
        for e in _reasoning_item_events(item_id, index, deltas)
    ]
    shift = len(orphans)
    out: list[bytes] = []
    for block, event in zip(blocks, events):
        if event is None:
            out.append(block + b"\n\n")
            continue
        if event.get("type") == _REASONING_DELTA and str(event.get("item_id")) in orphans:
            continue
        positioned = isinstance(event.get("output_index"), int)
        if reasoning and (positioned or event.get("type") in _TERMINAL_RESPONSE_EVENTS):
            out.extend(reasoning)
            reasoning = []
        if shift and positioned:
            out.append(_sse({**event, "output_index": event["output_index"] + shift}))
        elif any(event is fixed for fixed in null_summary):
            out.append(_sse(event))
        else:
            out.append(block + b"\n\n")
    out.extend(reasoning)
    return b"".join(out)


def _seal_streamed_reasoning(stream: bytes) -> bytes:
    """把 Claude 的签名思考补进流里那条思考条目。

    codex 只把 ``response.output_item.done`` 里的条目记进历史，下一轮原样发回。
    litellm 流式翻译发这条事件时只带思考的文字，签名只出现在最后的
    ``response.completed`` 快照里（两处条目 id 相同）。不补的话，下一轮 Claude
    收到的是没有签名的思考，前一轮的思考就断了。
    """
    lines = stream.split(b"\n")
    sealed: dict[str, str] = {}
    for line in lines:
        if line.startswith(b"data: ") and b"response.completed" in line:
            try:
                event = json.loads(line[6:])
            except (ValueError, UnicodeDecodeError):
                continue
            for item in (event.get("response") or {}).get("output") or []:
                if (isinstance(item, dict) and item.get("type") == "reasoning"
                        and item.get("encrypted_content")):
                    sealed[item.get("id")] = item["encrypted_content"]
    if not sealed:
        return stream
    for i, line in enumerate(lines):
        if not line.startswith(b"data: ") or b"response.output_item.done" not in line:
            continue
        try:
            event = json.loads(line[6:])
        except (ValueError, UnicodeDecodeError):
            continue
        item = event.get("item")
        if (isinstance(item, dict) and item.get("type") == "reasoning"
                and item.get("id") in sealed and not item.get("encrypted_content")):
            item["encrypted_content"] = sealed[item["id"]]
            lines[i] = b"data: " + json.dumps(event).encode()
    return b"\n".join(lines)


def _backfill_usage(stream: bytes, request: dict[str, Any]) -> bytes:
    """Fill missing token usage to keep the client context accounting consistent with the model response."""
    if b"message_start" not in stream:
        return stream
    # Prefer token counts returned by the upstream provider.
    in_tokens = out_tokens = 0
    final_usage = None
    for line in stream.split(b"\n"):
        if not line.startswith(b"data: "):
            continue
        try:
            event = json.loads(line[6:])
        except (ValueError, UnicodeDecodeError):
            continue
        usage = event.get("usage") or (event.get("message") or {}).get("usage")
        if not isinstance(usage, dict):
            continue
        if event.get("type") == "message_delta" and all(
                isinstance(usage.get(k), int) and usage[k] >= 0
                for k in ("input_tokens", "output_tokens")) and sum(
                    usage.get(k, 0) or 0 for k in ("input_tokens",
                    "cache_read_input_tokens", "cache_creation_input_tokens")) > 0:
            final_usage = usage
        for key, seen in (("input_tokens", in_tokens), ("output_tokens", out_tokens)):
            value = usage.get(key)
            if isinstance(value, int) and value > seen:
                if key == "input_tokens":
                    in_tokens = value
                else:
                    out_tokens = value

    # 上游确实没给输入侧时才自己数。litellm 对本网关上多数模型用的是兜底
    # tokenizer（qwen/kimi/minimax/glm/deepseek 对同一句话给出完全相同的数），
    # 所以这是近似值，只配当兜底——但比留 0 强得多：留 0 会让压缩永不触发。
    # 数不出来就返回 0 而不是编一个，错的量级和没有一样有害。
    if not in_tokens and final_usage is None:
        in_tokens = _count_input_tokens(request, "messages")
    if not (in_tokens or out_tokens) and final_usage is None:
        return stream

    lines = stream.split(b"\n")
    for i, line in enumerate(lines):
        if not line.startswith(b"data: ") or b"message_start" not in line:
            continue
        try:
            event = json.loads(line[6:])
        except (ValueError, UnicodeDecodeError):
            break
        usage = (event.get("message") or {}).get("usage")
        if not isinstance(usage, dict):
            break
        if in_tokens:
            usage["input_tokens"] = in_tokens
        if out_tokens:
            usage["output_tokens"] = out_tokens
        # 1.102.1 的最终 delta 已含真实计数；把缓存计数也同步到 start。
        # 全缓存命中时 input_tokens=0 是真值，不能用本地估算覆盖。
        if final_usage is not None:
            for key in ("input_tokens", "output_tokens",
                        "cache_read_input_tokens", "cache_creation_input_tokens"):
                usage[key] = final_usage.get(key, 0)
        lines[i] = b"data: " + json.dumps(event).encode()
        break
    return b"\n".join(lines)


def _count_input_tokens(request: dict[str, Any], key: str) -> int:
    """Estimate input usage from the translated request when the response omits it."""
    payload = request.get(key)
    if not isinstance(payload, list):
        return 0
    model = str(request.get("model") or "")
    try:
        if key == "messages":
            return int(litellm.token_counter(model=model, messages=payload))
        # Responses 的 ``input`` 不是 chat 的 messages 形状，先摊成文本再数。
        text = json.dumps(payload, ensure_ascii=False)
        return int(litellm.token_counter(model=model, text=text))
    except Exception:  # noqa: BLE001
        return 0


def _backfill_usage_responses(stream: bytes, request: dict[str, Any]) -> bytes:
    """Restore missing usage fields in Responses events for context accounting."""
    if b"usage" not in stream:
        return stream
    in_tokens = _count_input_tokens(request, "input")
    out_tokens = 0
    for line in stream.split(b"\n"):
        if not line.startswith(b"data: "):
            continue
        try:
            event = json.loads(line[6:])
        except (ValueError, UnicodeDecodeError):
            continue
        usage = (event.get("response") or {}).get("usage") or event.get("usage")
        if isinstance(usage, dict) and usage.get("output_tokens"):
            out_tokens = max(out_tokens, int(usage["output_tokens"]))
    if not (in_tokens or out_tokens):
        return stream

    lines = stream.split(b"\n")
    for i, line in enumerate(lines):
        if not line.startswith(b"data: ") or b"usage" not in line:
            continue
        try:
            event = json.loads(line[6:])
        except (ValueError, UnicodeDecodeError):
            continue
        usage = (event.get("response") or {}).get("usage") or event.get("usage")
        if not isinstance(usage, dict):
            continue
        if in_tokens and not usage.get("input_tokens"):
            usage["input_tokens"] = in_tokens
        if out_tokens and not usage.get("output_tokens"):
            usage["output_tokens"] = out_tokens
        lines[i] = b"data: " + json.dumps(event).encode()
    return b"\n".join(lines)


def _as_dict(value: Any) -> Any:
    """Normalise a litellm return value, which may be a model or a mapping."""
    if isinstance(value, dict):
        return value
    for method in ("model_dump", "dict"):
        if hasattr(value, method):
            return getattr(value, method)()
    return value


def _dump(value: Any) -> bytes:
    return json.dumps(_as_dict(value), default=str).encode()


def _sse(event: Any) -> bytes:
    """Frame one event as SSE with the ``event:`` line the CLIs expect."""
    body = _as_dict(event)
    name = body.get("type") if isinstance(body, dict) else None
    # ``ResponsesAPIStreamEvents`` is a *str* enum, so it passes
    # ``isinstance(name, str)`` while still formatting as
    # ``ResponsesAPIStreamEvents.RESPONSE_CREATED``. ``json.dumps`` writes the
    # wire value into ``data``, so guarding on the type check left the two
    # halves of every Responses event disagreeing. Take ``.value`` outright.
    name = getattr(name, "value", name)
    if name is not None and not isinstance(name, str):
        name = str(name)
    if isinstance(body, dict) and name:
        body = {**body, "type": name}
    prefix = f"event: {name}\n" if name else ""
    return f"{prefix}data: {json.dumps(body, default=str)}\n\n".encode()
