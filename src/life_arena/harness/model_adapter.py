"""The only module in this project that knows anything about model providers.

Everything provider-specific -- auth, endpoint, message shape, native tool-call
schema, multimodal encoding, usage parsing -- is handled here. By default
models go through LiteLLM; a route can instead use the gateway's raw
OpenAI-compatible JSON so signed provider fields survive round trips. The
harness above calls one method:

    response = await adapter.generate(messages, tools, max_tokens)

There is deliberately no branching on model name anywhere in this repo. If a
provider needs different handling, that belongs in litellm, not in an ``if``.

Why not Harbor's ``harbor.llms.LiteLLM``? Its ``LLMResponse`` carries only
``content`` -- there is no ``tool_calls`` field, and ``lite_llm.py`` never
mentions ``tools``. Harbor's own agents (terminus_2) therefore parse tool calls
out of text with a json/xml parser. For a Model Track that is the wrong trade:
text parsing measures how well a model imitates a bespoke format rather than
how well it uses tools, and it silently disadvantages models tuned for native
function calling. So ModelAdapter calls a native tool-capable transport and
keeps Harbor's model configuration (``--model``, ``api_base``) driving it. See
docs/architecture.md.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import litellm

from life_arena.core.model_policy import apply_model_policy

litellm.suppress_debug_info = True
# Provider errors should surface to the harness, which decides whether a retry
# is fair, rather than being papered over inside the SDK.
litellm.drop_params = False

#: How much longer than the socket timeout the whole call may take. Small,
#: because its only job is to let a healthy-but-slow response finish while
#: still bounding a hung one; the socket timeout is what should normally fire.
HTTP_TOTAL_TIMEOUT_MARGIN_SEC = 30


#: Give rate-limited requests enough time to cross a one-minute quota window.
RATE_LIMIT_RETRIES = 6

#: ``Retry-After`` 采信的上限，秒。超过这个数就当它没说——一条 run 的墙钟是
#: 小时级的，而一个「等 3 小时」的建议等于让这一格放弃，那种决定不该由一个
#: 响应头悄悄替我们做。
_RETRY_AFTER_CEILING_SEC = 300.0


def _retry_delay_sec(status: int | None, attempt: int,
                     retry_after: float | None = None) -> float:
    # 上游说了等多久就等多久：它知道自己什么时候有位置，我们只是在猜。
    if retry_after is not None:
        return retry_after
    if status == 429:
        # A TPM window is a minute long; the ladder has to cross one.
        return min(20.0 * (attempt + 1), 120.0)
    # Everything else ramps 1,2,4,8,16,30: quick where a blip is quick, and
    # bounded so six tries stay inside a single step's budget.
    return min(2 ** attempt, 30)


#: Allow bounded retries for temporary transport and gateway failures.
TRANSIENT_RETRIES = 5


def _attempts_allowed(status: int | None, max_retries: int) -> int:
    """How many retries this class of failure gets.

    A caller that asked for none gets none: ``max_retries=0`` is how a probe
    says "answer or fail, do not sit here", and widening it behind their back
    turns a one-second check into a minute-long stall.
    """
    if max_retries <= 0:
        return 0
    if status == 429:
        return RATE_LIMIT_RETRIES
    if status is None or status >= 500:
        return max(max_retries, TRANSIENT_RETRIES)
    return max_retries


# Limit the entire request as well as individual images. Older screenshots can accumulate across turns.
MAX_REQUEST_BYTES = 25 * 1024 * 1024


def _wire_name(model: str) -> str:
    """目录 id → 供应商要求的模型名。

    通常就是去掉 ``openai/`` 前缀；catalog 条目可以用 ``wire_name`` 指定
    供应商要求的 API 名（有 run config 时由模型配置的 ``api_model`` 决定）。在这里查而不是让调用方自己拼，是因为
    发请求的地方只有这一处，漏掉一处就是静默跑错模型。
    """
    from life_arena.harness import model_catalog
    return model_catalog.entry_for(model).api_name()

_IMAGE_DROPPED_NOTE = "[早先的截图已省略，以便请求不超过网关的体积上限]"


def _request_too_big(body: dict[str, Any]) -> bool:
    return len(json.dumps(body).encode("utf-8")) > MAX_REQUEST_BYTES


def _drop_oldest_images(messages: list[dict[str, Any]]) -> bool:
    """Replace the oldest surviving image with a note. False when none left."""
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for i, part in enumerate(content):
            if not isinstance(part, dict):
                continue
            is_chat_image = part.get("type") == "image_url"
            is_block_image = part.get("type") == "image"
            if part.get("type") == "input_image":
                content[i] = {"type": "input_text", "text": _IMAGE_DROPPED_NOTE}
                return True
            if is_chat_image or is_block_image:
                content[i] = {"type": "text", "text": _IMAGE_DROPPED_NOTE}
                return True
    return False


def fit_request_to_gateway(body: dict[str, Any], key: str = "messages") -> dict[str, Any]:
    """Shed the oldest images until the body fits, or there are none left."""
    while _request_too_big(body) and _drop_oldest_images(body.get(key) or []):
        pass
    return body


class ModelCallError(RuntimeError):
    pass


class _OpenAIHTTPError(RuntimeError):
    def __init__(self, status: int | None, detail: str,
                 headers: Mapping[str, str] | None = None):
        self.status = status
        #: 上游的响应头。留着是为了两个**上游自己给的**信号，比我们猜得准：
        #: ``Retry-After`` 说了该等多久，``x-should-retry: false`` 说了别重试。
        self.headers = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
        super().__init__(detail)

    @property
    def retryable(self) -> bool:
        # 上游明说别重试就别重试。Anthropic 系网关用这个头区分「这次不行，
        # 再试也不行」（比如请求体永远过大）和「现在不行」——而两者在状态码
        # 上可能长得一样。尊重它比我们从状态码反推准。
        if self.headers.get("x-should-retry", "").strip().lower() == "false":
            return False
        return self.status is None or self.status in (408, 409, 429) or (
            self.status is not None and self.status >= 500
        )

    @property
    def retry_after_sec(self) -> float | None:
        """上游给的 ``Retry-After``，秒。没有或读不懂就返回 None。

        它比我们的固定阶梯准：阶梯是「猜一个能跨过 TPM 窗口的数」，而这个头
        是服务端**知道**自己什么时候有位置。只在它落在合理区间时才采信——
        一个离谱的值（负数、几小时）多半是解析错了或者上游算错了，那时候宁可
        退回我们自己的阶梯。
        """
        raw = self.headers.get("retry-after")
        if not raw:
            return None
        try:
            seconds = float(raw.strip())
        except ValueError:
            # HTTP-date 形式。用 email.utils 解，别自己写格式串。
            try:
                when = parsedate_to_datetime(raw.strip())
            except (TypeError, ValueError):
                return None
            if when is None:
                return None
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            seconds = (when - datetime.now(timezone.utc)).total_seconds()
        if not 0 <= seconds <= _RETRY_AFTER_CEILING_SEC:
            return None
        return seconds


@dataclass(frozen=True)
class ToolCallRequest:
    call_id: str
    name: str
    arguments: dict[str, Any]
    #: Kept so a malformed call can be reported back to the model verbatim.
    raw_arguments: str = ""
    parse_error: str | None = None


@dataclass
class ModelResponse:
    content: str | None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    reasoning_content: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    finish_reason: str | None = None
    #: The assistant message exactly as the provider returned it, to be
    #: appended to the conversation. Round-tripping the provider's own object
    #: avoids losing fields (tool_call ids, reasoning blocks) it needs back.
    assistant_message: dict[str, Any] = field(default_factory=dict)

    #: Natural end-of-turn. Anything else means the provider cut the
    #: generation short, and the reply we are holding is a fragment.
    NATURAL_STOPS = ("stop", "end_turn", "eos", None)

    @property
    def truncated(self) -> bool:
        """The reply hit the output cap mid-sentence.

        Worth its own predicate because it looks exactly like a finished turn
        from the outside -- no tool calls -- while meaning the opposite.
        """
        return self.finish_reason == "length"

    @property
    def is_empty(self) -> bool:
        """No content, no tool calls. A provider hiccup, not an answer."""
        return not self.tool_calls and not (self.content or "").strip()

    @property
    def wants_to_stop(self) -> bool:
        """The model deliberately ended its turn.

        Emphatically *not* ``not self.tool_calls``. That reading cost us a whole
        battle: one entrant ran to the output cap mid-command and the other got
        an empty reply from the gateway, and we recorded both as "the model
        decided it was done" and failed them for producing no video. A turn with
        no tool call only means completion when the provider also says the model
        stopped on its own and there is something in the reply.
        """
        return (
            not self.tool_calls
            and self.finish_reason in self.NATURAL_STOPS
            and bool((self.content or "").strip())
        )


@dataclass(frozen=True)
class ModelConfig:
    """Everything that must be identical across models except the model id."""

    model: str
    api_base: str | None = None
    api_key_env: str = "LIFE_ARENA_MODEL_API_KEY"
    transport: str = "litellm"
    # One is the common explicit value accepted by every V1 model route.
    # OpenAI's current reasoning models reject temperature=0 rather than
    # silently ignoring it, so zero is not a portable fixed-harness setting.
    temperature: float = 1.0
    request_timeout_sec: int = 300
    max_retries: int = 2
    #: run.yaml 的模型配置。给了就由它定模型名、输出上限和 effort，不查自带的模型目录。
    model_policy: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {
            "model": self.model,
            "api_base": self.api_base,
            "api_key_env": self.api_key_env,
            "transport": self.transport,
            "temperature": self.temperature,
            "request_timeout_sec": self.request_timeout_sec,
            "max_retries": self.max_retries,
        }
        if self.model_policy is not None:
            d["model_policy"] = self.model_policy
        return d


class ModelAdapter:
    def __init__(self, config: ModelConfig):
        self.config = config
        self._api_key = os.environ.get(config.api_key_env)

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> ModelResponse:
        if self.config.transport == "openai_http":
            return await self._generate_openai_http(messages, tools, max_tokens)
        if self.config.transport == "anthropic_http":
            return await self._generate_anthropic_http(messages, tools, max_tokens)
        if self.config.transport == "openai_responses":
            return await self._generate_openai_responses(messages, tools, max_tokens)
        if self.config.transport != "litellm":
            raise ModelCallError(f"unknown model transport {self.config.transport!r}")

        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": max_tokens,
            "timeout": self.config.request_timeout_sec,
            "num_retries": self.config.max_retries,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.config.api_base:
            kwargs["api_base"] = self.config.api_base
        if self._api_key:
            kwargs["api_key"] = self._api_key

        try:
            raw = await litellm.acompletion(**kwargs)
        except Exception as e:  # noqa: BLE001 -- litellm raises a wide family
            raise ModelCallError(f"{type(e).__name__}: {e}") from e

        return self._parse(raw)

    async def _generate_openai_http(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> ModelResponse:
        """Call an OpenAI-compatible gateway without dropping unknown fields.

        Claude routes attach signed ``reasoning_details`` to assistant tool
        calls. They are not interpreted here, but the next request must carry
        them back exactly. LiteLLM's normalized message currently discards
        them, so this deliberately small transport preserves the raw JSON.
        """
        if not self.config.api_base:
            raise ModelCallError("openai_http transport requires api_base")
        if not self._api_key:
            raise ModelCallError(
                f"credential environment variable {self.config.api_key_env} is not set"
            )

        api_model = _wire_name(self.config.model)
        body: dict[str, Any] = {
            "model": api_model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        fit_request_to_gateway(body)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.config.api_base.rstrip('/')}/chat/completions"

        for attempt in range(max(self.config.max_retries, RATE_LIMIT_RETRIES,
                              TRANSIENT_RETRIES) + 1):
            try:
                # Bound the entire model call. A socket read timeout alone does not stop a stream that keeps emitting bytes.
                payload = await asyncio.wait_for(
                    asyncio.to_thread(
                        self._post_json,
                        url,
                        headers,
                        body,
                        self.config.request_timeout_sec,
                    ),
                    timeout=self.config.request_timeout_sec + HTTP_TOTAL_TIMEOUT_MARGIN_SEC,
                )
                try:
                    return self._parse_openai_payload(payload)
                except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                    # Some providers return HTTP 200 with null choices on rate limiting. Apply the same backoff as for HTTP 429.
                    if attempt >= RATE_LIMIT_RETRIES:
                        raise ModelCallError(
                            f"malformed OpenAI-compatible response: "
                            f"{type(exc).__name__}: {exc}"
                        ) from exc
                    await asyncio.sleep(_retry_delay_sec(429, attempt))
                    continue
            except TimeoutError as exc:
                # A hung gateway, not a refused request. Retried like any other
                # transient: the worker thread behind it is orphaned either way,
                # so the only question is whether this step gets another go.
                if attempt >= _attempts_allowed(None, self.config.max_retries):
                    raise ModelCallError(
                        f"gateway did not answer within "
                        f"{self.config.request_timeout_sec + HTTP_TOTAL_TIMEOUT_MARGIN_SEC}s "
                        f"({_attempts_allowed(None, self.config.max_retries) + 1} attempts)"
                    ) from exc
                # Ramped, not flat: more tries must not turn one bad minute
                # into five. A gateway that answers again usually does so on
                # the next try, and the whole ladder still fits inside the
                # step budget the caller allowed for.
                await asyncio.sleep(_retry_delay_sec(None, attempt))
            except _OpenAIHTTPError as exc:
                if (attempt >= _attempts_allowed(exc.status, self.config.max_retries)
                        or not exc.retryable):
                    raise ModelCallError(str(exc)) from exc
                await asyncio.sleep(
                    _retry_delay_sec(exc.status, attempt, exc.retry_after_sec))

        raise AssertionError("retry loop did not return or raise")

    async def _generate_anthropic_http(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> ModelResponse:
        """Call the Anthropic Messages endpoint directly for models that require it."""
        if not self.config.api_base:
            raise ModelCallError("anthropic_http transport requires api_base")
        if not self._api_key:
            raise ModelCallError(
                f"credential environment variable {self.config.api_key_env} is not set"
            )
        body = chat_to_anthropic_request(
            messages, tools, max_tokens,
            model=self._api_model(),
            temperature=self.config.temperature,
        )
        if self.config.model_policy is not None:
            # 思考和 effort 按 run.yaml 打开；带签名的思考块本来就逐轮原样带回。
            body = apply_model_policy(body, self.config.model_policy)
        fit_request_to_gateway(body)
        headers = {
            "x-api-key": self._api_key,
            # This deployment's gateway dispatches on the bearer token before it
            # routes; with only x-api-key it answers 404 "route not found: POST
            # /v1/messages". Sending both keeps a standard Anthropic endpoint
            # (x-api-key) and this gateway (Bearer) working from one path.
            "Authorization": f"Bearer {self._api_key}",
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        url = f"{self.config.api_base.rstrip('/')}/messages"
        for attempt in range(max(self.config.max_retries, RATE_LIMIT_RETRIES,
                              TRANSIENT_RETRIES) + 1):
            try:
                payload = await asyncio.to_thread(
                    self._post_json, url, headers, body,
                    self.config.request_timeout_sec,
                )
                try:
                    return parse_anthropic_payload(payload)
                except (KeyError, IndexError, TypeError) as exc:
                    raise ModelCallError(
                        f"malformed Anthropic response: {type(exc).__name__}: {exc}"
                    ) from exc
            except _OpenAIHTTPError as exc:
                if (attempt >= _attempts_allowed(exc.status, self.config.max_retries)
                        or not exc.retryable):
                    raise ModelCallError(str(exc)) from exc
                await asyncio.sleep(
                    _retry_delay_sec(exc.status, attempt, exc.retry_after_sec))
        raise AssertionError("retry loop did not return or raise")

    def _api_model(self) -> str:
        if self.config.model_policy is not None:
            return self.config.model_policy["profile"]["api_model"]
        return _wire_name(self.config.model)

    async def _generate_openai_responses(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> ModelResponse:
        """Call a Responses route so a GPT model's sealed reasoning comes back.

        The reply's output items are kept on the assistant message and sent
        back verbatim on the next turn; ``encrypted_content`` on the reasoning
        item is the model's previous thinking, which chat/completions drops.
        """
        if not self.config.api_base:
            raise ModelCallError("openai_responses transport requires api_base")
        if not self._api_key:
            raise ModelCallError(
                f"credential environment variable {self.config.api_key_env} is not set"
            )
        body = chat_to_responses_request(messages, tools, max_tokens, model=self._api_model())
        if self.config.model_policy is not None:
            body = apply_model_policy(body, self.config.model_policy)
        fit_request_to_gateway(body, key="input")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.config.api_base.rstrip('/')}/responses"
        for attempt in range(max(self.config.max_retries, RATE_LIMIT_RETRIES,
                              TRANSIENT_RETRIES) + 1):
            try:
                payload = await asyncio.to_thread(
                    self._post_json, url, headers, body,
                    self.config.request_timeout_sec,
                )
                try:
                    return parse_responses_payload(payload)
                except (KeyError, IndexError, TypeError) as exc:
                    raise ModelCallError(
                        f"malformed Responses reply: {type(exc).__name__}: {exc}"
                    ) from exc
            except _OpenAIHTTPError as exc:
                if (attempt >= _attempts_allowed(exc.status, self.config.max_retries)
                        or not exc.retryable):
                    raise ModelCallError(str(exc)) from exc
                await asyncio.sleep(
                    _retry_delay_sec(exc.status, attempt, exc.retry_after_sec))
        raise AssertionError("retry loop did not return or raise")

    @staticmethod
    def _post_json(
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout_sec: int,
    ) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_sec) as response:
                raw = response.read()
            try:
                return json.loads(raw)
            except json.JSONDecodeError as exc:
                raise _OpenAIHTTPError(
                    None, f"gateway returned invalid JSON: {str(exc)[:300]}"
                ) from exc
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode(errors="replace")
            try:
                parsed = json.loads(raw)
                detail = (parsed.get("error") or {}).get("message") or raw
            except json.JSONDecodeError:
                detail = raw
            # 带上响应头：``Retry-After`` 和 ``x-should-retry`` 是上游自己
            # 给的信号，比我们从状态码反推准。
            raise _OpenAIHTTPError(
                exc.code, f"HTTP {exc.code}: {str(detail)[:1000]}",
                headers=getattr(exc, "headers", None),
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError,
                http.client.HTTPException) as exc:
            # Treat HTTP protocol failures as transport errors so the caller can apply its retry policy.
            raise _OpenAIHTTPError(None, f"{type(exc).__name__}: {exc}") from exc

    @staticmethod
    def _parse_openai_payload(raw: dict[str, Any]) -> ModelResponse:
        choice = raw["choices"][0]
        message = choice["message"]
        calls: list[ToolCallRequest] = []
        for tc in message.get("tool_calls") or []:
            function = tc.get("function") or {}
            raw_args = function.get("arguments") or "{}"
            try:
                parsed = json.loads(raw_args)
                err = None
                if not isinstance(parsed, dict):
                    parsed, err = {}, "arguments must be a JSON object"
            except json.JSONDecodeError as exc:
                parsed, err = {}, f"arguments are not valid JSON: {exc}"
            calls.append(ToolCallRequest(
                call_id=tc.get("id") or "",
                name=function.get("name") or "",
                arguments=parsed,
                raw_arguments=raw_args,
                parse_error=err,
            ))

        usage = raw.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        return ModelResponse(
            content=message.get("content"),
            tool_calls=calls,
            reasoning_content=(
                message.get("reasoning_content") or message.get("reasoning")
            ),
            prompt_tokens=usage.get("prompt_tokens") or 0,
            completion_tokens=usage.get("completion_tokens") or 0,
            cached_tokens=details.get("cached_tokens") or 0,
            # Gateway pricing is not in LiteLLM's public price table. Raw token
            # usage remains authoritative; cost accounting belongs upstream.
            cost_usd=0.0,
            finish_reason=choice.get("finish_reason"),
            assistant_message=dict(message),
        )

    @staticmethod
    def _parse(raw: Any) -> ModelResponse:
        choice = raw.choices[0]
        message = choice.message
        calls: list[ToolCallRequest] = []
        for tc in getattr(message, "tool_calls", None) or []:
            raw_args = tc.function.arguments or "{}"
            try:
                parsed = json.loads(raw_args)
                err = None
                if not isinstance(parsed, dict):
                    parsed, err = {}, "arguments must be a JSON object"
            except json.JSONDecodeError as e:
                parsed, err = {}, f"arguments are not valid JSON: {e}"
            calls.append(
                ToolCallRequest(
                    call_id=tc.id,
                    name=tc.function.name,
                    arguments=parsed,
                    raw_arguments=raw_args,
                    parse_error=err,
                )
            )

        usage = getattr(raw, "usage", None)
        cached = 0
        if usage is not None:
            details = getattr(usage, "prompt_tokens_details", None)
            cached = getattr(details, "cached_tokens", 0) or 0

        try:
            cost = float(litellm.completion_cost(completion_response=raw) or 0.0)
        except Exception:  # noqa: BLE001 -- unknown/self-hosted models have no price sheet
            cost = 0.0

        return ModelResponse(
            content=message.content,
            tool_calls=calls,
            reasoning_content=getattr(message, "reasoning_content", None),
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cached_tokens=cached,
            cost_usd=cost,
            finish_reason=getattr(choice, "finish_reason", None),
            assistant_message=message.model_dump(),
        )


# --------------------------------------------------------------------------
# chat <-> Anthropic Messages conversion, for anthropic-native claude vendors
# --------------------------------------------------------------------------

#: Assistant messages produced by this transport carry the provider's own
#: content blocks under this key. The next request re-sends those blocks
#: verbatim instead of reconstructing them, which is what keeps signed
#: thinking blocks valid -- a reconstructed block has no signature and the
#: provider rejects the turn.
ANTHROPIC_BLOCKS_KEY = "_anthropic_content"

_ANTHROPIC_STOP_MAP = {
    "end_turn": "end_turn",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_use",
}


#: Resize large frames before sending them to endpoints with a 5 MB image limit.
_ANTHROPIC_IMAGE_LIMIT = 5 * 1024 * 1024


def _shrink_to_limit(media: str, data: str) -> tuple[str, str]:
    if len(data) * 3 // 4 <= _ANTHROPIC_IMAGE_LIMIT * 7 // 10:
        return media, data
    import base64
    import io

    from PIL import Image

    raw = base64.b64decode(data)
    img = Image.open(io.BytesIO(raw))
    img.load()
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    for scale, quality in ((1568, 85), (1568, 70), (1024, 70), (768, 60)):
        copy = img.copy()
        copy.thumbnail((scale, scale))
        out = io.BytesIO()
        copy.save(out, format="JPEG", quality=quality)
        if out.tell() <= _ANTHROPIC_IMAGE_LIMIT * 7 // 10:
            return "image/jpeg", base64.b64encode(out.getvalue()).decode("ascii")
    return "image/jpeg", base64.b64encode(out.getvalue()).decode("ascii")


def _data_uri_to_image_block(url: str) -> dict[str, Any]:
    head, _, data = url.partition(",")
    media = head.removeprefix("data:").split(";")[0] or "image/jpeg"
    try:
        media, data = _shrink_to_limit(media, data)
    except Exception:  # noqa: BLE001 -- 缩图失败就按原样发，最坏也就是原来的 400
        pass
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media, "data": data},
    }


def _user_parts_to_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    blocks: list[dict[str, Any]] = []
    for part in content or []:
        if part.get("type") == "image_url":
            blocks.append(_data_uri_to_image_block(
                (part.get("image_url") or {}).get("url", "")))
        else:
            blocks.append({"type": "text", "text": part.get("text", "")})
    return blocks


def _assistant_to_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    if message.get(ANTHROPIC_BLOCKS_KEY):
        return message[ANTHROPIC_BLOCKS_KEY]
    blocks: list[dict[str, Any]] = []
    if message.get("content"):
        blocks.append({"type": "text", "text": message["content"]})
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except json.JSONDecodeError:
            arguments = {}
        blocks.append({
            "type": "tool_use", "id": call.get("id") or "",
            "name": function.get("name") or "", "input": arguments,
        })
    return blocks


def chat_to_anthropic_request(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_tokens: int,
    *,
    model: str,
    temperature: float,
) -> dict[str, Any]:
    """Chat-format history -> one Messages API request.

    Anthropic wants strict user/assistant alternation, a top-level system
    string, tool results inside the *following user turn*, and images as
    base64 source blocks. Consecutive same-role turns are merged rather than
    rejected, because the harness legitimately produces tool results followed
    by an image observation -- two chat messages, one Anthropic turn.
    """
    system_parts: list[str] = []
    turns: list[dict[str, Any]] = []

    def append(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"].extend(blocks)
        else:
            turns.append({"role": role, "content": list(blocks)})

    for message in messages:
        role = message.get("role")
        if role == "system":
            system_parts.append(str(message.get("content") or ""))
        elif role == "user":
            append("user", _user_parts_to_blocks(message.get("content")))
        elif role == "assistant":
            append("assistant", _assistant_to_blocks(message))
        elif role == "tool":
            append("user", [{
                "type": "tool_result",
                "tool_use_id": message.get("tool_call_id") or "",
                "content": str(message.get("content") or ""),
            }])

    body: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": turns,
    }
    if system_parts:
        # cache_control because the harness re-sends the whole conversation
        # every step; the gateway reports cache_creation/cache_read fields,
        # so the marker is honoured, and a 90-minute run re-reads its system
        # prompt a few hundred times.
        body["system"] = [{
            "type": "text", "text": "\n\n".join(system_parts),
            "cache_control": {"type": "ephemeral"},
        }]
    if turns:
        final = turns[-1]["content"]
        if final and final[-1].get("type") in ("text", "tool_result"):
            final[-1] = {**final[-1], "cache_control": {"type": "ephemeral"}}
    if tools:
        body["tools"] = [
            {
                "name": (tool.get("function") or {}).get("name", ""),
                "description": (tool.get("function") or {}).get("description", ""),
                "input_schema": (tool.get("function") or {}).get(
                    "parameters", {"type": "object"}),
            }
            for tool in tools
        ]
    return body


def parse_anthropic_payload(raw: dict[str, Any]) -> ModelResponse:
    """One Messages API response -> the harness's ModelResponse."""
    if raw.get("type") == "error":
        raise ModelCallError(str((raw.get("error") or {}).get("message"))[:500])
    texts: list[str] = []
    thinking: list[str] = []
    calls: list[ToolCallRequest] = []
    for block in raw.get("content") or []:
        kind = block.get("type")
        if kind == "text":
            texts.append(block.get("text", ""))
        elif kind == "thinking":
            thinking.append(block.get("thinking", ""))
        elif kind == "tool_use":
            arguments = block.get("input")
            err = None
            if not isinstance(arguments, dict):
                arguments, err = {}, "tool input must be a JSON object"
            calls.append(ToolCallRequest(
                call_id=block.get("id") or "",
                name=block.get("name") or "",
                arguments=arguments,
                raw_arguments=json.dumps(block.get("input"), ensure_ascii=False),
                parse_error=err,
            ))
    content = "\n".join(texts) if texts else None
    usage = raw.get("usage") or {}
    assistant_message: dict[str, Any] = {
        "role": "assistant",
        "content": content,
        ANTHROPIC_BLOCKS_KEY: raw.get("content") or [],
    }
    if calls:
        # Mirrored in OpenAI shape too, so everything downstream that reads
        # the conversation (compaction, trajectory rendering) sees one format.
        assistant_message["tool_calls"] = [
            {
                "id": call.call_id, "type": "function",
                "function": {"name": call.name, "arguments": call.raw_arguments},
            }
            for call in calls
        ]
    return ModelResponse(
        content=content,
        tool_calls=calls,
        reasoning_content="\n".join(thinking) or None,
        prompt_tokens=(usage.get("input_tokens") or 0)
        + (usage.get("cache_read_input_tokens") or 0)
        + (usage.get("cache_creation_input_tokens") or 0),
        completion_tokens=usage.get("output_tokens") or 0,
        cached_tokens=usage.get("cache_read_input_tokens") or 0,
        cost_usd=0.0,
        finish_reason=_ANTHROPIC_STOP_MAP.get(
            raw.get("stop_reason"), raw.get("stop_reason")),
        assistant_message=assistant_message,
    )


# --------------------------------------------------------------------------
# chat <-> Responses conversion, for GPT models whose reasoning is sealed
# --------------------------------------------------------------------------

#: run.yaml 模型配置的协议 -> reference 用哪种发法。只有 GPT 和 Claude。
POLICY_TRANSPORTS = {
    "openai_responses": "openai_responses",
    "anthropic_messages": "anthropic_http",
}

#: Assistant messages produced by the Responses transport carry the reply's
#: output items under this key, and the next request sends them back as they
#: came. The reasoning item's ``encrypted_content`` only survives that way.
RESPONSES_ITEMS_KEY = "_responses_output"


def _parts_to_input(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "input_text", "text": content}]
    parts: list[dict[str, Any]] = []
    for part in content or []:
        if part.get("type") == "image_url":
            parts.append({"type": "input_image",
                          "image_url": (part.get("image_url") or {}).get("url", "")})
        else:
            parts.append({"type": "input_text", "text": part.get("text", "")})
    return parts


def chat_to_responses_request(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_tokens: int,
    *,
    model: str,
) -> dict[str, Any]:
    """Chat-format history -> one Responses API request."""
    items: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "assistant" and message.get(RESPONSES_ITEMS_KEY):
            items.extend(message[RESPONSES_ITEMS_KEY])
        elif role == "assistant":
            if message.get("content"):
                items.append({"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": message["content"]}]})
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                items.append({"type": "function_call", "call_id": call.get("id") or "",
                              "name": function.get("name") or "",
                              "arguments": function.get("arguments") or "{}"})
        elif role == "tool":
            items.append({"type": "function_call_output",
                          "call_id": message.get("tool_call_id") or "",
                          "output": str(message.get("content") or "")})
        else:
            items.append({"role": role, "content": _parts_to_input(message.get("content"))})
    body: dict[str, Any] = {
        "model": model,
        "input": items,
        "max_output_tokens": max_tokens,
        "include": ["reasoning.encrypted_content"],
    }
    if tools:
        body["tools"] = [
            {
                "type": "function",
                "name": (tool.get("function") or {}).get("name", ""),
                "description": (tool.get("function") or {}).get("description", ""),
                "parameters": (tool.get("function") or {}).get("parameters", {"type": "object"}),
            }
            for tool in tools
        ]
        body["tool_choice"] = "auto"
    return body


def parse_responses_payload(raw: dict[str, Any]) -> ModelResponse:
    """One Responses API reply -> the harness's ModelResponse."""
    if raw.get("error"):
        raise ModelCallError(str((raw.get("error") or {}).get("message"))[:500])
    output = raw["output"]
    texts: list[str] = []
    summaries: list[str] = []
    calls: list[ToolCallRequest] = []
    for item in output:
        kind = item.get("type")
        if kind == "message":
            texts.extend(part.get("text", "") for part in item.get("content") or []
                         if part.get("type") == "output_text")
        elif kind == "reasoning":
            summaries.extend(part.get("text", "") for part in item.get("summary") or [])
        elif kind == "function_call":
            raw_args = item.get("arguments") or "{}"
            try:
                arguments = json.loads(raw_args)
                err = None if isinstance(arguments, dict) else "arguments must be a JSON object"
            except json.JSONDecodeError as exc:
                arguments, err = {}, f"arguments are not valid JSON: {exc}"
            calls.append(ToolCallRequest(
                call_id=item.get("call_id") or "",
                name=item.get("name") or "",
                arguments=arguments if err is None else {},
                raw_arguments=raw_args,
                parse_error=err,
            ))
    content = "\n".join(texts) if texts else None
    assistant_message: dict[str, Any] = {
        "role": "assistant",
        "content": content,
        RESPONSES_ITEMS_KEY: output,
    }
    if calls:
        # Mirrored in chat shape, like the Anthropic transport, so compaction
        # and trajectory rendering read one format.
        assistant_message["tool_calls"] = [
            {
                "id": call.call_id, "type": "function",
                "function": {"name": call.name, "arguments": call.raw_arguments},
            }
            for call in calls
        ]
    incomplete = (raw.get("incomplete_details") or {}).get("reason")
    usage = raw.get("usage") or {}
    return ModelResponse(
        content=content,
        tool_calls=calls,
        reasoning_content="\n".join(summaries) or None,
        prompt_tokens=usage.get("input_tokens") or 0,
        completion_tokens=usage.get("output_tokens") or 0,
        cached_tokens=(usage.get("input_tokens_details") or {}).get("cached_tokens") or 0,
        cost_usd=0.0,
        finish_reason="length" if incomplete == "max_output_tokens"
        else incomplete or ("tool_calls" if calls else "stop"),
        assistant_message=assistant_message,
    )
