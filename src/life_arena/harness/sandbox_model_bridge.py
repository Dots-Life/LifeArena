"""Give a native harness inside a sandbox a way to reach the model gateway.

The harness talks to a localhost HTTP server; how that server gets upstream
depends on where the sandbox runs, and the bridge probes for it at startup
rather than being told.

**direct** -- the sandbox resolves and reaches the model gateway itself (for
example local Docker on a machine that can).  The relay forwards straight through and streams the
response back, which is what the harness would do natively.

**pull** -- E2B is a third-party US cloud where the gateway's private address
does not resolve.  The relay writes each request to a file; this bridge
downloads it through the already-authorized sandbox SDK, calls the model
gateway from the host machine, and uploads the response.  Every request costs four
control-plane round trips and the response is buffered whole, so this path is
measurably not native.

Either way it is transport: the harness's prompts, tools, context management
and trajectory remain untouched.  The one policy the relay does enforce lives
in the sandbox-side server, because both modes need it.
"""

from __future__ import annotations

import httpx

import asyncio
import base64
import functools
import inspect
import json
import os
import re
import shlex
import shutil
import tempfile
import time
import uuid
import urllib.error
import urllib.request
from pathlib import Path

from harbor.environments.base import BaseEnvironment

from life_arena.harness import model_catalog, relay_translation
from life_arena.runtime.model_context import current_model_policy, current_model_route

REMOTE_ROOT = "/tmp/life-arena-model-relay"
REMOTE_SCRIPT = f"{REMOTE_ROOT}/server.py"
REMOTE_COUNTER = f"{REMOTE_ROOT}/requests.json"
LOCAL_BASE_URL = "http://127.0.0.1:8765"
MAX_BODY_BYTES = 64 * 1024 * 1024
REQUEST_NAME = re.compile(r"^[0-9a-f]{32}\.json$")

#: How often the host asks the sandbox how many model requests have gone by.
#: Only used in direct mode, where nothing else needs the control plane: the
#: pull loop's 0.25s is a latency floor on every model call, but this is just
#: how stale the progress line may look.
PROGRESS_POLL_SEC = 2.0


def _normalise_path(path: str) -> str | None:
    clean = path.strip("/")
    if clean.endswith("messages"):
        return "v1/messages"
    if clean.endswith("responses"):
        return "v1/responses"
    return None


def _route_for(model: str) -> "model_catalog.ModelRoute":
    """Which gateway serves ``model`` when no run-config model profile is set.

    ``model_catalog`` owns this fallback for the reference harness; the
    installed CLIs go through the same table so a model cannot be routable in
    one harness and missing in the other.  With a model profile, the
    ``model_policy`` decides instead (see ``_upstream_base``).
    """
    return model_catalog.entry_for(f"openai/{relay_translation.bare_model(model)}").route


def _upstream_base(model: str) -> str:
    if policy := current_model_policy():
        return policy["profile"]["endpoint"].rstrip("/")
    if override := current_model_route():
        return (override.get("endpoint") or os.environ.get(override.get("endpoint_env", ""), "")).rstrip("/")
    route = _route_for(model)
    base = os.environ.get(route.api_base_env, "").rstrip("/")
    if not base:
        raise RuntimeError(f"{route.api_base_env} is required for model {model!r}")
    return base


def _upstream_key(model: str) -> str:
    if policy := current_model_policy():
        return os.environ.get(policy["profile"]["credential"]["env"], "")
    if override := current_model_route():
        return override.get("placeholder") or os.environ.get(override.get("credential_env", ""), "")
    return os.environ.get(_route_for(model).api_key_env, "")


#: 模型配置里的协议对应哪个 harness 的原生路径。两边一致才原样转发。
_NATIVE_PATHS = {
    "anthropic_messages": relay_translation.ANTHROPIC_MESSAGES,
    "openai_responses": relay_translation.OPENAI_RESPONSES,
}


@functools.lru_cache(maxsize=8)
def _download_takes_size(owner: type) -> bool:
    """这个环境的 download_file 收不收 size。

    Harbor 基类的签名是 ``(source_path, target_path)``；有的后端会加
    ``size``，用来决定走不走分块。传给收不到的实现会 TypeError，
    所以问一次、记住。
    """
    try:
        return "size" in inspect.signature(owner.download_file).parameters
    except (TypeError, ValueError):  # noqa: BLE001
        return False


def _wire_model(model: str) -> str:
    """The name the gateway knows this model by.

    Arena ids and vendor API names can drift apart: a vendor may serve a model
    under a name with no version in it, while the arena records a versioned
    id so results stay distinguishable. The run config's model profile carries
    the real API name as ``api_model``; without one, the catalog's
    ``ModelEntry.api_name`` is used.

    The reference harness goes through ``model_adapter``, which already does
    this. The relay used to forward whatever the CLI put in ``model``, so a
    versioned id went out verbatim and the gateway rejected it -- a 502 that
    the harness classified as ``UnknownApiError`` and the run as
    ``infra_failed``.
    """
    if policy := current_model_policy():
        return policy["profile"]["api_model"]
    try:
        return model_catalog.entry_for(
            f"openai/{relay_translation.bare_model(model)}").api_name()
    except Exception:  # noqa: BLE001
        return relay_translation.bare_model(model)


def _upstream_url(path: str, model: str) -> str:
    base = _upstream_base(model)
    if base.endswith("/v1") and path.startswith("v1/"):
        return f"{base}/{path[3:]}"
    return f"{base}/{path}"


#: Whether a gateway URL answers a protocol at all, keyed by the URL. Measured
#: once per process: it is a property of the deployment, not of the request.
_EXPOSED: dict[str, bool] = {}


def gateway_exposes(path: str, model: str, *, probe: bool = True) -> bool:
    """Probe whether the endpoint exists. Only a definitive missing route should preclude a native request."""
    url = _upstream_url(path, model)
    if url in _EXPOSED:
        return _EXPOSED[url]
    if not probe:
        # Callers on a page-load path take the cached answer or none at all.
        # Defer uncached probes to launch so that a slow endpoint cannot stall the page.
        return True
    request = urllib.request.Request(
        url,
        data=json.dumps({"model": "life-arena-probe", "messages": []}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15):
            exposed = True
    except urllib.error.HTTPError as exc:
        exposed = exc.code != 404
    except Exception:  # noqa: BLE001
        # One-sided on purpose, matching ``runner._route_absent``: a clear 404
        # is the only answer that means "no such route". A timeout or a DNS
        # failure could mean anything, and the two directions do not cost the
        # same -- assume present and a real request fails loudly against the
        # native route; assume absent and the request is quietly lowered, or a
        # model quietly leaves the picker, because the gateway blinked once.
        #
        # Not cached either way here: the answer was never obtained.
        return True
    _EXPOSED[url] = exposed
    return exposed


def _validate(request: dict, expected_model: str) -> tuple[str, bytes, dict] | dict:
    """Check one relay request, returning ``(path, body, payload)`` or an error."""
    path = _normalise_path(str(request.get("path", "")))
    if path is None:
        return _error(404, "model relay endpoint is not allowed")
    try:
        body = base64.b64decode(request["body"], validate=True)
        payload = json.loads(body)
    except (KeyError, ValueError, json.JSONDecodeError):
        return _error(400, "invalid model relay request")
    if not isinstance(payload, dict):
        return _error(400, "invalid model relay request")
    # The lease is per-model on purpose: a compromised sandbox must not be able
    # to spend the shared credential on a model this battle did not select.
    allowed_models = {expected_model}
    if policy := current_model_policy():
        profile = policy["profile"]
        if relay_translation.bare_model(profile["name"]) == expected_model:
            allowed_models.add(relay_translation.bare_model(profile["api_model"]))
    if relay_translation.bare_model(str(payload.get("model", ""))) not in allowed_models:
        return _error(403, "model relay lease does not allow this model")
    if not _upstream_key(expected_model):
        return _error(503, "model relay credential is not configured")
    # 租约按内部 id 校验（上面那步），出网按网关认识的名字发。两件事分开：
    # 前者是"这场对战允许用哪个模型"，后者是"网关管这个模型叫什么"。
    wire = _wire_model(expected_model)
    if "model" in payload and payload["model"] != wire:
        payload = dict(payload, model=wire)
        body = json.dumps(payload).encode()
    return path, body, payload


def _call_upstream(request: dict, expected_model: str) -> dict:
    """Forward a native-protocol request to a gateway that speaks it."""
    validated = _validate(request, expected_model)
    if isinstance(validated, dict):
        return validated
    path, body, payload = validated
    key = _upstream_key(expected_model)
    policy = current_model_policy()
    if policy:
        from life_arena.core.model_policy import apply_native_model_policy
        body = json.dumps(apply_native_model_policy(payload, policy)).encode()

    headers = {
        name: value
        for name, value in (request.get("headers") or {}).items()
        if name.lower()
        not in {
            "authorization", "x-api-key", "host", "content-length",
            "connection", "accept-encoding",
        }
    }
    credential = policy["profile"]["credential"] if policy else {}
    headers[credential.get("header", "Authorization")] = (
        credential.get("scheme", "Bearer") + " " + key).strip()
    outgoing = urllib.request.Request(
        _upstream_url(path, expected_model), data=body, headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(outgoing, timeout=_upstream_timeout() if policy else 600) as response:
            content = response.read(MAX_BODY_BYTES + 1)
            status = response.status
            content_type = response.headers.get("content-type", "application/json")
    except urllib.error.HTTPError as exc:
        content = exc.read(MAX_BODY_BYTES + 1)
        status = exc.code
        content_type = exc.headers.get("content-type", "application/json")
    except Exception as exc:  # noqa: BLE001
        return _error(502, f"model relay upstream failed: {type(exc).__name__}")
    if len(content) > MAX_BODY_BYTES:
        return _error(502, "model relay response is too large")
    return {
        "status": status,
        "content_type": content_type,
        "body": base64.b64encode(content).decode("ascii"),
    }


def _error(status: int, detail: str) -> dict:
    content = json.dumps({"error": {"message": detail}}).encode()
    return {
        "status": status,
        "content_type": "application/json",
        "body": base64.b64encode(content).decode("ascii"),
    }


def _upstream_timeout() -> int:
    """How long one model call may take, in seconds.

    Ten minutes is generous against a vendor API answering at tens of tokens
    a second, and far too short against a locally served model: a 27B on a pt
    backend decodes at roughly 8 tokens a second, so a single turn that
    writes a Blender script runs past the limit and comes back as
    ``Timeout on reading data from socket`` -- which reads like a network
    fault rather than a slow model. Batches against a slow deployment set
    ``LIFE_ARENA_MODEL_TIMEOUT_SEC``; everything else keeps the old value.
    """
    if policy := current_model_policy():
        return int(policy["transport"]["request_timeout_sec"])
    try:
        return max(60, int(os.environ.get("LIFE_ARENA_MODEL_TIMEOUT_SEC", "600")))
    except ValueError:
        return 600


class _SharedModelPolicyTransport(httpx.AsyncBaseTransport):
    def __init__(self, inner):
        self.inner = inner

    async def handle_async_request(self, request):
        policy = current_model_policy()
        if policy and request.url.path.rstrip("/").endswith(("/chat/completions", "/responses", "/messages")):
            from life_arena.core.model_policy import apply_model_policy
            body = apply_model_policy(json.loads(await request.aread()), policy)
            headers = dict(request.headers)
            headers.pop("content-length", None)
            credential = policy["profile"]["credential"]
            secret = os.environ.get(credential["env"])
            if not secret:
                raise ValueError("configured model credential is unavailable")
            headers.pop("authorization", None)
            headers[credential.get("header", "Authorization")] = (credential.get("scheme", "Bearer") + " " + secret).strip()
            request = httpx.Request(request.method, request.url, headers=headers,
                content=json.dumps(body).encode(), extensions=request.extensions)
        return await self.inner.handle_async_request(request)

    async def aclose(self):
        await self.inner.aclose()


async def _call_translated(request: dict, expected_model: str) -> dict:
    """Serve a request whose protocol the gateway does not speak for this model.

    Only reached when ``speaks_natively`` is false, so nothing that depends on
    byte-exact provider fields takes this path.
    """
    validated = _validate(request, expected_model)
    if isinstance(validated, dict):
        return validated
    path, _body, payload = validated
    from openai import AsyncOpenAI
    from .usage_observer import _UpstreamUsage, _UsageCaptureTransport
    policy = current_model_policy()
    upstream = (policy["profile"].get("protocol") if policy else None) or "openai_chat"
    capture = _UpstreamUsage()
    # Read usage before the SDK translates the response.
    transport = _SharedModelPolicyTransport(_UsageCaptureTransport(httpx.AsyncHTTPTransport(), capture))
    if upstream == "openai_chat" and path == relay_translation.ANTHROPIC_MESSAGES and \
            relay_translation._reasoning_roundtrip_enabled(_upstream_base(expected_model)):
        transport = relay_translation._ReasoningContentTransport(transport)
    api_base = _upstream_base(expected_model)
    if upstream == "anthropic_messages":
        # litellm 会在 Anthropic 地址后补 /v1/messages，给完整地址它就不补。
        api_base = _upstream_url(relay_translation.ANTHROPIC_MESSAGES, expected_model)
    if upstream in ("openai_responses", "anthropic_messages"):
        # litellm 调 Responses 和 Anthropic 只认它自己的 HTTP handler，不认 OpenAI SDK 客户端。
        from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
        client = AsyncHTTPHandler(transport=transport, timeout=_upstream_timeout())
    else:
        client = AsyncOpenAI(api_key=_upstream_key(expected_model),
            base_url=_upstream_base(expected_model),
            http_client=httpx.AsyncClient(
                transport=transport,
                timeout=_upstream_timeout()))
    try:
        status, content_type, content = await relay_translation.translate_and_call(
            path,
            payload,
            api_base=api_base,
            api_key=_upstream_key(expected_model),
            timeout_sec=_upstream_timeout(),
            client=client,
            upstream_protocol=upstream,
        )
    except relay_translation.TranslationError as exc:
        return _error(502, f"model relay translation failed: {exc}")
    except Exception as exc:  # noqa: BLE001
        # Preserve the HTTP status so the client can distinguish backoff from a permanent request error.
        status = getattr(exc, "status_code", None)
        body = getattr(exc, "message", None) or str(exc)
        if isinstance(status, int) and 400 <= status < 600:
            return _error(status, f"upstream {status}: {body[:600]}")
        return _error(502, "model relay translation failed: "
                           f"{type(exc).__name__}: {body[:600]}")
    finally:
        await client.close()
    if len(content) > MAX_BODY_BYTES:
        return _error(502, "model relay response is too large")
    return {
        "status": status,
        "content_type": content_type,
        "body": base64.b64encode(content).decode("ascii"),
        "upstream_usage": capture.usage,
        "upstream_content_encoding": capture.content_encoding,
        "upstream_system_policy": relay_translation._midturn_system_policy(
            _upstream_base(expected_model), expected_model),
    }


# Use a separate temporary relay directory for each trial.
_RELAY_ROOT = os.environ.get("LIFE_ARENA_RELAY_ROOT") or None

# Warn about low disk space before large requests fill the temporary directory.
_CRAMPED_BYTES = 5 * 1024 ** 3


class SandboxModelBridge:
    def __init__(
        self,
        environment: BaseEnvironment,
        model: str,
        progress_path: Path | None = None,
        protocol: str | None = None,
        relay_root: Path | None = None,
    ):
        self.environment = environment
        self.model = model.split("/", 1)[-1]
        self.progress_path = progress_path
        #: The native protocol this harness speaks, as a relay_translation
        #: path. Direct mode needs it to tell a native pairing from one that
        #: has to be translated on the host; None keeps the safe pull path.
        self.protocol = protocol
        #: Decided by probing the sandbox in __aenter__.
        self.mode = "pull"
        #: Whether the gateway serves ``protocol`` at all. Gates verbatim
        #: forwarding on both paths, not just direct mode.
        self.native = False
        self._stop = asyncio.Event()
        self._worker: asyncio.Task | None = None
        selected_root = relay_root if relay_root is not None else _RELAY_ROOT
        if selected_root is not None:
            Path(selected_root).mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(
            prefix="life-arena-relay-", dir=selected_root)
        self._warn_if_cramped()
        self._requests = 0
        self._handled_requests: set[str] = set()
        self._request_locks: dict[str, asyncio.Lock] = {}
        #: 每个请求的字节数,全量不截尾。见 _handle 里的注释。
        self._request_bytes: list[int] = []
        self._started = time.monotonic()

    async def __aenter__(self):
        script = Path(__file__).with_name("sandbox_relay_server.py")
        await self.environment.exec(
            f"rm -rf {REMOTE_ROOT} && mkdir -p {REMOTE_ROOT}/requests "
            f"{REMOTE_ROOT}/responses",
            timeout_sec=30,
        )
        await self.environment.upload_file(script, REMOTE_SCRIPT)
        self.native = await self._native_upstream()
        self.mode = await self._probe_mode()
        result = await self.environment.exec(
            f"nohup env {' '.join(self._relay_env())} "
            f"python3 {REMOTE_SCRIPT} >{REMOTE_ROOT}/server.log 2>&1 & "
            f"echo $! >{REMOTE_ROOT}/server.pid; "
            "for i in $(seq 1 50); do "
            f"curl -fsS {LOCAL_BASE_URL}/health >/dev/null && exit 0; "
            "sleep 0.1; done; exit 1",
            timeout_sec=15,
        )
        if result.return_code != 0:
            raise RuntimeError("sandbox model relay did not become ready")
        self._worker = asyncio.create_task(
            self._watch() if self.mode == "direct" else self._serve()
        )
        return self

    async def _native_upstream(self) -> bool:
        if policy := current_model_policy():
            # 模型配置写明了协议，和 harness 自己的协议一致就原样转发，不用再探测网关。
            return _NATIVE_PATHS.get(policy["profile"].get("protocol")) == self.protocol
        return await self._probe_native_upstream()

    async def _probe_native_upstream(self) -> bool:
        """Can this harness's bytes go upstream untouched, on either path?

        Asked before the sandbox is probed at all, because a gateway that does
        not serve the protocol rules out verbatim forwarding from anywhere --
        the host's pull loop included. Getting this wrong on the pull path is
        the quieter failure of the two: ``_call_upstream`` hands the CLI a 404
        *body*, so the relay records a response returned and the harness dies
        several turns later with a message that reads like an outage.
        """
        if self.protocol is None or not relay_translation.speaks_natively(
            self.protocol, self.model
        ):
            return False
        return await asyncio.to_thread(
            gateway_exposes, self.protocol, self.model
        )

    async def _probe_mode(self) -> str:
        """Check sandbox access and protocol support before choosing how to route requests."""
        if not self.native or current_model_policy():
            # 有模型配置时由宿主机转发：模型名、输出上限和 effort 要在出站前改写，
            # key 也不进沙箱。
            return "pull"
        native = _upstream_url(self.protocol, self.model)
        probe = (
            "import json,urllib.request,urllib.error\n"
            f"req=urllib.request.Request({native!r},"
            "data=json.dumps({'model':'life-arena-probe','messages':[]}).encode(),"
            "headers={'Content-Type':'application/json'},method='POST')\n"
            "try: urllib.request.urlopen(req,timeout=15); print('DIRECT')\n"
            "except urllib.error.HTTPError as e:"
            " print('PULL' if e.code == 404 else 'DIRECT')\n"
            "except Exception: print('PULL')\n"
        )
        remote = f"{REMOTE_ROOT}/probe.py"
        await self.environment.upload_file(
            self._local_file("probe.py", probe), remote
        )
        try:
            result = await self.environment.exec(
                f"python3 {remote} 2>/dev/null", timeout_sec=40
            )
        except Exception:  # noqa: BLE001
            return "pull"
        return "direct" if "DIRECT" in result.stdout else "pull"

    def _local_file(self, name: str, text: str) -> Path:
        path = Path(self._temporary.name) / name
        path.write_text(text, encoding="utf-8")
        return path

    def _relay_env(self) -> list[str]:
        """Environment for the relay process only.

        Passed on the relay's own command line rather than exported into the
        sandbox, so the agent's shell never carries the credential: an entrant
        that lists its environment finds only the localhost base URL. This does
        not stop one that goes reading /proc, and is not meant to -- the threat
        being managed is an accident, not an adversary.
        """
        values = {
            "LIFE_ARENA_RELAY_MODE": self.mode,
            "LIFE_ARENA_RELAY_MODEL": self.model,
        }
        # The relay runs inside the sandbox, so its patience is set here or
        # not at all: exporting the variable on the host reaches the bridge
        # and stops there. It has to be at least as large as this process's
        # own upstream timeout, or the in-sandbox side gives up first and the
        # CLI reports a connection failure with no status code.
        values["LIFE_ARENA_RELAY_TIMEOUT_SEC"] = str(
            max(_upstream_timeout() + 300,
                int(os.environ.get("LIFE_ARENA_RELAY_TIMEOUT_SEC", "900"))))
        if policy := current_model_policy():
            clock = policy["transport"]
            values["LIFE_ARENA_KEEPALIVE_AFTER_SEC"] = str(clock["keepalive_sec"])
            values["LIFE_ARENA_KEEPALIVE_EVERY_SEC"] = str(clock["keepalive_sec"])
            # Same two names _validate accepts on the host: the harness sends
            # the API name, and the relay checks the lease before we see it.
            profile = policy["profile"]
            if relay_translation.bare_model(profile["name"]) == self.model:
                values["LIFE_ARENA_RELAY_API_MODEL"] = relay_translation.bare_model(
                    profile["api_model"])
        if self.mode == "direct":
            # Per-model, not a fixed gateway: the two carry disjoint rosters
            # and sending a model to the wrong one is a 400 that reads like an
            # outage. Same routing the pull path uses.
            values["LIFE_ARENA_RELAY_UPSTREAM"] = _upstream_base(self.model)
            values["LIFE_ARENA_RELAY_KEY"] = _upstream_key(self.model)
        return [f"{name}={shlex.quote(value)}" for name, value in values.items()]

    async def _watch(self) -> None:
        """Report progress in direct mode, where no request passes through us."""
        while not self._stop.is_set():
            try:
                result = await self.environment.exec(
                    f"cat {REMOTE_COUNTER} 2>/dev/null", timeout_sec=15
                )
                if result.return_code == 0 and result.stdout.strip():
                    seen = json.loads(result.stdout)
                    if seen.get("requests", 0) != self._requests:
                        self._requests = int(seen["requests"])
                        path = _normalise_path(str(seen.get("path", ""))) or "native API"
                        self._write_progress(f"模型调用中 · {path} #{self._requests}")
            except Exception:  # noqa: BLE001
                # Progress is cosmetic; a hiccup reading it must not fail a
                # trial that is otherwise running fine.
                pass
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=PROGRESS_POLL_SEC)
            except TimeoutError:
                pass

    def _warn_if_cramped(self) -> None:
        """Warn when the relay temporary directory has too little free space."""
        try:
            usage = shutil.disk_usage(self._temporary.name)
        except OSError:
            return                      # 量不到就算了,不能因为探测失败而失败
        if usage.free < _CRAMPED_BYTES:
            self._log(
                "model relay: 暂存目录 %s 只剩 %.1f GB,"
                "设 LIFE_ARENA_RELAY_ROOT 指到别处",
                self._temporary.name, usage.free / 1024 ** 3)

    def _log(self, message: str, *args) -> None:
        logger = getattr(self.environment, "logger", None)
        if logger is not None:
            logger.info(message, *args)

    async def __aexit__(self, *exc_info):
        try:
            await self._stop_relay(*exc_info)
        finally:
            self._temporary.cleanup()

    async def _stop_relay(self, *exc_info):
        self._stop.set()
        if self._worker:
            try:
                await self._worker
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                # 别盖掉正在传播的那个异常。泵死于一小时前的 502，而 agent 刚
                # 因为 "Request timed out" 退出——harbor 已经把后者正确分类成
                # NetworkConnectionError 了，这里一抛就把「死因的死因」顶上去，
                # exception_stats 里记的是错的那个。
                #
                # 还有个副作用：原来这一行抛出去，下面 relay 的用量统计就再也
                # 打不出来了。
                if exc_info and exc_info[0] is not None:
                    self._log("model relay: 泵早先已经死了（%s: %s），"
                              "不覆盖正在传播的 %s",
                              type(exc).__name__, str(exc)[:200],
                              exc_info[0].__name__)
                else:
                    raise
        await self.environment.exec(
            f"test ! -f {REMOTE_ROOT}/server.pid || "
            f"kill $(cat {REMOTE_ROOT}/server.pid) 2>/dev/null || true",
            timeout_sec=10,
        )
        if self._request_bytes:
            ordered = sorted(self._request_bytes)
            self._log(
                "model relay: %d requests, median %dKB, p90 %dKB, max %dKB",
                len(ordered), ordered[len(ordered) // 2] // 1024,
                ordered[int(len(ordered) * 0.9) - 1] // 1024,
                ordered[-1] // 1024)

    async def _serve(self) -> None:
        # Retry transient control-plane failures without abandoning the request pump.
        failures = 0
        while not self._stop.is_set():
            # %s 顺路把大小带出来。download_file 拿不到 size 就得自己探一次，
            # 而这条路是每个模型请求都要走的——多一个往返就是给每次模型调用
            # 加延迟。请求名是 32 位 hex，不会有空格。
            try:
                result = await self.environment.exec(
                    f"find {REMOTE_ROOT}/requests -maxdepth 1 -type f "
                    "-name '*.json' -printf '%s %f\\n'",
                    timeout_sec=15,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                failures += 1
                # 头几次和之后每 20 次记一条：断供期可能持续几十分钟，
                # 0.25 秒一行会把日志淹掉，而完全不记就又回到"没人看见"。
                if failures <= 3 or failures % 20 == 0:
                    self._log("model relay: 轮询第 %d 次失败，继续重试 —— %s: %s",
                              failures, type(exc).__name__, str(exc)[:200])
                # 退避到 4 秒封顶：控制面 502 通常几秒就好，一直 0.25 秒打
                # 只是在帮着把它打死。
                delay = min(0.25 * 2 ** min(failures, 4), 4.0)
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=delay)
                except TimeoutError:
                    pass
                continue
            if failures:
                self._log("model relay: 轮询在第 %d 次失败后恢复", failures)
                failures = 0
            if result.return_code == 0:
                for line in result.stdout.splitlines():
                    size, _, name = line.partition(" ")
                    if not REQUEST_NAME.fullmatch(name):
                        continue
                    await self._handle(name, int(size) if size.isdigit() else None)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=0.25)
            except TimeoutError:
                pass

    async def _handle(self, name: str, size: int | None = None) -> None:
        # A poll can repeat a filename, including within the same listing.
        # Serialize by ID and never regenerate an already handled request.
        async with self._request_locks.setdefault(name, asyncio.Lock()):
            await self._handle_admitted(name, size)

    async def _remove_remote_request(self, name: str) -> None:
        try:
            result = await self.environment.exec(
                f"rm -f {REMOTE_ROOT}/requests/{name}", timeout_sec=10)
            if result.return_code != 0:
                self._log("model relay: request_remove_failed id=%s return_code=%s",
                          name, result.return_code)
        except Exception as exc:
            self._log("model relay: request_remove_failed id=%s error=%s",
                      name, type(exc).__name__)

    async def _publish_cached_response(self, name: str, source: Path) -> None:
        # Parse before publishing: damaged local evidence must not reach the CLI.
        def validate():
            response = json.loads(source.read_text(encoding="utf-8"))
            base64.b64decode(response["body"], validate=True)
            int(response["status"])
        await asyncio.to_thread(validate)
        remote_temporary = f"{REMOTE_ROOT}/responses/.{name}"
        remote_response = f"{REMOTE_ROOT}/responses/{name}"
        await self.environment.upload_file(source, remote_temporary)
        result = await self.environment.exec(
            f"mv {remote_temporary} {remote_response}", timeout_sec=10)
        if result.return_code != 0:
            raise RuntimeError("failed to publish sandbox relay response")

    @staticmethod
    def _write_reply_once(path: Path, response: dict) -> None:
        # Exclusive creation prevents accidental overwrite even if a future
        # caller bypasses the in-memory guard. Publish only after write+fsync.
        temporary = path.with_name('.publish-'+uuid.uuid4().hex)
        try:
            with temporary.open("x", encoding="utf-8") as handle:
                json.dump(response, handle)
                handle.flush()
                os.fsync(handle.fileno())
            # link 是排他、原子的发布：目标已存在就报错，不覆盖第一次回答。
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    async def _handle_admitted(self, name: str, size: int | None = None) -> None:
        # A retry may only replay the first reply. The cache lives for this bridge's lifetime.
        directory = Path(self._temporary.name)
        cached = directory / ".replies" / name
        if name in self._handled_requests:
            self._log("model relay: duplicate_request id=%s action=replay_first_response", name)
            await self._remove_remote_request(name)
            try:
                await self._publish_cached_response(name, cached)
            except Exception as exc:
                self._log("model relay: replay_failed id=%s error=%s; refusing regeneration",
                          name, type(exc).__name__)
            return
        self._handled_requests.add(name)
        self._requests += 1
        local_request = directory / f"request-{name}"
        remote_request = f"{REMOTE_ROOT}/requests/{name}"
        try:
            if size is not None and _download_takes_size(type(self.environment)):
                await self.environment.download_file(
                    remote_request, local_request, size=size)
            else:
                await self.environment.download_file(
                    remote_request, local_request)
            # Measure all request sizes, including those below the chunking threshold.
            self._request_bytes.append(size if size is not None
                                       else local_request.stat().st_size)
            await self._remove_remote_request(name)
            request = await asyncio.to_thread(lambda:json.loads(local_request.read_text(encoding="utf-8")))
            path = _normalise_path(str(request.get("path", "")))
            label = path or "native API"
            native = self.native and path == self.protocol
            mode = "" if native else " · 协议转换"
            self._write_progress(f"等待模型回应 · {label}{mode} #{self._requests}")
            if native:
                # Byte-for-byte forwarding keeps provider fields intact, which
                # Claude's signed reasoning_details require on the next turn.
                response = await asyncio.to_thread(
                    _call_upstream, request, self.model
                )
            else:
                factory = functools.partial(_call_translated, request, self.model)
                if os.environ.get('LIFE_ARENA_RELAY_TRANSLATION_WORKER') == '1':
                    from .async_translation import translate
                    response = await translate(factory)
                else:
                    response = await factory()
            # An upstream 4xx/5xx comes back as a *body*, not an exception, so
            # reporting every one of them as "returned" is how a gateway that
            # 404s each turn reads like a healthy relay right up until the
            # harness gives up.
            status = int(response.get("status", 0))
            self._write_progress(
                f"模型回应已返回 · #{self._requests}"
                if status < 400
                else f"网关返回 {status} · #{self._requests}"
            )
        except Exception as exc:  # noqa: BLE001
            response = _error(502, f"model relay bridge failed: {type(exc).__name__}")
        finally:
            try:
                local_request.unlink(missing_ok=True)
            except OSError as exc:
                self._log("model relay: scratch cleanup failed: %s", type(exc).__name__)
        try:
            cached.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(self._write_reply_once, cached, response)
            await self._publish_cached_response(name, cached)
        except Exception as exc:  # noqa: BLE001
            # 这一条请求丢了，但泵要活着：沙箱侧的 CLI 会自己重试，而泵一死
            # 就再也没人搬运，整条 run 只能等超时。
            self._log("发布响应失败，这一条丢弃，泵继续：%s: %s",
                      type(exc).__name__, exc)

    def _write_progress(self, note: str) -> None:
        if self.progress_path is None:
            return
        # No denominator, deliberately. This counter is relay *requests*, not
        # agent steps, and there is no ceiling on it that we set -- the CLI
        # stops on its own turn cap or on harbor's clock. It used to write a
        # flat 120, which the UI rendered as "第 74/120 步" on a run whose real
        # cap was 400 and whose unit was not steps at all. A number nobody can
        # act on is worse than no number.
        payload = {
            "step": self._requests,
            "max_steps": None,
            "elapsed_sec": time.monotonic() - self._started,
            "note": note,
        }
        temporary = self.progress_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(self.progress_path)
