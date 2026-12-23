"""Local-only HTTP endpoint used by an installed harness inside its sandbox.

This file is uploaded into the sandbox by ``SandboxModelBridge``.  The harness
points its native protocol at it, so everything here is transport: prompts,
tools, context management and trajectories stay untouched.

Two ways out, chosen by the bridge at startup:

``direct``
    The sandbox can route to the model gateway itself,
    so this process forwards straight upstream and hands the response back
    byte for byte -- once it is whole (see ``_forward``: a stream cut short is
    turned into a 502 the harness retries, not passed on as an answer).

``pull``
    The sandbox cannot reach the model gateway (on E2B, a third-party cloud,
    a private gateway address does not resolve).  Requests become files for the
    trusted host-side bridge to collect through the sandbox control plane.

Both modes enforce the same thing, which is the one piece of policy that is not
transport: a side may only call the exact model it was leased.  That invariant
is what lets a battle claim the only difference is the model, so it lives here
rather than in the harness, which we do not modify.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path("/tmp/life-arena-model-relay")
REQUESTS = ROOT / "requests"
RESPONSES = ROOT / "responses"
COUNTER = ROOT / "requests.json"
# Bound request size. Screenshots retained across turns can make later requests much larger.
MAX_BODY = 256 * 1024 * 1024

#: Allow enough time for a complete upstream response before giving up.
try:
    _UPSTREAM_TIMEOUT = max(60, int(os.environ.get("LIFE_ARENA_RELAY_TIMEOUT_SEC", "900")))
except ValueError:
    _UPSTREAM_TIMEOUT = 900

# Limit the wait for replies from the host bridge.
_PULL_WAIT = max(60, int(os.environ.get("LIFE_ARENA_PULL_WAIT_SEC", "1800")))

#: SSE comments keep streaming clients connected during long requests.
#: Delay the first one because it commits the HTTP status before the upstream responds.
_KEEPALIVE_AFTER = max(5, int(os.environ.get("LIFE_ARENA_KEEPALIVE_AFTER_SEC", "240")))
_KEEPALIVE_EVERY = max(1, int(os.environ.get("LIFE_ARENA_KEEPALIVE_EVERY_SEC", "10")))

MODE = os.environ.get("LIFE_ARENA_RELAY_MODE", "pull")
EXPECTED_MODEL = os.environ.get("LIFE_ARENA_RELAY_MODEL", "")
#: The harness is told to send the model's API name, which for some models is
#: not the name the lease is held under (a versioned arena id whose vendor API
#: name carries no version). The bridge passes both and the lease covers both, the same
#: two names its host-side check accepts.
LEASED_MODELS = {name for name in (
    EXPECTED_MODEL, os.environ.get("LIFE_ARENA_RELAY_API_MODEL", "")) if name}
UPSTREAM = os.environ.get("LIFE_ARENA_RELAY_UPSTREAM", "").rstrip("/")
CREDENTIAL = os.environ.get("LIFE_ARENA_RELAY_KEY", "")

#: Stripped before forwarding: hop-by-hop headers, and anything carrying the
#: caller's own idea of authentication -- the relay supplies its own.
DROP_HEADERS = {
    "authorization", "x-api-key", "host", "content-length",
    "connection", "accept-encoding",
}

_served = 0


def _upstream_url(path: str) -> str:
    if not UPSTREAM:
        raise RuntimeError("LIFE_ARENA_RELAY_UPSTREAM is required")
    if UPSTREAM.endswith("/v1") and path.startswith("v1/"):
        return f"{UPSTREAM}/{path[3:]}"
    return f"{UPSTREAM}/{path}"


#: The API surface a harness is leased. Prefixes, not exact paths: an exact
#: allowlist was tried and 404'd ``/v1/messages/count_tokens``, after which
#: Claude Code silently fell back to estimating its own context -- so anything
#: *under* the protocol the harness speaks is in.
#:
#: What is out is everything else on that host. In direct mode this process
#: attaches the arena's gateway credential to whatever it forwards, so an
#: unrestricted path turns a localhost port inside the sandbox into an
#: authenticated proxy for the whole gateway -- and the entrant has a shell.
#: The host-side bridge has always been strict here (``_normalise_path``);
#: this is that same rule, applied where direct mode can also see it.
ALLOWED_PREFIXES = ("v1/messages", "v1/responses")


def _allowed_path(raw: str) -> str | None:
    """The upstream path for this request, or None if it is not leased.

    Dot segments are rejected rather than resolved: ``v1/messages/../../x``
    passes a naive prefix test and is normalised by the far end into
    something entirely different, which is the whole trick.
    """
    clean = raw.split("?", 1)[0].strip("/")
    segments = clean.split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        return None
    # 与宿主桥的 _normalise_path 同款宽容：CLI 拿到的 base 不带 /v1（codex
    # 发裸 "responses"），收窄面时把这层规范化丢了，等于把 codex 全体关在
    # 门外——收窄后的第一批 codex 运行整场 404。补 v1/ 前缀后再过白名单。
    if clean.split("/")[0] in ("messages", "responses"):
        clean = "v1/" + clean
    return clean if any(
        clean == prefix or clean.startswith(prefix + "/")
        for prefix in ALLOWED_PREFIXES
    ) else None


def _leased_model(body: bytes) -> str | None:
    """The model this request asks for, or None if it is not a model call.

    Endpoints that carry no model (token counting, capability probes) are
    forwarded untouched: there is nothing to lease-check, and 404-ing them
    would change how the harness manages its own context.
    """
    try:
        payload = json.loads(body)
    except (ValueError, json.JSONDecodeError):
        return None
    model = payload.get("model") if isinstance(payload, dict) else None
    return model if isinstance(model, str) else None


def _truncated_reason(request_body: bytes, status: int, content: bytes) -> str | None:
    """Why a 200 answer to a model call is not a whole answer, or None.

    Only successful model calls are judged: an error body is passed on as the
    upstream wrote it, and anything that is not a Messages call is not ours to
    second-guess. A streamed Messages answer ends with ``message_stop``; one
    that does not was cut, whatever the transport said. A non-streamed one
    must at least be JSON.
    """
    if status != 200:
        return None
    try:
        payload = json.loads(request_body)
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or "messages" not in payload:
        return None
    if payload.get("stream"):
        if b"message_stop" not in content:
            return f"stream ended without message_stop after {len(content)} bytes"
        return None
    try:
        json.loads(content)
    except (ValueError, json.JSONDecodeError):
        return f"body is not JSON ({len(content)} bytes)"
    return None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args) -> None:
        return

    def _reject(self, status: int, detail: str) -> None:
        content = json.dumps({"error": {"message": detail}}).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            # The effective timeout rides along, because a value that is
            # merely believed to have arrived is how this side spent an
            # evaluation run giving up at 900s while the host thought it had
            # been told 2700: the variable is read inside the sandbox, and an
            # ``os.environ.get`` that finds nothing falls back to a value
            # that looks perfectly reasonable. Reading it back from the
            # consumer is the only check that can fail.
            payload = f"ok timeout={_UPSTREAM_TIMEOUT}".encode()
            self.send_response(200)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if MODE == "direct":
            if _allowed_path(self.path) is None:
                self._reject(404, "model relay endpoint is not allowed")
                return
            self._forward(b"")
            return
        # Pull mode has no way to carry a GET: the host bridge only replays
        # POST bodies. Nothing the harnesses need goes over GET today.
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        try:
            size = int(self.headers.get("content-length", "0"))
        except ValueError:
            self.send_error(400)
            return
        if size < 0 or size > MAX_BODY:
            self.send_error(413)
            return
        body = self.rfile.read(size) if size else b""

        if _allowed_path(self.path) is None:
            self._reject(404, "model relay endpoint is not allowed")
            return

        model = _leased_model(body)
        if model is not None and LEASED_MODELS and model not in LEASED_MODELS:
            self._reject(403, "model relay lease does not allow this model")
            return

        global _served
        _served += 1
        try:
            COUNTER.write_text(
                json.dumps({"requests": _served, "path": self.path}), encoding="utf-8"
            )
        except OSError:
            pass

        if MODE == "direct":
            self._forward(body)
        else:
            self._enqueue(body)

    def _forward(self, body: bytes) -> None:
        """Pass upstream's response through untouched, once it is whole.

        Only ever reached for a path ``_allowed_path`` has cleared; it is
        re-derived here rather than passed in so there is one definition of
        what the URL is built from.
        """
        path = _allowed_path(self.path)
        if path is None:  # defensive: both callers check first
            self._reject(404, "model relay endpoint is not allowed")
            return
        query = self.path.split("?", 1)[1] if "?" in self.path else ""
        url = _upstream_url(path) + (f"?{query}" if query else "")
        headers = {
            name: value
            for name, value in self.headers.items()
            if name.lower() not in DROP_HEADERS
        }
        if CREDENTIAL:
            headers["Authorization"] = f"Bearer {CREDENTIAL}"
        request = urllib.request.Request(
            url, data=body or None, headers=headers,
            method="POST" if body or self.command == "POST" else "GET",
        )
        # Longer than the CLI's own patience (``CLI_MODEL_TIMEOUT_MS``):
        # the relay must never be the hop that gives up first, or a slow
        # prefill surfaces as a 502 the CLI retries into the same wall.
        try:
            response = urllib.request.urlopen(request, timeout=_UPSTREAM_TIMEOUT)
        except urllib.error.HTTPError as exc:
            response = exc
        except Exception as exc:  # noqa: BLE001
            self._reject(502, f"model relay upstream failed: {type(exc).__name__}")
            return
        # Read the response before sending it so transport errors can still be reported to the client.
        with response:
            status = response.status
            upstream_headers = list(response.headers.items())
            try:
                content = response.read()
                error = None
            except Exception as exc:  # noqa: BLE001
                content, error = b"", exc
        if error is not None:
            self._reject(
                502, f"model relay upstream broke mid-response: {type(error).__name__}"
            )
            return
        reason = _truncated_reason(body, status, content)
        if reason:
            self._reject(502, f"model relay upstream response incomplete: {reason}")
            return
        self.send_response(status)
        for name, value in upstream_headers:
            if name.lower() in {"content-length", "transfer-encoding", "connection"}:
                continue
            self.send_header(name, value)
        self.send_header("content-length", str(len(content)))
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            # The harness gave up first. Its problem, not an error worth
            # turning into a trial failure.
            pass

    def _event(self, name: str, **fields: object) -> None:
        """One machine-readable line per countable event.

        Separate from the human-readable log on purpose. Counting predicates
        written against prose break silently when the prose is reworded, and
        a log line usually carries more than one phrase that matches -- this
        evening a ``grep -c 'POST#'`` over a log with an open line and a close
        line per request reported exactly double, three times, in three
        different scripts. The prose can say whatever reads best; anything
        anyone will ever count goes here instead.
        """
        parts = " ".join(f"{k}={v}" for k, v in fields.items())
        print(f"EVENT {name} {parts}".rstrip(), flush=True)

    def _enqueue(self, body: bytes) -> None:
        """Hand the request to the host bridge and wait for it to answer."""
        name = f"{uuid.uuid4().hex}.json"
        payload = {
            "path": self.path.split("?", 1)[0].strip("/"),
            "headers": dict(self.headers.items()),
            "body": base64.b64encode(body).decode("ascii"),
        }
        temporary = REQUESTS / f".{name}"
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(temporary, REQUESTS / name)

        # Only streaming clients can accept SSE keepalive frames.
        streaming = False
        try:
            streaming = bool(json.loads(body or b"{}").get("stream"))
        except Exception:  # noqa: BLE001
            pass

        response_path = RESPONSES / name
        deadline = time.monotonic() + _PULL_WAIT
        started = time.monotonic()
        headers_sent = False
        next_ping = started + _KEEPALIVE_AFTER
        while not response_path.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
            if not streaming or time.monotonic() < next_ping:
                continue
            try:
                if not headers_sent:
                    self._begin_stream()
                    headers_sent = True
                self._chunk(b": life-arena relay keepalive\n\n")
            except (BrokenPipeError, ConnectionResetError):
                self._event("keepalive_abandoned",
                            waited=int(time.monotonic() - started))
                return
            next_ping = time.monotonic() + _KEEPALIVE_EVERY

        waited = int(time.monotonic() - started)
        if not response_path.exists():
            self._event("upstream_timeout", waited=waited, streaming=streaming,
                        committed=headers_sent)
            self.log_message("model relay: 上游 %ds 未返回，放弃", waited)
            if headers_sent:
                # The status line went out at the first keepalive, so there is
                # no way back to a 504 here. Ending the stream cleanly is the
                # best of the remaining options: the CLI reports it as
                # ``no_events, StreamNoEventsError``, which is named and
                # greppable. Injecting an ``event: error`` instead was tried
                # and is worse -- it replaces that named code with a bare
                # ``other`` while still not being parsed as an error.
                self._end_stream()
            else:
                self.send_error(504)
            return

        try:
            response = json.loads(response_path.read_text(encoding="utf-8"))
            response_path.unlink(missing_ok=True)
            content = base64.b64decode(response["body"], validate=True)
        except Exception:  # noqa: BLE001
            self._event("response_unreadable", waited=waited,
                        committed=headers_sent)
            if headers_sent:
                self._end_stream()
            else:
                self.send_error(502)
            return

        status = int(response["status"])
        self._event("response", waited=waited, status=status,
                    bytes=len(content), streaming=streaming,
                    committed=headers_sent)
        if headers_sent:
            # A keepalive has already committed the HTTP status.
            if status >= 400:
                self.log_message(
                    "model relay: 上游 %d 到得太晚（%ds），已经发过保活，"
                    "状态码传不回去了", status, waited)
            self._chunk(content)
            self._end_stream()
            return
        self.send_response(status)
        self.send_header(
            "content-type", response.get("content_type", "application/json")
        )
        self.send_header("content-length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _begin_stream(self) -> None:
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        self._event("keepalive_started")

    def _chunk(self, payload: bytes) -> None:
        if not payload:
            return
        self.wfile.write(b"%x\r\n" % len(payload) + payload + b"\r\n")
        self.wfile.flush()

    def _end_stream(self) -> None:
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def main() -> None:
    REQUESTS.mkdir(parents=True, exist_ok=True)
    print(f"relay up, upstream timeout={_UPSTREAM_TIMEOUT}s", flush=True)
    RESPONSES.mkdir(parents=True, exist_ok=True)
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()


if __name__ == "__main__":
    main()
