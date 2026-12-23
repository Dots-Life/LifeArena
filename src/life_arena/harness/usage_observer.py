"""透明记录上游 usage；转换与 token 统计完全交给上游 LiteLLM。"""
from __future__ import annotations
from typing import Any
import json

import httpx


class _UpstreamUsage:
    """Observe response usage without retaining request bodies."""

    __slots__ = ("usage", "content_encoding")

    def __init__(self) -> None:
        self.usage: dict[str, Any] | None = None
        self.content_encoding = "identity"

    def note(self, raw: bytes) -> None:
        """Extract usage from an SSE data line or a complete JSON response."""
        if not any(key in raw for key in (b'"prompt_tokens"', b'"input_tokens"', b'"output_tokens"')):
            return
        text = raw.strip()
        if text.startswith(b"data:"):
            text = text[5:].strip()
        try:
            obj = json.loads(text)
        except (ValueError, UnicodeDecodeError):
            return
        usage = obj.get("usage") if isinstance(obj, dict) else None
        for owner in ("response", "message"):  # Responses 的 response.completed；Anthropic 的 message_start
            if usage is None and isinstance(obj, dict) and isinstance(obj.get(owner), dict):
                usage = obj[owner].get("usage")
        if isinstance(usage, dict) and any(
                usage.get(key) for key in ("prompt_tokens", "input_tokens", "output_tokens")):
            self.usage = {**(self.usage or {}), **usage}


class _UsageTeeStream(httpx.AsyncByteStream):
    """字节原样往下传，顺手把带 usage 的那一行记下来。一个字节都不改。"""

    def __init__(self, inner: Any, capture: _UpstreamUsage, decoder=None) -> None:
        self._inner, self._capture = inner, capture
        self._decoder = decoder

    async def __aiter__(self):
        # 非流式是一整个 JSON body；流式是一行一行的 SSE。按第一个非空块定。
        mode: str | None = None
        partial = b""
        body: list[bytes] = []
        def observe(chunk):
            nonlocal mode, partial
            if mode is None and chunk.strip():
                mode = "json" if chunk.lstrip()[:1] == b"{" else "lines"
            if mode == "json":
                body.append(chunk)
            else:
                partial += chunk
                *lines, partial = partial.split(b"\n")
                for line in lines:
                    self._capture.note(line)
        async for chunk in self._inner:
            observe(self._decoder.decode(chunk) if self._decoder else chunk)
            yield chunk  # 下游仍收到原始字节，照常由自己的 HTTPX 解码。
        if self._decoder:
            observe(self._decoder.flush())
        if mode == "json":
            self._capture.note(b"".join(body))
        elif partial:
            self._capture.note(partial)

    async def aclose(self) -> None:
        close = getattr(self._inner, "aclose", None)
        if close is not None:
            await close()


class _UsageCaptureTransport(httpx.AsyncBaseTransport):
    def __init__(self, inner: httpx.AsyncBaseTransport, capture: _UpstreamUsage) -> None:
        self._inner, self._capture = inner, capture

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self._inner.handle_async_request(request)
        self._capture.content_encoding = response.headers.get("content-encoding", "identity")
        # 独立 HTTPX 解码器复用 gzip/deflate/br/zstd 与多层编码的既有实现。
        # 用新的响应对象，避免复用可能已被 MockTransport 消费的解码器状态。
        observer = httpx.Response(response.status_code, headers=response.headers,
                                  stream=response.stream)
        decoder = observer._get_content_decoder()
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            stream=_UsageTeeStream(response.stream, self._capture, decoder),
            extensions=response.extensions,
        )

    async def aclose(self) -> None:
        await self._inner.aclose()
