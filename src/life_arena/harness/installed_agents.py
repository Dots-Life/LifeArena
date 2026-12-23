"""Transport-only adapters for Harbor's installed CLI agents.

The CLI harnesses run inside a sandbox, which may not be able to reach the
model gateway directly (E2B, for instance, cannot resolve a private gateway
address). These subclasses point the native protocol at a localhost relay
without changing prompts, tools, planning or trajectories.
"""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
from typing import Any

from harbor.agents.installed.claude_code import ClaudeCode
from harbor.agents.installed.codex import Codex
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from life_arena.harness import relay_translation
from life_arena.harness import claude_code_policy
from life_arena.runtime.model_context import MODEL_POLICY_UNSET, current_model_policy
from life_arena.harness.sandbox_model_bridge import LOCAL_BASE_URL, SandboxModelBridge

# CC 的 Bun fetch 有独立 idle 超时，CLI 的流式超时变量无法关闭它。
# Agent 安装前上传 preload，执行时由 SharedClaudeCodeMixin 注入超时设置。
_BUN_PRELOAD_REMOTE = "/tmp/life-arena-bun-llm-timeout.mjs"
_BUN_PRELOAD_LOCAL = Path(__file__).with_name("bun_llm_timeout.mjs")


def _merged(extra_env: dict[str, str] | None, **values: str) -> dict[str, str]:
    return {**(extra_env or {}), **values}


# Server-side tools cannot be translated into local tool calls. Disable them before the model runs.
DISALLOWED_TOOLS = ",".join(claude_code_policy.DEFAULT_DISALLOWED_TOOLS)


# Re-export for callers that inspect recorded CC terminal events.
from life_arena.harness.cc_context import (  # noqa: F401 -- re-exported
    final_result_event as _final_result_event, ClaudeCodeApiError,
)


class ArenaClaudeCode(claude_code_policy.SharedClaudeCodeMixin, ClaudeCode):
    def __init__(self, logs_dir: Path, *args: Any, extra_env=None,
                 behavior=None, model_alias: str | None = None, model_policy=MODEL_POLICY_UNSET, model_route=None, setting_sources=None,
                 tools=None, model_retries=None, **kwargs: Any):
        if args:
            raise TypeError("Claude Code configuration must use named fields")
        for name, value in (("setting_sources", setting_sources), ("tools", tools), ("model_retries", model_retries)):
            if value is not None:
                kwargs[name] = value
        model = kwargs.get("model_name")
        if "shared_behavior" in kwargs:
            raise ValueError("shared_behavior has been removed; use the common behavior contract")
        profile, kwargs = claude_code_policy.normalize_kwargs(
            {**kwargs, **({"behavior": behavior} if behavior is not None else {})}, extra_env)
        if profile.model is None:
            profile = profile.model_copy(update={"model": model})
        self._model_policy = current_model_policy() if model_policy is MODEL_POLICY_UNSET else model_policy
        self._model_route = model_route
        self._relay_model = model_alias or model or profile.model or ""
        home = "/tmp/life-cc-home-" + hashlib.sha256(str(logs_dir).encode()).hexdigest()[:32]
        self.initialize_behavior(logs_dir, profile, binding={
            "home": home, "path": "/usr/local/bin:/usr/bin:/bin",
            "base_url": LOCAL_BASE_URL, "auth": "life-arena-local-relay", "preload": _BUN_PRELOAD_REMOTE}, **kwargs)

    async def install(self, environment: BaseEnvironment) -> None:
        # Upload the preload script before the CLI bootstrap can reference it.
        await environment.upload_file(_BUN_PRELOAD_LOCAL, _BUN_PRELOAD_REMOTE)
        await super().install(environment)

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        from life_arena.runtime.model_context import model_policy_scope
        from life_arena.harness.managed_mcp import managed_services
        with model_policy_scope(self._model_policy,self._model_route):
            async with managed_services(self, environment):
                await self._run_with_bridge(instruction, environment, context)

    async def _run_with_bridge(self, instruction, environment, context):
        async with SandboxModelBridge(
            environment,
            self._relay_model,
            self.logs_dir / "progress.json",
            protocol=relay_translation.ANTHROPIC_MESSAGES,
            relay_root=self.logs_dir.parent,
        ):
            # Fail early if the preload needed to override Bun’s idle timeout is missing.
            if not _BUN_PRELOAD_LOCAL.is_file():
                raise RuntimeError(
                    f"缺少 {_BUN_PRELOAD_LOCAL.name}:没有它 CC 的每次模型调用"
                    "都会在 300 秒被 Bun 内置的 fetch idle 掐断,而且报出来的是"
                    "超时不是缺文件")
            await environment.upload_file(_BUN_PRELOAD_LOCAL, _BUN_PRELOAD_REMOTE)
            await super().run(instruction, environment, context)


class ArenaCodex(Codex):
    def __init__(
        self,
        logs_dir: Path,
        *args: Any,
        extra_env: dict[str, str] | None = None,
        shared_behavior: bool = False,
        shared_model: str | None = None,
        shared_model_name: str | None = None,
        shared_transport: dict | None = None,
        model_retries: int = 3,
        model_policy=MODEL_POLICY_UNSET,
        model_route=None,
        **kwargs: Any,
    ) -> None:
        if shared_behavior and not (shared_model and shared_model_name and shared_transport):
            raise ValueError("shared native behavior must come from the complete common configuration")
        self._model_policy = current_model_policy() if model_policy is MODEL_POLICY_UNSET else model_policy
        self._model_route = model_route
        self._shared_behavior = shared_behavior
        self._shared_model = shared_model
        self._shared_model_name = shared_model_name
        self._shared_model_retries = model_retries
        self._shared_transport = shared_transport or {}
        scope = hashlib.sha256(str(logs_dir).encode()).hexdigest()[:32]
        self._shared_home = f"/tmp/life-codex-user-{scope}"
        if shared_behavior:
            self._REMOTE_CODEX_HOME = PurePosixPath(f"/tmp/life-codex-home-{scope}")
            self._REMOTE_CODEX_SECRETS_DIR = PurePosixPath(f"/tmp/life-codex-auth-{scope}")
        if not shared_behavior:
            # 和 claude-code 默认禁 WebSearch 同一个理由（见 DISALLOWED_TOOLS）：评测结果
            # 不能取决于当天网上搜到了什么。显式传了 web_search 的以传的值为准。
            kwargs.setdefault("web_search", "disabled")
        super().__init__(
            logs_dir,
            *args,
            extra_env=_merged(
                extra_env,
                OPENAI_API_KEY="life-arena-local-relay",
                OPENAI_BASE_URL=LOCAL_BASE_URL,
            ),
            **kwargs,
        )

    def _env_sources(self):
        return (self._extra_env,) if self._shared_behavior else super()._env_sources()

    def _resolve_auth_json_path(self):
        return None if self._shared_behavior else super()._resolve_auth_json_path()

    def _build_effective_config(self, openai_base_url=None):
        config = super()._build_effective_config(openai_base_url)
        if self._shared_behavior:
            config["model_provider"] = "life_runtime"
            config["model_providers"] = {"life_runtime": {"name": "life_runtime", "base_url": LOCAL_BASE_URL, "env_key": "OPENAI_API_KEY", "wire_api": "responses", "requires_openai_auth": False, "supports_websockets": False, "request_max_retries": self._shared_model_retries, "stream_max_retries": self._shared_model_retries, "stream_idle_timeout_ms": self._shared_transport["client_idle_timeout_sec"] * 1000}}
        return config

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        if self._shared_behavior:
            env = {**(env or {}), "HOME": self._shared_home, "PATH": "/usr/local/bin:/usr/bin:/bin", "CODEX_HOME": self._REMOTE_CODEX_HOME.as_posix()}
            command = 'mkdir -p "$HOME" && ' + command
        return await super().exec_as_agent(environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec)

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        from life_arena.runtime.model_context import model_policy_scope
        with model_policy_scope(self._model_policy,self._model_route):
            await self._run_with_bridge(instruction, environment, context)

    async def _run_with_bridge(self, instruction, environment, context):
        if self._shared_behavior:
            self.model_name = self._shared_model
        async with SandboxModelBridge(
            environment,
            self._shared_model_name if self._shared_behavior else (self.model_name or ""),
            self.logs_dir / "progress.json",
            protocol=relay_translation.OPENAI_RESPONSES,
            relay_root=self.logs_dir.parent,
        ):
            await super().run(instruction, environment, context)
