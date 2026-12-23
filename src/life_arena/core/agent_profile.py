"""公共 native agent 行为契约；不依赖留档与导出实现。"""

from __future__ import annotations
from typing import Any, Literal
from pydantic import Field, model_validator
from life_arena.core.model_profile import Settings

# Numeric token ceilings are public configuration, not API credentials.
TOKEN_BUDGET_ENV = frozenset({
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
    "MAX_THINKING_TOKENS",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
    "CLAUDE_CODE_AUTO_COMPACT_WINDOW",
})

MANAGED_ENV = frozenset(
    {
        "LIFE_AGENT_MODEL_POLICY",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
        "CLAUDE_CONFIG_DIR",
        "BUN_OPTIONS",
        "LLM_CLIENT_TIMEOUT_SEC",
        "CLAUDE_STREAM_IDLE_TIMEOUT_MS",
        "CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS",
        "CLAUDE_CODE_MAX_RETRIES",
        "TRAJECTORY_ID",
        "EXTRA_BODY",
        "HOME",
        "PATH",
        "ANTHROPIC_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "CLAUDE_CODE_SUBAGENT_MODEL",
        "CLAUDE_FORCE_OAUTH",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "AWS_BEARER_TOKEN_BEDROCK",
    }
)


class ManagedMCPService(Settings):
    """Executor-owned per-trial service; no code/credentials in task assets."""
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    archives: list[str] = Field(min_length=1)
    launcher: str
    port: int = Field(ge=1024, le=65535)
    expected_tools: list[str] = Field(min_length=1)


class HarnessProfile(Settings):
    adapter: str
    version: str
    prompt_template_path: str | None = Field(default=None, min_length=1)
    settings: dict[str, Any] = Field(default_factory=dict)
    tools: list[str] | None = None
    allowed_tools: list[str] | None = None
    disallowed_tools: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    mcp_servers: list[dict[str, Any]] = Field(default_factory=list)
    max_turns: int | None = Field(default=None, gt=0)
    model_retries: int = Field(default=3, ge=0)
    setting_sources: list[Literal["user", "project", "local"]] = Field(
        default_factory=list
    )
    cli_options: dict[str, Any] = Field(default_factory=dict)
    managed_mcp_services: list[ManagedMCPService] = Field(default_factory=list)
    no_new_privileges: bool = False

    @model_validator(mode="after")
    def settings_ownership(self):
        if self.managed_mcp_services:
            if self.adapter != "claude_code" or not self.no_new_privileges:
                raise ValueError("managed MCP currently requires Claude Code with no_new_privileges")
            if "user" not in self.setting_sources:
                raise ValueError("managed MCP requires the isolated user setting source")
            names=[s.name for s in self.managed_mcp_services]
            ports=[s.port for s in self.managed_mcp_services]
            if len(set(names))!=len(names) or len(set(ports))!=len(ports):
                raise ValueError("managed MCP service names and ports must be unique")
        env = self.settings.get("env", {})
        if not isinstance(env, dict):
            raise ValueError("harness.settings.env must be an object")
        conflicts = MANAGED_ENV.intersection(env)
        if conflicts:
            raise ValueError(
                f"harness settings override runtime-owned fields: {sorted(conflicts)}"
            )
        if "model" in self.settings:
            raise ValueError("harness.settings.model is owned by the model profile")
        permissions = self.settings.get("permissions", {})
        if isinstance(permissions, dict) and any(
            k in permissions for k in ("allow", "deny")
        ):
            raise ValueError(
                "use allowed_tools/disallowed_tools instead of settings.permissions allow/deny"
            )
        return self
