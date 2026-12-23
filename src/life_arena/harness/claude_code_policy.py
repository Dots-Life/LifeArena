"""Claude Code 评测行为配置。"""
from __future__ import annotations

from life_arena.core.agent_profile import TOKEN_BUDGET_ENV

import shlex

from pydantic import Field
from life_arena.core.agent_profile import HarnessProfile
from life_arena.core.model_profile import Settings

DEFAULT_SETTING_SOURCES = ("user", "project", "local")
DEFAULT_DISALLOWED_TOOLS = ("WebSearch", "WebFetch")
DEFAULT_MAX_OUTPUT_TOKENS = 32000
DEFAULT_CONTEXT_TOKENS = 400000


class DeclaredSkillsMixin:
    """只注册声明的 skills，不继承沙箱用户目录的隐式副本。"""

    def _build_register_skills_command(self):
        # Harbor 在调用此钩子前复制 ~/.claude/skills。先清理目标，避免
        # 镜像预装内容（包括同名 skill 的额外文件）混入本次任务。
        reset = 'rm -rf -- "$CLAUDE_CONFIG_DIR/skills" && mkdir -p "$CLAUDE_CONFIG_DIR/skills"'
        configured = super()._build_register_skills_command()
        return reset + (f" && {configured}" if configured else "")


def wrap_no_new_privileges(command: str) -> str:
    # BaseInstalledAgent enables pipefail in its outer shell. Preserve that
    # contract across the additional shell so a failed CLI | tee stays failed.
    return "setpriv --no-new-privs -- /bin/bash -o pipefail -c " + shlex.quote(command)


def build_cli_flags(agent, *, setting_sources, tools=None) -> str:
    if isinstance(setting_sources, str) or any(
        source not in DEFAULT_SETTING_SOURCES for source in setting_sources
    ):
        raise ValueError("setting_sources must be a list of user/project/local")
    parts = []
    for flag in agent.CLI_FLAGS:
        value = agent._resolved_flags.get(flag.kwarg)
        if value is None:
            continue
        if flag.format is not None:
            parts.append(flag.format.format(value=shlex.quote(str(value))))
        elif flag.type == "bool":
            if value:
                parts.append(flag.cli)
        else:
            parts.append(f"{flag.cli} {shlex.quote(str(value))}")
    parts.append("--setting-sources " + shlex.quote(",".join(setting_sources)))
    if tools is not None:
        parts.append("--tools " + shlex.quote(",".join(tools)))
    return " ".join(parts)


# Agent behavior is independent of whether its HTTP endpoint records requests.


class ClaudeCodeBehavior(Settings):
    harness: HarnessProfile
    model: str | None = None
    max_output_tokens: int = Field(default=DEFAULT_MAX_OUTPUT_TOKENS, gt=0)
    client_idle_timeout_sec: int = Field(default=2100, gt=0)


def normalize_kwargs(options, env=None):
    """Resolve CLI and web options into the agent configuration."""
    import copy
    import os
    from pathlib import Path
    from life_arena.core.config_io import read_mapping
    from life_arena.harness.registry import CLAUDE_CODE
    values = copy.deepcopy(options)
    explicit = values.pop('behavior', None)
    if explicit is not None:
        behavior = ClaudeCodeBehavior.model_validate(explicit)
        profile = behavior.harness.model_dump(mode='json')
        output, idle = behavior.max_output_tokens, behavior.client_idle_timeout_sec
        model = behavior.model
    else:
        profile = dict(adapter='claude_code', version=CLAUDE_CODE.version,
            setting_sources=list(DEFAULT_SETTING_SOURCES),
            disallowed_tools=list(DEFAULT_DISALLOWED_TOOLS), settings={'env': {
                'CLAUDE_CODE_ATTRIBUTION_HEADER': os.environ.get('CLAUDE_CODE_ATTRIBUTION_HEADER', '0')}})
        output = int(os.environ.get('CLAUDE_CODE_MAX_OUTPUT_TOKENS', DEFAULT_MAX_OUTPUT_TOKENS))
        idle = 2100
        model = None
    for key in ['version', 'max_turns', 'setting_sources', 'prompt_template_path',
                'tools', 'allowed_tools', 'disallowed_tools', 'model_retries',
                'managed_mcp_services', 'no_new_privileges']:
        if key in values:
            item = values.pop(key)
            if key in {'tools','allowed_tools','disallowed_tools'} and isinstance(item, str):
                item = item.split(',') if item else []
            if key in {'setting_sources','disallowed_tools'} and item is None:
                item = list(DEFAULT_SETTING_SOURCES) if key == 'setting_sources' else []
            profile[key] = item
    if 'config' in values:
        config = values.pop('config')
        profile['settings'] = read_mapping(Path(config)) if isinstance(config,str) else copy.deepcopy(config or {})
    supplied = dict(env or {})
    if 'CLAUDE_CODE_MAX_OUTPUT_TOKENS' in supplied:
        output = int(supplied.pop('CLAUDE_CODE_MAX_OUTPUT_TOKENS'))
    if 'CLAUDE_CODE_MAX_RETRIES' in supplied:
        profile['model_retries'] = int(supplied.pop('CLAUDE_CODE_MAX_RETRIES'))
    elif explicit is None and 'model_retries' not in profile:
        profile['model_retries'] = int(os.environ.get('CLAUDE_CODE_MAX_RETRIES', '3'))
    settings = profile.setdefault('settings', {})
    settings['env'] = {**settings.get('env', {}), **supplied}
    settings['env'].setdefault('CLAUDE_CODE_ATTRIBUTION_HEADER', '0')
    context_tokens = str(DEFAULT_CONTEXT_TOKENS)
    settings['env'].setdefault('CLAUDE_CODE_MAX_CONTEXT_TOKENS', context_tokens)
    settings['env'].setdefault('CLAUDE_CODE_AUTO_COMPACT_WINDOW', context_tokens)
    from harbor.agents.installed.claude_code import ClaudeCode
    for flag in ClaudeCode.ENV_VARS:
        if flag.kwarg in values:
            item = values.pop(flag.kwarg)
            if item is not None:
                settings['env'][flag.env] = str(int(item)) if flag.type == 'int' else str(item)
        elif explicit is None and flag.env_fallback and flag.env_fallback in os.environ:
            settings['env'].setdefault(flag.env, os.environ[flag.env_fallback])
    cli_options = profile.setdefault('cli_options', {})
    for flag in ClaudeCode.CLI_FLAGS:
        if flag.kwarg in values:
            cli_options[flag.kwarg] = values.pop(flag.kwarg)
    if 'fallback_model' in cli_options:
        raise ValueError('fallback_model cannot override the configured model')
    result = ClaudeCodeBehavior(harness=HarnessProfile.model_validate(profile), model=model,
                               max_output_tokens=output, client_idle_timeout_sec=idle)
    return result, values


class SharedClaudeCodeMixin(DeclaredSkillsMixin):
    def initialize_behavior(self, logs_dir, behavior, *, binding, **kwargs):
        self.cc_behavior = ClaudeCodeBehavior.model_validate(behavior)
        self.cc_binding = dict(binding)
        self._cc_running = False
        profile = self.cc_behavior.harness
        if profile.adapter != 'claude_code':
            raise ValueError('Claude Code behavior requires the claude_code adapter')
        if (profile.skills or profile.mcp_servers or kwargs.get('skills_dir') or kwargs.get('mcp_servers')) and 'user' not in profile.setting_sources:
            raise ValueError('Harbor-installed skills/MCP require the isolated user setting source')
        owned = {'version', 'config', 'max_turns', 'allowed_tools', 'disallowed_tools', 'fallback_model'}
        allowed = {flag.kwarg for flag in self.CLI_FLAGS} - owned
        if invalid := set(profile.cli_options) - allowed:
            raise ValueError(f'unsupported or runtime-owned Claude CLI options: {sorted(invalid)}')
        self._output_token_limit = str(self.cc_behavior.max_output_tokens)
        kwargs.pop('model_name', None)
        super().__init__(logs_dir, model_name=self.cc_behavior.model,
            version=profile.version, prompt_template_path=profile.prompt_template_path,
            config=profile.settings, max_turns=profile.max_turns,
            allowed_tools=','.join(profile.allowed_tools) if profile.allowed_tools is not None else None,
            disallowed_tools=','.join(profile.disallowed_tools) or None,
            extra_env={**{key: value for key, value in profile.settings.get('env', {}).items()
                         if key not in {'BUN_OPTIONS', 'LLM_CLIENT_TIMEOUT_SEC'}},
                       'ANTHROPIC_API_KEY': binding['auth'], 'ANTHROPIC_AUTH_TOKEN': binding['auth'],
                       'ANTHROPIC_BASE_URL': binding['base_url'],
                       'CLAUDE_CODE_MAX_RETRIES': str(profile.model_retries)},
            **profile.cli_options, **kwargs)

    @property
    def extra_env(self):
        return {key: value for key, value in super().extra_env.items()
                if key not in TOKEN_BUDGET_ENV
                and not (key in {'ANTHROPIC_API_KEY','ANTHROPIC_AUTH_TOKEN'}
                        and value == self.cc_binding['auth'])}

    def _env_sources(self):
        return (self._extra_env, self.cc_behavior.harness.settings.get('env', {}))

    def build_cli_flags(self):
        profile = self.cc_behavior.harness
        return build_cli_flags(self, setting_sources=profile.setting_sources, tools=profile.tools)

    def _convert_events_to_trajectory(self, session_dir):
        from life_arena.harness.cc_context import preserve_context
        return preserve_context(super()._convert_events_to_trajectory(session_dir), session_dir)

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        behavior, binding = self.cc_behavior, self.cc_binding
        self.model_name = behavior.model
        managed = {'HOME': binding['home'], 'PATH': binding['path'],
            'ANTHROPIC_BASE_URL': binding['base_url'], 'ANTHROPIC_AUTH_TOKEN': binding['auth'],
            'ANTHROPIC_API_KEY': binding['auth'], 'CLAUDE_CODE_OAUTH_TOKEN': '',
            'CLAUDE_CODE_USE_BEDROCK': '0', 'CLAUDE_CODE_USE_VERTEX': '0',
            'CLAUDE_FORCE_OAUTH': '0', 'AWS_BEARER_TOKEN_BEDROCK': '',
            'CLAUDE_CODE_MAX_OUTPUT_TOKENS': self._output_token_limit,
            'CLAUDE_CODE_MAX_RETRIES': str(behavior.harness.model_retries),
            'BUN_OPTIONS': '--preload ' + binding['preload'],
            'LLM_CLIENT_TIMEOUT_SEC': str(behavior.client_idle_timeout_sec),
            'CLAUDE_STREAM_IDLE_TIMEOUT_MS': str(behavior.client_idle_timeout_sec * 1000),
            'CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS': '1800000',
            'CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING': str(behavior.harness.settings.get('env', {}).get('CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING', '0'))}
        if behavior.model:
            managed.update({key: behavior.model for key in ('ANTHROPIC_MODEL', 'ANTHROPIC_DEFAULT_SONNET_MODEL',
                'ANTHROPIC_DEFAULT_OPUS_MODEL', 'ANTHROPIC_DEFAULT_HAIKU_MODEL', 'CLAUDE_CODE_SUBAGENT_MODEL')})
        execution_env = {**behavior.harness.settings.get('env', {}), **(env or {}), **managed}
        # Harbor may call exec_as_agent while installing the CLI. The preload
        # is for model requests and the relay file may not exist during setup.
        if not self._cc_running:
            execution_env.pop('BUN_OPTIONS', None)
            execution_env.pop('LLM_CLIENT_TIMEOUT_SEC', None)
        if behavior.harness.no_new_privileges:
            # Applied as the existing unprivileged agent user. The kernel flag
            # survives child execs and prevents sudo/setuid privilege gain.
            command = wrap_no_new_privileges(command)
        return await super().exec_as_agent(environment, 'mkdir -p "$HOME" && ' + command,
            env=execution_env, cwd=cwd, timeout_sec=timeout_sec)

    async def run(self, instruction, environment, context):
        self._cc_running = True
        try:
            try:
                await super().run(instruction, environment, context)
            except BaseException as exc:
                self._attribute(exc)
                raise
            self._attribute(None)
        finally:
            self._cc_running = False

    def _attribute(self, exc):
        from life_arena.harness.cc_context import final_result_event, ClaudeCodeApiError
        event = final_result_event(self.logs_dir / 'claude-code.txt')
        if event is None:
            self.logger.warning('CC result event unavailable; terminal state is unknown')
            return
        if event.get('terminal_reason') != 'api_error':
            from life_arena.harness.cc_context import output_limit_event
            from harbor.agents.installed.base import OutputTokenExceededError
            limited = output_limit_event(self.logs_dir / 'claude-code.txt')
            if limited is not None:
                message = limited.get('message') or {}
                detail = (f"CC final model response stop_reason=max_tokens, "
                          f"message_id={message.get('id')}; native result cannot "
                          "override the model's exhausted output limit")
                if exc is not None:
                    exc.add_note(detail)
                else:
                    raise OutputTokenExceededError(detail)
            return
        detail = (f"CC terminal_reason=api_error, api_error_status={event.get('api_error_status')}, "
                  f"result={str(event.get('result'))[:200]}")
        if exc is not None:
            exc.add_note(detail)
        else:
            raise ClaudeCodeApiError(detail)
