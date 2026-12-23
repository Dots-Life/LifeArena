"""Compile Harbor's public configuration once for evaluation jobs."""
from __future__ import annotations

from life_arena.core.agent_profile import TOKEN_BUDGET_ENV

import copy
from pathlib import Path
import re

from harbor.models.job.config import JobConfig
from harbor.models.trial.config import AgentConfig
from harbor.utils.env import is_sensitive_env_key
from life_arena.core.config_io import write_yaml


def compile_agent_config(agent: str, model_name: str | None, *, kwargs=None,
                         env=None, skills=None, mcp_servers=None,
                         timeout_sec=None, setup_timeout_sec=None,
                         extra_allowed_hosts=None) -> AgentConfig:
    """Constructor kwargs and Harbor-owned arguments must never collide."""
    options = copy.deepcopy(kwargs or {})
    legacy_env = options.pop('extra_env', {})
    environment = dict(legacy_env)
    for key, value in (env or {}).items():
        if key in environment and environment[key] != value:
            raise ValueError(f'agent environment declared twice: {key}')
        environment[key] = value
    if agent == 'life_arena.harness.installed_agents:ArenaClaudeCode':
        from life_arena.harness.claude_code_policy import normalize_kwargs
        behavior, options = normalize_kwargs(options, environment)
        if behavior.model is None:
            behavior = behavior.model_copy(update={'model': model_name})
        options['behavior'] = behavior.model_dump(mode='json')
        # Keep references in Harbor's env field so AgentFactory resolves them
        # only in the child process. The shared behavior records the declaration.
    reserved = {'logs_dir', 'model_name', 'mcp_servers', 'skills_dir',
                'override_setup_timeout_sec'} & options.keys()
    if reserved:
        raise ValueError(f'use Harbor agent fields instead of kwargs: {sorted(reserved)}')
    from harbor.models.task.config import MCPServerConfig
    servers = []
    for server in mcp_servers or []:
        raw = server.model_dump(mode="json") if hasattr(server, "model_dump") else server
        if unknown := set(raw) - set(MCPServerConfig.model_fields):
            raise ValueError(f"unsupported Harbor MCP fields: {sorted(unknown)}")
        parsed = MCPServerConfig.model_validate(raw)
        if not parsed.name.strip():
            raise ValueError("MCP server name is empty")
        servers.append(parsed)
    identity = {'import_path': agent} if ':' in agent else {'name': agent}
    return AgentConfig(**identity, model_name=model_name, kwargs=options,
        env=environment, skills=list(skills or []), mcp_servers=servers,
        override_timeout_sec=timeout_sec, override_setup_timeout_sec=setup_timeout_sec,
        extra_allowed_hosts=list(extra_allowed_hosts or []))


def job_document(job: JobConfig) -> dict:
    # Harbor's default serializer redacts TOKEN-named values, including numeric
    # budgets. Executable configs need lossless values; credentials stay refs.
    value = job.model_dump(mode='json', context={'redact_sensitive_env': False})
    def validate(node):
        if isinstance(node, list):
            for item in node:
                validate(item)
        elif isinstance(node, dict):
            for name, item in node.items():
                if name in {'env', 'extra_env'} and isinstance(item, dict):
                    for key, content in item.items():
                        if (is_sensitive_env_key(key)
                                and key not in TOKEN_BUDGET_ENV
                                and not re.fullmatch(r'\$\{[A-Za-z_][A-Za-z0-9_]*\}', str(content))):
                            raise ValueError(f'persist an environment reference, not a credential value: {key}')
                validate(item)
    validate(value)
    return value


def write_job(job: JobConfig, executable: str | Path) -> list[str]:
    """Keep the subprocess boundary; stop flattening typed configuration to argv."""
    destination = Path(job.jobs_dir) / '.configs' / (job.job_name + '.yaml')
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(destination, job_document(job))
    return [str(executable), 'run', '-c', str(destination), '-y']
