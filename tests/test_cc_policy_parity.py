"""验证普通评测入口的 Claude Code 配置和运行行为。"""
import asyncio
import json
import shlex
import subprocess

from harbor.agents.installed.claude_code import ClaudeCode
import pytest

from life_arena.harness import claude_code_policy as policy
from life_arena.harness.installed_agents import ArenaClaudeCode


@pytest.mark.parametrize("declared", [False, True])
def test_harbor_setup_loads_only_declared_skills_during_eval(tmp_path, monkeypatch, declared):
    """执行真实 Harbor 初始化命令，检查镜像 skill 和同名目录残留不会混入。"""
    monkeypatch.delenv("CLAUDE_FORCE_OAUTH", raising=False)
    home = tmp_path / "sandbox-home"
    implicit = home / ".claude" / "skills"
    (implicit / "image-only").mkdir(parents=True)
    (implicit / "image-only" / "SKILL.md").write_text("implicit image skill")
    (implicit / "topic").mkdir()
    (implicit / "topic" / "SKILL.md").write_text("old topic")
    (implicit / "topic" / "undeclared-script.py").write_text("old helper")
    source = tmp_path / "declared skills with spaces"
    (source / "topic").mkdir(parents=True)
    (source / "topic" / "SKILL.md").write_text("explicit topic")
    (source / "topic" / "helper.py").write_text("explicit helper")
    skills_dir = str(source) if declared else None
    agent = ArenaClaudeCode(tmp_path / "ordinary", skills_dir=skills_dir)

    class SetupCaptured(Exception):
        pass

    config_dir = tmp_path / "task-config"
    (config_dir / "skills" / "leftover").mkdir(parents=True)
    (config_dir / "skills" / "leftover" / "SKILL.md").write_text("old run")
    (config_dir / "keep.txt").write_text("unrelated config")

    async def execute_setup(environment, command, env=None, **kwargs):
        # Capture before model execution; map sandbox paths into this test's
        # temporary filesystem, with no host credentials or network access.
        subprocess.run(["/bin/sh", "-c", command], check=True,
            env={"HOME": str(home), "CLAUDE_CONFIG_DIR": str(config_dir),
                 "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        raise SetupCaptured

    monkeypatch.setattr(agent, "exec_as_agent", execute_setup)
    with pytest.raises(SetupCaptured):
        asyncio.run(ClaudeCode.run(agent, "test instruction", None, None))
    files = {str(path.relative_to(config_dir / "skills")): path.read_text()
             for path in (config_dir / "skills").rglob("*") if path.is_file()}
    assert files == ({"topic/SKILL.md": "explicit topic",
                      "topic/helper.py": "explicit helper"} if declared else {})
    assert (config_dir / "keep.txt").read_text() == "unrelated config"

    # Reset applies only to the active skills copy, never its original sources.
    assert (implicit / "topic" / "SKILL.md").read_text() == "old topic"
    assert (source / "topic" / "SKILL.md").read_text() == "explicit topic"


@pytest.mark.parametrize("host,explicit,expected", [
    (None, None, "0"), ("1", None, "1"), ("0", "1", "1"), ("1", "0", "0"),
])
def test_attribution_explicit_override_survives_transport_env_merge(
        tmp_path, monkeypatch, host, explicit, expected):
    key = "CLAUDE_CODE_ATTRIBUTION_HEADER"
    monkeypatch.delenv(key, raising=False)
    if host is not None:
        monkeypatch.setenv(key, host)
    supplied = {} if explicit is None else {key: explicit}
    agent = ArenaClaudeCode(tmp_path, extra_env=supplied)
    assert agent.extra_env[key] == expected
    assert supplied == ({} if explicit is None else {key: explicit})


@pytest.mark.parametrize("sources", [None, ["user"], []])
def test_evaluation_uses_declared_cli_policy(tmp_path, monkeypatch, sources):
    for key in ("CLAUDE_CODE_EFFORT_LEVEL", "CLAUDE_CODE_MAX_TURNS", "MAX_THINKING_TOKENS",
                "CLAUDE_CODE_MAX_OUTPUT_TOKENS", "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
                "CLAUDE_CODE_AUTO_COMPACT_WINDOW"):
        monkeypatch.delenv(key, raising=False)
    ordinary = ArenaClaudeCode(tmp_path / "ordinary", version="2.1.240",
        max_turns=None, setting_sources=sources)
    ordinary_flags = shlex.split(ordinary.build_cli_flags())
    expected = list(policy.DEFAULT_SETTING_SOURCES) if sources is None else sources
    assert ordinary_flags[ordinary_flags.index("--setting-sources") + 1] == ",".join(expected)

    execution_envs = []
    async def capture(self, environment, command, env=None, **kwargs):
        execution_envs.append(env)
    monkeypatch.setattr(ClaudeCode, "exec_as_agent", capture)
    asyncio.run(ordinary.exec_as_agent(None, "true"))
    assert [env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] for env in execution_envs] == ["32000"]
    for key in ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "CLAUDE_CODE_AUTO_COMPACT_WINDOW"):
        assert [env[key] for env in execution_envs] == ["400000"]


def test_tool_permissions_survive_shell_parsing_identically(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_EFFORT_LEVEL", raising=False)
    allowed = ["Bash(python3 *)", "Read"]
    ordinary = ArenaClaudeCode(tmp_path / "ordinary", max_turns=100,
        allowed_tools=",".join(allowed), disallowed_tools=None)
    flags = shlex.split(ordinary.build_cli_flags())
    assert flags[flags.index("--allowedTools") + 1] == ",".join(allowed)
    assert "--disallowedTools" not in flags


def test_cc_rejects_api_error(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from life_arena.harness import installed_agents
    from life_arena.harness.cc_context import ClaudeCodeApiError

    class Transport:
        def __init__(self, *args, **kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
    monkeypatch.setattr(installed_agents, 'SandboxModelBridge', Transport)
    async def native_run(self, *args):
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir/'claude-code.txt').write_text(json.dumps({
            'type':'result','subtype':'success','is_error':True,
            'terminal_reason':'api_error','result':'fixture error'}, separators=(',',':'))+'\n')
    monkeypatch.setattr(ClaudeCode, 'run', native_run)
    agent = ArenaClaudeCode(tmp_path/'agent')
    environment = SimpleNamespace(upload_file=AsyncMock(), exec=AsyncMock(return_value=SimpleNamespace(return_code=0)))
    with pytest.raises(ClaudeCodeApiError, match='terminal_reason=api_error'):
        asyncio.run(agent.run('fixture', environment, None))


@pytest.mark.parametrize('fails',[False,True])
def test_preload_and_clock_are_scoped_to_native_run_not_installation(tmp_path,monkeypatch,fails):
    from life_arena.harness.claude_code_policy import SharedClaudeCodeMixin
    agent=ArenaClaudeCode(tmp_path/'agent')
    assert 'BUN_OPTIONS' not in agent.extra_env
    assert 'LLM_CLIENT_TIMEOUT_SEC' not in agent.extra_env
    calls=[]
    async def execute(self,environment,command,env=None,**kwargs):calls.append(env)
    monkeypatch.setattr(ClaudeCode,'exec_as_agent',execute)
    monkeypatch.setattr(SharedClaudeCodeMixin,'_attribute',lambda *args:None)
    async def native(self,instruction,environment,context):
        await self.exec_as_agent(environment,'claude --print fixture')
        if fails:raise RuntimeError('native failure')
    monkeypatch.setattr(ClaudeCode,'run',native)
    async def scenario():
        await agent.exec_as_agent(None,'claude --version',env={'BUN_OPTIONS':'stale','LLM_CLIENT_TIMEOUT_SEC':'bad'})
        if fails:
            with pytest.raises(RuntimeError,match='native failure'):
                await SharedClaudeCodeMixin.run(agent,'fixture',None,None)
        else:await SharedClaudeCodeMixin.run(agent,'fixture',None,None)
        await agent.exec_as_agent(None,'claude --version')
    asyncio.run(scenario())
    for index in (0,2):
        assert 'BUN_OPTIONS' not in calls[index] and 'LLM_CLIENT_TIMEOUT_SEC' not in calls[index]
    assert calls[1]['BUN_OPTIONS']=='--preload '+agent.cc_binding['preload']
    assert calls[1]['LLM_CLIENT_TIMEOUT_SEC']==str(agent.cc_behavior.client_idle_timeout_sec)


def test_harbor_finalization_keeps_numeric_budgets_and_scrubs_credentials(
        tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from harbor.trial.trial import Trial

    secret = "fixture-api-key-should-be-scrubbed"
    settings = {"env": {
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "512000",
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "512000",
        "MAX_THINKING_TOKENS": "16000",
        "PROVIDER_API_KEY": secret,
    }}
    logs = tmp_path / "agent"
    logs.mkdir()
    agent = ArenaClaudeCode(logs, config=settings)
    executed = []

    async def execute(self, environment, command, env=None, **kwargs):
        executed.append(env)

    monkeypatch.setattr(ClaudeCode, "exec_as_agent", execute)
    asyncio.run(agent.exec_as_agent(None, "true"))
    assert executed[0]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "512000"
    assert executed[0]["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "512000"
    assert executed[0]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "32000"
    assert executed[0]["MAX_THINKING_TOKENS"] == "16000"

    event = {"type": "result", "is_error": False, "terminal_reason": "completed",
             "contextWindow": 512000, "maxOutputTokens": 32000,
             "thinkingBudget": 16000, "credential": secret}
    path = logs / "claude-code.txt"
    path.write_text(json.dumps(event) + "\n")
    trial = NS(agent=agent, paths=NS(trial_dir=tmp_path),
               task=NS(config=NS(verifier=NS(env={}))),
               config=NS(verifier=NS(env={})))
    Trial._scrub_jobs_dir(trial)

    assert json.loads(path.read_text()) == {**event, "credential": "[REDACTED]"}
    assert secret not in path.read_text()
