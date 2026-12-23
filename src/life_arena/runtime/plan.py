"""Complete, transport-independent plans consumed by every run entry point."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any, Literal

from harbor.models.task.config import MCPServerConfig
from harbor.models.task.task import Task
from harbor.models.trial.config import (
    AgentConfig,
    EnvironmentConfig,
    TrialConfig,
    VerifierConfig,
)
from harbor.utils.templating import render_prompt_template
from pydantic import Field

from life_arena.core.model_profile import Settings
from life_arena.core.task_runtime import public_runtime, resolve_task_runtime
from life_arena.runtime.identity import ModelIdentity


class TrialPlan(Settings):
    task_id: str
    harness: str
    model: ModelIdentity
    repeats: int = Field(default=1, ge=1)
    trial: TrialConfig
    timeout_sec: float = Field(gt=0, allow_inf_nan=False)
    manifest: dict[str, Any] = Field(default_factory=dict)

    @property
    def identity(self):
        return {
            "task_id": self.task_id,
            "harness": self.harness,
            "model": self.model.model_dump(mode="json"),
        }


def environment_config(import_path, kwargs=None, **fields):
    """An adapter and its options are one value; never inherit another adapter's kwargs."""
    return EnvironmentConfig(
        import_path=import_path, kwargs=copy.deepcopy(kwargs or {}), **fields
    )


def compile_trial_plan(
    task_path,
    *,
    task_id,
    harness,
    model,
    agent: AgentConfig,
    environment: EnvironmentConfig,
    verifier: VerifierConfig | None = None,
    trial_id="preflight",
    trials_dir=Path("."),
    repeats=1,
    runtime_source="execution plan",
    prompt_template_path=None,
    timeout_sec=None,
    install_only=False,
) -> TrialPlan:
    source = Task(Path(task_path))
    verifier = verifier or VerifierConfig()
    agent = agent.model_copy(deep=True)
    overrides = {}
    resources = {
        key: getattr(environment, "override_" + key)
        for key in ("cpus", "memory_mb", "storage_mb")
        if getattr(environment, "override_" + key) is not None
    }
    if resources:
        overrides["environment"] = resources
        if source.config.verifier.environment is not None:
            overrides["verifier"] = {"environment": copy.deepcopy(resources)}
    if agent.override_timeout_sec is not None:
        overrides["agent"] = {"timeout_sec": agent.override_timeout_sec}
    if verifier.override_timeout_sec is not None:
        overrides.setdefault("verifier", {})["timeout_sec"] = (
            verifier.override_timeout_sec
        )
    runtime = resolve_task_runtime(
        source.config.model_dump(mode="json"), overrides, source=runtime_source
    )
    task_mcp = [
        server.model_dump(mode="json")
        for server in source.config.environment.mcp_servers
    ]
    agent_mcp = []
    for server in agent.mcp_servers:
        value = (
            server.model_dump(mode="json") if hasattr(server, "model_dump") else server
        )
        if unknown := set(value) - set(MCPServerConfig.model_fields):
            raise ValueError(f"unsupported Harbor MCP fields: {sorted(unknown)}")
        parsed = MCPServerConfig.model_validate(value)
        if not parsed.name.strip():
            raise ValueError("MCP server name is empty")
        agent_mcp.append(parsed.model_dump(mode="json"))
    merged_mcp = {server["name"]: server for server in task_mcp + agent_mcp}
    agent.mcp_servers = [MCPServerConfig.model_validate(v) for v in merged_mcp.values()]
    agent.override_timeout_sec = runtime["effective"]["agent"]["timeout_sec"]
    verifier = verifier.model_copy(
        update={"override_timeout_sec": runtime["effective"]["verifier"]["timeout_sec"]}
    )
    trial = TrialConfig(
        task={"path": str(source.task_dir)},
        trial_name=trial_id,
        trials_dir=trials_dir,
        agent=agent,
        environment=environment,
        verifier=verifier,
        install_only=install_only,
    )
    # Every adapter ultimately declares the same native prompt template.
    template = prompt_template_path or agent.kwargs.get("prompt_template_path")
    if prompt_template_path is None and (behavior := agent.kwargs.get("behavior")):
        template = behavior["harness"].get("prompt_template_path")
    rendered = (
        render_prompt_template(Path(template), source.instruction)
        if template
        else source.instruction
    )
    manifest = {
        "schema_version": 1,
        "task_id": task_id,
        "trial_id": trial_id,
        "task_path": str(source.task_dir),
        "effective_runtime": public_runtime(runtime),
        "task_config_sha256": hashlib.sha256(
            (source.task_dir / "task.toml").read_bytes()
        ).hexdigest(),
        "instruction_sha256": hashlib.sha256(source.instruction.encode()).hexdigest(),
        "prompt_template_sha256": hashlib.sha256(
            Path(template).read_bytes()
        ).hexdigest()
        if template
        else None,
        "rendered_instruction_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
        "extension_sources": {
            "task_mcp": task_mcp,
            "harness_mcp": agent_mcp,
            "task_skills_dir": source.config.environment.skills_dir,
        },
    }
    from life_arena.core.task_runtime import execution_timeout

    deadline = execution_timeout(
        runtime["effective"],
        timeout_sec,
        setup_timeout_sec=agent.override_setup_timeout_sec or 360,
        install_only=install_only,
    )
    import json

    task_metadata = source.task_dir / "arena_task.json"
    if task_metadata.is_file():
        declared = json.loads(task_metadata.read_text())
        manifest.update(
            domain=declared.get("domain"), track=declared.get("track", "bash")
        )
    plan = TrialPlan(
        timeout_sec=deadline,
        task_id=task_id,
        harness=harness,
        model=model,
        repeats=repeats,
        trial=trial,
        manifest=manifest,
    )
    manifest["identity"] = plan.identity
    return plan.model_copy(update={"manifest": manifest})


def instantiate_trial_plan(plan: TrialPlan, staging: Path):
    """Validate both factories without starting or contacting the sandbox."""
    from harbor.agents.factory import AgentFactory
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.trial.paths import TrialPaths

    task = Task(plan.trial.task.path)
    if (
        hashlib.sha256((task.task_dir / "task.toml").read_bytes()).hexdigest()
        != plan.manifest["task_config_sha256"]
    ):
        raise ValueError("task configuration differs from the frozen execution plan")
    extras = (
        {"mcp_servers": plan.trial.agent.mcp_servers}
        if plan.trial.agent.mcp_servers
        else {}
    )
    if task.config.environment.skills_dir:
        extras["skills_dir"] = task.config.environment.skills_dir
    agent = AgentFactory.create_agent_from_config(
        plan.trial.agent, logs_dir=staging / "agent", **extras
    )
    environment = EnvironmentFactory.create_environment_from_config(
        plan.trial.environment,
        environment_dir=task.paths.environment_dir,
        environment_name="preflight",
        session_id="preflight",
        trial_paths=TrialPaths(trial_dir=staging),
        task_env_config=task.config.environment,
    )
    if validate := getattr(environment, "validate_execution_plan", None):
        validate(plan.trial, task.config)
    render = getattr(agent, "render_instruction", None)
    actual_instruction = (
        render(task.instruction) if render is not None else task.instruction
    )
    if (
        hashlib.sha256(actual_instruction.encode()).hexdigest()
        != plan.manifest["rendered_instruction_sha256"]
    ):
        raise ValueError("harness prompt differs from the frozen execution plan")
    return agent, environment


class RunPlan(Settings):
    """The frozen input to preparation, execution, recovery and presentation."""

    schema_version: Literal[1] = 1
    output_dir: str
    trials: list[TrialPlan] = Field(min_length=1)
    scheduler: "SchedulerProfile" = Field(default_factory=lambda: SchedulerProfile())
    extension: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def document(self):
        from life_arena.runtime.harbor_config import job_document

        return job_document(self)

    @property
    def sha256(self):
        import json

        return hashlib.sha256(
            json.dumps(
                self.document(),
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()


from life_arena.core.execution_profile import SchedulerProfile

RunPlan.model_rebuild()
