"""Convert frontend inputs to Harbor declarations at one boundary."""

from __future__ import annotations

from pathlib import Path

from life_arena.harness import model_catalog
from life_arena.harness import registry as harness_registry
from life_arena.runtime.defaults import _effective_limits, sandbox_backend


def build_job(
    task_dir: Path,
    model: str,
    job_name: str,
    jobs_dir: Path,
    *,
    track: str = "bash",
    harness: str = "reference",
    sandbox: str | None = None,
    install_only: bool = False,
    agent_options=None,
    agent_skills=None,
    setup_timeout_sec=None,
    environment_options=None,
    model_policy=None,
):
    from harbor.cli.utils import parse_kwargs
    from harbor.models.job.config import JobConfig
    from harbor.models.task.task import Task

    from life_arena.runtime.harbor_config import compile_agent_config

    spec = harness_registry.get(harness)
    backend = sandbox_backend(sandbox)
    limits = _effective_limits(sandbox, task_dir)
    declared_environment = environment_options or {}
    environment_path = declared_environment.get("import_path", backend["import_path"])
    environment = (
        dict(declared_environment.get("kwargs", {}))
        if declared_environment.get("import_path")
        else {
            **parse_kwargs(backend["env_kwargs"]),
            **declared_environment.get("kwargs", {}),
        }
    )
    if harness == "reference":
        if model_policy is not None:
            # run.yaml 的模型配置定地址、key 和发法，不查自带的模型目录。
            route = {"model_policy": model_policy}
        else:
            entry = model_catalog.entry_for(model)
            route = {
                "api_base": model_catalog.api_base_for(model),
                "api_key_env": entry.route.api_key_env,
                "transport": entry.route.transport,
            }
        options = {
            **route,
            "temperature": 1.0,
            "toolset_profile": track,
            **{
                key: limits[key]
                for key in (
                    "wall_clock_sec",
                    "max_total_images",
                    "keep_recent_text_observations",
                )
            },
            "max_steps": limits.get("max_steps"),
        }
        replace_file, extra_file = (
            task_dir / "system_prompt_replace.txt",
            task_dir / "system_prompt_extra.txt",
        )
        if replace_file.exists():
            options["system_prompt_replace_path"] = str(replace_file)
        elif extra_file.exists():
            options["system_prompt_extra_path"] = str(extra_file)
    else:
        template = task_dir / f"harness_prompt-{harness}.j2"
        if not template.exists():
            template = task_dir / "harness_prompt.j2"
        options = {"version": spec.version, "prompt_template_path": str(template)}
    if agent_options:
        # A resolved native behavior is complete; legacy argv-like inputs only
        # overlay the single shared default definition here.
        if "behavior" in agent_options:
            import copy

            options = copy.deepcopy(agent_options)
            profile = options["behavior"]["harness"]
            if profile.get("prompt_template_path") is None:
                profile["prompt_template_path"] = str(template)
        else:
            options.update(agent_options)
    if harness != "reference":
        options["model_policy"] = model_policy
        if model_policy is None and "model_route" not in options:
            import os

            entry = model_catalog.entry_for(
                model if "/" in model else "openai/" + model
            )
            options["model_route"] = {
                "endpoint": os.environ.get(entry.route.api_base_env),
                "endpoint_env": entry.route.api_base_env,
                "credential_env": entry.route.api_key_env,
            }
    agent = compile_agent_config(
        spec.agent,
        spec.model_arg(model),
        kwargs=options,
        skills=agent_skills,
        setup_timeout_sec=setup_timeout_sec,
        timeout_sec=Task(task_dir).config.agent.timeout_sec
        or limits["agent_timeout_sec"],
        extra_allowed_hosts=spec.agent_hosts,
    )
    return JobConfig(
        job_name=job_name,
        jobs_dir=jobs_dir,
        n_concurrent_trials=1,
        install_only=install_only,
        agents=[agent],
        tasks=[{"path": str(task_dir)}],
        environment={"import_path": environment_path, "kwargs": environment},
        verifier={"disable": install_only},
    )


def job_plan(
    job,
    *,
    harness,
    model,
    identity=None,
    timeout_sec=None,
    entry="web",
    max_attempts=None,
):
    import json
    import re

    from life_arena.core.execution_profile import SchedulerProfile
    from life_arena.runtime.identity import ModelIdentity
    from life_arena.runtime.plan import RunPlan, compile_trial_plan

    if len(job.agents) != 1:
        raise ValueError(
            "frontend jobs must declare one agent; batch plans may contain multiple trials"
        )
    agent = job.agents[0]
    alias = re.sub(r"[^A-Za-z0-9_.-]", "-", model).strip("-")
    identity = identity or ModelIdentity.from_agent(alias, model, agent)
    destination = Path(job.jobs_dir) / job.job_name
    trials = []
    for task in job.tasks:
        path = Path(task.path)
        info = (
            json.loads((path / "arena_task.json").read_text())
            if (path / "arena_task.json").is_file()
            else {}
        )
        item = compile_trial_plan(
            path,
            task_id=info.get("task_id", path.name),
            harness=harness,
            model=identity,
            agent=agent,
            environment=job.environment,
            verifier=job.verifier,
            trials_dir=destination / "trials",
            timeout_sec=timeout_sec,
            install_only=job.install_only,
        )
        item.manifest.update(domain=info.get("domain"), track=info.get("track", "bash"))
        trials.append(item)
    return RunPlan(
        output_dir=str(destination),
        trials=trials,
        scheduler=SchedulerProfile(
            workers=1,
            trials_per_worker=job.n_concurrent_trials,
            concurrency=job.n_concurrent_trials,
            max_attempts=max_attempts
            or SchedulerProfile.model_fields["max_attempts"].default,
        ),
        metadata={"mode": "ordinary", "capture": {"enabled": False}, "entry": entry},
    )


def write_run_plan(plan, executable):
    from life_arena.core.config_io import write_yaml

    destination = Path(plan.output_dir)
    source = destination.parent / ".configs" / (destination.name + ".yaml")
    source.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(source, plan.document())
    return [
        str(executable),
        "-m",
        "life_arena.runtime.execution",
        "--config",
        str(source),
    ]


def bind_endpoint(plan, endpoint):
    """Project a common routing decision into the adapter's public declaration."""

    kwargs = plan.trial.agent.kwargs
    if policy := kwargs.get("model_policy"):
        policy["profile"]["endpoint"] = endpoint
    elif route := kwargs.get("model_route"):
        route["endpoint"] = endpoint
    elif "api_base" in kwargs:
        kwargs["api_base"] = endpoint
    else:
        raise ValueError("this agent does not declare a configurable model route")
    plan.manifest["selected_endpoint"] = endpoint
    return plan
