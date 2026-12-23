"""Evaluation run configuration: one YAML file, schema 2.

A config declares the model inline (endpoint, protocol, credential environment variable), one
harness, the task runtime overrides and the batch options under ``run``.
Training-data capture is not part of this package.
"""
from __future__ import annotations

from life_arena.core.agent_profile import TOKEN_BUDGET_ENV
from life_arena.core.arena_budget import OUTPUT_TOKENS_PER_TURN

import copy
from dataclasses import dataclass, field, replace
import hashlib
import importlib
import inspect
import json
import math
import os
import re
from pathlib import Path
from urllib.parse import urlparse

from life_arena.core.task_runtime import apply_task_runtime, validate_overrides
from life_arena.core.config_io import read_mapping
from life_arena.core.model_profile import ModelProfile
from life_arena.core.agent_profile import HarnessProfile
from life_arena.runtime.identity import ModelIdentity
from life_arena.harness import registry, model_catalog
from harbor.utils.env import is_sensitive_env_key

from life_arena.evaluation.cells import HARNESSES


RUN_FIELDS = {"tasks", "asset_store", "select", "plan", "harness", "model", "repeats", "limit", "offset",
              "concurrency", "max_attempts", "sandbox", "timeout", "workspace", "out", "image", "resume"}
PATH_FIELDS = {"asset_store", "plan", "workspace", "out"}
PATH_LIST_FIELDS = {"tasks"}
SANDBOXES = {"e2b", "docker"}
DOCKER_ENVIRONMENT = "life_arena.environments.docker:ArenaDockerEnvironment"


def read_config(path: Path) -> dict:
    return read_mapping(path)


def apply_run_options(args, value: dict, directory: Path) -> None:
    options = value.get("run", {})
    if not isinstance(options, dict):
        raise ValueError("run must be an object")
    if set(options) - RUN_FIELDS:
        raise ValueError(f"unsupported run options: {sorted(set(options) - RUN_FIELDS)}")
    for key, raw in options.items():
        option = "--" + key.replace("_", "-")
        if option in args.provided_options:
            continue
        v = copy.deepcopy(raw)
        if key in {"harness", "model", "select"} | PATH_LIST_FIELDS:
            if isinstance(v, str):
                v = [v]
            if not isinstance(v, list) or not v or not all(isinstance(x, str) and x.strip() for x in v):
                raise ValueError(f"run.{key} must be a string or list of strings")
        if key in PATH_LIST_FIELDS:
            v = [str((directory / item).resolve()) for item in v]
        if key in PATH_FIELDS:
            if not isinstance(v, str):
                raise ValueError(f"run.{key} must be a path")
            v = str((directory / v).absolute() if key == "out" else (directory / v).resolve())
        if key in {"concurrency", "max_attempts", "repeats", "limit", "timeout"}:
            if type(v) is not int or v <= 0:
                raise ValueError(f"run.{key} must be a positive integer")
        if key == "offset" and (type(v) is not int or v < 0):
            raise ValueError("run.offset must be a nonnegative integer")
        if key == "resume" and type(v) is not bool:
            raise ValueError("run.resume must be a boolean")
        if key == "image" and (not isinstance(v, str) or not v.strip()):
            raise ValueError("run.image must be an image name")
        if key == "sandbox" and v not in SANDBOXES:
            raise ValueError(f"run.sandbox must be one of {sorted(SANDBOXES)}")
        if key == "harness" and set(v) - set(HARNESSES):
            raise ValueError(f"unsupported run.harness: {sorted(set(v) - set(HARNESSES))}")
        setattr(args, key, v)
        if key != "resume" or v:
            args.provided_options.add(option)


@dataclass(frozen=True)
class RuntimeConfig:
    source: str
    sha256: str
    task: dict = field(default_factory=dict)
    harness: dict = field(default_factory=dict)
    routing: dict = field(default_factory=dict)
    environment: dict = field(default_factory=dict)
    model_policy: dict | None = None
    model_identity: ModelIdentity | None = None
    scheduler: dict = field(default_factory=dict)

    def apply_task(self, task_dir: Path) -> dict:
        return apply_task_runtime(task_dir, self.task, source=self.source)

    def validate_harness(self, harness: str) -> None:
        spec = registry.get(harness)
        module, name = spec.agent.split(":")
        cls = getattr(importlib.import_module(module), name)
        keys = {k for base in cls.__mro__ if base is not object
                for k in inspect.signature(base.__init__).parameters
                if k not in {"self", "logs_dir", "args", "kwargs", "model_name", "logger", "mcp_servers", "skills_dir"}}
        keys |= {flag.kwarg for flag in getattr(cls, "CLI_FLAGS", ())}
        keys |= {flag.kwarg for flag in getattr(cls, "ENV_VARS", ())}
        keys |= {"config", "prompt_template_path", "extra_env"}
        # These public CC profile fields are compiled by life-arena before
        # construction, so constructor introspection alone cannot discover them.
        if harness == "claude-code":
            keys |= {"managed_mcp_services", "no_new_privileges"}
        unknown = set(self.harness.get("kwargs", {})) - keys
        if unknown:
            raise ValueError(f"unsupported {harness} kwargs: {sorted(unknown)}")
        for flag in (*getattr(cls, "CLI_FLAGS", ()), *getattr(cls, "ENV_VARS", ())):
            value = self.harness.get("kwargs", {}).get(flag.kwarg)
            if value is not None and flag.choices and value not in flag.choices:
                raise ValueError(f"unsupported {harness}.{flag.kwarg}: {value}")

    def validate_environment(self, sandbox: str) -> None:
        # These are adapter options, separate from task resources.
        supported = {"e2b": {"sandbox_timeout_sec"},
                     "docker": {"keep_containers"}}[sandbox]
        kwargs = self.environment.get("kwargs", {})
        if unknown := set(kwargs) - supported:
            raise ValueError(f"unsupported {sandbox} environment kwargs: {sorted(unknown)}")
        for key, value in kwargs.items():
            if key == "keep_containers":
                if type(value) is not bool:
                    raise ValueError("environment.kwargs.keep_containers must be a boolean")
            elif key.endswith("_sec"):
                if type(value) is not int or value <= 0:
                    raise ValueError(f"environment.kwargs.{key} must be a positive integer")
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f"environment.kwargs.{key} must be a nonempty string")

    def compile_job(self, task, model, job_name, jobs_dir, *, harness, sandbox, track="bash", prompt_template_path=None):
        from life_arena.runtime.inputs import build_job
        options = copy.deepcopy(self.harness.get("kwargs", {}))
        if prompt_template_path is not None:
            if "behavior" in options:
                options["behavior"]["harness"]["prompt_template_path"] = str(prompt_template_path)
            else:
                options["prompt_template_path"] = str(prompt_template_path)
        return build_job(task, model, job_name, jobs_dir, harness=harness, sandbox=sandbox,
            track=track, agent_options=options,
            agent_skills=self.harness.get("skills", []),
            setup_timeout_sec=self.harness.get("setup_timeout_sec"),
            environment_options=self.environment, model_policy=self.model_policy)

    def apply_job(self, job):
        from life_arena.runtime.harbor_config import compile_agent_config
        result = job.model_copy(deep=True)
        agents = []
        for agent in result.agents:
            options = {**agent.kwargs, **copy.deepcopy(self.harness.get("kwargs", {}))}
            if "behavior" in options and "behavior" in agent.kwargs:
                options["behavior"] = copy.deepcopy(options["behavior"])
                profile = options["behavior"]["harness"]
                if profile.get("prompt_template_path") is None:
                    profile["prompt_template_path"] = agent.kwargs["behavior"]["harness"].get("prompt_template_path")
            agents.append(compile_agent_config(agent.import_path or agent.name, agent.model_name,
                kwargs=options,
                env=agent.env, skills=[*agent.skills, *self.harness.get("skills", [])],
                mcp_servers=agent.mcp_servers, timeout_sec=agent.override_timeout_sec,
                setup_timeout_sec=self.harness.get("setup_timeout_sec", agent.override_setup_timeout_sec),
                extra_allowed_hosts=agent.extra_allowed_hosts))
        result.agents = agents
        from life_arena.runtime.plan import environment_config
        if self.environment.get("import_path"):
            fields = result.environment.model_dump(exclude={"type", "import_path", "kwargs"})
            result.environment = environment_config(self.environment["import_path"],
                self.environment.get("kwargs", {}), **fields)
        else:
            result.environment.kwargs.update(copy.deepcopy(self.environment.get("kwargs", {})))
        return result

    def route_env(self, cell) -> dict[str, str]:
        route = self.routing.get(cell.model_key)
        if not route:
            return {}
        entry = model_catalog.entry_for(cell.model if "/" in cell.model else f"openai/{cell.model}")
        env = {entry.route.api_base_env: route["endpoint"]}
        if key := route.get("credential_env"):
            secret = os.environ.get(key)
            if not secret:
                raise ValueError(f"credential environment variable unavailable: {key}")
            env[entry.route.api_key_env] = secret
        if self.model_policy is not None:
            env["LIFE_AGENT_MODEL_POLICY"] = json.dumps(self.model_policy)
        return env


def load_runtime(path: Path, value: dict | None = None, *, model_identity: ModelIdentity | None = None) -> RuntimeConfig:
    path = path.resolve()
    value = read_config(path) if value is None else value
    unknown = set(value) - {"schema_version", "run", "task", "harness", "routing", "environment"}
    if unknown:
        raise ValueError(f"unknown runtime config fields: {sorted(unknown)}")
    if value.get("schema_version", 1) != 1:
        raise ValueError("unsupported runtime config schema")
    task = value.get("task", {})
    validate_overrides(task)
    harness = copy.deepcopy(value.get("harness", {}))
    if not isinstance(harness, dict) or set(harness) - {"kwargs", "skills", "setup_timeout_sec", "hint_file"}:
        raise ValueError("harness supports kwargs, skills, setup_timeout_sec and hint_file")
    if "hint_file" in harness:
        hint = harness["hint_file"]
        if not isinstance(hint, str) or not hint.strip():
            raise ValueError("harness.hint_file must be a nonempty file path; omit it to disable")
        hint_path = (path.parent / hint).resolve()
        if not hint_path.is_file():
            raise ValueError("harness.hint_file does not exist or is not a file")
        try:
            text = hint_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ValueError("harness.hint_file must be readable UTF-8 text") from exc
        if not text.strip():
            raise ValueError("harness.hint_file is empty; omit it to disable")
        harness["hint_file"] = str(hint_path)
    if "setup_timeout_sec" in harness and (isinstance(harness["setup_timeout_sec"], bool)
            or not isinstance(harness["setup_timeout_sec"], (int, float))
            or not math.isfinite(harness["setup_timeout_sec"]) or harness["setup_timeout_sec"] <= 0):
        raise ValueError("harness.setup_timeout_sec must be positive")
    if not isinstance(harness.get("kwargs", {}), dict):
        raise ValueError("harness.kwargs must be an object")
    extra_env = harness.get("kwargs", {}).get("extra_env", {})
    if not isinstance(extra_env, dict) or any(not isinstance(item, str) for item in extra_env.values()):
        raise ValueError("harness.kwargs.extra_env must map environment names to strings")
    # Token ceilings are ordinary CLI settings, despite TOKEN in their names.
    for key in extra_env:
        if is_sensitive_env_key(key) and key not in TOKEN_BUDGET_ENV:
            raise ValueError("credentials belong in routing.credential_env, not harness kwargs")
    skills = harness.get("skills", [])
    if not isinstance(skills, list) or not all(isinstance(v, str) for v in skills):
        raise ValueError("harness.skills must be a list of paths or Git sources")
    harness["skills"] = [v if "://" in v or (not v.startswith((".", "/"))
        and not (path.parent / v).exists() and re.fullmatch(r"[^/]+/[^/]+", v))
        else str((path.parent / v).resolve()) for v in skills]
    for key in ("prompt_template_path", "config"):
        if isinstance(harness.get("kwargs", {}).get(key), str):
            harness["kwargs"][key] = str((path.parent / harness["kwargs"][key]).resolve())
            if not Path(harness["kwargs"][key]).is_file():
                raise ValueError(f"harness.kwargs.{key} file does not exist")
    routing = value.get("routing", {})
    if not isinstance(routing, dict):
        raise ValueError("routing must be an object keyed by model")
    model_keys = {model_identity.alias} if model_identity else set()
    if set(routing) - model_keys:
        raise ValueError(f"unknown routing model keys: {sorted(set(routing) - model_keys)}")
    for name, route in routing.items():
        if not isinstance(route, dict) or set(route) - {"endpoint", "credential_env"}:
            raise ValueError(f"routing.{name} supports endpoint and credential_env")
        endpoint = route.get("endpoint", "")
        if not isinstance(endpoint, str):
            raise ValueError(f"routing.{name}.endpoint must be an HTTP URL")
        parsed = urlparse(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError(f"routing.{name}.endpoint must be an HTTP URL")
        if "credential_env" in route and (not isinstance(route["credential_env"], str)
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", route["credential_env"])):
            raise ValueError(f"routing.{name}.credential_env must name an environment variable")
    environment = value.get("environment", {})
    if not isinstance(environment, dict) or set(environment) - {"kwargs", "import_path"} or not isinstance(environment.get("kwargs", {}), dict):
        raise ValueError("environment supports adapter kwargs only; resources belong in task.environment")
    return RuntimeConfig(str(path), hashlib.sha256(path.read_bytes()).hexdigest(), task, harness, routing, environment, model_identity=model_identity)


COMMON = {
    "schema_version",
    "run",
    "task",
    "harness",
    "model",
    "environment",
    "effort",
    "max_output_tokens",
    "transport",
    "capture",
    "scheduler",
}


def check_capture(value):
    """``capture`` may be omitted or ``{enabled: false}``; capture itself is not supported."""
    capture = value.get("capture")
    if capture is None:
        return
    if capture != {"enabled": False}:
        raise ValueError(
            "training-data capture is not part of life-arena evaluation; "
            "omit capture or set capture: {enabled: false}"
        )


def resolve(path: Path, value: dict, args):
    """Compile a schema 2 document into the shared runtime configuration."""
    if value.get("schema_version") != 2:
        raise ValueError("evaluation configs require schema_version: 2")
    check_capture(value)
    from life_arena.core.execution_profile import SchedulerProfile
    scheduler = copy.deepcopy(value.get("scheduler") or {})
    slots = scheduler.get("trials_per_worker", SchedulerProfile.model_fields["trials_per_worker"].default)
    if "--concurrency" in args.provided_options or not any(k in scheduler for k in ("workers", "trials_per_worker", "concurrency")):
        scheduler.update(concurrency=args.concurrency, workers=math.ceil(args.concurrency/slots))
    else:
        args.concurrency = scheduler.get("concurrency") or scheduler.get("workers", 1)*slots
    if "--max-attempts" in args.provided_options:
        scheduler["max_attempts"] = args.max_attempts
    else:
        args.max_attempts = scheduler.get("max_attempts", SchedulerProfile.model_fields["max_attempts"].default)
    scheduler = SchedulerProfile.model_validate(scheduler).model_dump(mode="json")
    if unknown := set(value) - COMMON:
        raise ValueError(f"unknown unified config fields: {sorted(unknown)}")
    if (
        args.harness is None
        or len(args.harness) != 1
        or args.harness[0] not in {"claude-code", "codex", "reference"}
    ):
        raise ValueError("schema 2 selects exactly one claude-code, codex or reference harness")
    if args.model is None or len(args.model) != 1:
        raise ValueError("schema 2 selects exactly one model profile")
    model = ModelProfile.model_validate(value.get("model"))
    identity = ModelIdentity.from_profile(args.model[0], model)
    effort = value.get("effort")
    model.request_parameters(effort)
    transport = {
        "request_timeout_sec": 1800,
        "client_idle_timeout_sec": 2100,
        "keepalive_sec": 10,
        **value.get("transport", {}),
    }
    if set(transport) - {
        "request_timeout_sec",
        "client_idle_timeout_sec",
        "keepalive_sec",
    } or any(type(x) is not int or x <= 0 for x in transport.values()):
        raise ValueError(
            "transport requires positive integer request_timeout_sec/client_idle_timeout_sec/keepalive_sec"
        )
    if (
        not transport["keepalive_sec"]
        < transport["request_timeout_sec"]
        < transport["client_idle_timeout_sec"]
    ):
        raise ValueError("require keepalive < request timeout < client idle timeout")
    ceiling = value.get("max_output_tokens", OUTPUT_TOKENS_PER_TURN)
    if type(ceiling) is not int or ceiling <= 0:
        raise ValueError("max_output_tokens must be a positive integer")
    common = {
        k: copy.deepcopy(value[k])
        for k in ("run", "task", "harness", "environment")
        if k in value
    }
    common["schema_version"] = 1
    common["routing"] = {
        args.model[0]: {
            "endpoint": model.endpoint,
            "credential_env": model.credential.env,
        }
    }
    if args.sandbox == "docker":
        settings = value.get("environment", {})
        if not isinstance(settings, dict) or set(settings) - {"keep_containers"}:
            raise ValueError("Docker environment supports keep_containers only")
        common["environment"] = {"import_path": DOCKER_ENVIRONMENT, "kwargs": settings}
    else:
        settings = value.get("environment", {})
        if not isinstance(settings, dict) or set(settings) - {"sandbox_timeout_sec"}:
            raise ValueError("E2B environment supports sandbox_timeout_sec only")
        common["environment"] = {
            "import_path": "life_arena.environments.e2b_capped:CappedE2BEnvironment",
            "kwargs": settings,
        }
    # model_retries is a shared profile option, not a Harbor descriptor.
    original = common.get("harness", {}).get("kwargs", {})
    if {
        "behavior",
        "model_policy",
        "model_route",
        "keep_relay_archive",
        "model_alias",
        "shared_behavior",
        "shared_transport",
        "shared_model",
        "shared_model_name",
    } & original.keys():
        raise ValueError("internal shared harness options cannot be set directly")
    retries = original.pop("model_retries", 3)
    runtime = load_runtime(path, common, model_identity=identity)
    runtime.validate_harness(args.harness[0])
    runtime.validate_environment(args.sandbox)
    if args.image and runtime.task.get("environment", {}).get("docker_image"):
        raise ValueError(
            "choose one image override: run.image or task.environment.docker_image"
        )
    if args.harness[0] == "reference":
        return _resolve_reference(path, value, common, identity, scheduler, model,
                                  effort, ceiling, transport)
    kwargs = copy.deepcopy(runtime.harness.get("kwargs", {}))
    settings = kwargs.pop("config", {})
    if not isinstance(settings, dict):
        raise ValueError("schema 2 harness.kwargs.config must be an inline mapping")
    settings = copy.deepcopy(settings)
    env = copy.deepcopy(kwargs.pop("extra_env", {}))
    if env.keys() & settings.get("env", {}).keys():
        raise ValueError("agent env is duplicated in config.env and extra_env")
    adapter = args.harness[0].replace("-", "_")
    version = kwargs.pop("version", None)
    if not isinstance(version, str) or not version:
        raise ValueError("schema 2 requires a pinned harness.kwargs.version")
    profile = {
        "adapter": adapter,
        "version": version,
        "settings": settings,
        "skills": runtime.harness["skills"],
        "model_retries": retries,
    }
    for name in (
        "prompt_template_path",
        "max_turns",
        "setting_sources",
        "tools",
        "allowed_tools",
        "disallowed_tools",
        "managed_mcp_services",
        "no_new_privileges",
    ):
        if name in kwargs:
            item = kwargs.pop(name)
            if name in {"tools", "allowed_tools", "disallowed_tools"} and isinstance(
                item, str
            ):
                item = item.split(",") if item else []
            profile[name] = item
    if adapter == "claude_code":
        from life_arena.harness.claude_code_policy import DEFAULT_SETTING_SOURCES, DEFAULT_DISALLOWED_TOOLS

        profile.setdefault("setting_sources", list(DEFAULT_SETTING_SOURCES))
        profile.setdefault("disallowed_tools", list(DEFAULT_DISALLOWED_TOOLS))
        if {"CLAUDE_CODE_MAX_OUTPUT_TOKENS", "CLAUDE_CODE_MAX_RETRIES"} & (
            env.keys() | settings.get("env", {}).keys()
        ):
            raise ValueError(
                "output tokens belong in max_output_tokens; retries in harness.kwargs.model_retries"
            )
        settings["env"] = {**settings.get("env", {}), **env}
        settings["env"].setdefault("CLAUDE_CODE_ATTRIBUTION_HEADER", "0")
    elif env or "env" in settings:
        raise ValueError(
            "Codex extra_env cannot be represented by the shared native config"
        )
    if (
        adapter == "codex"
        and {
            "model",
            "model_provider",
            "model_providers",
            "openai_base_url",
            "mcp_servers",
        }
        & settings.keys()
    ):
        raise ValueError("Codex native config cannot override common model/MCP routing")
    if adapter == "codex" and "web_search" not in kwargs and "web_search" not in settings:
        # 和 claude-code 默认禁 WebSearch、WebFetch 同一个理由：结果不能取决于当天网上搜到了什么。
        kwargs["web_search"] = "disabled"
    if "fallback_model" in kwargs:
        raise ValueError(
            "fallback_model cannot override the single common model profile"
        )
    from harbor.agents.installed.claude_code import ClaudeCode
    from harbor.agents.installed.codex import Codex

    native = ClaudeCode if adapter == "claude_code" else Codex
    if set(kwargs) - {flag.kwarg for flag in native.CLI_FLAGS}:
        raise ValueError(
            "schema 2 native options must be supported CLI flags; settings belong in config"
        )
    profile["cli_options"] = kwargs
    profile = HarnessProfile.model_validate(profile)
    if adapter == "codex" and (
        profile.max_turns is not None
        or profile.setting_sources
        or profile.tools is not None
        or profile.allowed_tools is not None
        or profile.disallowed_tools
    ):
        raise ValueError("Codex uses native config/CLI options, not CC-only settings")
    if (
        adapter == "claude_code"
        and (
            profile.skills
            or runtime.task.get("environment", {}).get("skills_dir")
            or runtime.task.get("environment", {}).get("mcp_servers")
        )
        and "user" not in profile.setting_sources
    ):
        raise ValueError(
            "declared CC skills/MCP require the isolated user setting source in both paths"
        )
    common_harness = {
        "skills": profile.skills,
        "setup_timeout_sec": runtime.harness.get("setup_timeout_sec", 600),
        "kwargs": {
            "version": profile.version,
            "config": profile.settings,
            **profile.cli_options,
        },
    }
    if profile.prompt_template_path:
        common_harness["kwargs"]["prompt_template_path"] = profile.prompt_template_path
    if adapter == "claude_code":
        common_harness["kwargs"] = {
            "behavior": {"harness": profile.model_dump(mode="json"), "model": model.api_model,
                         "max_output_tokens": ceiling,
                         "client_idle_timeout_sec": transport["client_idle_timeout_sec"]},
            "model_alias": model.name,
        }
    else:
        # Codex's transport behavior is outside the CC refactor; its job config
        # still goes through the same Harbor compiler and YAML subprocess entry.
        common_harness["kwargs"].update(shared_behavior=True, shared_transport=transport,
            shared_model=model.api_model, shared_model_name=model.name, model_retries=profile.model_retries)
    if "hint_file" in runtime.harness:
        common_harness["hint_file"] = runtime.harness["hint_file"]
    common["harness"] = common_harness
    runtime = load_runtime(path, common, model_identity=identity)
    runtime = replace(
        runtime,
        model_identity=identity,
        scheduler=scheduler,
        model_policy={
            "profile": model.model_dump(mode="json"),
            "effort": effort,
            "max_output_tokens": ceiling,
            "transport": transport,
        },
    )
    if runtime.environment.get("import_path") is None:
        raise ValueError(
            "schema 2 requires an explicit environment.import_path for this sandbox"
        )
    if not model.capabilities.tools:
        raise ValueError("the selected harness requires model tool calling")
    timeout = runtime.task.get("agent", {}).get("timeout_sec")
    if timeout is None or timeout <= transport["request_timeout_sec"]:
        raise ValueError(
            "schema 2 requires explicit task.agent.timeout_sec above the model request timeout"
        )
    return runtime


#: reference 的这些参数由公共字段定：model 定地址、key、发法和采样参数，
#: max_output_tokens 定输出上限，transport 定单次请求超时。重试次数用它自己的 max_retries。
REFERENCE_OWNED = {"api_base", "api_key_env", "transport", "temperature",
                   "max_output_tokens", "request_timeout_sec", "model_retries"}


def _resolve_reference(path, value, common, identity, scheduler, model, effort,
                       ceiling, transport):
    """reference 在宿主机上直接调模型，不经过沙箱网关，只用来评测 GPT 和 Claude。"""
    if model.protocol not in {"openai_responses", "anthropic_messages"}:
        raise ValueError(
            "schema 2 reference takes an openai_responses or anthropic_messages model; "
            "open models use the catalog route"
        )
    if not model.capabilities.tools:
        raise ValueError("the selected harness requires model tool calling")
    if owned := REFERENCE_OWNED & value.get("harness", {}).get("kwargs", {}).keys():
        raise ValueError(
            f"reference cannot set {sorted(owned)}: they come from the common model, "
            "max_output_tokens and transport fields; retries are max_retries"
        )
    common.setdefault("harness", {}).setdefault("kwargs", {}).update(
        max_output_tokens=ceiling, request_timeout_sec=transport["request_timeout_sec"])
    runtime = load_runtime(path, common, model_identity=identity)
    timeout = runtime.task.get("agent", {}).get("timeout_sec")
    if timeout is None or timeout <= transport["request_timeout_sec"]:
        raise ValueError(
            "schema 2 requires explicit task.agent.timeout_sec above the model request timeout"
        )
    return replace(
        runtime,
        model_identity=identity,
        scheduler=scheduler,
        model_policy={
            "profile": model.model_dump(mode="json"),
            "effort": effort,
            "max_output_tokens": ceiling,
            "transport": transport,
        },
    )


