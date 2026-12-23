"""Resolve explicit runtime overrides once, without topic-specific policy."""
from __future__ import annotations

from life_arena.core.agent_profile import TOKEN_BUDGET_ENV

import copy
import hashlib
import json
import math
from pathlib import Path
import tomllib

import toml
from harbor.models.task.config import AgentConfig, EnvironmentConfig, MCPServerConfig, TaskConfig, VerifierConfig
from harbor.utils.env import is_sensitive_env_key


def merge(base: dict, overrides: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        previous = result.get(key)
        result[key] = merge(previous if isinstance(previous, dict) else {}, value) if isinstance(value, dict) else copy.deepcopy(value)
    return result


def validate_overrides(overrides: dict) -> None:
    sections = {"environment": EnvironmentConfig, "agent": AgentConfig, "verifier": VerifierConfig}
    if not isinstance(overrides, dict) or set(overrides) - sections.keys():
        raise ValueError("task overrides support environment, agent and verifier only")
    for section, values in overrides.items():
        if not isinstance(values, dict):
            raise ValueError(f"task.{section} must be an object")
        unknown = set(values) - sections[section].model_fields.keys()
        if unknown:
            raise ValueError(f"unknown task.{section} fields: {sorted(unknown)}")
        if section == "verifier" and "environment" in values:
            validate_overrides({"environment": values["environment"]})
        if section == "environment" and "mcp_servers" in values:
            servers = values["mcp_servers"]
            if not isinstance(servers, list):
                raise ValueError("task.environment.mcp_servers must be a list")
            names = set()
            for server in servers:
                if not isinstance(server, dict) or set(server) - MCPServerConfig.model_fields.keys():
                    raise ValueError("unsupported task.environment.mcp_servers fields")
                parsed = MCPServerConfig.model_validate(server)
                if not parsed.name.strip() or parsed.name in names:
                    raise ValueError("MCP names must be nonempty and unique")
                names.add(parsed.name)
        for key, value in values.items():
            if value is None:
                raise ValueError(f"task.{section}.{key}: omit inherited fields rather than setting null")
            if key in {"cpus", "memory_mb", "storage_mb", "timeout_sec", "build_timeout_sec"}:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"task.{section}.{key} must be positive")


def resolve_task_runtime(task: dict, overrides: dict, *, source: str = "run config") -> dict:
    validate_overrides(overrides)
    result = merge(task, overrides)
    validated = TaskConfig.model_validate(result).model_dump(mode="json")
    values = {key: validated[key] for key in ("environment", "agent", "verifier")}
    provenance = {}
    def walk(node, prefix=""):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                walk(value, path)
            else:
                provenance[path] = source
    walk(overrides)
    return {"task": result, "effective": values, "overrides": copy.deepcopy(overrides),
            "overridden_fields": provenance,
            "inherited_fields_source": "task.toml / Harbor defaults"}


def read_task_runtime(task_dir: Path, overrides: dict | None = None, *, source="run config") -> dict:
    path = task_dir / "task.toml"
    resolved = resolve_task_runtime(tomllib.loads(path.read_text()), overrides or {}, source=source)
    resolved["task_config_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return resolved


def apply_task_runtime(task_dir: Path, overrides: dict, *, source="run config") -> dict:
    resolved = read_task_runtime(task_dir, overrides, source=source)
    path = task_dir / "task.toml"
    if overrides:
        path.write_text(toml.dumps(resolved["task"]))
    resolved["effective_task_config_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Records only runtime sections, never credentials from host environment.
    report = public_runtime(resolved)
    (task_dir / "runtime-effective.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return resolved


def public_runtime(resolved: dict) -> dict:
    def redact(value):
        if isinstance(value, dict):
            return {key: ("[REDACTED]" if is_sensitive_env_key(key)
                          and key not in TOKEN_BUDGET_ENV and isinstance(item, str)
                          and not item.startswith("${") else redact(item)) for key, item in value.items()}
        if isinstance(value, list):
            return [redact(item) for item in value]
        return value
    return redact({k: v for k, v in resolved.items() if k != "task"})


def execution_timeout(effective: dict, explicit: float | None = None, *, setup_timeout_sec=360, install_only=False) -> float:
    """One outer deadline for all entry points, based on resolved Harbor phases."""
    if explicit is not None and (not math.isfinite(explicit) or explicit <= 0):
        raise ValueError("execution timeout must be positive and finite")
    agent = 0 if install_only else effective["agent"]["timeout_sec"]
    if agent is None:
        if explicit is None:
            raise ValueError("unbounded agent timeout requires an explicit process timeout")
        return explicit
    # Harbor gives a separate verifier environment another environment-start
    # phase, currently using the top-level build timeout for that phase too.
    starts = 2 if (not install_only and (effective["verifier"]["environment_mode"] == "separate"
                   or effective["verifier"]["environment"] is not None)) else 1
    minimum = (starts * effective["environment"]["build_timeout_sec"] + setup_timeout_sec + agent
               + (0 if install_only else effective["verifier"]["timeout_sec"]) + 600)
    if explicit is not None and explicit < minimum:
        raise ValueError(f"process timeout {explicit}s is below phase budget {minimum}s")
    return explicit if explicit is not None else minimum
