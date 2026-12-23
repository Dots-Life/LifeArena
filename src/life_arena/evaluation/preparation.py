"""Prepare one frozen task set for every execution mode."""

from __future__ import annotations

import json
import hashlib
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import tomllib

from harbor.environments.definition import require_agent_environment_definition


def _can_reuse_task(cell, directory: Path, backend: str, image: str | None) -> bool:
    """Recognise completed preparation, including batches made before receipts.

    create_task writes arena_task.json last, after copying the whole context.
    An interrupted write or a mismatched input is never reused.
    """
    try:
        manifest = json.loads((directory / "arena_task.json").read_text())
        task_config = tomllib.loads((directory / "task.toml").read_text())
        source_manifest = cell.task.source_dir / "arena_task.json"
        if source_manifest.is_file():
            expected = json.loads(source_manifest.read_text())
            if manifest != expected:
                return False
        else:
            expected = {
                "task_id": cell.label,
                "domain": cell.task.domain,
                "track": cell.task.track,
                "harness": cell.harness,
                "sandbox": backend,
                "brief": cell.task.brief,
            }
            if any(manifest.get(key) != value for key, value in expected.items()):
                return False
            assets = manifest.get("assets", [])
            if [
                (a.get("original_filename"), a.get("sha256"), a.get("size"))
                for a in assets
            ] != [(a.filename, a.sha256, a.size) for a in cell.task.assets]:
                return False
            for asset in assets:
                path = directory / "environment" / "assets" / asset["filename"]
                if not path.is_file() or path.stat().st_size != asset["size"]:
                    return False
        if image and task_config["environment"].get("docker_image") != image:
            return False
        return (
            (directory / "instruction.md").is_file()
            and (directory / "tests" / "constraints.json").is_file()
            and (directory / "harness_prompt.j2").is_file()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def prepare_tasks(
    cells,
    workspace,
    scheduler,
    backend: str,
    image: str | None,
    runtime=None,
    *,
    resume: bool = False,
    prompt_template_path=None,
) -> list[dict]:
    from life_arena.evaluation.workspace import build_task_dir, freeze_constraints

    repeats = Counter(cell.label for cell in cells)
    unique = {cell.label: cell for cell in cells}
    root = workspace.tasks_dir.resolve()
    for label in unique:
        if not (root / label).resolve().is_relative_to(root):
            raise ValueError("task identity escapes the workspace")
    # Freeze behavior before copying. Resuming with removed overrides must not
    # retain their old values in an already-prepared task.toml.
    from dataclasses import asdict

    from life_arena.runtime.execution import atomic_json

    behavior = asdict(runtime) if runtime is not None else None
    if behavior:
        for key in ("source", "sha256", "scheduler"):
            behavior.pop(key, None)
    declaration = {
        "cells": [asdict(cell) for cell in cells],
        "backend": backend,
        "image": image,
        "runtime": behavior,
        "prompt_template_path": prompt_template_path,
    }

    hint = None
    if runtime is not None and runtime.harness.get("hint_file"):
        hint_path = Path(runtime.harness["hint_file"])
        text = hint_path.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError("harness.hint_file is empty; omit it to disable")
        hint = {"path": str(hint_path), "text": text,
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
        declaration["hint"] = hint
        if prompt_template_path:
            declaration["hint_base_template_sha256"] = hashlib.sha256(
                Path(prompt_template_path).read_bytes()).hexdigest()

    def encode(value):
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"unserializable preparation field: {type(value).__name__}")

    declaration = json.loads(json.dumps(declaration, default=encode))
    receipt = workspace.root / "preparation-plan.json"
    if receipt.is_file():
        if not resume:
            raise FileExistsError("task preparation exists; use --resume")
        if json.loads(receipt.read_text()) != declaration:
            raise ValueError(
                "resume changes frozen task preparation inputs or behavior"
            )
    elif resume and workspace.tasks_dir.exists() and any(workspace.tasks_dir.iterdir()):
        raise ValueError(
            "historical preparation has no frozen inputs; use a new workspace"
        )
    atomic_json(receipt, declaration)
    # Initialise SQLite once, before parallel workers touch task directories.
    workspace.task_store
    workers = min(scheduler.prepare_concurrency, len(unique))
    started = time.monotonic()
    state_path = workspace.root / "preparation-status.json"

    def record(completed, reused, state):
        value = {
            "state": state,
            "total": len(unique),
            "completed": completed,
            "reused": reused,
            "concurrency": workers,
            "elapsed_sec": round(time.monotonic() - started, 2),
        }
        pending = state_path.with_suffix(".tmp")
        pending.write_text(json.dumps(value, ensure_ascii=False) + "\n")
        pending.replace(state_path)
        print(
            f"[prepare] {completed}/{len(unique)} complete, reused={reused}, "
            f"concurrency={workers}, state={state}",
            file=sys.stderr,
            flush=True,
        )

    def prepare_one(cell):
        directory = workspace.tasks_dir / cell.label
        reused = resume and _can_reuse_task(cell, directory, backend, image)
        if not reused:
            directory = build_task_dir(cell, workspace, sandbox=backend, image=image)
        else:
            freeze_constraints(directory)
        if runtime is not None:
            resolved = runtime.apply_task(directory)
            # Validate the effective environment after applying run overrides.
            # Imported packages can supply their own build definition.
            require_agent_environment_definition(
                directory / "environment",
                docker_image=resolved["effective"]["environment"].get("docker_image"),
            )
        template = directory / f"harness_prompt-{cell.harness}.j2"
        if not template.exists():
            template = directory / "harness_prompt.j2"
        chosen = prompt_template_path or str(template)
        if cell.harness == "reference":
            # reference 不用 harness 提示词，系统提示在任务目录的 system_prompt_*.txt 里。
            if hint is not None:
                raise ValueError("hint_file goes into the harness prompt, which reference does not use")
            chosen = None
        elif not Path(chosen).is_file():
            raise ValueError("prepared task is missing its harness prompt")
        if hint is not None:
            # A literal Jinja string prevents hint text (including {{ ... }})
            # from being interpreted as template code. Keep the base untouched.
            body = Path(chosen).read_text(encoding="utf-8")
            composed = "{{ " + json.dumps(hint["text"], ensure_ascii=False) + " }}\n\n" + body
            chosen = directory / "prompt-with-hint.j2"
            metadata = {"hint_sha256": hint["sha256"],
                        "base_template_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                        "template_sha256": hashlib.sha256(composed.encode("utf-8")).hexdigest()}
            manifest = directory / "hint-manifest.json"
            if reused and manifest.exists():
                if (json.loads(manifest.read_text()) != metadata or not chosen.is_file()
                        or chosen.read_text(encoding="utf-8") != composed):
                    raise ValueError("resume changes frozen hint template")
            else:
                chosen.write_text(composed, encoding="utf-8")
                atomic_json(manifest, metadata)
        return {
            "task_id": cell.task.task_id,
            "path": str(directory.resolve()),
            "model_identity": cell.model_identity.model_dump(mode="json")
            if cell.model_identity
            else None,
            "repeats": repeats[cell.label],
            "overrides": {
                "harness": {
                    "overrides": {"prompt_template_path": str(Path(chosen).resolve()) if chosen else None}
                }
            },
        }, reused

    prepared = {}
    reused_count = 0
    record(0, 0, "preparing")
    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            pending = {
                pool.submit(prepare_one, cell): label for label, cell in unique.items()
            }
            try:
                for future in as_completed(pending):
                    item, reused = future.result()
                    prepared[pending[future]] = item
                    reused_count += int(reused)
                    if len(prepared) % 25 == 0 or len(prepared) == len(unique):
                        record(len(prepared), reused_count, "preparing")
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
    except BaseException:
        record(len(prepared), reused_count, "interrupted")
        raise
    record(len(prepared), reused_count, "complete")
    # Completion order must not change the input order or repeat assignment.
    return [prepared[label] for label in unique]
