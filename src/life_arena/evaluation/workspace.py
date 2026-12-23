"""Where one evaluation batch keeps its prepared tasks and job outputs."""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from life_arena.webapp import runner as arena_runner

from life_arena.evaluation.cells import Cell


@dataclass(frozen=True)
class Workspace:
    root: Path

    @property
    def tasks_dir(self) -> Path:
        return self.root / "tasks"

    @property
    def jobs_dir(self) -> Path:
        return self.root / "jobs"

    @cached_property
    def task_store(self):
        """Reuse the batch store instead of reopening its schema per task."""
        return arena_runner.Store(self.root)


def discard(path: Path) -> None:
    """Move a directory aside atomically, then delete it best effort.

    On network filesystems a plain ``rmtree`` can fail the final rmdir with
    ``Directory not empty`` while entries settle; renaming first lets the
    caller proceed immediately.
    """
    if not path.exists():
        return
    doomed = path.with_name(f"{path.name}.discard-{os.getpid()}-{time.time_ns()}")
    try:
        path.rename(doomed)
    except OSError:
        shutil.rmtree(path, ignore_errors=True)
        return
    shutil.rmtree(doomed, ignore_errors=True)


def freeze_constraints(task_dir: Path) -> bool:
    """Pin the task's constraints as they ship.

    Removes ``constraints.dynamic.json`` so every run of a question is graded
    against the template's ``tests/constraints.json``. Nothing is written into
    the task directory: Harbor builds the sandbox payload from a fixed list of
    task files, and an unknown file aborts the trial.
    """
    for candidate in task_dir.rglob("constraints.dynamic.json"):
        candidate.unlink()
    return (task_dir / "tests" / "constraints.json").exists()


def _is_arena_task(source: Path) -> bool:
    return (source / "arena_task.json").exists()


def build_from_template(cell: Cell, workspace: Workspace, *, sandbox: str,
                        image: str | None = None) -> Path:
    """Build a task directory from (brief, assets) through ``create_task``."""
    from life_arena.webapp.asset_store import StoredAsset
    from life_arena.webapp.runner import create_task

    uploads = [
        StoredAsset(
            asset_id=asset.sha256[:16],
            filename=asset.filename,
            sha256=asset.sha256,
            size=asset.size,
            blob_path=asset.path(),
        )
        for asset in cell.task.assets
    ]
    discard(workspace.tasks_dir / cell.label)
    task_dir = create_task(
        workspace.task_store,
        task_id=cell.label,
        domain_key=cell.task.domain,
        brief=cell.task.brief,
        uploads=uploads,
        track=cell.task.track,
        harness=cell.harness,
        sandbox=sandbox,
        image=image,
    )
    freeze_constraints(task_dir)
    return task_dir


def build_task_dir(cell: Cell, workspace: Workspace, *, sandbox: str,
                   image: str | None = None) -> Path:
    """Materialise the task directory for this cell.

    A complete arena task is copied (assets hard-linked when possible) rather
    than rebuilt; anything else is built from the domain template.
    """
    if not _is_arena_task(cell.task.source_dir):
        return build_from_template(cell, workspace, sandbox=sandbox, image=image)

    original = json.loads((cell.task.source_dir / "arena_task.json").read_text())
    if original.get("sandbox") and original["sandbox"] != sandbox:
        raise ValueError(
            "task was prepared for a different sandbox; keep its backend or rebuild from source inputs"
        )

    target = workspace.tasks_dir / cell.label
    discard(target)
    shutil.copytree(cell.task.source_dir, target, symlinks=True)
    # Per-run edits must never follow a metadata symlink back into the source.
    for path in (target / "task.toml", target / "arena_task.json", *target.glob("harness_prompt*.j2")):
        if path.is_symlink():
            content = path.read_bytes()
            path.unlink()
            path.write_bytes(content)

    assets_dir = target / "environment" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for asset in cell.task.assets:
        source = asset.path()
        if not source.exists():
            raise FileNotFoundError(f"asset missing for {cell.label}: {asset.filename}")
        destination = assets_dir / asset.filename
        if not destination.exists():
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)

    freeze_constraints(target)
    _override_image(target, cell.task.domain, sandbox, image)
    return target


def _override_image(task_dir: Path, domain: str, sandbox: str, image: str | None) -> None:
    if image is None:
        return
    arena_runner._apply_prebuilt_images(task_dir, sandbox, domain, image)
    manifest_path = task_dir / "arena_task.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["sandbox_image"] = image
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
