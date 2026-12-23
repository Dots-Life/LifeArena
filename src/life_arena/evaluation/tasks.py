"""Read runnable questions out of arena task directories.

A task library is a directory whose children each hold an ``arena_task.json``
manifest -- the layout ``webapp.runner.create_task`` writes and the human
panel imports. The same brief can appear under several task ids (one copy per
harness that once ran it); those copies are one question, so selection groups
them by (brief, assets).

Assets resolve to the file the task directory vendors under
``environment/assets/``. A library that keeps only content hashes can name a
content-addressed store (``<store>/<sha[:2]>/<sha>``) instead.
"""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Asset:
    filename: str
    sha256: str
    size: int
    #: Set when the manifest's task directory ships the file itself.
    local: Path | None = None
    #: Optional content-addressed store to fall back on.
    store: Path | None = None

    def path(self) -> Path:
        """Where the bytes are: the vendored copy first, then the store."""
        if self.local is not None and self.local.exists():
            return self.local
        if self.store is not None:
            return self.store / self.sha256[:2] / self.sha256
        return self.local or Path(self.filename)


@dataclass(frozen=True)
class Task:
    task_id: str
    domain: str
    track: str
    brief: str
    assets: tuple[Asset, ...]
    source_dir: Path

    @property
    def key(self) -> str:
        """Identity of the *question*, independent of which harness ran it."""
        digest = hashlib.sha256(self.brief.encode()).hexdigest()[:8]
        joined = ",".join(sorted(a.sha256 for a in self.assets))
        return f"{self.domain}-{digest}-{hashlib.sha256(joined.encode()).hexdigest()[:6]}"

    def missing_assets(self) -> list[Asset]:
        return [a for a in self.assets if not a.path().exists()]


def _coerce_assets(raw, task_dir: Path, store: Path | None) -> tuple[Asset, ...]:
    """Assets may be a list of dicts, or a string holding that list as JSON."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return ()
    out = []
    for item in raw or ():
        if not isinstance(item, dict):
            continue
        sha = item.get("sha256") or ""
        if not sha:
            continue
        filename = item.get("filename", "")
        vendored = task_dir / "environment" / "assets" / filename
        out.append(Asset(filename, sha, int(item.get("size") or 0),
                         vendored if vendored.exists() else None, store))
    return tuple(out)


def task_domain(directory: Path, declared: str) -> str:
    """Identify old animation packages by their explicit template metadata."""
    if declared == "video_edit" and (directory / "task.toml").is_file():
        with (directory / "task.toml").open("rb") as handle:
            metadata = tomllib.load(handle).get("metadata", {})
        if metadata.get("origin") in {"animation-arena-v2", "animation-arena"}:
            return "animation"
    return declared


def load_all(*libraries: Path, asset_store: Path | None = None) -> list[Task]:
    tasks: list[Task] = []
    for library in libraries:
        library = Path(library)
        if not library.is_dir():
            raise FileNotFoundError(f"task library does not exist: {library}")
        for manifest in sorted(library.glob("*/arena_task.json")):
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            tasks.append(
                Task(
                    task_id=data.get("task_id", manifest.parent.name),
                    domain=task_domain(manifest.parent, data.get("domain", "")),
                    track=data.get("track", "bash"),
                    brief=data.get("brief") or "",
                    assets=_coerce_assets(data.get("assets"), manifest.parent, asset_store),
                    source_dir=manifest.parent,
                )
            )
    return tasks


def unique_questions(tasks: list[Task]) -> dict[str, Task]:
    """One representative per question, preferring a copy whose assets exist
    and, among those, one that carries per-harness prompt templates."""
    best: dict[str, Task] = {}
    for task in tasks:
        current = best.get(task.key)
        if current is None:
            best[task.key] = task
            continue
        if len(current.missing_assets()) > len(task.missing_assets()):
            best[task.key] = task
        elif (len(current.missing_assets()) == len(task.missing_assets())
              and not _has_harness_prompts(current)
              and _has_harness_prompts(task)):
            best[task.key] = task
    return best


def _has_harness_prompts(task: Task) -> bool:
    return any(task.source_dir.glob("harness_prompt-*.j2"))


def find(pattern: str, tasks: list[Task]) -> list[Task]:
    """Locate questions by task id or a substring of the brief."""
    pool = unique_questions(tasks).values()
    return [t for t in pool if pattern == t.task_id or pattern in t.brief]
