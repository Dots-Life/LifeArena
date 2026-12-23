"""The unit of an evaluation batch: one question under one harness and model."""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, replace
from pathlib import Path

from life_arena.runtime.identity import ModelIdentity

from life_arena.evaluation.tasks import Task, find, load_all, unique_questions

HARNESSES = ("claude-code", "codex", "reference")

#: Task concurrency above this only warns; it is not a model request limit.
CONCURRENCY_WARNING_THRESHOLD = 512


class ConcurrencyLimitError(ValueError):
    """Invalid task concurrency."""


def check_concurrency(value: int) -> int:
    """Validate positivity and warn, without changing requested concurrency."""
    if value < 1:
        raise ConcurrencyLimitError(f"concurrency must be >= 1, got {value}")
    if value > CONCURRENCY_WARNING_THRESHOLD:
        logging.getLogger(__name__).warning(
            "Requested task concurrency %s exceeds the advisory threshold of %s; "
            "continuing with %s. Task concurrency is not model request concurrency.",
            value, CONCURRENCY_WARNING_THRESHOLD, value,
        )
    return value


@dataclass(frozen=True)
class Cell:
    task: Task
    harness: str
    model_key: str
    model_identity: ModelIdentity | None = None

    @property
    def model(self) -> str:
        """The model name the harness is given; comes from the declared model."""
        if self.model_identity is None:
            raise ValueError("an evaluation cell needs the model declared in its run config")
        if self.model_identity.alias != self.model_key:
            raise ValueError("cell model key differs from its run identity")
        return self.model_identity.name

    @property
    def label(self) -> str:
        return f"{self.task.task_id}-{self.harness}-{self.model_key}"


def build_matrix(tasks: list[Task], *, harnesses, models, repeats: int = 1) -> list[Cell]:
    if unknown := set(harnesses) - set(HARNESSES):
        raise ValueError(f"unsupported harnesses: {sorted(unknown)}")
    cells = [Cell(t, h, m) for t, h, m in itertools.product(tasks, harnesses, models)]
    return [c for c in cells for _ in range(repeats)]


def _library(args) -> list[Task]:
    if not args.tasks:
        raise ValueError("run.tasks must name at least one task library directory")
    store = Path(args.asset_store) if args.asset_store else None
    return load_all(*map(Path, args.tasks), asset_store=store)


def _windowed(tasks: list[Task], args) -> list[Task]:
    window = tasks[args.offset:]
    return window[:args.limit] if args.limit else window


def _selected(args) -> list[Task]:
    tasks = list(unique_questions(_library(args)).values())
    if args.select:
        picked: dict[str, Task] = {}
        for pattern in args.select:
            hits = [t for t in find(pattern, tasks) if not t.missing_assets()]
            if not hits:
                raise ValueError(f"no runnable question matches {pattern!r}")
            picked[hits[0].key] = hits[0]
        tasks = list(picked.values())
    else:
        if missing := [t.task_id for t in tasks if t.missing_assets()]:
            raise ValueError(
                f"{len(missing)} questions have missing assets: {', '.join(missing[:5])}"
                + (" ..." if len(missing) > 5 else "")
            )
    return _windowed(tasks, args)


def _plan_cells(args) -> list[Cell]:
    """The cells named in a plan file: ``task_id [harness]`` per line, ``#`` comments."""
    wanted: dict[str, str] = {}
    for raw in Path(args.plan).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        task_id, _, harness = line.partition(" ")
        harness = harness.strip()
        if harness and harness not in HARNESSES:
            raise ValueError(f"{harness!r} is not a supported harness")
        wanted[task_id] = harness
    found = {t.task_id: t for t in _library(args)}
    if missing := sorted(set(wanted) - set(found)):
        raise ValueError(
            f"{len(missing)} planned questions are not in the task libraries: "
            + ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        )
    return [Cell(found[task_id], harness, args.model[0])
            for task_id, chosen in wanted.items()
            for harness in ((chosen,) if chosen else args.harness)]


def select_cells(args, model_identity: ModelIdentity) -> list[Cell]:
    if args.plan:
        cells = _plan_cells(args) * args.repeats
    else:
        cells = build_matrix(_selected(args), harnesses=args.harness,
                             models=args.model, repeats=args.repeats)
    if any(cell.model_key != model_identity.alias for cell in cells):
        raise ValueError("selected cells differ from the shared model identity")
    cells = [replace(cell, model_identity=model_identity) for cell in cells]
    if not cells or any(
        cell.harness != args.harness[0] or cell.model != model_identity.name
        for cell in cells
    ):
        raise ValueError("selected cells differ from the shared model/harness")
    return cells
