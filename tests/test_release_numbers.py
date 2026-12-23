"""README.md states the arena's execution budget to readers.

The task templates and example configurations must match the runtime defaults.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from life_arena.core import arena_budget as b
from life_arena.harness.budget import Budget

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = sorted((ROOT / "tasks/_templates").glob("*/task.toml*"))
CONFIGS = sorted(
    p for p in (ROOT / "examples").rglob("*.yaml") if p.is_file()
)

HOURS = f"{b.HOURS_PER_TASK} hours per task"
TOKENS = f"{b.OUTPUT_TOKENS_PER_TURN // 1000}K max output tokens per turn"
SANDBOX = f"{b.SANDBOX_CPUS} vCPUs / {b.SANDBOX_MEMORY_MB // 1024} GiB RAM"


def _sections(text: str) -> dict[str, dict[str, object]]:
    """Section → key → value, for templates that are and are not valid TOML.

    ``task.toml.in`` carries ``{name}``-style placeholders, so it cannot go
    through tomllib; the templates that can are parsed by hand all the same, so
    one reading covers both.
    """
    out: dict[str, dict[str, object]] = {}
    section = ""
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line
            continue
        if "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if value.isdigit():
            out.setdefault(section, {})[key] = int(value)
    return out


def test_the_readme_states_the_budget_the_code_defines():
    text = (ROOT / "README.md").read_text("utf-8")
    assert HOURS in text
    assert TOKENS in text
    assert SANDBOX in text


def test_the_task_readme_states_the_same_budget():
    text = (ROOT / "tasks/README.md").read_text("utf-8")
    assert HOURS in text
    assert TOKENS in text
    assert SANDBOX in text


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.parent.name)
def test_every_task_template_carries_that_budget(path):
    sections = _sections(path.read_text("utf-8"))
    assert sections["[agent]"]["timeout_sec"] == b.WALL_CLOCK_SEC, path
    assert sections["[environment]"]["cpus"] == b.SANDBOX_CPUS, path
    assert sections["[environment]"]["memory_mb"] == b.SANDBOX_MEMORY_MB, path


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_shipped_configs_use_that_budget(path):
    config = yaml.safe_load(path.read_text("utf-8")) or {}
    if "max_output_tokens" in config:
        assert config["max_output_tokens"] == b.OUTPUT_TOKENS_PER_TURN, path
    task = config.get("task") or {}
    if "agent" in task:
        assert task["agent"]["timeout_sec"] == b.WALL_CLOCK_SEC, path
    environment = task.get("environment") or {}
    if "cpus" in environment:
        assert environment["cpus"] == b.SANDBOX_CPUS, path
    if "memory_mb" in environment:
        assert environment["memory_mb"] == b.SANDBOX_MEMORY_MB, path


def test_the_code_defaults_are_that_budget():
    assert Budget().max_output_tokens == b.OUTPUT_TOKENS_PER_TURN

    from life_arena.runtime import defaults

    docker = defaults.BACKEND_TIMEOUTS["docker"]
    assert docker["wall_clock_sec"] == b.WALL_CLOCK_SEC
    assert docker["agent_timeout_sec"] == b.AGENT_KILL_SEC
    assert docker["side_timeout_sec"] == b.SIDE_KILL_SEC

    # The default the evaluation config falls back to when a run omits it.
    from life_arena.evaluation import config as evaluation_config

    source = Path(evaluation_config.__file__).read_text("utf-8")
    assert "max_output_tokens\", 32000" not in source


def test_the_e2b_budget_stays_under_its_lease():
    """E2B refuses a lease over an hour; the template number cannot leak there."""
    from life_arena.runtime import defaults

    e2b = defaults.BACKEND_TIMEOUTS["e2b"]
    assert e2b["agent_timeout_sec"] < 3600
    assert e2b["side_timeout_sec"] < 3600

def test_template_docs_do_not_restate_a_different_budget():
    """A template README or prompt that repeats the numbers can drift too."""
    for path in sorted((ROOT / "tasks/_templates").rglob("*")):
        if path.suffix not in {".md", ".j2"}:
            continue
        text = path.read_text("utf-8")
        assert "64000" not in text, path
        assert "4 CPU、32 GiB" not in text, path
        assert "2 小时" not in text, path


def test_public_track_names_and_order():
    import re

    from life_arena.webapp import domains

    tracks = {
        "interior_3d": "3D interiors", "travel_planning": "Travel planning",
        "photo_edit": "Photo editing", "video_edit": "Video editing",
        "animation": "2D animation", "shopping": "Shopping",
    }
    assert list(domains.DOMAINS) == list(tracks)
    readme = (ROOT / "README.md").read_text("utf-8")
    assert re.findall(r'<tr><td width="18%">([^<]+)</td>', readme) == list(tracks.values())
    templates = (ROOT / "tasks/README.md").read_text("utf-8")
    assert re.findall(r"^\| ([^|]+) \| \[`(\w+)`\]", templates, re.M) == [
        (label, key) for key, label in tracks.items()
    ]
