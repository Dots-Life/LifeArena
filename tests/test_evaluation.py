"""life_arena.evaluation: selection, preparation, config and dry-run planning."""
import json
import threading
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from life_arena.core.config_io import write_yaml
from life_arena.core.execution_profile import SchedulerProfile
from life_arena.evaluation import cli, preparation, workspace as ws
from life_arena.evaluation.cells import Cell, ConcurrencyLimitError, check_concurrency
from life_arena.evaluation.config import check_capture
from life_arena.evaluation.tasks import Asset, Task, find, load_all, unique_questions


# ---- concurrency -------------------------------------------------------------

@pytest.mark.parametrize("value", [513, 4096])
def test_large_concurrency_warns_without_clamping(value, caplog):
    assert check_concurrency(value) == value
    assert "continuing with" in caplog.text and str(value) in caplog.text


@pytest.mark.parametrize("value", [1, 512])
def test_small_concurrency_is_unchanged_without_warning(value, caplog):
    assert check_concurrency(value) == value
    assert not caplog.records


@pytest.mark.parametrize("value", [0, -1])
def test_nonpositive_concurrency_is_invalid(value):
    with pytest.raises(ConcurrencyLimitError, match=">= 1"):
        check_concurrency(value)


# ---- preparation -------------------------------------------------------------

def cells_at(tmp_path, count=3):
    source = tmp_path / "input"
    source.mkdir()
    media = source / "clip.mp4"
    media.write_bytes(b"media")
    return [
        Cell(Task(f"task-{i}", "video_edit", "bash", f"brief-{i}",
                  (Asset("clip.mp4", "a" * 64, 5, media),), source),
             "claude-code", "model")
        for i in range(count)
    ]


def fake_build(cell, workspace, **kwargs):
    directory = workspace.tasks_dir / cell.label
    (directory / "environment/assets").mkdir(parents=True, exist_ok=True)
    (directory / "tests").mkdir(exist_ok=True)
    (directory / "environment/assets/clip.mp4").write_bytes(b"media")
    (directory / "tests/constraints.json").write_text("{}")
    (directory / "task.toml").write_text('[environment]\ndocker_image = "fixture:image"\n')
    (directory / "instruction.md").write_text(cell.task.brief)
    (directory / "harness_prompt.j2").write_text("original prompt")
    (directory / "arena_task.json").write_text(json.dumps({
        "task_id": cell.label, "domain": cell.task.domain, "track": cell.task.track,
        "harness": cell.harness, "sandbox": kwargs["sandbox"], "brief": cell.task.brief,
        "assets": [{"filename": "clip.mp4", "original_filename": "clip.mp4",
                    "sha256": "a" * 64, "size": 5}],
    }))
    return directory


def test_parallel_preparation_preserves_order_and_repeats(tmp_path, monkeypatch):
    cells = cells_at(tmp_path)
    barrier = threading.Barrier(3, timeout=10)
    calls, guard = [], threading.Lock()

    def build(cell, workspace, **kwargs):
        with guard:
            calls.append(cell.label)
        barrier.wait()
        return fake_build(cell, workspace, **kwargs)

    monkeypatch.setattr(ws, "build_task_dir", build)
    workspace = ws.Workspace(tmp_path / "work")
    scheduler = SchedulerProfile(prepare_concurrency=3)
    result = preparation.prepare_tasks(
        [cells[2], cells[0], cells[2], cells[1]], workspace, scheduler, "e2b", "fixture:image"
    )
    assert [r["task_id"] for r in result] == ["task-2", "task-0", "task-1"]
    assert [r["repeats"] for r in result] == [2, 1, 1]
    assert Counter(calls) == Counter(c.label for c in cells)
    status = json.loads((workspace.root / "preparation-status.json").read_text())
    assert status["completed"] == 3 and status["concurrency"] == 3


def test_resume_reuses_complete_tasks_and_rebuilds_partial_or_changed(tmp_path, monkeypatch):
    cells = cells_at(tmp_path)
    workspace = ws.Workspace(tmp_path / "work")
    scheduler = SchedulerProfile()
    monkeypatch.setattr(ws, "build_task_dir", fake_build)
    preparation.prepare_tasks(cells, workspace, scheduler, "e2b", "fixture:image")
    (workspace.tasks_dir / cells[1].label / "arena_task.json").unlink()
    p = workspace.tasks_dir / cells[2].label / "arena_task.json"
    value = json.loads(p.read_text())
    value["brief"] = "different input"
    p.write_text(json.dumps(value))
    calls = []

    def build(cell, workspace, **kwargs):
        calls.append(cell.label)
        return fake_build(cell, workspace, **kwargs)

    monkeypatch.setattr(ws, "build_task_dir", build)
    with pytest.raises(FileExistsError):
        preparation.prepare_tasks(cells, workspace, scheduler, "e2b", "fixture:image")
    preparation.prepare_tasks(cells, workspace, scheduler, "e2b", "fixture:image", resume=True)
    assert set(calls) == {cells[1].label, cells[2].label}
    state = json.loads((workspace.root / "preparation-status.json").read_text())
    assert state["reused"] == 1 and state["completed"] == 3


def test_workspace_initializes_store_once(tmp_path, monkeypatch):
    calls, sentinel = [], object()
    monkeypatch.setattr(ws.arena_runner, "Store", lambda root: calls.append(root) or sentinel)
    workspace = ws.Workspace(tmp_path)
    assert workspace.task_store is sentinel
    assert workspace.task_store is sentinel
    assert calls == [tmp_path]


# ---- task libraries ----------------------------------------------------------

def _manifest(directory: Path, task_id, brief, assets, *, vendor=True, prompts=False):
    directory.mkdir(parents=True)
    (directory / "arena_task.json").write_text(json.dumps({
        "task_id": task_id, "domain": "interior_3d", "track": "bash",
        "brief": brief, "assets": assets,
    }))
    if vendor:
        (directory / "environment/assets").mkdir(parents=True)
        for item in (json.loads(assets) if isinstance(assets, str) else assets):
            (directory / "environment/assets" / item["filename"]).write_bytes(b"x")
    if prompts:
        (directory / "harness_prompt-claude-code.j2").write_text("p")


def test_library_groups_copies_and_prefers_runnable_prompted_copy(tmp_path):
    asset = [{"filename": "plan.png", "sha256": "b" * 64, "size": 1}]
    _manifest(tmp_path / "lib/a", "a", "测试输入甲组", asset, vendor=False)
    _manifest(tmp_path / "lib/b", "b", "测试输入甲组", asset)
    _manifest(tmp_path / "lib/c", "c", "测试输入甲组", asset, prompts=True)
    _manifest(tmp_path / "lib/d", "d", "测试输入乙组", json.dumps(asset))
    tasks = load_all(tmp_path / "lib")
    assert len(tasks) == 4
    best = unique_questions(tasks)
    assert sorted(t.task_id for t in best.values()) == ["c", "d"]
    assert [t.task_id for t in find("d", tasks)] == ["d"]
    assert [t.task_id for t in find("乙组", tasks)] == ["d"]


def test_library_falls_back_to_content_store(tmp_path):
    sha = "c" * 64
    _manifest(tmp_path / "lib/a", "a", "brief", [{"filename": "x.png", "sha256": sha, "size": 1}],
              vendor=False)
    (tmp_path / "store" / sha[:2]).mkdir(parents=True)
    (tmp_path / "store" / sha[:2] / sha).write_bytes(b"x")
    assert load_all(tmp_path / "lib")[0].missing_assets()
    assert not load_all(tmp_path / "lib", asset_store=tmp_path / "store")[0].missing_assets()


def test_missing_library_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_all(tmp_path / "absent")


# ---- config ------------------------------------------------------------------

@pytest.mark.parametrize("value", [
    {"capture": {"enabled": True}},
    {"capture": {"enabled": "false"}},
    {"capture": {"enabled": False, "export": {}}},
])
def test_capture_is_rejected(value):
    with pytest.raises(ValueError, match="capture"):
        check_capture(value)


@pytest.mark.parametrize("value", [{}, {"capture": {"enabled": False}}])
def test_absent_or_disabled_capture_is_accepted(value):
    check_capture(value)


# ---- end-to-end dry run ------------------------------------------------------

def run_config(tmp_path, sandbox="e2b", environment=None, task_image="registry.test/arena:fixture", **run):
    from life_arena.webapp.asset_store import StoredAsset
    from life_arena.webapp.runner import Store, create_task
    import hashlib

    image = tmp_path / "floorplan.png"
    Image.new("RGB", (16, 16), "white").save(image)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    store = Store(tmp_path / "library-root")
    create_task(store, task_id="living-room", domain_key="interior_3d", brief="测试输入-3D",
                uploads=[StoredAsset(asset_id=digest[:16], filename="floorplan.png", sha256=digest,
                                     size=image.stat().st_size, blob_path=image)],
                harness="claude-code", sandbox=sandbox, image=task_image)
    value = {
        "schema_version": 2,
        "run": {
            "tasks": [str(store.tasks_dir)],
            "harness": ["claude-code"],
            "model": ["fixture"],
            "sandbox": sandbox,
            "workspace": str(tmp_path / "output"),
            "out": str(tmp_path / "results.jsonl"),
            "concurrency": 2,
            "max_attempts": 3,
            **run,
        },
        "task": {"agent": {"timeout_sec": 7200}, "verifier": {"timeout_sec": 600}},
        "harness": {"kwargs": {"version": "2.1.240", "max_turns": None}, "skills": []},
        "model": {
            "name": "fixture-model",
            "api_model": "fixture-model",
            "endpoint": "https://models.example.com/v1",
            "credential": {"env": "FIXTURE_API_KEY"},
            "capabilities": {"tools": True, "images": True},
            "thinking_pattern": "none",
        },
        "max_output_tokens": 32000,
        "environment": {"sandbox_timeout_sec": 7800} if environment is None else environment,
    }
    path = tmp_path / "run.yaml"
    write_yaml(path, value)
    return path, value


def test_dry_run_compiles_plan_without_touching_workspace(tmp_path, capsys):
    path, _ = run_config(tmp_path)
    assert cli.main(["eval", "run", "--config", str(path), "--dry-run"]) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["mode"] == "ordinary"
    assert view["transport"] == "host_relay"
    assert [p["cell"] for p in view["plans"]] == ["living-room-claude-code-fixture"]
    assert view["execution_plan"]["extension"] == "life_arena.evaluation.results:EvaluationResults"
    assert view["execution_plan"]["scheduler"]["max_attempts"] == 3
    assert view["model_policy"]["profile"]["credential"]["env"] == "FIXTURE_API_KEY"
    assert not (tmp_path / "output").exists()


def test_cli_options_override_run_block(tmp_path, capsys):
    path, _ = run_config(tmp_path)
    assert cli.main(["eval", "run", "--config", str(path), "--dry-run",
                     "--max-attempts", "5", "--repeats", "2"]) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["execution_plan"]["scheduler"]["max_attempts"] == 5
    assert view["execution_plan"]["trials"][0]["repeats"] == 2


def test_selection_that_matches_nothing_is_an_error(tmp_path):
    path, _ = run_config(tmp_path, select=["不存在的题"])
    with pytest.raises(ValueError, match="no runnable question"):
        cli.main(["eval", "run", "--config", str(path), "--dry-run"])


def test_plan_file_selects_exact_tasks(tmp_path, capsys):
    (tmp_path / "plan.txt").write_text("living-room  # 只跑这道\n")
    path, _ = run_config(tmp_path, plan=str(tmp_path / "plan.txt"))
    assert cli.main(["eval", "run", "--config", str(path), "--dry-run"]) == 0
    view = json.loads(capsys.readouterr().out)
    assert [p["cell"] for p in view["plans"]] == ["living-room-claude-code-fixture"]


def test_unsupported_sandbox_gateway_is_not_silently_ignored(tmp_path):
    path, value = run_config(tmp_path)
    value["gateway"] = {}
    write_yaml(path, value)
    with pytest.raises(ValueError, match="unknown unified config fields.*gateway"):
        cli.main(["eval", "run", "--config", str(path), "--dry-run"])


def test_schema_1_is_rejected(tmp_path):
    path, value = run_config(tmp_path)
    value["schema_version"] = 1
    write_yaml(path, value)
    with pytest.raises(ValueError, match="schema_version: 2"):
        cli.main(["eval", "run", "--config", str(path), "--dry-run"])


def test_existing_workspace_is_refused(tmp_path):
    path, _ = run_config(tmp_path)
    (tmp_path / "output").mkdir()
    with pytest.raises(FileExistsError, match="new workspace"):
        cli.main(["eval", "run", "--config", str(path)])


# ---- local docker backend ------------------------------------------------------

def test_docker_dry_run_uses_the_tool_preparing_docker_environment(tmp_path, capsys):
    path, _ = run_config(tmp_path, sandbox="docker", environment={})
    assert cli.main(["eval", "run", "--config", str(path), "--dry-run"]) == 0
    view = json.loads(capsys.readouterr().out)
    trial = view["plans"][0]["trial_config"]
    assert trial["environment"]["import_path"] == "life_arena.environments.docker:ArenaDockerEnvironment"
    assert view["plans"][0]["environment"]["import_path"] == trial["environment"]["import_path"]
    assert not (tmp_path / "output").exists()


def test_preflight_requires_an_external_environment(tmp_path):
    path, _ = run_config(tmp_path, sandbox="docker", environment={}, task_image=None)
    with pytest.raises(FileNotFoundError, match="docker_image"):
        cli.main(["eval", "run", "--config", str(path), "--dry-run"])


def test_run_image_can_supply_the_task_environment(tmp_path, capsys):
    path, _ = run_config(tmp_path, sandbox="docker", environment={}, task_image=None,
                         image="registry.test/arena:override")
    assert cli.main(["eval", "run", "--config", str(path), "--dry-run"]) == 0
    view = json.loads(capsys.readouterr().out)
    trial = view["execution_plan"]["trials"][0]
    assert trial["manifest"]["effective_runtime"]["effective"]["environment"]["docker_image"] == "registry.test/arena:override"


def test_external_docker_image_preserves_enforced_allowlist(tmp_path):
    import tomllib
    from life_arena.core import network_policy

    run_config(tmp_path, sandbox="docker", environment={})
    task = tmp_path / "library-root" / "tasks" / "living-room"
    config = tomllib.loads((task / "task.toml").read_text())
    assert config["environment"]["docker_image"] == "registry.test/arena:fixture"
    assert (task / "environment" / "Dockerfile").read_text() == "FROM registry.test/arena:fixture\n"
    assert json.loads((task / "arena_task.json").read_text())["sandbox"] == "docker"
    assert network_policy.is_enforced("docker")
    assert "outbound traffic is blocked" in (task / "harness_prompt.j2").read_text()


@pytest.mark.parametrize("environment, message", [
    ({"sandbox_timeout_sec": 3600}, "keep_containers only"),
    ({"keep_containers": "yes"}, "keep_containers must be a boolean"),
])
def test_docker_environment_options_are_validated(tmp_path, environment, message):
    path, _ = run_config(tmp_path, sandbox="docker", environment=environment)
    with pytest.raises(ValueError, match=message):
        cli.main(["eval", "run", "--config", str(path), "--dry-run"])


def test_task_prepared_for_another_sandbox_is_refused(tmp_path):
    path, value = run_config(tmp_path, sandbox="docker", environment={})
    value["run"]["sandbox"] = "e2b"
    value["environment"] = {"sandbox_timeout_sec": 7800}
    write_yaml(path, value)
    with pytest.raises(ValueError, match="different sandbox"):
        cli.main(["eval", "run", "--config", str(path), "--dry-run"])
