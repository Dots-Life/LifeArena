"""life-arena panel import：从评测工作区每格选一次 trial，打包，经 import_sweep 导进人评站。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from life_arena.evaluation import panel as panel_import
from life_arena.evaluation.cli import main
from life_arena.webapp import import_sweep
from life_arena.webapp.panel import PanelStore
from life_arena.webapp.store import Store

DOMAIN = "photo_edit"
CC_DONE = [{"type": "assistant"},
           {"type": "result", "subtype": "success", "is_error": False, "terminal_reason": "completed"}]


def _task(workspace: Path, task_id: str) -> Path:
    path = workspace / "tasks" / task_id
    (path / "environment/assets").mkdir(parents=True, exist_ok=True)
    (path / "environment/assets/photo.jpg").write_bytes(b"photo")
    (path / "environment/assets/.gitkeep").write_bytes(b"")
    (path / "arena_task.json").write_text(json.dumps({"domain": DOMAIN, "brief": f"测试输入 {task_id}"}))
    (path / "instruction.md").write_text(f"测试输入 {task_id}\n\nYour source material is in `/task/assets`.\n")
    return path


def _trial(workspace: Path, name: str, task_id: str, model: str, *, created: str,
           deliver: bool = False, etype: str | None = None, ended: bool = True,
           cc: list | None = CC_DONE, agent_outcome: str | None = None, repeat: int = 0) -> Path:
    task = _task(workspace, task_id)
    d = workspace / "jobs/trials" / name
    (d / "agent").mkdir(parents=True)
    identity = {"task_id": task_id, "harness": "claude-code",
                "model": {"alias": model, "name": model, "api_model": model}}
    (d / "execution-manifest.json").write_text(json.dumps({
        "identity": identity, "repeat_index": repeat, "created_at": created,
        "domain": DOMAIN, "task_path": str(task)}))
    info = {"exception_type": etype, "exception_message": ""} if etype else None
    (d / "result.json").write_text(json.dumps({"exception_info": info}))
    if cc is not None:
        (d / "agent/claude-code.txt").write_text("\n".join(json.dumps(e, separators=(",", ":")) for e in cc) + "\n")
    if agent_outcome:
        (d / "agent/outcome.json").write_text(json.dumps({"outcome": agent_outcome}))
    (d / "agent/trajectory.json").write_text(json.dumps(
        {"final_metrics": {"total_steps": 7}, "steps": [{"tool_calls": [{}, {}]}]}))
    if etype is None:
        (d / "verifier").mkdir()
        (d / "verifier/reward.json").write_text(json.dumps({"score": 1}))
    (d / "artifacts/output").mkdir(parents=True)
    if deliver:
        (d / "artifacts/output/final.jpg").write_bytes(f"{name}-jpg".encode())
    if ended:
        (d / "events").mkdir()
        (d / "events/end.json").write_text("{}")
    return d


def _workspace(root: Path) -> Path:
    ws = root / "ws"
    # p1：a 先被取消再交付，b 跑完没交（模型失败），c 只有 infra 失败
    _trial(ws, "p1-a-1", "p1", "a", created="2026-11-01T00:00:00", etype="CancelledError")
    _trial(ws, "p1-a-2", "p1", "a", created="2026-11-01T01:00:00", deliver=True)
    _trial(ws, "p1-b-1", "p1", "b", created="2026-11-01T00:00:00")
    _trial(ws, "p1-c-1", "p1", "c", created="2026-11-01T00:00:00", etype="CancelledError")
    # p2：只有 a 交付，b 还没跑完 → 凑不成对子
    _trial(ws, "p2-a-1", "p2", "a", created="2026-11-01T00:00:00", deliver=True)
    _trial(ws, "p2-b-1", "p2", "b", created="2026-11-01T00:00:00", ended=False)
    return ws


def _args(ws: Path, data: Path, *extra: str) -> list[str]:
    return ["panel", "import", "--workspace", str(ws), "--data", str(data),
            "--domain", DOMAIN, "--batch", "b1", *extra]


def _run(data: Path, task: str, model: str):
    store = PanelStore(Store(data).db_path)
    return store.run(import_sweep.run_id_for("b1", task, f"{model}__claude-code"))


def test_collect_picks_the_earliest_counted_attempt(tmp_path):
    ws = _workspace(tmp_path)
    cells = {(c.task_id, c.model): c for c in panel_import.collect([ws])}
    assert cells["p1", "a"].outcome.status == "success"
    assert cells["p1", "a"].trial.name == "p1-a-2"
    assert cells["p1", "b"].outcome.status == "fail-model"
    assert cells["p1", "b"].outcome.reason == "not_delivered"
    assert cells["p1", "c"].outcome.status == "fail-infra"
    assert cells["p2", "b"].outcome is None


def test_preview_builds_the_package_and_writes_nothing(tmp_path, capsys):
    ws, data = _workspace(tmp_path), tmp_path / "data"
    assert main(_args(ws, data)) == 0
    out = capsys.readouterr().out
    assert "将导入：题 1，run 2；已存在跳过 0" in out
    assert "fail-infra，不导：1" in out and "没有跑完的尝试，不导：1" in out
    assert "a__claude-code p2" in out  # 只有一条 run 的题，列出来不导
    assert not data.exists()

    package = ws / "panel" / "b1"
    manifest = json.loads((package / "manifest.json").read_text())
    assert manifest["batch"] == "b1"
    assert {t["task_key"]: t["runs_included"] for t in manifest["tasks"]} == {
        "p1": ["a__claude-code", "b__claude-code"], "p2": ["a__claude-code"]}
    task = package / "tasks/p1"
    assert (task / "brief.txt").read_text() == "测试输入 p1\n"
    assert [p.name for p in (task / "assets").iterdir()] == ["photo.jpg"]
    assert (task / "runs/a__claude-code/output").resolve() == ws / "jobs/trials/p1-a-2/artifacts/output"
    failed = json.loads((task / "runs/b__claude-code/outcome.json").read_text())
    assert failed["outcome"] == "gave_up"
    assert failed["detail"].startswith("未交付：")
    assert failed["stats"]["import_source"]["native_end"]["source"] == "agent/claude-code.txt"
    assert not (task / "runs/b__claude-code/output").exists()


def test_apply_imports_links_and_is_idempotent(tmp_path, capsys):
    ws, data = _workspace(tmp_path), tmp_path / "data"
    assert main(_args(ws, data, "--apply")) == 0

    done, failed = _run(data, "p1", "a"), _run(data, "p1", "b")
    assert done.status == "done" and done.outcome == "completed"
    original = ws / "jobs/trials/p1-a-2/artifacts/output/final.jpg"
    assert os.path.samefile(done.artifact_path, original)  # 硬链接，没有第二份
    assert done.trajectory_path == str(ws / "jobs/trials/p1-a-2/agent/trajectory.json")
    assert done.stats["steps"] == 7 and done.stats["tool_calls"] == 2
    assert failed.status == "failed" and failed.outcome == "gave_up"
    assert _run(data, "p1", "c") is None and _run(data, "p2", "a") is None
    [task] = PanelStore(Store(data).db_path).tasks()
    assert task.task_id == "p1" and task.domain == DOMAIN

    capsys.readouterr()
    assert main(_args(ws, data, "--apply")) == 0
    assert "没有要导的新 run" in capsys.readouterr().out


def test_runs_already_on_the_panel_still_make_up_a_pair(tmp_path, capsys):
    ws, data = _workspace(tmp_path), tmp_path / "data"
    assert main(_args(ws, data, "--apply")) == 0
    # 补跑：p1 的 c 这次交付了；a、b 已在站上，只用来凑对子
    _trial(ws, "p1-c-2", "p1", "c", created="2026-11-02T00:00:00", deliver=True)
    capsys.readouterr()
    assert main(_args(ws, data, "--apply")) == 0
    assert "将导入：题 0，run 1；已存在跳过 2" in capsys.readouterr().out
    assert _run(data, "p1", "c").status == "done"


def test_an_unexplained_failure_stops_the_import(tmp_path, capsys):
    ws, data = _workspace(tmp_path), tmp_path / "data"
    # 跑完了、没交东西，CC 的结果行却是出错：既不是用完预算，也说不清是自己放弃
    _trial(ws, "p1-d-1", "p1", "d", created="2026-11-01T00:00:00",
           cc=[{"type": "result", "subtype": "error_during_execution", "is_error": True}])
    assert main(_args(ws, data, "--apply")) == 1
    out = capsys.readouterr().out
    assert "停下" in out and "d__claude-code p1" in out
    assert not data.exists()


def test_a_task_of_another_type_is_refused(tmp_path):
    ws, data = _workspace(tmp_path), tmp_path / "data"
    with pytest.raises(ValueError, match="不能导入评审分组 video_edit"):
        main(["panel", "import", "--workspace", str(ws), "--data", str(data),
              "--domain", "video_edit", "--batch", "b1"])


def test_rebuild_refuses_a_directory_that_is_not_a_package(tmp_path):
    ws, data = _workspace(tmp_path), tmp_path / "data"
    stranger = tmp_path / "keep-me"
    (stranger / "x").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        main(_args(ws, data, "--package", str(stranger)))
    assert (stranger / "x").is_dir()


@pytest.mark.parametrize("filename", ["final.png", "final.WeBp", "final.jpeg", "final.JPG"])
def test_import_preserves_photo_cover_format(tmp_path, filename):
    from life_arena.evaluation.delivery import judge
    from PIL import Image

    ws, data = _workspace(tmp_path), tmp_path / "data"
    trial = ws / "jobs/trials/p1-a-2"
    out = trial / "artifacts/output"
    (out / "final.jpg").unlink()
    hero = out / filename
    Image.linear_gradient("L").save(hero)
    assert judge(trial, DOMAIN).artifacts == (filename,)
    assert main(_args(ws, data, "--apply")) == 0
    run = _run(data, "p1", "a")
    assert run.status == "done" and run.outcome == "completed"
    assert Path(run.artifact_path).name == filename
    assert hero.samefile(run.artifact_path)


def test_legacy_animation_workspace_uses_template_origin(tmp_path):
    from life_arena.evaluation.tasks import load_all

    ws = tmp_path / "ws"
    trial = _trial(ws, "old", "clip", "a", created="2026-11-01T00:00:00")
    task = ws / "tasks" / "clip"
    for file in (trial / "execution-manifest.json", task / "arena_task.json"):
        original = json.loads(file.read_text())
        file.write_text(json.dumps({**original, "domain": "video_edit"}))
    assert panel_import.collect([ws])[0].domain == "video_edit"
    (task / "task.toml").write_text('[metadata]\norigin = "animation-arena-v2"\n')
    assert load_all(ws / "tasks")[0].domain == "animation"
    assert panel_import.collect([ws])[0].domain == "animation"
    with pytest.raises(ValueError, match="animation"):
        main(["panel", "import", "--workspace", str(ws), "--data", str(tmp_path / "data"),
              "--domain", "video_edit", "--batch", "wrong"])
    assert not (ws / "panel").exists()
