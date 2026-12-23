"""life_arena.webapp.import_sweep（scripts/panel/import_sweep.py）：外面跑好的 run 导进评审台，保留各领域产物角色。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from life_arena.webapp import import_sweep as sweep
from life_arena.webapp.panel import PanelStore
from life_arena.webapp.store import Store



def _package(root: Path, asset: str, runs: dict[str, dict[str, bytes]]) -> Path:
    """一道题 ``t1``；``runs`` 是 选手 -> output 里的文件。"""
    task = root / "tasks" / "t1"
    (task / "assets").mkdir(parents=True)
    (task / "assets" / asset).write_bytes(b"source")
    (task / "brief.txt").write_text("测试输入-VE", encoding="utf-8")
    for contestant, files in runs.items():
        rd = task / "runs" / contestant.replace("/", "_")
        rd.mkdir(parents=True)
        (rd / "outcome.json").write_text(json.dumps({"outcome": "delivered"}))
        for name, data in files.items():
            (rd / "output").mkdir(exist_ok=True)
            (rd / "output" / name).write_bytes(data)
    manifest = {"batch": "b1", "author": "test", "notes": "",
                "tasks": [{"task_key": "t1", "runs_included": list(runs)}]}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def _runs(data: Path, runs: dict) -> dict[str, object]:
    panel = PanelStore(Store(data).db_path)
    return {c: panel.run(sweep.run_id_for("b1", "t1", c)) for c in runs}


def test_video_run_serves_final_mp4(tmp_path):
    runs = {"openai/a__claude-code": {"final.mp4": b"video-a", "timeline.json": b"{}"},
            "openai/b__codex": {}}
    pkg = _package(tmp_path / "pkg", "clip.mp4", runs)
    data = tmp_path / "data"

    assert sweep.main(["--package", str(pkg), "--data", str(data),
                       "--domain", "video_edit", "--apply"]) == 0

    got = _runs(data, runs)
    done, failed = got["openai/a__claude-code"], got["openai/b__codex"]
    assert done.status == "done"
    assert Path(done.artifact_path).name == "final.mp4"
    assert Path(done.artifact_path).read_bytes() == b"video-a"
    assert done.model3d_path is None and done.extra_artifact_paths == []
    assert done.project_state_path is None
    assert not (Path(done.artifact_path).parent / "timeline.json").exists()
    assert failed.status == "failed" and failed.artifact_path is None
    [task] = PanelStore(Store(data).db_path).tasks()
    assert task.domain == "video_edit"


def test_interior_run_unchanged(tmp_path):
    runs = {"openai/a__claude-code": {"final.png": b"hero", "view_1.png": b"side",
                                      "scene.glb": b"glb", "scene.json": b"{}", "scene.blend": b"blend"},
            "openai/b__codex": {"final.png": b"hero-b"}}
    pkg = _package(tmp_path / "pkg", "floorplan.png", runs)
    data = tmp_path / "data"

    assert sweep.main(["--package", str(pkg), "--data", str(data), "--apply"]) == 0

    run = _runs(data, runs)["openai/a__claude-code"]
    assert run.status == "done"
    assert Path(run.artifact_path).name == "final.png"
    assert Path(run.model3d_path).name == "scene.glb"
    assert Path(run.project_state_path).read_bytes() == b"{}"
    assert [Path(p).name for p in run.extra_artifact_paths] == ["view_1.png"]
    assert not (Path(run.artifact_path).parent / "scene.blend").exists()


def test_photo_gallery_copies_in_numeric_order_and_repeat_keeps_history(tmp_path):
    files = {"final.jpg": b"cover", "final_100.png": b"hundred", "final_11.jpeg": b"eleven",
             "final_03.webp": b"three", "final_02.PNG": b"two", "final_04.jpg": b"",
             "final_01.jpg": b"not an extra", "scene.glb": b"not a model", "scene.json": b"{}"}
    runs = {"a__reference": files, "b__reference": {"final.jpg": b"other"}}
    pkg = _package(tmp_path / "pkg", "source.jpg", runs)
    data = tmp_path / "data"
    args = ["--package", str(pkg), "--data", str(data), "--domain", "photo_edit", "--apply"]
    assert sweep.domains.PHOTO_EDIT.artifact.extra_glob == ""
    assert sweep.main(args) == 0
    got = _runs(data, runs)
    run = got["a__reference"]
    assert run.status == "done" and run.delivered
    assert run.model3d_path is None and run.project_state_path is None
    paths = [Path(run.artifact_path), *map(Path, run.extra_artifact_paths)]
    assert [p.name for p in paths] == [
        "final.jpg", "final_02.PNG", "final_03.webp", "final_11.jpeg", "final_100.png"]
    source = pkg / "tasks/t1/runs/a__reference/output"
    assert all(p.read_bytes() == files[p.name] and not p.samefile(source / p.name) for p in paths)
    assert set(paths[0].parent.iterdir()) == set(paths)
    panel = PanelStore(data / "arena.sqlite3")
    panel.record_vote(voter_id="synthetic", task_id="t1", run_a=run.run_id,
                      run_b=got["b__reference"].run_id, choice="a", comment="附图导入后的合成测试票")
    before = _snapshot(data)
    (source / "final.jpg").write_bytes(b"changed cover")
    (source / "final_02.PNG").write_bytes(b"changed extra")
    (source / "final_05.jpg").write_bytes(b"later extra")
    (source.parent / "outcome.json").unlink()
    assert sweep.main(args) == 0
    assert _snapshot(data) == before
    assert all(p.read_bytes() == files[p.name] for p in paths)
    assert set(paths[0].parent.iterdir()) == set(paths)


@pytest.mark.parametrize("files,primary,extras", [
    ({"final.jpg": b"cover"}, "final.jpg", []),
    ({"final.jpg": b"cover", "final_02.PNG": b""}, "final.jpg", []),
    ({"final.png": b"cover", "final_02.PNG": b"extra"}, "final.png", ["final_02.PNG"]),
    ({"final.webp": b"cover"}, "final.webp", []),
    ({"final.JPEG": b"cover"}, "final.JPEG", []),
    ({"final.jpg": b"cover", "final.png": b"other"}, "final.jpg", []),
    ({"final.jpg": b"", "final.png": b"cover"}, "final.png", []),
    ({"final_02.PNG": b"extra"}, None, []),
    ({"final.jpg": b"", "final_02.PNG": b"extra"}, None, ["final_02.PNG"]),
], ids=["primary-only", "empty-extra", "png", "webp", "jpeg", "prefer-jpg",
        "fallback-from-empty-jpg", "extra-only", "empty-primary"])
def test_photo_extras_are_optional_and_never_replace_primary(tmp_path, files, primary, extras):
    runs = {"a__reference": files, "b__reference": {"final.jpg": b"other"}}
    pkg = _package(tmp_path / "pkg", "source.jpg", runs)
    data = tmp_path / "data"
    assert sweep.main(["--package", str(pkg), "--data", str(data),
                       "--domain", "photo_edit", "--apply"]) == 0
    run = _runs(data, runs)["a__reference"]
    assert run.status == ("done" if primary else "failed")
    assert run.delivered == bool(primary)
    assert (Path(run.artifact_path).name if run.artifact_path else None) == primary
    assert [Path(p).name for p in run.extra_artifact_paths] == extras
    assert run.model3d_path is None and run.project_state_path is None
    copied = data / "imported/b1/t1/a__reference"
    assert all(p.stat().st_size > 0 for p in copied.iterdir())


def _snapshot(data):
    with PanelStore.read_only(data / "arena.sqlite3")._session() as conn:
        tables = [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        return {table: [tuple(row) for row in conn.execute(f'SELECT * FROM "{table}" ORDER BY 1')]
                for table in tables}


def _no_writable_store(*args, **kwargs):
    pytest.fail("preview must not initialize a writable store")


def test_preview_missing_database_creates_nothing(tmp_path, monkeypatch, capsys):
    pkg = _package(tmp_path / "pkg", "clip.mp4", {"a__reference": {}, "b__reference": {}})
    data = tmp_path / "missing-data"
    monkeypatch.setattr(sweep, "Store", _no_writable_store)
    monkeypatch.setattr(sweep, "AssetStore", _no_writable_store)
    monkeypatch.setattr(PanelStore, "__init__", _no_writable_store)
    assert sweep.main(["--package", str(pkg), "--data", str(data), "--domain", "video_edit"]) == 0
    assert not data.exists()
    assert "将导入：题 1，run 2；已存在跳过 0" in capsys.readouterr().out


def test_preview_existing_database_uses_read_only(tmp_path, monkeypatch, capsys):
    pkg = _package(tmp_path / "pkg", "clip.mp4", {"a__reference": {}, "b__reference": {}})
    data = tmp_path / "data"
    PanelStore(Store(data).db_path)
    before = _snapshot(data)
    monkeypatch.setattr(sweep, "Store", _no_writable_store)
    monkeypatch.setattr(sweep, "AssetStore", _no_writable_store)
    monkeypatch.setattr(PanelStore, "__init__", _no_writable_store)
    assert sweep.main(["--package", str(pkg), "--data", str(data), "--domain", "video_edit"]) == 0
    assert _snapshot(data) == before
    assert "将导入：题 1，run 2" in capsys.readouterr().out


@pytest.mark.parametrize("files", [{}, {"final.mp4": b""}])
def test_confirmed_failure_without_output_or_with_empty_file(tmp_path, files):
    runs = {"a__reference": {"final.mp4": b"video"}, "b__reference": files}
    pkg = _package(tmp_path / "pkg", "clip.mp4", runs)
    source = tmp_path / "source-trial"
    source.mkdir()
    (source / "end.json").write_text(json.dumps({"outcome": "budget_exhausted"}))
    evidence = {"status": "fail-model", "no_artifact": True, "reason": "预算用完",
                "source_run": str(source), "outcome": "budget_exhausted"}
    evidence["evidence_id"] = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
    rd = pkg / "tasks/t1/runs/b__reference"
    (rd / "outcome.json").write_text(json.dumps({"outcome": "budget_exhausted",
        "detail": "预算用完", "stats": {"import_source": evidence, "other": 17}}))
    data = tmp_path / "data"
    args = ["--package", str(pkg), "--data", str(data), "--domain", "video_edit", "--apply"]
    assert sweep.main(args) == 0
    failed = _runs(data, runs)["b__reference"]
    assert failed.status == "failed" and failed.outcome == "budget_exhausted"
    assert failed.artifact_path is None and failed.model3d_path is None
    assert failed.extra_artifact_paths == [] and failed.project_state_path is None
    assert failed.stats == {"import_source": evidence, "other": 17}
    assert failed.votable and not failed.delivered


def test_glb_only_and_nonempty_copy_filter(tmp_path):
    runs = {"a__reference": {"final.png": b"", "scene.glb": b"model",
                              "view_1.png": b"", "view_2.png": b"side", "scene.json": b""},
            "b__reference": {"final.png": b"hero"}}
    pkg = _package(tmp_path / "pkg", "floorplan.png", runs)
    data = tmp_path / "data"
    assert sweep.main(["--package", str(pkg), "--data", str(data), "--apply"]) == 0
    glb = _runs(data, runs)["a__reference"]
    assert glb.status == "failed" and glb.artifact_path is None and glb.delivered
    assert Path(glb.model3d_path).read_bytes() == b"model"
    assert [Path(p).name for p in glb.extra_artifact_paths] == ["view_2.png"]
    assert glb.project_state_path is None
    assert not (Path(glb.model3d_path).parent / "view_1.png").exists()
    assert "import_source" not in glb.stats


def test_existing_run_and_votes_untouched_when_adding_and_replaying(tmp_path, capsys):
    runs = {"a__reference": {"final.mp4": b"a"}, "b__reference": {"final.mp4": b"b"}}
    pkg = _package(tmp_path / "pkg", "clip.mp4", runs)
    data = tmp_path / "data"
    args = ["--package", str(pkg), "--data", str(data), "--domain", "video_edit", "--apply"]
    assert sweep.main(args) == 0
    got = _runs(data, runs)
    panel = PanelStore(data / "arena.sqlite3")
    panel.record_vote(voter_id="synthetic", task_id="t1", run_a=got["a__reference"].run_id,
                      run_b=got["b__reference"].run_id, choice="a", comment="已有合成测试票不能被改写")
    before = _snapshot(data)
    # 已有 ID 完全跳过，连包中的 outcome / 文件都不再要求可用。
    (pkg / "tasks/t1/runs/a__reference/outcome.json").unlink()
    (pkg / "tasks/t1/runs/a__reference/output/final.mp4").write_bytes(b"changed source")
    manifest = json.loads((pkg / "manifest.json").read_text())
    manifest["tasks"][0]["runs_included"].append("c__reference")
    (pkg / "manifest.json").write_text(json.dumps(manifest))
    rd = pkg / "tasks/t1/runs/c__reference"
    rd.mkdir()
    (rd / "outcome.json").write_text(json.dumps({"outcome": "gave_up"}))
    assert sweep.main(args) == 0
    after = _snapshot(data)
    assert all(row in after["panel_runs"] for row in before["panel_runs"])
    assert len(after["panel_runs"]) == len(before["panel_runs"]) + 1
    assert {k: v for k, v in after.items() if k != "panel_runs"} == {
        k: v for k, v in before.items() if k != "panel_runs"}
    assert Path(got["a__reference"].artifact_path).read_bytes() == b"a"
    assert sweep.main(args) == 0
    assert _snapshot(data) == after
    assert "导入：题 0，run 0；已存在跳过 3" in capsys.readouterr().out


def test_renamed_model_keeps_existing_id_and_votes_on_reimport(tmp_path, capsys):
    data = tmp_path / "data"
    old = _package(tmp_path / "old", "clip.mp4", {
        "old__reference": {"final.mp4": b"original"},
        "b__reference": {"final.mp4": b"opponent"}})
    args = ["--data", str(data), "--domain", "video_edit"]
    assert sweep.main(["--package", str(old), *args, "--apply"]) == 0
    panel = PanelStore(data / "arena.sqlite3")
    original_id = sweep.run_id_for("b1", "t1", "old__reference")
    panel.record_vote(voter_id="synthetic", task_id="t1", run_a=original_id,
                      run_b=sweep.run_id_for("b1", "t1", "b__reference"), choice="a",
                      comment="更名前的合成测试票")
    with panel._session() as conn:
        conn.execute("UPDATE panel_runs SET model=? WHERE run_id=?", ("corrected", original_id))
    renamed = _package(tmp_path / "renamed", "clip.mp4", {
        "corrected__reference": {}, "b__reference": {}})
    (renamed / "tasks/t1/runs/corrected__reference/outcome.json").unlink()
    before = _snapshot(data)
    for extra in ([], ["--apply"], ["--apply"]):
        assert sweep.main(["--package", str(renamed), *args, *extra]) == 0
        assert _snapshot(data) == before
        assert "run 0；已存在跳过 2" in capsys.readouterr().out
    assert panel.run(original_id).model == "corrected"
    assert panel.run(sweep.run_id_for("b1", "t1", "corrected__reference")) is None
    assert Path(panel.run(original_id).artifact_path).read_bytes() == b"original"
    assert not (data / "imported/b1/t1/corrected__reference").exists()


@pytest.mark.parametrize("registered", [False, True])
def test_travel_import_needs_no_execution_template_or_image(tmp_path, monkeypatch, capsys, registered):
    from life_arena.webapp import domains, runner

    runs = {"a__claude-code": {"final.png": b"overview", "page_02.png": b"second",
                               "page_01.png": b"first", "plan.md": b"plan", "sources.json": b"[]"},
            "b__claude-code": {"final.png": b"other"}}
    pkg = _package(tmp_path / "pkg", "placeholder.png", runs)
    assets = pkg / "tasks/t1/assets"
    (assets / "placeholder.png").unlink()
    assets.rmdir()
    evidence = {"recovered": True, "original_exception": "SandboxApiException"}
    (pkg / "tasks/t1/runs/a__claude-code/outcome.json").write_text(json.dumps(
        {"outcome": "completed", "stats": {"import_source": evidence}}))
    data = tmp_path / "data"
    domain = "travel_planning"
    if registered:
        domain = "travel_exp"
        domains.register(data, key=domain, label="EXP 旅行规划", source_domain="travel_planning")
    monkeypatch.setattr(runner, "TEMPLATES", tmp_path / "no-templates")
    monkeypatch.setattr(runner, "create_task", lambda *a, **k: pytest.fail("import must not prepare execution"))
    args = ["--package", str(pkg), "--data", str(data), "--domain", domain]
    assert sweep.main(args) == 0
    assert not (data / "arena.sqlite3").exists()
    assert not (data / "tasks").exists()
    assert sweep.main(args + ["--apply"]) == 0
    got = _runs(data, runs)["a__claude-code"]
    assert got.status == "done" and got.votable
    assert got.stats == {"import_source": evidence}
    assert Path(got.artifact_path).read_bytes() == b"overview"
    assert [Path(p).name for p in got.extra_artifact_paths] == ["page_01.png", "page_02.png"]
    assert not Path(got.artifact_path).samefile(pkg / "tasks/t1/runs/a__claude-code/output/final.png")
    assert got.project_state_path is None and got.model3d_path is None
    assert not (Path(got.artifact_path).parent / "plan.md").exists()
    task_dir = data / "tasks/t1"
    manifest = json.loads((task_dir / "arena_task.json").read_text())
    assert manifest["domain"] == "travel_planning" and manifest["assets"] == []
    assert (task_dir / "instruction.md").read_text() == "测试输入-VE\n"
    assert not (task_dir / "task.toml").exists()
    assert not (task_dir / "tests").exists()
    assert not (task_dir / "environment/Dockerfile").exists()
    before = _snapshot(data)
    assert sweep.main(args + ["--apply"]) == 0
    assert _snapshot(data) == before
    assert "导入：题 0，run 0；已存在跳过 2" in capsys.readouterr().out


def test_missing_asset_directory_is_still_an_error_for_video(tmp_path):
    pkg = _package(tmp_path / "pkg", "clip.mp4", {"a__reference": {}, "b__reference": {}})
    assets = pkg / "tasks/t1/assets"
    (assets / "clip.mp4").unlink()
    assets.rmdir()
    data = tmp_path / "data"
    with pytest.raises(FileNotFoundError, match="附件目录不存在"):
        sweep.main(["--package", str(pkg), "--data", str(data), "--domain", "video_edit"])
    assert not data.exists()


def test_artifact_copy_uses_declared_names_and_roles(tmp_path):
    from dataclasses import replace
    from life_arena.webapp import domains

    artifact = replace(domains.INTERIOR_3D.artifact, filename="cover.png", extra_glob="detail_*.png",
                       model3d=replace(domains.INTERIOR_3D.artifact.model3d, filename="space.glb"))
    spec = replace(domains.INTERIOR_3D, artifact=artifact, project_state_filename="layout.json")
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    for name in ("cover.png", "detail_02.png", "detail_01.png", "space.glb", "layout.json"):
        (source / name).write_bytes(name.encode())
    fields = sweep.copy_artifacts(source, target, spec)
    assert Path(fields["artifact_path"]).name == "cover.png"
    assert Path(fields["model3d_path"]).name == "space.glb"
    assert Path(fields["project_state_path"]).name == "layout.json"
    assert [Path(p).name for p in json.loads(fields["extra_artifacts_json"])] == ["detail_01.png", "detail_02.png"]


@pytest.mark.parametrize("domain,asset,primary", [
    ("video_edit", "clip.mp4", "final.mp4"),
    ("interior_3d", "floorplan.png", "final.png"),
])
def test_reimport_preserves_failed_run_evidence(tmp_path, domain, asset, primary):
    pkg = _package(tmp_path / "pkg", asset, {
        "a__reference": {primary: b"finished"}, "b__reference": {},
    })
    rd = pkg / "tasks/t1/runs/b__reference"
    (rd / "outcome.json").write_text(json.dumps({
        "outcome": "budget_exhausted", "stats": {"import_source": "original evidence"},
    }))
    (rd / "trajectory.json").write_text("{}")
    data = tmp_path / "data"
    args = ["--package", str(pkg), "--data", str(data), "--domain", domain, "--apply"]
    assert sweep.main(args) == 0
    panel = PanelStore(data / "arena.sqlite3")
    failed, = panel.runs(status="failed")
    assert failed.outcome == "budget_exhausted"
    before = _snapshot(data)
    assert sweep.main(args) == 0
    assert _snapshot(data) == before
    assert panel.run(failed.run_id).stats == {"import_source": "original evidence"}


def test_failed_task_import_removes_only_its_new_directory(tmp_path):
    pkg = _package(tmp_path / "pkg", "invalid.txt", {"a__reference": {}, "b__reference": {}})
    data = tmp_path / "data"
    args = ["--package", str(pkg), "--data", str(data), "--domain", "video_edit", "--apply"]
    with pytest.raises(ValueError, match="不接受"):
        sweep.main(args)
    assert not (data / "tasks/t1").exists()
    (pkg / "tasks/t1/assets/invalid.txt").rename(pkg / "tasks/t1/assets/clip.mp4")
    directory = data / "tasks/t1"
    directory.mkdir()
    marker = directory / "unrelated.txt"
    marker.write_text("leave existing files alone")
    with pytest.raises(FileExistsError):
        sweep.main(args)
    assert marker.read_text() == "leave existing files alone"
    marker.unlink()
    directory.rmdir()
    assert sweep.main(args) == 0
    assert len(PanelStore.read_only(data / "arena.sqlite3").tasks()) == 1


def test_single_run_still_not_imported(tmp_path, capsys):
    pkg = _package(tmp_path / "pkg", "clip.mp4", {"a__reference": {}})
    data = tmp_path / "data"
    assert sweep.main(["--package", str(pkg), "--data", str(data), "--domain", "video_edit"]) == 0
    assert not data.exists()
    assert "将导入：题 0，run 0" in capsys.readouterr().out
