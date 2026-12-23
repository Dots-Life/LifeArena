"""Public tracks and separate historical review groups."""
from __future__ import annotations

import json
import pytest

from life_arena.vote_planning.assignments import make_assignments
from life_arena.vote_planning.planning import build_plan
from life_arena.webapp import domains
from life_arena.webapp.panel import PanelStore
from life_arena.webapp.store import Store
from test_import_sweep import _package, _snapshot, sweep
from test_panel_api import client


def package(root, task_id, *, empty_assets=False):
    result = _package(root, "input.png", {
        "alpha__claude-code": {"final.png": b"alpha image", "scene.glb": b"alpha glb",
                               "view_1.png": b"side view", "scene.json": b"{}"},
        "beta__claude-code": {"final.png": b"beta image", "scene.glb": b"beta glb"},
    })
    (result / "tasks/t1").rename(result / "tasks" / task_id)
    manifest = json.loads((result / "manifest.json").read_text())
    manifest["batch"] = "batch-" + task_id
    manifest["tasks"][0]["task_key"] = task_id
    (result / "manifest.json").write_text(json.dumps(manifest))
    if empty_assets:
        (result / "tasks" / task_id / "assets/input.png").unlink()
    return result


def import_args(pkg, data, domain):
    return ["--package", str(pkg), "--data", str(data), "--domain", domain]


def publish(panel, domain, round_id):
    plan = build_plan(panel.manifest(), unique_by_domain={domain: 1},
                      consensus_by_domain={domain: 0}, repeat_by_domain={domain: 0},
                      round_id=round_id, seed=11)
    result = make_assignments(plan, ["local"], existing_assignments=panel.assignments(),
                              prior_votes=panel.planning_votes(), seed=11)
    assert not result["shortages"]
    rows = [r for r in result["assignments"] if r["round_id"] == round_id]
    assert len(rows) == 1 and rows[0]["domain"] == domain
    panel.publish_plan(round_id=round_id, plan_id=plan["plan_id"], plan=plan, assignments=rows)
    return rows[0]


def test_default_tracks_match_website(tmp_path, monkeypatch):
    expected = [
        ("interior_3d", "3D 装修"), ("travel_planning", "旅行规划"),
        ("photo_edit", "图片编辑"), ("video_edit", "视频剪辑"),
        ("animation", "2D 视频创作"), ("shopping", "电商"),
    ]
    assert list(domains.load(tmp_path)) == [key for key, _ in expected]
    assert domains.DEFAULT_DOMAIN == expected[0][0]
    _, _, _, http = client(tmp_path, monkeypatch)
    with http:
        rows = http.get("/api/panel/overview?details=false").json()["domains"]
        assert [(row["key"], row["label"]) for row in rows] == expected
        assert all(row["task_template"] == row["key"] for row in rows)


def test_legacy_interior_shares_the_viewer_but_not_a_board():
    current, legacy = domains.get("interior_3d"), domains.get("interior_3d_v2")
    assert legacy.artifact is current.artifact
    assert legacy.task_template == current.task_template == "interior_3d"
    assert legacy.preserve_asset_paths and current.preserve_asset_paths
    assert not legacy.available and current.available


@pytest.mark.parametrize("empty_assets", [False, True])
def test_native_assets_use_original_execution_domain_and_replay(tmp_path, empty_assets):
    pkg = package(tmp_path / "pkg", "fixture_0001", empty_assets=empty_assets)
    asset_dir = pkg / "tasks/fixture_0001/assets"
    attachments = {"scene/start.blend": b"blend //textures/albedo.png",
                   "scene/textures/albedo.png": b"texture",
                   "scene/textures/material.mtlx": b"<materialx/>"}
    if not empty_assets:
        for name, content in attachments.items():
            target = asset_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    source = {p.relative_to(pkg): p.read_bytes() for p in pkg.rglob("*") if p.is_file()}
    data = tmp_path / "data"
    args = import_args(pkg, data, "interior_3d")
    assert sweep.main(args) == 0 and not data.exists()
    assert sweep.main(args + ["--apply"]) == 0
    store = Store(data)
    panel = PanelStore(store.db_path)
    task, = panel.tasks()
    assert task.domain == "interior_3d" and task.seq == 1
    assert json.loads(task.meta_json)["source_domain"] == "interior_3d"
    frozen = store.tasks_dir / task.task_id
    manifest = json.loads((frozen / "arena_task.json").read_text())
    assert manifest["domain"] == "interior_3d"
    if empty_assets:
        assert manifest["assets"] == []
    else:
        for name, content in attachments.items():
            assert (frozen / "environment/assets" / name).read_bytes() == content
        assert {a["filename"] for a in manifest["assets"]} == {*attachments, "input.png"}
    assert all(r.model3d_path for r in panel.runs())
    before = _snapshot(data)
    for flags in ([], ["--apply"]):
        assert sweep.main(args + flags) == 0
        assert _snapshot(data) == before
    assert {p.relative_to(pkg): p.read_bytes() for p in pkg.rglob("*") if p.is_file()} == source


@pytest.mark.parametrize("apply", [False, True])
def test_domain_collision_refused_before_any_write(tmp_path, monkeypatch, apply):
    old = package(tmp_path / "old", "same-id")
    data = tmp_path / "data"
    assert sweep.main(import_args(old, data, "interior_3d") + ["--apply"]) == 0
    new = package(tmp_path / "new", "same-id", empty_assets=True)
    before = _snapshot(data)
    monkeypatch.setattr(sweep, "Store", lambda *a: pytest.fail("must reject before writable store"))
    with pytest.raises(ValueError, match="已属于 interior_3d"):
        sweep.main(import_args(new, data, "interior_3d_v2") + (["--apply"] if apply else []))
    assert _snapshot(data) == before


@pytest.mark.parametrize("missing, error", [
    ("directory", FileNotFoundError), ("linked-file", FileNotFoundError),
    ("linked-directory", ValueError),
])
def test_missing_native_assets_are_not_silently_empty(tmp_path, missing, error):
    pkg = package(tmp_path / "pkg", "fixture_0001", empty_assets=True)
    assets = pkg / "tasks/fixture_0001/assets"
    if missing == "directory":
        assets.rmdir()
    elif missing == "linked-file":
        (assets / "missing.blend").symlink_to(tmp_path / "not-found")
    else:
        external = tmp_path / "external"
        external.mkdir()
        (external / "texture.png").write_bytes(b"texture")
        (assets / "textures").symlink_to(external, target_is_directory=True)
    data = tmp_path / "data"
    for flags in ([], ["--apply"]):
        with pytest.raises(error, match="附件"):
            sweep.main(import_args(pkg, data, "interior_3d_v2") + flags)
        assert not data.exists()


def test_historical_board_keeps_separate_votes_and_plans(tmp_path):
    data = tmp_path / "data"
    old = package(tmp_path / "old", "old-room")
    assert sweep.main(import_args(old, data, "interior_3d") + ["--apply"]) == 0
    panel = PanelStore(data / "arena.sqlite3")
    row = publish(panel, "interior_3d", "original-round")
    panel.record_vote(voter_id="local", task_id=row["task_id"], run_a=row["artifact_a"],
                      run_b=row["artifact_b"], choice="a", comment="原榜的合成测试票",
                      assignment_id=row["assignment_id"])
    original_board = panel.leaderboard(domain="interior_3d")
    original_rows = panel.assignments(round_id="original-round")
    before = _snapshot(data)
    new = package(tmp_path / "new", "fixture_0001", empty_assets=True)
    assert sweep.main(import_args(new, data, "interior_3d_v2") + ["--apply"]) == 0
    assert panel.leaderboard(domain="interior_3d") == original_board
    assert panel.leaderboard(domain="interior_3d_v2")["total_votes"] == 0
    new_row = publish(panel, "interior_3d_v2", "separate-round")
    assert new_row["task_id"] == "fixture_0001"
    panel.record_vote(voter_id="local", task_id=new_row["task_id"], run_a=new_row["artifact_a"],
                      run_b=new_row["artifact_b"], choice="b", comment="新榜的合成测试票",
                      assignment_id=new_row["assignment_id"])
    assert panel.leaderboard(domain="interior_3d") == original_board
    assert panel.leaderboard(domain="interior_3d_v2")["total_votes"] == 1
    assert panel.assignments(round_id="original-round") == original_rows
    after = _snapshot(data)
    for table in ("panel_tasks", "panel_runs", "panel_votes", "panel_plan_versions", "panel_assignments"):
        assert all(row in after[table] for row in before[table]), table
    with pytest.raises(ValueError, match="单个领域"):
        panel.leaderboard()


def test_http_separate_boards_and_shared_artifact_routes(tmp_path, monkeypatch):
    data = tmp_path / "data"
    for domain, task in [("interior_3d", "old-room"), ("interior_3d_v2", "fixture_0001")]:
        pkg = package(tmp_path / task, task)
        assert sweep.main(import_args(pkg, data, domain) + ["--apply"]) == 0
    _, panel, _, http = client(data, monkeypatch, store=Store(data))
    run = panel.runs(task_id="fixture_0001")[0]
    with http:
        overview = http.get("/api/panel/overview").json()
        spec, = [d for d in overview["domains"] if d["key"] == "interior_3d_v2"]
        assert spec["label"] == "3D 装修（历史分组）" and spec["artifact"]["model3d"]["filename"] == "scene.glb"
        assert http.get("/api/panel/leaderboard").status_code == 400
        assert http.get("/api/panel/leaderboard?domain=bogus").status_code == 400
        for domain in ("interior_3d", "interior_3d_v2"):
            board = http.get(f"/api/panel/leaderboard?domain={domain}").json()
            assert board["domain"] == domain and board["tasks"] == 1
        assert http.get(f"/api/panel/runs/{run.run_id}/artifact").status_code == 200
        response = http.get(f"/api/panel/runs/{run.run_id}/model3d", headers={"Range": "bytes=0-3"})
        assert response.status_code == 206 and len(response.content) == 4
        assert http.post("/api/panel/tasks", data={"domain": "interior_3d_v2", "brief": "合成测试不启动任何模型"}).status_code in (404, 405)


def test_nested_only_assets_are_listed_and_downloadable_over_http(tmp_path, monkeypatch):
    data = tmp_path / "data"
    pkg = package(tmp_path / "pkg", "fixture_nested", empty_assets=True)
    assets = pkg / "tasks/fixture_nested/assets"
    contents = {"references/floorplan.png": b"reference image",
                "materials/floorplan.png": b"material image"}
    for name, content in {**contents, "references/.internal.txt": b"hidden"}.items():
        path = assets / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    assert sweep.main(import_args(pkg, data, "interior_3d") + ["--apply"]) == 0
    _, panel, _, http = client(data, monkeypatch, store=Store(data))
    publish(panel, "interior_3d", "nested-round")
    expected = [{"index": i, "name": name} for i, name in enumerate(sorted(contents))]
    with http:
        served = http.get("/api/panel/next").json()
        assert served["task"]["input_assets"] == expected
        browsed = http.get("/api/panel/admin/browse?domain=interior_3d").json()
        assert "input_assets" not in browsed["tasks"][0]
        listed = http.get("/api/panel/tasks/fixture_nested/input").json()
        assert listed["input_assets"] == expected
        assert http.get("/api/panel/tasks/no-such-task/input").status_code == 404
        for item in expected:
            response = http.get(f"/api/panel/tasks/fixture_nested/input/{item['index']}")
            assert response.status_code == 200
            assert response.content == contents[item["name"]]
        assert http.get("/api/panel/tasks/fixture_nested/input/2").status_code == 404


def test_old_input_asset_indices_do_not_include_nested_files(tmp_path, monkeypatch):
    data = tmp_path / "data"
    pkg = package(tmp_path / "pkg", "old-room")
    assert sweep.main(import_args(pkg, data, "interior_3d") + ["--apply"]) == 0
    store = Store(data)
    nested = store.tasks_dir / "old-room/environment/assets/aaa/floorplan.png"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"old nested file, never part of the old index")
    _, panel, _, http = client(data, monkeypatch, store=store)
    publish(panel, "interior_3d", "original-round")
    with http:
        served = http.get("/api/panel/next").json()
        assert served["task"]["input_assets"] == [{"index": 0, "name": "input.png"}]
        response = http.get("/api/panel/tasks/old-room/input/0")
        assert response.status_code == 200 and response.content == b"source"
        assert http.get("/api/panel/tasks/old-room/input/1").status_code == 404


def test_reimport_keeps_incomplete_run_and_its_model(tmp_path):
    data = tmp_path / "data"
    pkg = package(tmp_path / "pkg", "fixture_0001")
    (pkg / "tasks/fixture_0001/runs/beta__claude-code/output/final.png").unlink()
    assert sweep.main(import_args(pkg, data, "interior_3d") + ["--apply"]) == 0
    panel = PanelStore(data / "arena.sqlite3")
    failed, = panel.runs(status="failed")
    assert failed.model == "beta" and failed.artifact_path is None
    assert failed.model3d_path and failed.delivered
    before = _snapshot(data)
    assert sweep.main(import_args(pkg, data, "interior_3d") + ["--apply"]) == 0
    assert panel.run(failed.run_id) == failed
    assert _snapshot(data) == before


def test_blend_assets_offer_a_glb_preview_only_once_built(tmp_path, monkeypatch):
    data = tmp_path / "data"
    pkg = package(tmp_path / "pkg", "fixture_blend", empty_assets=True)
    assets = pkg / "tasks/fixture_blend/assets"
    for name, content in {"pack/sofa.blend": b"BLENDER-zstd", "pack/manifest.json": b"{}"}.items():
        path = assets / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    assert sweep.main(import_args(pkg, data, "interior_3d") + ["--apply"]) == 0
    _, panel, _, http = client(data, monkeypatch, store=Store(data))
    publish(panel, "interior_3d", "blend-round")
    with http:
        listed = http.get("/api/panel/next").json()["task"]["input_assets"]
        assert listed == [{"index": 0, "name": "pack/manifest.json"}, {"index": 1, "name": "pack/sofa.blend"}]
        assert http.get("/api/panel/tasks/fixture_blend/input/1/preview").status_code == 404
        preview = data / "asset_previews/fixture_blend/pack/sofa.blend.glb"
        preview.parent.mkdir(parents=True)
        preview.write_bytes(b"glTF-preview")
        listed = http.get("/api/panel/next").json()["task"]["input_assets"]
        assert listed[1] == {"index": 1, "name": "pack/sofa.blend", "preview": True}
        assert "preview" not in listed[0], "only .blend files carry a preview"
        response = http.get("/api/panel/tasks/fixture_blend/input/1/preview")
        assert response.status_code == 200 and response.content == b"glTF-preview"
        assert response.headers["content-type"] == "model/gltf-binary"
        assert http.get("/api/panel/tasks/fixture_blend/input/9/preview").status_code == 404


def test_historical_video_registration_keeps_its_own_key(tmp_path):
    for key in ("animation_v2", "video_edit_v2"):
        domains.register(tmp_path, key=key, label=key, source_domain="video_edit")
    (tmp_path / "panel_domains/animation.json").write_text(json.dumps({
        "key": "animation", "label": "old", "source_domain": "video_edit",
    }))
    loaded = domains.load(tmp_path)
    assert loaded["animation"] is domains.ANIMATION
    assert list(loaded)[:6] == list(domains.DOMAINS)
    assert loaded["animation_v2"].task_template == "animation"
    assert loaded["video_edit_v2"].task_template == "video_edit"
    assert len(loaded) == 8
    with pytest.raises(ValueError, match="不能覆盖"):
        domains.register(tmp_path, key="animation", label="new", source_domain="video_edit")


def test_animation_and_editing_have_separate_votes(tmp_path, monkeypatch):
    data = tmp_path / "data"
    for domain in ("video_edit", "animation"):
        pkg = _package(tmp_path / domain, "input.png", {
            "alpha__claude-code": {"final.mp4": b"alpha"},
            "beta__claude-code": {"final.mp4": b"beta"},
        })
        if domain == "animation":
            (pkg / "tasks/t1/assets/input.png").unlink()
            (pkg / "tasks/t1/assets").rmdir()
        (pkg / "tasks/t1").rename(pkg / "tasks" / domain)
        manifest = json.loads((pkg / "manifest.json").read_text())
        manifest["tasks"][0]["task_key"] = domain
        manifest["domain"] = domain
        (pkg / "manifest.json").write_text(json.dumps(manifest))
        if domain == "animation":
            with pytest.raises(ValueError, match="animation"):
                sweep.main(import_args(pkg, data, "video_edit") + ["--apply"])
        assert sweep.main(import_args(pkg, data, domain) + ["--apply"]) == 0
    _, panel, _, http = client(data, monkeypatch, store=Store(data))
    publish(panel, "animation", "animation-round")
    with http:
        pair = http.get("/api/panel/next").json()
        assert pair["task"]["domain"] == "animation"
        assert http.get(f"/api/panel/runs/{pair['left']['run_id']}/artifact").content in (b"alpha", b"beta")
        response = http.post("/api/panel/vote", json={
            "assignment_id": pair["assignment_id"], "choice": "left", "comment": "fixture vote"})
        assert response.status_code == 200
    assert panel.leaderboard(domain="animation")["total_votes"] == 1
    assert panel.leaderboard(domain="video_edit")["total_votes"] == 0
