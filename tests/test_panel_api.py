"""Human evaluation over HTTP: blind judging without web-triggered execution."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest
from fastapi.testclient import TestClient

from life_arena.webapp import app as app_module
from life_arena.webapp import runner
from life_arena.webapp.panel import PanelStore
from life_arena.webapp.panel_auth import PanelAuth
from life_arena.webapp.store import Store

from test_panel_store import contestant_runs, hand_out


def client(tmp_path, monkeypatch, *, store=None):
    store = store or Store(tmp_path)
    pstore = PanelStore(store.db_path)
    pauth = PanelAuth(store.db_path)
    monkeypatch.setattr(app_module, "store", store)
    monkeypatch.setattr(app_module, "panel_store", pstore)
    monkeypatch.setattr(app_module, "panel_auth", pauth)
    return store, pstore, pauth, TestClient(app_module.app)


def panel_users(tmp_path, monkeypatch, store, *specs):
    """Provision panel accounts on the store's db and wire them into the app.

    specs: (username, role) tuples. Returns {username: password}.
    """
    pauth = PanelAuth(store.db_path)
    monkeypatch.setattr(app_module, "panel_auth", pauth)
    creds = {}
    for username, role in specs:
        password = f"pw-{username}-123"
        pauth.create_user(username=username, password=password, role=role)
        creds[username] = password
    return creds


def user_ids(store) -> dict[str, str]:
    return {u.username: u.user_id for u in PanelAuth(store.db_path).list_users()}


def panel_login(http, username, password):
    resp = http.post("/api/panel/auth/login",
                     json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text


def seed_pair(pstore: PanelStore, tmp_path, models=("m1", "m2")):
    pstore.add_task(task_id="t1", domain="video_edit", track="bash",
                    sandbox="e2b", brief="测试输入-30 秒")
    artifact = tmp_path / "final.mp4"
    artifact.write_bytes(b"pretend video")
    for model in models:
        run, = contestant_runs(pstore, model)
        pstore.mark_run_finished(
            run.run_id, status="done", outcome="completed",
            artifact_path=str(artifact),
            rewards={"ok": 1.0}, stats={"steps": 5},
        )


def test_judging_flow_reveals_only_after_the_vote(tmp_path, monkeypatch):
    _, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)

    hand_out(pstore, "local")
    with http:
        served = http.get("/api/panel/next").json()
        assert served["done"] is False
        blob = json.dumps(served)
        assert "m1" not in blob and "m2" not in blob, \
            "the pair payload must not name the contestants"

        # The artifact streams before the vote -- that is what judging is.
        art = http.get(f"/api/panel/runs/{served['left']['run_id']}/artifact")
        assert art.status_code == 200
        assert "m1" not in art.headers.get("content-disposition", "")

        result = http.post("/api/panel/vote", json={
            "assignment_id": served["assignment_id"],
            "choice": "left", "comment": "测试用理由",
        }).json()
        assert {result["left"]["model"], result["right"]["model"]} == {"m1", "m2"}

        assert http.get("/api/panel/next").json()["done"] is True

        board = http.get("/api/panel/leaderboard").json()
        won_model = (result["left"]["model"])
        rows = {r["model"]: r for r in board["rows"]}
        assert rows[won_model]["wins"] == 1


def test_the_display_choice_words_map_to_the_pair(tmp_path, monkeypatch):
    """'left'/'right' are display words; the store speaks run ids."""
    _, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)
    hand_out(pstore, "local")
    with http:
        served = http.get("/api/panel/next").json()
        response = http.post("/api/panel/vote", json={
            "assignment_id": served["assignment_id"],
            "choice": "right", "comment": "测试用理由",
        })
        assert response.status_code == 200
        rows = {r["model"]: r
                for r in http.get("/api/panel/leaderboard").json()["rows"]}
        winner_model = response.json()["right"]["model"]
        assert rows[winner_model]["wins"] == 1


@pytest.mark.parametrize("role", [None, "evaluator", "admin"])
def test_web_execution_routes_are_absent_even_for_admins(tmp_path, monkeypatch, role):
    store, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)
    run = pstore.runs()[0]
    pstore.update_run(run.run_id, status="failed", outcome="infra_failed")
    before = [asdict(r) for r in pstore.runs()]
    if role:
        panel_users(tmp_path, monkeypatch, store, ("user", role))

    def forbidden(*args, **kwargs):
        raise AssertionError("HTTP requests must not build or launch evaluations")

    monkeypatch.setattr(runner, "create_task", forbidden)
    monkeypatch.setattr(runner, "preflight", forbidden)
    assert not hasattr(pstore, "enqueue_contestant")
    assert not hasattr(pstore, "requeue_run")
    with http:
        if role:
            panel_login(http, "user", "pw-user-123")
        responses = [
            http.post("/api/panel/tasks", data={"brief": "不得新建执行题目"}),
            http.post("/api/panel/contestants", json={"model": "m3", "harness": "reference"}),
            http.post(f"/api/panel/runs/{run.run_id}/retry"),
        ]
        assert all(r.status_code in (404, 405) for r in responses)
        assert len(pstore.tasks()) == 1
        assert [asdict(r) for r in pstore.runs()] == before


def test_overview_has_no_execution_picker_metadata(tmp_path, monkeypatch):
    _, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)
    with http:
        response = http.get("/api/panel/overview")
    assert response.status_code == 200
    payload = response.json()
    assert "models" not in payload and "harnesses" not in payload
    assert payload["tasks"] and payload["contestants"] and payload["domains"]


def test_judging_requires_a_signed_in_account(tmp_path, monkeypatch):
    """面板有自己的账号密码体系，评题必须先登录。"""
    store, pstore, _, http = client(tmp_path, monkeypatch)
    panel_users(tmp_path, monkeypatch, store, ("eva", "evaluator"))
    with http:
        assert http.get("/api/panel/next").status_code == 401
        assert http.post("/api/panel/vote", json={}).status_code == 401
        # 竞技场的 cookie 不解锁面板：两套登录是独立的
        http.cookies.set("arena_session", "whatever")
        assert http.get("/api/panel/next").status_code == 401
        # 错密码进不来，对密码进得来
        assert http.post("/api/panel/auth/login", json={
            "username": "eva", "password": "wrong"}).status_code == 401
        panel_login(http, "eva", "pw-eva-123")
        assert http.get("/api/panel/next").status_code == 200


def test_the_question_set_is_admin_only(tmp_path, monkeypatch):
    store, pstore, _, http = client(tmp_path, monkeypatch)
    panel_users(tmp_path, monkeypatch, store, ("eva", "evaluator"))
    with http:
        panel_login(http, "eva", "pw-eva-123")
        # An evaluator can judge...
        assert http.get("/api/panel/next").status_code == 200
        # ...but cannot change what is being measured.
        assert http.delete("/api/panel/tasks/t1").status_code == 403
        # 也不能碰账号管理
        assert http.get("/api/panel/users").status_code == 403


def test_admin_can_retire_tasks_without_deleting_historical_runs(tmp_path, monkeypatch):
    store, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)
    panel_users(tmp_path, monkeypatch, store, ("boss", "admin"))
    before = [asdict(r) for r in pstore.runs()]
    with http:
        panel_login(http, "boss", "pw-boss-123")
        response = http.delete("/api/panel/tasks/t1")
        assert response.status_code == 200
        assert response.json() == {"retired": "t1"}
        assert not pstore.tasks()
        assert len(pstore.tasks(include_retired=True)) == 1
        assert [asdict(r) for r in pstore.runs()] == before


def test_votes_are_recorded_per_evaluator(tmp_path, monkeypatch):
    store, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)
    panel_users(tmp_path, monkeypatch, store,
                ("alice", "evaluator"), ("bob", "evaluator"))

    hand_out(pstore, user_ids(store)["alice"], user_ids(store)["bob"])
    with http:
        panel_login(http, "alice", "pw-alice-123")
        served = http.get("/api/panel/next").json()
        http.post("/api/panel/vote", json={
            "assignment_id": served["assignment_id"],
            "choice": "tie", "comment": "测试用理由",
        })
        assert http.get("/api/panel/next").json()["done"] is True

        panel_login(http, "bob", "pw-bob-123")
        assert http.get("/api/panel/next").json()["done"] is False, \
            "alice's vote must not use up bob's"


def test_a_vote_can_only_answer_a_row_on_your_own_list(tmp_path, monkeypatch):
    """票只认派给本人的那张：别人的清单行、编出来的行号都投不进去。"""
    store, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)
    panel_users(tmp_path, monkeypatch, store,
                ("alice", "evaluator"), ("bob", "evaluator"))
    hand_out(pstore, user_ids(store)["alice"])
    with http:
        panel_login(http, "alice", "pw-alice-123")
        served = http.get("/api/panel/next").json()
        panel_login(http, "bob", "pw-bob-123")
        assert http.get("/api/panel/next").json() == {
            "done": True, "waiting": False, "voted": 0, "skipped": 0, "remaining": 0}
        for aid in (served["assignment_id"], "made-up"):
            assert http.post("/api/panel/vote", json={
                "assignment_id": aid, "choice": "left", "comment": "测试用理由",
            }).status_code == 404
            assert http.post("/api/panel/skip", json={
                "assignment_id": aid, "comment": "测试用理由",
            }).status_code == 404
    assert pstore.export_rows() == []


def test_a_judge_is_served_every_file_of_the_deliverable(tmp_path, monkeypatch):
    """An interior brief is judged on several viewpoints and a walkthrough.

    The panel served only the hero, so an evaluator ranked a photograph while
    the arena's own page showed the same run's gallery and glb. Two pages
    disagreeing about what the deliverable *is* is not a rendering detail --
    it is two different questions being asked of the same votes.
    """
    _, pstore, _, http = client(tmp_path, monkeypatch)
    pstore.add_task(task_id="t1", domain="interior_3d", track="bash",
                    sandbox="e2b", brief="测试输入-3D")
    run, = contestant_runs(pstore, "m1")

    hero = tmp_path / "final.png"; hero.write_bytes(b"png")
    view = tmp_path / "view_1.png"; view.write_bytes(b"png")
    glb = tmp_path / "scene.glb"; glb.write_bytes(b"glb")
    pstore.mark_run_finished(
        run.run_id, status="done", outcome="completed",
        artifact_path=str(hero), extra_artifact_paths=[str(view)],
        model3d_path=str(glb),
    )

    with http:
        base = f"/api/panel/runs/{run.run_id}"
        assert http.get(f"{base}/artifact").status_code == 200
        assert http.get(f"{base}/artifact/0").status_code == 200
        assert http.get(f"{base}/model3d").status_code == 200
        # Absent is a 404, never a 500: past the end, and a domain that
        # declares no turntable at all.
        assert http.get(f"{base}/artifact/1").status_code == 404
        assert http.get(f"{base}/motion").status_code == 404


@pytest.mark.parametrize(("hero_name", "mime"), [
    ("final.jpg", "image/jpeg"), ("final.PNG", "image/png"), ("final.webp", "image/webp"),
])
@pytest.mark.parametrize("system_mime_types", [True, False])
def test_photo_extras_keep_order_real_mime_and_blind_filenames(
    tmp_path, monkeypatch, system_mime_types, hero_name, mime,
):
    if not system_mime_types:
        monkeypatch.setattr("starlette.responses.guess_type", lambda _: (None, None))
    _, pstore, _, http = client(tmp_path, monkeypatch)
    pstore.add_task(task_id="photo-set", domain="photo_edit", track="bash",
                    sandbox="docker", brief="测试输入-PE")
    hero = tmp_path / hero_name
    hero.write_bytes(b"photo hero")
    files = [
        ("final_02.PNG", "image/png", b"png second"),
        ("final_03.webp", "image/webp", b"webp third"),
        ("final_10.jpeg", "image/jpeg", b"jpeg tenth"),
    ]
    extras = []
    for name, _, content in files:
        path = tmp_path / name
        path.write_bytes(content)
        extras.append(str(path))
    for index in range(2):
        pstore.insert_imported_run(
            run_id=f"photo-{index}", task_id="photo-set", model=f"private-model-{index}",
            harness="claude-code", sandbox="docker", status="done", outcome="completed",
            artifact_path=str(hero), extra_artifacts_json=json.dumps(extras),
            created_at="2026-11-04T00:00:00+00:00",
        )
    hand_out(pstore, "local")
    with http:
        served = http.get("/api/panel/next").json()
        assert served["left"]["extra_artifacts"] == served["right"]["extra_artifacts"] == 3
        body = json.dumps(served)
        assert "private-model-" not in body and str(tmp_path) not in body
        assert all(name not in body for name, _, _ in files)
        base = f"/api/panel/runs/{served['left']['run_id']}/artifact"
        primary = http.get(base)
        assert primary.status_code == 200 and primary.content == hero.read_bytes()
        assert primary.headers["content-type"] == mime
        assert hero_name.lower() in primary.headers["content-disposition"]
        assert "private-model-" not in primary.headers["content-disposition"]
        for index, (name, media_type, content) in enumerate(files):
            response = http.get(f"{base}/{index}")
            assert response.status_code == 200 and response.content == content
            assert response.headers["content-type"] == media_type
            assert name not in response.headers["content-disposition"]
            partial = http.get(f"{base}/{index}", headers={"Range": "bytes=1-3"})
            assert partial.status_code == 206 and partial.content == content[1:4]
            assert partial.headers["content-type"] == media_type
        assert http.get(f"{base}/-1").status_code == 404
        assert http.get(f"{base}/3").status_code == 404


def test_the_pair_payload_says_how_many_files_without_naming_them(
    tmp_path, monkeypatch
):
    """The counts are what let the page build the gallery URLs. The filenames
    are what would tell a judge which model made it, so they stay behind."""
    _, pstore, _, http = client(tmp_path, monkeypatch)
    pstore.add_task(task_id="t1", domain="interior_3d", track="bash",
                    sandbox="e2b", brief="测试输入-3D")
    for model in ("m1", "m2"):
        run, = contestant_runs(pstore, model)
        pstore.mark_run_finished(
            run.run_id, status="done", outcome="completed",
            artifact_path="/o/final.png",
            extra_artifact_paths=["/o/view_1.png", "/o/view_2.png"],
            model3d_path="/o/scene.glb",
        )

    hand_out(pstore, "local")
    with http:
        served = http.get("/api/panel/next").json()

    assert served["left"]["extra_artifacts"] == 2
    assert served["left"]["has_model3d"] is True
    body = json.dumps(served)
    assert "view_1.png" not in body and "m1" not in body


def test_a_vote_must_carry_a_reason(tmp_path, monkeypatch):
    """评估任务要求每票写依据；事后补的理由是编的理由。"""
    store, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)
    panel_users(tmp_path, monkeypatch, store, ("eva", "evaluator"))
    hand_out(pstore, user_ids(store)["eva"])
    with http:
        panel_login(http, "eva", "pw-eva-123")
        served = http.get("/api/panel/next").json()
        base = {"assignment_id": served["assignment_id"], "choice": "left"}

        assert http.post("/api/panel/vote", json=base).status_code == 400
        assert http.post("/api/panel/vote",
                         json={**base, "comment": "  "}).status_code == 400

        ok = http.post("/api/panel/vote", json={
            **base, "comment": "左边节奏更稳，右边漏了字幕要求",
            "task_flagged": True})
        assert ok.status_code == 200, ok.text


def test_the_admin_can_read_why_and_which_questions_are_flagged(tmp_path, monkeypatch):
    store, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)
    panel_users(tmp_path, monkeypatch, store,
                ("eva", "evaluator"), ("boss", "admin"))
    hand_out(pstore, user_ids(store)["eva"])
    with http:
        panel_login(http, "eva", "pw-eva-123")
        served = http.get("/api/panel/next").json()
        http.post("/api/panel/vote", json={
            "assignment_id": served["assignment_id"],
            "choice": "tie", "comment": "两边都没做到 30 秒的要求",
            "task_flagged": True})
        # 评估员看不到别人的反馈汇总
        assert http.get("/api/panel/feedback").status_code == 403

        http.cookies.clear()
        panel_login(http, "boss", "pw-boss-123")
        items = http.get("/api/panel/feedback").json()["items"]
    assert len(items) == 1
    assert items[0]["comment"] == "两边都没做到 30 秒的要求"
    assert items[0]["flagged"] is True


def test_a_broken_question_can_be_skipped_without_faking_a_preference(
    tmp_path, monkeypatch
):
    """题目坏了就没法比出高下——逼评委在两个答案里选一个只会污染排名。"""
    store, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)
    panel_users(tmp_path, monkeypatch, store,
                ("eva", "evaluator"), ("boss", "admin"))
    hand_out(pstore, user_ids(store)["eva"])
    with http:
        panel_login(http, "eva", "pw-eva-123")
        served = http.get("/api/panel/next").json()
        base = {"assignment_id": served["assignment_id"]}

        assert http.post("/api/panel/skip", json=base).status_code == 400, \
            "跳过也要说清哪里坏了"
        ok = http.post("/api/panel/skip",
                       json={**base, "comment": "题面要求的素材根本不在包里"})
        assert ok.status_code == 200, ok.text

        # 跳过的那张不会再派给他，但也不算他评过
        after = http.get("/api/panel/next").json()
        assert after["done"] and after["remaining"] == 0
        assert (after["voted"], after["skipped"]) == (0, 1), "跳过不是投票"

        # 榜单不吃这条
        board = http.get("/api/panel/leaderboard").json()
        assert board["total_votes"] == 0

        # 管理端看得到，且标着题目有问题
        http.cookies.clear()
        panel_login(http, "boss", "pw-boss-123")
        items = http.get("/api/panel/feedback").json()["items"]
    assert len(items) == 1
    assert items[0]["flagged"] is True
    assert items[0]["choice"] == "skipped"


def test_the_record_keeps_what_an_analysis_will_need(tmp_path, monkeypatch):
    """位置、时长、题目维度——都是事后补不回来的东西。

    配对按 run id 排序存储（这样一对只有一个身份），那一步顺手抹掉了
    「哪边显示在左」，而左右偏好是这类系统的标准体检项。
    """
    store, pstore, _, http = client(tmp_path, monkeypatch)
    pstore.add_task(task_id="t-meta", domain="video_edit", track="bash",
                    sandbox="e2b", brief="测试输入-30 秒",
                    meta={"capability": "调色", "prompt_style": "terse"})
    artifact = tmp_path / "final.mp4"
    artifact.write_bytes(b"v")
    for model in ("m1", "m2"):
        run, = contestant_runs(pstore, model)
        pstore.mark_run_finished(run.run_id, status="done", outcome="completed",
                                 artifact_path=str(artifact))
    panel_users(tmp_path, monkeypatch, store,
                ("eva", "evaluator"), ("boss", "admin"))
    hand_out(pstore, user_ids(store)["eva"])
    with http:
        panel_login(http, "eva", "pw-eva-123")
        served = http.get("/api/panel/next").json()
        left_run = served["left"]["run_id"]
        assert http.post("/api/panel/vote", json={
            "assignment_id": served["assignment_id"], "choice": "left",
            "comment": "左边节奏更稳", "dwell_ms": 42_000,
        }).status_code == 200

        http.cookies.clear()
        panel_login(http, "boss", "pw-boss-123")
        data = http.get("/api/panel/export").json()
        csv_resp = http.get("/api/panel/export", params={"fmt": "csv"})

    assert data["count"] == 1
    row = data["rows"][0]
    assert row["shown_left"] == left_run, "展示位置必须留下来，否则查不了左右偏好"
    assert row["dwell_ms"] == 42_000
    assert row["task_meta"]["capability"] == "调色"
    assert row["voter"] == "eva"
    assert row["delivered_a"] and row["delivered_b"]
    assert row["left_model"].endswith("·reference")
    assert csv_resp.status_code == 200
    assert "shown_left" in csv_resp.text.splitlines()[0]
    assert "meta_capability" in csv_resp.text.splitlines()[0]


def test_the_export_is_admin_only(tmp_path, monkeypatch):
    store, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)
    panel_users(tmp_path, monkeypatch, store, ("eva", "evaluator"))
    with http:
        panel_login(http, "eva", "pw-eva-123")
        assert http.get("/api/panel/export").status_code == 403


def test_the_judge_can_see_the_task_s_own_input_files(tmp_path, monkeypatch):
    """户型图得真发出去，不能只在 brief 里留一行路径。

    装修域的题面末尾写着 ``[户型图 /task/assets/floorplan.jpg]``——那是给沙箱里
    的模型看的路径。评委看到的只是一行字，于是"布局照没照户型图来"这类判断根本
    做不了，而那恰恰是这个域最该判的东西。

    这份材料**不算盲评内容**：两侧共用同一份，跟 brief 一样，泄漏不了任何关于
    模型的信息，所以不像成品那样在投票前遮蔽。
    """
    store, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)
    assets = store.tasks_dir / "t1" / "environment" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "floorplan.jpg").write_bytes(b"\xff\xd8\xff pretend jpeg")
    # 模板自带的占位文件不是评委该看到的输入
    (assets / ".gitkeep").write_bytes(b"")

    hand_out(pstore, "local")
    with http:
        served = http.get("/api/panel/next").json()
        listed = served["task"]["input_assets"]
        assert [a["name"] for a in listed] == ["floorplan.jpg"], \
            "点文件是模板占位，不该列给评委"

        got = http.get(f"/api/panel/tasks/t1/input/{listed[0]['index']}")
        assert got.status_code == 200
        assert got.content == b"\xff\xd8\xff pretend jpeg"
        # 仍然不能借这条路认出选手
        assert "m1" not in json.dumps(served) and "m2" not in json.dumps(served)

        assert http.get("/api/panel/tasks/t1/input/9").status_code == 404


def test_admin_browse_names_the_models_and_takes_no_vote(tmp_path, monkeypatch):
    """刷完一批要确认「跑出了什么」，走评题页得投几十票才看得全。

    所以另开一条只读的路：一次给出整道题的所有 run，带模型名，不动
    派票清单，也不记票。
    """
    store, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)
    creds = panel_users(tmp_path, monkeypatch, store, ("boss", "admin"))

    hand_out(pstore, user_ids(store)["boss"])
    with http:
        panel_login(http, "boss", creds["boss"])
        data = http.get("/api/panel/admin/browse").json()
        task = data["tasks"][0]
        assert {r["model"] for r in task["runs"]} == {"m1", "m2"}
        assert task["delivered"] == 2
        assert all(r["has_artifact"] for r in task["runs"])
        # 翻看不消耗清单：评题页拿到的还是同一张，一张都没评。
        assert http.get("/api/panel/next").json()["done"] is False
        assert http.get("/api/panel/next").json()["voted"] == 0


def test_admin_browse_is_closed_to_evaluators(tmp_path, monkeypatch):
    """评委走这条路就等于绕开盲评。"""
    store, pstore, _, http = client(tmp_path, monkeypatch)
    seed_pair(pstore, tmp_path)
    creds = panel_users(tmp_path, monkeypatch, store, ("judge", "evaluator"))

    with http:
        panel_login(http, "judge", creds["judge"])
        assert http.get("/api/panel/admin/browse").status_code == 403
