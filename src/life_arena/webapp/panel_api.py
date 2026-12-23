"""HTTP surface of the human evaluation panel for imported results.

Evaluators work through a fixed set and must never learn who made what before
voting. Anyone signed in may judge; only admins may browse named results,
retire tasks or manage accounts. With accounts disabled (local development),
votes are recorded as "local".
"""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse

from life_arena.webapp.panel import PAIR_CHOICES, SKIP_CHOICE, PanelRun, PanelStore, PanelTask
from life_arena.webapp.panel_auth import PANEL_COOKIE, PanelAuth, PanelUser
from life_arena.webapp.store import Store

_IMAGE_TYPES = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".png": "image/png", ".webp": "image/webp",
}


#: 压缩副本的文件名。离线用 gltf-transform 生成（Draco 几何 + 贴图转 WebP，
#: 不做简化/合并），和原件同目录。
COMPRESSED_MODEL3D = "scene.draco.glb"

#: 前端能不能解 Draco。接上 DRACOLoader 之后改 True。
_VIEWER_DECODES_DRACO = True

#: 评题页提前下载几对：当前这对之后的这么多对，随 /next 一起告诉页面。
UPCOMING_PAIRS = 2


def _served_model3d(original: Path) -> Path:
    """Prefer a local Draco copy when the viewer can decode it."""
    compressed = original.with_name(COMPRESSED_MODEL3D)
    if not compressed.exists() or not _VIEWER_DECODES_DRACO:
        # Compressed geometry requires the Draco decoder in the viewer.
        return original
    return compressed


def build_router(
    *,
    store: Callable[[], Store],
    pstore_of: Callable[[], PanelStore],
    pauth_of: Callable[[], PanelAuth],
) -> APIRouter:
    """Assemble the panel's routes around late-bound dependencies.

    Every dependency is a zero-arg callable resolved per request rather than
    an object captured at import: the rest of the app is tested by
    monkeypatching module globals, and a router that froze its references at
    startup would quietly test the wrong store.

    Authentication uses the panel's username/password system (``panel_auth``);
    evaluators are provisioned by an admin.
    """
    router = APIRouter(prefix="/api/panel")

    def current_user(request: Request) -> PanelUser | None:
        return pauth_of().authenticate(request.cookies.get(PANEL_COOKIE))

    def accounts_enabled() -> bool:
        # Enforced once anyone exists to log in as; an empty table is a dev
        # checkout or a test rig.
        return pauth_of().enabled()

    def _voter(user: PanelUser | None) -> str:
        if user is not None:
            return user.user_id
        if accounts_enabled():
            raise HTTPException(401, "请先登录")
        return "local"

    def _require_admin(user: PanelUser | None) -> None:
        if accounts_enabled() and (user is None or user.role != "admin"):
            raise HTTPException(403, "题库和参赛名单只有管理员能改")

    # -- overview ----------------------------------------------------------

    @router.get("/overview")
    def overview(details: bool = True, user: PanelUser | None = Depends(current_user)) -> dict[str, Any]:
        _voter(user)
        result = {
            "is_admin": (not accounts_enabled()) or (user and user.role == "admin"),
            "domains": [d.to_json() for d in pstore_of().domains.values()],
        }
        if not details:
            return result
        tasks = pstore_of().tasks(include_retired=True)
        runs = pstore_of().runs()
        by_task: dict[str, list[dict[str, Any]]] = {}
        for run in runs:
            by_task.setdefault(run.task_id, []).append({
                "run_id": run.run_id, "model": run.model, "harness": run.harness,
                "status": run.status, "outcome": run.outcome,
                "detail": run.detail, "attempt": run.attempt,
            })
        return {
            **result,
            "tasks": [t.to_json() | {"runs": by_task.get(t.task_id, [])}
                      for t in tasks],
            "contestants": pstore_of().contestants(),
        }

    # -- the question set (admin) -------------------------------------------

    @router.delete("/tasks/{task_id}")
    def retire_task(
        task_id: str, user: PanelUser | None = Depends(current_user)
    ) -> dict[str, Any]:
        _require_admin(user)
        if not pstore_of().retire_task(task_id):
            raise HTTPException(404, "没有这道题，或它已经退役")
        return {"retired": task_id}

    # -- judging -----------------------------------------------------------

    def _input_asset_paths(task_id: str, *, task: PanelTask | None = None) -> list[Path]:
        """这道题的输入素材，顺序固定。

        跳过点文件：题目模板在 assets 目录里放了个 .gitkeep 占位，那不是评委
        该看到的输入。按分组设置枚举附件子目录；旧题只取顶层，已有素材索引不变。
        """
        assets_dir = store().tasks_dir / task_id / "environment" / "assets"
        if not assets_dir.is_dir():
            return []
        if task is None:
            task = pstore_of().task(task_id)
        nested = task is not None and pstore_of().domains[task.domain].preserve_asset_paths
        if task is not None and task.domain == "interior_3d":
            # Older flat imports never indexed subdirectories. Keep their URLs stable.
            nested = task.meta.get("nested_assets", False)
        paths = assets_dir.rglob("*") if nested else assets_dir.iterdir()
        return sorted(
            (x for x in paths if x.is_file()
             and not any(p.startswith(".") for p in x.relative_to(assets_dir).parts)),
            key=lambda x: x.relative_to(assets_dir).as_posix(),
        )

    def _asset_preview_path(task_id: str, name: str) -> Path:
        """浏览器打不开 .blend：导入后由 scripts/panel/build_panel_asset_previews.py 转成 glb，
        放在数据目录的 asset_previews/ 下，不写进题目目录。"""
        return store().root / "asset_previews" / task_id / f"{name}.glb"

    def _input_assets_json(task_id: str, *, task: PanelTask | None = None) -> list[dict[str, Any]]:
        assets_dir = store().tasks_dir / task_id / "environment" / "assets"
        out = []
        for i, x in enumerate(_input_asset_paths(task_id, task=task)):
            name = x.relative_to(assets_dir).as_posix()
            item = {"index": i, "name": name}
            if name.endswith(".blend") and _asset_preview_path(task_id, name).is_file():
                item["preview"] = True
            out.append(item)
        return out

    def _prefetch_json(run: PanelRun) -> dict[str, Any]:
        path = Path(run.artifact_path) if run.artifact_path else None
        return {**run.blind_json(),
                "artifact_bytes": path.stat().st_size if path and path.exists() else None}

    @router.get("/tasks/{task_id}/input")
    def task_input_list(
        task_id: str, user: PanelUser | None = Depends(current_user)
    ) -> dict[str, Any]:
        """一道题的素材清单。浏览页翻到这道题才取：一次列全部题的素材目录，共享盘上要几十秒。"""
        _voter(user)
        task = pstore_of().task(task_id)
        if task is None:
            raise HTTPException(404, "没有这道题")
        return {"input_assets": _input_assets_json(task_id, task=task)}

    @router.get("/tasks/{task_id}/input/{index}")
    def task_input_asset(
        task_id: str, index: int, user: PanelUser | None = Depends(current_user)
    ):
        """题面里的那张户型图（或参考图、素材）。

        **不算盲评内容**：它是题目的一部分，两侧共用同一份，跟 brief 一样。
        泄漏不了任何关于模型的信息，所以不像成品那样在投票前遮蔽。

        不给它就等于没出全题：装修域的 brief 末尾写着
        ``[户型图 /task/assets/floorplan.jpg]``——那是给沙箱里的模型看的路径，
        评委看到的只是一行字。没有图，"布局对不对"这类判断根本做不了。
        """
        _voter(user)
        paths = _input_asset_paths(task_id)
        if not 0 <= index < len(paths):
            raise HTTPException(404, "没有这个输入素材")
        path = paths[index]
        return FileResponse(
            path,
            media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            filename=path.name,
        )

    @router.get("/tasks/{task_id}/input/{index}/preview")
    def task_input_preview(
        task_id: str, index: int, user: PanelUser | None = Depends(current_user)
    ):
        """题目素材里 .blend 的 glb 预览，评委在页面里用 3D 查看器看。"""
        _voter(user)
        paths = _input_asset_paths(task_id)
        if not 0 <= index < len(paths):
            raise HTTPException(404, "没有这个输入素材")
        assets_dir = store().tasks_dir / task_id / "environment" / "assets"
        preview = _asset_preview_path(task_id, paths[index].relative_to(assets_dir).as_posix())
        if not preview.is_file():
            raise HTTPException(404, "这个素材没有生成预览")
        return FileResponse(preview, media_type="model/gltf-binary")

    @router.get("/next")
    def next_pair(user: PanelUser | None = Depends(current_user)) -> dict[str, Any]:
        voter = _voter(user)
        served, upcoming, waiting, counts = pstore_of().next_assignment_page(voter, UPCOMING_PAIRS)
        if served is None:
            return {"done": True, "waiting": waiting, **counts}
        return {
            "done": False,
            # Whether this row is a repeat stays on the server: a consistency
            # check the judge can see in the payload is one they can pass by
            # looking it up.
            "assignment_id": served.assignment_id,
            **counts,
            "task": {
                "task_id": served.task.task_id, "domain": served.task.domain,
                "brief": served.task.brief, "seq": served.task.seq,
                # 题面材料，不是交付物——两侧共用，先于投票展示。
                "input_assets": _input_assets_json(served.task.task_id, task=served.task),
            },
            "left": served.left.blind_json(),
            "right": served.right.blind_json(),
            "choices": list(PAIR_CHOICES),
            # 后面几对，页面趁评委看这一对时先下载。只给下载要用的：run id、
            # 有哪些文件、主成品多大（太大的视频不预下）。不带行号，是不是
            # 复评照旧只有服务器知道。
            "upcoming": [
                {
                    "task": {
                        "task_id": u.task.task_id, "domain": u.task.domain,
                        "input_assets": _input_assets_json(u.task.task_id, task=u.task),
                    },
                    "left": _prefetch_json(u.left),
                    "right": _prefetch_json(u.right),
                }
                for u in upcoming
            ],
        }

    @router.get("/admin/browse")
    def admin_browse(
        domain: str = "", user: PanelUser | None = Depends(current_user)
    ) -> dict[str, Any]:
        """每道题的全部 run，**带模型名**，给管理员自己翻。

        评题页是盲的，而且一次只发一对、投过票才走下一对——那是为了让票可信，
        不是为了方便看结果。刷完一批要确认「这批到底跑出了什么」时，那套流程
        是反的：管理员得投几十票才能把一道题的几个选手看全，投出来的票还污染
        统计。所以这里另开一条只读的路：不发对子、不记票、不进派票清单，
        直接把一道题下所有 run 摊开，谁是谁写在脸上。

        仅管理员。评委走这里就等于绕开盲评。
        """
        _require_admin(user)
        store_ = pstore_of()
        # 一次取完再按题分组：库在共享盘上，每次查询都要重新开连接，逐题查五百多道题要一两分钟。
        by_task: dict[str, list[PanelRun]] = {}
        for r in store_.runs(domain=domain or None):
            by_task.setdefault(r.task_id, []).append(r)
        out = []
        for task in store_.tasks(domain=domain or None):
            runs = [
                {
                    **r.revealed_json(),
                    "has_artifact": bool(r.artifact_path),
                    "extra_artifacts": len(r.extra_artifact_paths),
                    "has_model3d": bool(r.model3d_path),
                    "has_motion": bool(r.motion_path),
                    "detail": r.detail,
                }
                for r in by_task.get(task.task_id, [])
            ]
            runs.sort(key=lambda r: (r["model"], r["harness"]))
            out.append({
                "task_id": task.task_id, "domain": task.domain,
                "seq": task.seq, "brief": task.brief,
                "runs": runs,
                "delivered": sum(1 for r in runs if r["status"] == "done"),
            })
        return {"tasks": out}

    def _assigned(voter: str, payload: dict[str, Any]):
        """The list row a vote answers, and its pair in display order.

        The pair comes from the row, not the browser: a vote can only be for
        what was handed to this evaluator.
        """
        row = pstore_of().assignment(str(payload.get("assignment_id") or ""))
        if row is None or row["reviewer_id"] != voter:
            raise HTTPException(404, "你的清单里没有这一张")
        left = row["shown_left"]
        right = row["run_b"] if left == row["run_a"] else row["run_a"]
        return row, left, right

    @router.get("/checks/{assignment_id}")
    def get_checks(assignment_id: str, user: PanelUser | None = Depends(current_user)):
        try:
            return pstore_of().review_checks(assignment_id, _voter(user))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from None

    @router.put("/checks/{assignment_id}")
    def put_checks(assignment_id: str, payload: dict[str, Any],
                   user: PanelUser | None = Depends(current_user)):
        if "marks" not in payload or payload["marks"] is None:
            raise HTTPException(400, "缺少核查记录")
        try:
            return pstore_of().review_checks(assignment_id, _voter(user), payload["marks"])
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @router.get("/admin/check-summary")
    def check_summary(user: PanelUser | None = Depends(current_user)):
        _require_admin(user)
        return {"rows": pstore_of().review_check_summary(),
                "scope": "已提交首评的人工标记；未检查不算通过，不参与BT排名"}

    def _m3d_usage(payload: dict[str, Any], left: str,
                   right: str) -> dict[str, dict[str, int]] | None:
        """每侧在 3D 里的停留毫秒数和拖动次数，从页面的左右换成 run id。
        只收非负整数，别的丢掉：这是记录，不该因为一个坏数挡住投票。"""
        raw = payload.get("m3d")
        if not isinstance(raw, dict):
            return None
        out = {}
        for side, run_id in (("left", left), ("right", right)):
            usage = raw.get(side)
            if not isinstance(usage, dict):
                continue
            try:
                out[run_id] = {"ms": max(0, int(usage.get("ms") or 0)),
                               "drags": max(0, int(usage.get("drags") or 0)),
                               "moves": max(0, int(usage.get("moves") or 0))}
            except (TypeError, ValueError):
                continue
        return out or None

    @router.post("/vote")
    def vote(
        payload: dict[str, Any], user: PanelUser | None = Depends(current_user)
    ) -> dict[str, Any]:
        voter = _voter(user)
        row, left, right = _assigned(voter, payload)
        # The browser speaks in display positions; the store speaks in the
        # pair's own order. Translate here so neither learns the other's
        # vocabulary.
        choice = {"left": "a", "right": "b"}.get(
            payload.get("choice") or "", payload.get("choice") or ""
        )
        try:
            pstore_of().record_vote(
                voter_id=voter, task_id=row["task_id"], run_a=left, run_b=right,
                choice=choice, comment=str(payload.get("comment") or ""),
                task_flagged=bool(payload.get("task_flagged")),
                dwell_ms=int(payload.get("dwell_ms") or 0),
                assignment_id=row["assignment_id"],
                m3d=_m3d_usage(payload, left, right),
            )
        except KeyError as e:
            raise HTTPException(404, str(e)) from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return {
            # The judgement is in; now the blindfold can come off.
            "left": pstore_of().run(left).revealed_json(),
            "right": pstore_of().run(right).revealed_json(),
        }

    @router.get("/leaderboard")
    def leaderboard(
        domain: str = "", user: PanelUser | None = Depends(current_user)
    ) -> dict[str, Any]:
        _voter(user)
        if domain and domain not in pstore_of().domains:
            raise HTTPException(400, "未知领域")
        try:
            return pstore_of().leaderboard(domain=domain or None)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    # -- artifacts, addressed by run so the URL carries no identity ----------

    def _run_and_spec(run_id: str, user: PanelUser | None):
        _voter(user)
        run = pstore_of().run(run_id)
        if run is None:
            raise HTTPException(404, "没有这个成品")
        task = pstore_of().task(run.task_id)
        return run, pstore_of().domains[task.domain if task else "video_edit"]

    @router.get("/runs/{run_id}/artifact")
    def artifact(run_id: str, user: PanelUser | None = Depends(current_user)):
        run, spec = _run_and_spec(run_id, user)
        if not run.artifact_path:
            raise HTTPException(404, "没有这个成品")
        path = Path(run.artifact_path)
        if not path.exists():
            raise HTTPException(404, "成品文件已经不在了")
        filename, media_type = spec.artifact.filename, spec.artifact.media_type
        suffix = path.suffix.lower()
        if spec.task_template == "photo_edit" and suffix in _IMAGE_TYPES:
            filename = Path(filename).with_suffix(suffix).name
            media_type = _IMAGE_TYPES[suffix]
        return FileResponse(path, media_type=media_type, filename=f"panel-{run_id}-{filename}")

    # The deliverable is not always one file. An interior brief asks for
    # several viewpoints and ships a glb, and a judge shown only the hero is
    # judging a photograph rather than a design. Indexed rather than named for
    # the same reason the hero is served by run: a filename the entrant chose
    # can carry a hint about which model made it, and this is served before
    # the vote.
    @router.get("/runs/{run_id}/artifact/{index}")
    def extra_artifact(
        run_id: str, index: int, user: PanelUser | None = Depends(current_user)
    ):
        run, _ = _run_and_spec(run_id, user)
        paths = run.extra_artifact_paths
        if not 0 <= index < len(paths) or not Path(paths[index]).exists():
            raise HTTPException(404, "没有这一张")
        return FileResponse(
            paths[index],
            media_type=_IMAGE_TYPES[Path(paths[index]).suffix.lower()],
            filename=f"panel-{run_id}-{index + 1}{Path(paths[index]).suffix}",
        )

    @router.get("/runs/{run_id}/model3d")
    def model3d(run_id: str, user: PanelUser | None = Depends(current_user)):
        run, spec = _run_and_spec(run_id, user)
        if spec.artifact.model3d is None or not run.model3d_path \
                or not Path(run.model3d_path).exists():
            raise HTTPException(404, "没有 3D 模型文件")
        return FileResponse(
            _served_model3d(Path(run.model3d_path)),
            media_type=spec.artifact.model3d.media_type,
            filename=f"panel-{run_id}-{spec.artifact.model3d.filename}",
        )

    @router.get("/runs/{run_id}/motion")
    def motion(run_id: str, user: PanelUser | None = Depends(current_user)):
        run, spec = _run_and_spec(run_id, user)
        motion_spec = spec.artifact.motion
        if motion_spec is None or not run.motion_path \
                or not Path(run.motion_path).exists():
            raise HTTPException(404, "没有转台")
        return FileResponse(
            run.motion_path, media_type=motion_spec.media_type,
            filename=f"panel-{run_id}-{motion_spec.filename}",
        )


    @router.post("/skip")
    def skip_pair(
        payload: dict[str, Any], user: PanelUser | None = Depends(current_user)
    ) -> dict[str, Any]:
        """Set this pair aside as unjudgeable, with the reason why.

        Separate from a vote because it is a different statement: "this
        question cannot be answered" is not a preference, and scoring it as
        one would put noise into the ranking. The pair is still recorded so
        the same evaluator is not handed it again.
        """
        voter = _voter(user)
        row, left, right = _assigned(voter, payload)
        try:
            pstore_of().record_vote(
                voter_id=voter, task_id=row["task_id"], run_a=left, run_b=right,
                choice=SKIP_CHOICE, comment=str(payload.get("comment") or ""),
                task_flagged=True, dwell_ms=int(payload.get("dwell_ms") or 0),
                assignment_id=row["assignment_id"],
                m3d=_m3d_usage(payload, left, right),
            )
        except KeyError as e:
            raise HTTPException(404, str(e)) from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return {"skipped": True}

    @router.get("/progress")
    def progress(user: PanelUser | None = Depends(current_user)) -> dict[str, Any]:
        """Saved submissions and current pending work, with round/batch attribution."""
        _require_admin(user)
        users = {
            u.user_id: {"name": u.display_name or u.username,
                        "username": u.username, "active": u.active}
            for u in pauth_of().list_users()
        } if accounts_enabled() else {}
        report = pstore_of().assignment_progress()
        for scope in [report["total"], report["unassigned"], *report["rounds"]]:
            lists = [scope["lists"], *(b["lists"] for b in scope.get("batches", []))]
            for people in lists:
                for person in people:
                    who = person["reviewer_id"]
                    person.update(users.get(who, {"name": who, "username": ""}))
        return report

    @router.get("/rounds")
    def rounds(user: PanelUser | None = Depends(current_user)) -> list[dict[str, Any]]:
        """Keep the round-list API unchanged; it uses the same progress reader."""
        return progress(user)["rounds"]

    @router.get("/export")
    def export_votes(
        fmt: str = "json", user: PanelUser | None = Depends(current_user)
    ) -> Any:
        """The whole judging record, flat, for analysis outside this app."""
        _require_admin(user)
        rows = pstore_of().export_rows()
        if fmt != "csv":
            return {"count": len(rows), "rows": rows}
        import csv
        import io

        buf = io.StringIO()
        if rows:
            flat = []
            for r in rows:
                d = dict(r)
                meta = d.pop("task_meta", {}) or {}
                for k, v in meta.items():
                    d[f"meta_{k}"] = v
                d["brief"] = (d.get("brief") or "").replace("\n", " ")[:200]
                flat.append(d)
            fields = sorted({k for d in flat for k in d})
            writer = csv.DictWriter(buf, fieldnames=fields)
            writer.writeheader()
            writer.writerows(flat)
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition":
                     'attachment; filename="panel-votes.csv"'},
        )

    @router.get("/feedback")
    def feedback(user: PanelUser | None = Depends(current_user)) -> dict[str, Any]:
        _require_admin(user)
        names = {u.user_id: (u.display_name or u.username)
                 for u in pauth_of().list_users()} if accounts_enabled() else {}
        items = []
        for it in pstore_of().feedback():
            it = dict(it)
            it["voter"] = names.get(it["voter_id"], it["voter_id"][:8])
            items.append(it)
        return {"items": items}

    # -- panel accounts: username/password, provisioned by an admin ---------

    @router.post("/auth/login")
    def auth_login(payload: dict[str, str], response: Response) -> dict[str, Any]:
        result = pauth_of().login(
            payload.get("username") or "", payload.get("password") or "")
        if result is None:
            raise HTTPException(401, "用户名或密码不对")
        user, token = result
        # The panel is served over plain HTTP inside the company network, so
        # the cookie cannot be Secure; HttpOnly and SameSite still apply.
        response.set_cookie(
            PANEL_COOKIE, token, httponly=True, samesite="lax",
            max_age=30 * 24 * 3600, path="/",
        )
        return {"user": user.to_json()}

    @router.post("/auth/logout", status_code=204)
    def auth_logout(request: Request, response: Response) -> None:
        pauth_of().logout(request.cookies.get(PANEL_COOKIE))
        response.delete_cookie(PANEL_COOKIE, path="/")

    @router.get("/auth/me")
    def auth_me(user: PanelUser | None = Depends(current_user)) -> dict[str, Any]:
        return {
            "enabled": accounts_enabled(),
            "user": user.to_json() if user else None,
        }

    @router.post("/auth/password", status_code=204)
    def auth_change_password(
        payload: dict[str, str],
        user: PanelUser | None = Depends(current_user),
    ) -> None:
        if user is None:
            raise HTTPException(401, "请先登录")
        check = pauth_of().login(user.username, payload.get("old") or "")
        if check is None:
            raise HTTPException(403, "旧密码不对")
        try:
            pauth_of().set_password(user.user_id, payload.get("new") or "")
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @router.get("/users")
    def list_users(user: PanelUser | None = Depends(current_user)) -> dict[str, Any]:
        _require_admin(user)
        return {"users": [u.to_json() for u in pauth_of().list_users()]}

    @router.post("/users")
    def create_user(
        payload: dict[str, str],
        user: PanelUser | None = Depends(current_user),
    ) -> dict[str, Any]:
        _require_admin(user)
        # 初始密码一律随机生成，只在这次响应里返回一次；评估员登录后可自己改。
        username = (payload.get("username") or "").strip().lower()
        import secrets as _secrets
        password = _secrets.token_urlsafe(9)
        try:
            made = pauth_of().create_user(
                username=username,
                display_name=payload.get("display_name") or "",
                role=payload.get("role") or "evaluator",
                password=password,
            )
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        # Returned exactly once; the hash is all that survives server-side.
        return {"user": made.to_json(), "password": password}

    @router.post("/users/{user_id}/password")
    def reset_password(
        user_id: str, user: PanelUser | None = Depends(current_user)
    ) -> dict[str, Any]:
        _require_admin(user)
        import secrets as _secrets
        password = _secrets.token_urlsafe(9)
        if not pauth_of().set_password(user_id, password):
            raise HTTPException(404, "没有这个账号")
        return {"password": password}

    @router.post("/users/{user_id}/active")
    def set_active(
        user_id: str, payload: dict[str, Any],
        user: PanelUser | None = Depends(current_user),
    ) -> dict[str, Any]:
        _require_admin(user)
        if user is not None and user.user_id == user_id and not payload.get("active", True):
            raise HTTPException(400, "不能停用自己")
        if not pauth_of().set_active(user_id, bool(payload.get("active", True))):
            raise HTTPException(404, "没有这个账号")
        return {"user_id": user_id, "active": bool(payload.get("active", True))}

    @router.post("/users/{user_id}/role")
    def set_role(
        user_id: str, payload: dict[str, Any],
        user: PanelUser | None = Depends(current_user),
    ) -> dict[str, Any]:
        _require_admin(user)
        role = str(payload.get("role") or "")
        if user is not None and user.user_id == user_id and role != "admin":
            # Losing your own admin rights mid-session locks the page for
            # everyone if you happen to be the only admin.
            raise HTTPException(400, "不能取消自己的管理员权限")
        try:
            ok = pauth_of().set_role(user_id, role)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        if not ok:
            raise HTTPException(404, "没有这个账号")
        return {"user_id": user_id, "role": role}

    @router.get("/stats/voters")
    def voter_stats(
        domain: str = "", window: Literal["recent", "all"] = "all",
        user: PanelUser | None = Depends(current_user),
    ) -> dict[str, Any]:
        """Who has judged how much, and how well they agree with themselves.

        ``domain`` narrows it to one domain: 视频剪辑和装修是两种活，合起来
        的进度会把「一个域还没开始」藏起来。
        """
        _require_admin(user)
        names = {u.user_id: (u.display_name or u.username)
                 for u in pauth_of().list_users()} if accounts_enabled() else {}
        rows = []
        for row in pstore_of().voter_stats(domain=domain or None, window=window):
            row = dict(row)
            row["name"] = names.get(row["voter_id"], row["voter_id"])
            rows.append(row)
        return {"voters": rows, "domain": domain, "window": window}

    return router


def panel_page(static_dir: Path, asset_version: str) -> HTMLResponse:
    html = (static_dir / "panel.html").read_text(encoding="utf-8")
    html = html.replace('href="styles.css"', f'href="styles.css?v={asset_version}"')
    html = html.replace('src="panel.js"', f'src="panel.js?v={asset_version}"')
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})
