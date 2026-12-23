"""将已完成的评测结果导入人评面板。

    .venv/bin/python scripts/panel/import_sweep.py --package <目录> --data <评审台数据目录>
    .venv/bin/python scripts/panel/import_sweep.py --package <目录> --data <...> --apply

评测结果不必手工打包：``life-arena panel import`` 从评测工作区选 trial、打包后调用这里。

不加 ``--apply`` 只打印会发生什么，什么都不动。

导入包结构::

    manifest.json               batch / author / notes / tasks[]
    tasks/<task_key>/brief.txt
    tasks/<task_key>/assets/*
    tasks/<task_key>/runs/<model>__<harness>/outcome.json
    tasks/<task_key>/runs/<model>__<harness>/trajectory.json
    tasks/<task_key>/runs/<model>__<harness>/output/{final.png,scene.glb,...}

视频剪辑加 ``--domain video_edit``，``output/`` 里放 ``final.mp4``。

只导入可以配对的结果。按主产物是否存在标记 done 或 failed，
保留原始 outcome。只拷贝评审需要的文件，不拷贝 scene.blend。
同一批次重复导入时，已入库的 run_id 会跳过。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from life_arena.runtime.defaults import default_backend
from life_arena.webapp import domains
from life_arena.webapp.asset_store import AssetStore, StoredAsset
from life_arena.webapp.panel import PanelStore
from life_arena.webapp.store import Store
from life_arena.webapp.task_inputs import save_task_inputs


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_id_for(batch: str, task_key: str, contestant: str) -> str:
    seed = f"{batch}/{task_key}/{contestant}"
    return hashlib.sha256(seed.encode()).hexdigest()[:12]


def ingest_file(store: AssetStore, path: Path, *, filename: str | None = None) -> StoredAsset:
    """按内容哈希保存本地素材，并记录原始文件名。"""
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    blob = store._blob_path(sha)
    blob.parent.mkdir(parents=True, exist_ok=True)
    reused = blob.exists()
    if not reused:
        blob.write_bytes(data)
        blob.chmod(0o444)
    asset_id = uuid.uuid4().hex
    receipt = {"asset_id": asset_id, "filename": filename if filename is not None else path.name,
               "sha256": sha, "size": len(data)}
    (store.receipts / f"{asset_id}.json").write_text(
        json.dumps(receipt, ensure_ascii=False), encoding="utf-8")
    return StoredAsset(**receipt, blob_path=blob, reused=reused)


def nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def place(source: Path, target: Path, *, link: bool) -> None:
    """拷一份；``link`` 时先试硬链接（同一文件系统上不占第二份空间），不行再拷。"""
    if link:
        try:
            os.link(source.resolve(), target)
            return
        except OSError:
            pass
    shutil.copy2(source, target)


def copy_artifacts(src: Path, dest: Path, spec: domains.DomainSpec, *,
                   link: bool = False) -> dict[str, object]:
    """Copy the domain's review files, keeping storage roles separate from names."""
    dest.mkdir(parents=True, exist_ok=True)
    fields: dict[str, object] = {}
    primary = domains.primary_artifact(spec, src).name
    names = {"artifact_path": primary}
    if spec.artifact.model3d:
        names["model3d_path"] = spec.artifact.model3d.filename
    if spec.import_project_state and spec.project_state_filename:
        names["project_state_path"] = spec.project_state_filename
    for field, name in names.items():
        source = src / name
        if not nonempty(source):
            continue
        target = dest / name
        if not target.exists():
            place(source, target, link=link)
        fields[field] = str(target)
    extra = []
    for source in domains.collect_extra_artifacts(spec, src):
        if not nonempty(source) or source.name == primary:
            continue
        target = dest / source.name
        if not target.exists():
            place(source, target, link=link)
        extra.append(str(target))
    fields["extra_artifacts_json"] = json.dumps(extra)
    return fields


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="评审台的数据目录")
    ap.add_argument("--domain", default="interior_3d", help="内置领域或 --data 中已登记的评审分组")
    ap.add_argument("--sandbox", default=default_backend())
    ap.add_argument("--link", action="store_true",
                    help="产物先试硬链接到包里的原件，跨文件系统时退回拷贝")
    ap.add_argument("--apply", action="store_true", help="真写；不加只打印")
    args = ap.parse_args(argv)
    registry = domains.load(args.data, include_legacy=True)
    if args.domain not in registry:
        ap.error(f"未知评审分组 {args.domain!r}；请先用 scripts/panel/panel_domains.py --data <同一目录> register 登记")
    spec = registry[args.domain]

    manifest = json.loads((args.package / "manifest.json").read_text("utf-8"))
    if manifest.get("domain", args.domain) != args.domain:
        raise ValueError(f"导入包属于 {manifest['domain']}，不能导入到 {args.domain}")
    batch = manifest["batch"]
    tasks = manifest["tasks"]

    usable = [t for t in tasks if len(t["runs_included"]) >= 2]
    thin = [t for t in tasks if len(t["runs_included"]) == 1]
    empty = [t for t in tasks if not t["runs_included"]]
    print(f"{batch}: manifest {len(tasks)} 题 / "
          f"能凑对子 {len(usable)} / 只有一条 run {len(thin)} / 空 {len(empty)}")

    db = args.data / "arena.sqlite3"
    panel = PanelStore.read_only(db) if db.is_file() else None
    existing = {t.task_id: t for t in panel.tasks(include_retired=True)} if panel else {}
    native_assets = spec.preserve_asset_paths
    source_domain = spec.task_template
    task_assets = {}
    for task in usable:
        key = task["task_key"]
        prior = existing.get(key)
        if prior is not None and prior.domain != args.domain:
            raise ValueError(f"题号 {prior.task_id} 已属于 {prior.domain}，不能导入到 {args.domain}")
        if prior is None:
            asset_dir = args.package / "tasks" / key / "assets"
            if not spec.asset_kinds and not asset_dir.exists():
                task_assets[key] = []
                continue
            if not asset_dir.is_dir():
                raise FileNotFoundError(f"题目附件目录不存在：{asset_dir}")
            paths = sorted(asset_dir.rglob("*") if native_assets else asset_dir.iterdir())
            if native_assets:
                for path in paths:
                    if path.is_symlink() and not path.exists():
                        raise FileNotFoundError(f"题目附件链接失效：{path}")
                    if path.is_symlink() and path.is_dir():
                        raise ValueError(f"题目附件不接受目录链接：{path}")
            task_assets[key] = [p for p in paths if p.is_file()]
    existing_runs = {(r.task_id, r.model, r.harness): r.run_id
                     for r in panel.runs()} if panel else {}
    if args.apply:
        store = Store(args.data)
        panel = PanelStore(store.db_path)
        assets = AssetStore(args.data)

    added_tasks = added_runs = skipped = 0
    for task in usable:
        task_key = task["task_key"]
        src = args.package / "tasks" / task_key
        brief = (src / "brief.txt").read_text("utf-8").strip()
        if task_key in existing:
            print(f"  = {task_key} 已在，跳过建题")
        elif args.apply:
            asset_dir = src / "assets"
            uploads = [ingest_file(assets, p, filename=p.relative_to(asset_dir).as_posix())
                       for p in task_assets[task_key]]
            task_dir = store.tasks_dir / task_key
            task_dir.mkdir(parents=True, exist_ok=False)
            try:
                inputs = save_task_inputs(
                    task_dir, spec=spec, brief=brief, uploads=uploads,
                    preserve_asset_paths=native_assets,
                    allow_empty_assets=native_assets or not spec.asset_kinds)
                (task_dir / "arena_task.json").write_text(json.dumps(
                    {**inputs, "task_id": task_key, "track": "bash", "sandbox": args.sandbox},
                    ensure_ascii=False, indent=2), encoding="utf-8")
                panel.add_task(task_id=task_key, domain=args.domain, track="bash",
                               sandbox=args.sandbox, brief=brief,
                               meta={"imported_from": batch, "source_domain": source_domain,
                                     "nested_assets": any("/" in a.filename for a in uploads),
                                     "import_only": True, "author": manifest.get("author", ""),
                                     "notes": manifest.get("notes", "")})
            except Exception:
                # mkdir above refuses existing data; only this unregistered task is ours.
                shutil.rmtree(task_dir)
                raise
            added_tasks += 1
        else:
            added_tasks += 1

        for contestant in task["runs_included"]:
            model, _, harness = contestant.rpartition("__")
            rid = existing_runs.get((task_key, model, harness))
            if rid is None:
                rid = run_id_for(batch, task_key, contestant)
            if panel is not None and panel.run(rid) is not None:
                skipped += 1
                continue
            rd = src / "runs" / contestant.replace("/", "_")
            outcome = json.loads((rd / "outcome.json").read_text("utf-8"))
            out = rd / "output"
            if not args.apply:
                added_runs += 1
                continue
            fields = copy_artifacts(out, args.data / "imported" / batch
                                    / task_key / contestant.replace("/", "_"), spec, link=args.link)
            traj = rd / "trajectory.json"
            panel.insert_imported_run(
                run_id=rid, task_id=task_key, model=model, harness=harness,
                sandbox=args.sandbox,
                # 不变量：有产物才是 done。见模块文档。
                status="done" if fields.get("artifact_path") else "failed",
                outcome=outcome.get("outcome"),
                detail=outcome.get("detail", ""),
                stats=outcome.get("stats") or {},
                # 包里的轨迹可能是链接；记原件，包删了也能看。
                trajectory_path=str(traj.resolve()) if traj.exists() else None,
                created_at=now(), **fields)
            added_runs += 1

    verb = "导入" if args.apply else "将导入"
    print(f"{verb}：题 {added_tasks}，run {added_runs}；已存在跳过 {skipped}")
    if not args.apply:
        print("（只看模式，加 --apply 才真写）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
