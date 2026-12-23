"""生成 3D 装修、旅行规划、图片编辑和视频剪辑的 Harbor 题包。

    .venv/bin/python scripts/tasks/build_tasks.py --track photo_edit --source <题库 YAML> \\
        --assets <素材目录> --out <输出目录> [--image <镜像>] [--ids PE01 PE02 ...]

题库由调用方通过 --source 指定。带素材的题，素材要自己准备：放在
``<素材目录>/<题号>/<文件名>``，文件名、大小和 sha256 必须与外部题库登记的一致。
题包由网站同一套 runner.create_task 生成，prompt、
约束和验证器都和站上建题时一样；写在 ``<输出目录>/tasks/<题号>/``，评测时把这个目录
当题库传入。

各赛道的环境由外部提供。建题时可用 --image 指定，或在评测时配置 run.image。
2D 视频创作和电商另有脚本：build_animation_tasks.py、build_shopping_tasks.py。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from life_arena.webapp import runner  # noqa: E402
from life_arena.webapp.asset_store import StoredAsset  # noqa: E402
from life_arena.webapp.store import Store  # noqa: E402

TRACKS = ("interior_3d", "travel_planning", "photo_edit", "video_edit")


def load(track: str, source: Path) -> tuple[dict, dict[str, list[dict]]]:
    text = source.read_text("utf-8")
    travel_list = track == "travel_planning" and text.lstrip().startswith("[")
    if travel_list:
        # Standalone travel lists have no assets, even beside another bank's manifest.
        data = {"domain": "travel_planning", "tasks": [
            {"id": row["id"], "brief": row["instruction"]} for row in json.loads(text)
        ]}
    else:
        data = yaml.safe_load(text)
    domain = data.get("domain") if isinstance(data, dict) else None
    if domain != track:
        raise ValueError(f"--track {track} 要求 domain 为 {track}，实际为 {domain!r}")
    ids = [t["id"] for t in data["tasks"]]
    if len(set(ids)) != len(ids):
        raise ValueError("题号重复")
    return data, {} if travel_list else asset_lists(source, data)


def asset_lists(source: Path, data: dict) -> dict[str, list[dict]]:
    """Each task's registered assets. 3D keeps its long manifests in assets.jsonl."""
    registered = {t["id"]: t.get("assets", []) for t in data["tasks"]}
    manifest = source.with_name("assets.jsonl")
    if manifest.is_file():
        for line in manifest.read_text("utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                registered[row["id"]] = row["assets"]
    return registered


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_assets(task_id: str, registered: list[dict], assets_dir: Path | None) -> list[StoredAsset]:
    if not registered:
        return []
    if assets_dir is None:
        raise FileNotFoundError(f"{task_id} 带 {len(registered)} 个素材，要用 --assets 指定素材目录")
    found = []
    for item in registered:
        path = assets_dir / task_id / item["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"{task_id}: 缺素材 {path}")
        if path.stat().st_size != item["size"] or _sha256(path) != item["sha256"]:
            raise ValueError(f"{task_id}: {item['filename']} 和题库登记的大小或 sha256 不一致")
        found.append(StoredAsset(asset_id=item["sha256"], filename=item["filename"],
                                 sha256=item["sha256"], size=item["size"], blob_path=path))
    return found


def build(track: str, out: Path, *, assets_dir: Path | None = None, image: str | None = None,
          ids: list[str] | None = None, sandbox: str = "docker", source: Path | None = None) -> list[Path]:
    if source is None:
        raise ValueError("需要 --source 指向外部题库；本仓库不随包发布题目")
    if track not in TRACKS:
        raise ValueError(f"不认识的赛道 {track}；可选：{', '.join(TRACKS)}")
    data, registered = load(track, source)
    by_id = {t["id"]: t for t in data["tasks"]}
    ids = ids or list(by_id)
    if len(set(ids)) != len(ids):
        raise ValueError("题号重复")
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise KeyError(f"题库里没有这些题：{unknown}")
    if out.exists():
        raise FileExistsError(f"{out} 已存在，换一个输出目录")
    # Resolve every asset before writing anything, so a missing file fails fast.
    uploads = {i: resolve_assets(i, registered.get(i, []), assets_dir) for i in ids}

    store = Store(out)
    written = []
    for i in ids:
        nested = any("/" in a.filename for a in uploads[i])
        written.append(runner.create_task(
            store, task_id=i, domain_key=data["domain"], brief=by_id[i]["brief"],
            uploads=uploads[i], harness="claude-code", sandbox=sandbox, image=image,
            preserve_asset_paths=nested, allow_empty_assets=not uploads[i]))
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--track", required=True, choices=TRACKS, type=lambda key: key.removesuffix("_v2"))
    parser.add_argument("--source", type=Path, required=True, help="题库 YAML，旅行规划也接受含 id 和 instruction 的 JSON 数组")
    parser.add_argument("--out", type=Path, required=True, help="输出目录，题包在其下 tasks/<题号>/")
    parser.add_argument("--assets", type=Path, help="素材目录，按 <题号>/<文件名> 摆放")
    parser.add_argument("--image", help="外部沙箱镜像；也可在评测时设置 run.image")
    parser.add_argument("--sandbox", default="docker", help="沙箱后端，默认 docker")
    parser.add_argument("--ids", nargs="+", help="只生成这些题；默认全部")
    args = parser.parse_args(argv)
    written = build(args.track, args.out, assets_dir=args.assets, image=args.image,
                    ids=args.ids, sandbox=args.sandbox, source=args.source)
    print(f"{len(written)} 题写进 {args.out / 'tasks'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
