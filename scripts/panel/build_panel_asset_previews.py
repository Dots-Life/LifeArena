"""把评审台题目素材里的 .blend 转成 glb 预览，评委在页面里用 3D 查看器看。

浏览器读不了 .blend，评委只能下载、再找 Blender 打开。导入题目之后跑一遍本脚本，
预览写到 ``<数据目录>/asset_previews/<task_id>/<素材相对路径>.glb``，不改题目目录；
网站按这个位置判断哪些 .blend 有预览，不用重启。

    .venv/bin/python scripts/panel/build_panel_asset_previews.py --data <评审台数据目录> --blender <blender 可执行文件>

已有且比源文件新的预览跳过，``--force`` 全部重转。Blender 用与出题镜像相同的大版本
（首期 3D 装修使用 Blender 4.5），旧版本读不了新版本存的文件。任何一个文件转失败，结尾列出并以
非零退出码结束，已转成的保留。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

EXPORT = """
import bpy, sys
out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_apply=True, export_lights=True)
"""


def blend_files(tasks_dir: Path):
    for assets in sorted(tasks_dir.glob("*/environment/assets")):
        task_id = assets.parents[1].name
        for path in sorted(assets.rglob("*.blend")):
            rel = path.relative_to(assets)
            if path.is_file() and not any(p.startswith(".") for p in rel.parts):
                yield task_id, rel.as_posix(), path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="评审台数据目录（ARENA_DATA）")
    parser.add_argument("--blender", type=Path, required=True, help="blender 可执行文件")
    parser.add_argument("--force", action="store_true", help="已有预览也重转")
    args = parser.parse_args()

    tasks_dir = args.data / "tasks"
    if not tasks_dir.is_dir():
        raise SystemExit(f"没有题目目录：{tasks_dir}")
    done = skipped = 0
    failed: list[tuple[str, str]] = []
    for task_id, rel, src in blend_files(tasks_dir):
        out = args.data / "asset_previews" / task_id / f"{rel}.glb"
        if not args.force and out.is_file() and out.stat().st_mtime >= src.stat().st_mtime:
            skipped += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part.glb")
        proc = subprocess.run(
            [str(args.blender), "-b", "--factory-startup", str(src),
             "--python-expr", EXPORT, "--", str(tmp)],
            capture_output=True, text=True,
        )
        if proc.returncode != 0 or not tmp.is_file():
            tmp.unlink(missing_ok=True)
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            failed.append((f"{task_id}/{rel}", " | ".join(tail)))
            print(f"失败 {task_id}/{rel}：{' | '.join(tail)}", file=sys.stderr)
            continue
        tmp.replace(out)
        done += 1
        print(f"转好 {task_id}/{rel} → {out.stat().st_size // 1024} KB")
    print(f"共转 {done} 个，跳过已有 {skipped} 个，失败 {len(failed)} 个")
    for name, why in failed:
        print(f"  失败：{name}  {why}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
