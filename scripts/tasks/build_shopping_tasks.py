"""从外部 YAML 生成电商题包和题号清单。购物工具接口见 tasks/_templates/shopping/tools.json。"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
TEMPLATE = REPO / "tasks" / "_templates" / "shopping"


def build(source: Path, out: Path, ids: list[str] | None = None) -> list[Path]:
    data = yaml.safe_load(source.read_text("utf-8"))
    by_id = {}
    for task in data["tasks"]:
        task_id = task["id"]
        if task_id in by_id:
            raise ValueError(f"题号重复：{task_id}")
        by_id[task_id] = task
    ids = ids or list(by_id)
    if len(set(ids)) != len(ids):
        raise ValueError("题号重复")
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise KeyError(f"题库里没有这些题：{unknown}")
    if out.exists():
        raise FileExistsError(f"{out} 已存在，换一个输出目录")

    written = []
    for i in ids:
        task_dir = out / "agent" / "input" / i
        (task_dir / "tests").mkdir(parents=True)
        brief = by_id[i]["prompt"]
        (task_dir / "instruction.md").write_text(brief, "utf-8")
        for name in ("harness_prompt.j2", "task.toml", "tests/test.sh", "tests/constraints.json"):
            shutil.copyfile(TEMPLATE / name, task_dir / name)
        (task_dir / "arena_task.json").write_text(json.dumps(
            {"task_id": i, "domain": "shopping", "track": "bash", "brief": brief, "assets": []},
            ensure_ascii=False, indent=2), "utf-8")
        written.append(task_dir)

    (out / "agent" / "import-manifest.json").write_text(json.dumps(
        {"kind": "life-traj-native-task-library", "state": "complete", "task_ids": ids},
        indent=2), "utf-8")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True,
                        help="题库 YAML（不随仓库发布）")
    parser.add_argument("--out", type=Path, required=True, help="输出目录")
    parser.add_argument("--ids", nargs="+", help="只生成这些题；默认全部")
    args = parser.parse_args(argv)
    written = build(args.source, args.out, args.ids)
    print(f"{len(written)} 题写进 {args.out / 'agent' / 'input'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
