"""登记或列出只接收成品导入的评审分组，不操作题目、运行或派票。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from life_arena.webapp import domains  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="与网站 ARENA_DATA 相同的数据目录")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="列出内置类型与已登记分组（JSON）")
    add = commands.add_parser("register", help="新增分组；不能覆盖、改名或删除已有分组")
    add.add_argument("key", help="新分组的唯一标识")
    add.add_argument("--label", required=True, help="页面显示名")
    add.add_argument("--source-domain", required=True, help="复用的基础类型，如 interior_3d")
    args = parser.parse_args(argv)

    if args.command == "register":
        spec = domains.register(args.data, key=args.key, label=args.label,
                                source_domain=args.source_domain)
        print(f"已登记 {spec.key}（{spec.label}）；重启网站后生效。未导入、未派票。")
    else:
        print(json.dumps([
            {"key": spec.key, "label": spec.label, "source_domain": spec.task_template,
             "available": spec.available}
            for spec in domains.load(args.data).values()
        ], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
