"""把 2D 视频创作题库物化成 Harbor 题包，供 life-arena 评测直接跑。

    .venv/bin/python scripts/tasks/build_animation_tasks.py --source <题库 YAML> \\
        --image <animation-2d 镜像，按 digest 固定> --out <输出目录> [--ids MV01 KT03 ...]

题库由调用方通过 --source 指定，模板在 tasks/_templates/animation/。
每道题写成 ``<out>/tasks/<id>/``，评测时把 ``<out>/tasks`` 当题库目录传入：

- instruction.md：题面 = prompt + 一行交付规格（尺寸、帧率、时长）。
- harness_prompt.j2：系统侧说明，``{{ instruction }}`` 处填入题面。
  歌曲 MV 题用 harness_prompt-mv.j2，允许自取歌曲音频并要求记录来源。
- task.toml：预算和沙箱规格；环境与验证器都用 --image 指定的镜像。
- tests/：只做技术检查（编码、尺寸、帧率、时长、可解码、有源工程和 README），
  作品好坏由人评。

调用方通过 --image 指定外部运行环境，仓库不提供平台镜像。
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
TEMPLATE = REPO / "tasks" / "_templates" / "animation"
MV = "歌曲MV"


def brief(task: dict) -> str:
    """题面，和人评站上展示的完全一致。"""
    d = task["delivery"]
    length = "时长由你选择的歌曲片段决定" if d["duration_seconds"] is None else f"{d['duration_seconds']}秒"
    return f"{task['prompt']}\n\n成片：{length}，{d['width']}×{d['height']}，{d['fps']}fps。"


def _check(task: dict) -> None:
    if task.get("assets"):
        raise ValueError(f"{task['id']}: 动画题只接受纯文字题，不带素材")
    if (task["category"] == MV) != (task["delivery"]["duration_seconds"] is None):
        raise ValueError(f"{task['id']}: 只有歌曲 MV 题可以不定时长")


def build(source: Path, out: Path, image: str, ids: list[str] | None = None) -> list[Path]:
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
    for i in ids:
        _check(by_id[i])

    toml_template = (TEMPLATE / "task.toml.in").read_text("utf-8")
    written = []
    for i in ids:
        task = by_id[i]
        task_dir = out / "tasks" / i
        (task_dir / "environment" / "assets").mkdir(parents=True)
        text = brief(task)
        prompt = TEMPLATE / ("harness_prompt-mv.j2" if task["category"] == MV else "harness_prompt.j2")

        (task_dir / "instruction.md").write_text(text + "\n", "utf-8")
        shutil.copyfile(prompt, task_dir / "harness_prompt.j2")
        values = {"name": f"animation-arena/{i.lower()}", "description": task["title"],
                  "category": task["category"], "image": image}
        config = toml_template
        for key, value in values.items():
            # JSON 字符串转义与 TOML 基本字符串兼容。模板里有 TOML 内联表的花括号，不能用 str.format。
            config = config.replace("{" + key + "}", json.dumps(value, ensure_ascii=False))
        (task_dir / "task.toml").write_text(config, "utf-8")
        (task_dir / "environment" / "Dockerfile").write_text(f"FROM {image}\n", "utf-8")

        tests = task_dir / "tests"
        shutil.copytree(TEMPLATE / "tests", tests)
        (tests / "Dockerfile").write_text(
            f"FROM {image}\nCOPY test.sh verify.py constraints.json /tests/\n", "utf-8")
        (tests / "constraints.json").write_text(json.dumps(
            {**task["delivery"], "required_artifacts": ["final.mp4", "project"]},
            ensure_ascii=False, indent=2), "utf-8")
        (task_dir / "arena_task.json").write_text(json.dumps(
            {"task_id": i, "domain": "animation", "track": "bash", "harness": "claude-code",
             "sandbox": "docker", "sandbox_image": image, "brief": text, "assets": []},
            ensure_ascii=False, indent=2), "utf-8")
        written.append(task_dir)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True,
                        help="题库 YAML（不随仓库发布）")
    parser.add_argument("--image", required=True, help="animation-2d 镜像，按 digest 固定")
    parser.add_argument("--out", type=Path, required=True, help="输出目录，题包在其下 tasks/<id>/")
    parser.add_argument("--ids", nargs="+", help="只生成这些题；默认全部")
    args = parser.parse_args(argv)
    written = build(args.source, args.out, args.image, args.ids)
    print(f"{len(written)} 题写进 {args.out / 'tasks'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
