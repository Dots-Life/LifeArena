# 2D 视频创作赛道模板

模型在沙箱里从零做一支二维动画短片，交付 `/output/final.mp4` 和可复现的源工程 `/output/project`。题目全是纯文字，不附素材。

| 文件 | 作用 |
|---|---|
| 题库 YAML | 由使用者自带，构建时用 `--source` 传入；本仓库不发布题目 |
| [`harness_prompt.j2`](harness_prompt.j2) | 系统侧说明：沙箱里有什么、能做什么、交付什么；`{{ instruction }}` 处填题面 |
| [`harness_prompt-mv.j2`](harness_prompt-mv.j2) | 歌曲 MV 题用：允许自取歌曲音频，要求记录来源 |
| [`task.toml.in`](task.toml.in) | 预算与沙箱规格（6 小时、8 CPU、64 GiB、公网） |
| [`tests/verify.py`](tests/verify.py) | 技术检查：编码、尺寸、帧率、时长、可解码、有源工程和 README；作品好坏由人评 |

Dots 维护的动画沙箱提供 Python、Node、Chromium、FFmpeg 和绘图工具。仓库保留任务模板与技术检查，镜像和构建材料不随仓库发布。

## 首期评测设置

所有模型使用相同的运行设置。

| 项 | 值 |
|---|---|
| Harness | Claude Code 2.1.240，禁用 WebSearch / WebFetch（shell 仍可联网） |
| 时间 | 每题 6 小时（21600 秒）；题面和 prompt 里不写预算 |
| 轮数 | 不设上限 |
| 单轮输出 | 32000 token |
| 沙箱 | 8 CPU、64 GiB；验证器离线，2 CPU、8 GiB |
| 重试 | 平台故障（如上游 5xx、归档失败）自动重试，最多 3 次；模型自己没做完不重跑 |

技术检查只决定成片能不能进人评：超时但成片和工程都合格的算交付，超时且不合格的算模型失败。

## 生成题包

```bash
.venv/bin/python scripts/tasks/build_animation_tasks.py --source <题库 YAML> --image <animation-2d 镜像 digest> --out <输出目录>
```

题包写在 `<输出目录>/tasks/<题号>/`，评测时把这个目录当题库传入。

## 人评与排名

导入评测结果时使用 `--domain animation`。人评面板默认提供「2D 视频创作」分组，与「视频剪辑」共用播放器，分别派票和排名。
