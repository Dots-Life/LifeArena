# interior_3d

室内设计任务在沙箱中使用 Blender。模型可通过 shell 操作工具，技术验证器检查交付物，作品质量由评委判断。

## 这里有什么

| 文件 | 作用 |
|---|---|
| `tools.py` | 动作空间：一个 shell，描述指向 Blender |
| `verify.py` | 检查渲染图、工程文件和 GLB 等交付物 |
| `constraints.py` | 从 brief 里抽出可机检的约束（分辨率、宽高比；**没有时长**） |
| `scene_dump.py` | 在 Blender 里跑，把 `.blend` 摘成 `scene.json` |

## 环境与产物

构建方式见[题包说明](../../../../tasks/README.md)。验证器读取渲染图和 `arena-scene-dump` 导出的 `scene.json`，无需重新打开项目文件。预览三维模型需要在产物中提供相应的 GLB 文件。
