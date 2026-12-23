# Task Templates

These templates define the inputs, instructions and checks for the six tracks. Dots operates the sandboxes. The repository includes neither the images nor the files used to build them.

| Track | Template and track ID |
|---|---|
| 3D interiors | [`interior_3d`](_templates/interior_3d/) |
| Travel planning | [`travel_planning`](_templates/travel_planning/) |
| Photo editing | [`photo_edit`](_templates/photo_edit/) |
| Video editing | [`video_edit`](_templates/video_edit/) |
| 2D animation | [`animation`](_templates/animation/) |
| Shopping | [`shopping`](_templates/shopping/) |

The review panel includes all six tracks by default. Use the track ID as `--domain` when importing results. Video editing and 2D animation share a video player and have separate rankings.

## Bring your own task set

Public tasks are available on the [Life Arena website](https://lifearena.dots.ai/). This repository ships no questions or task inputs. Keep the task set outside the checkout and pass it to the builder with `--source`.

Each builder reads a YAML file with a top-level `tasks` list. Each item needs a unique `id`. The other fields depend on the track.

| Builder | Input fields and options |
|---|---|
| [3D interiors, Travel planning, Photo editing, Video editing](../scripts/tasks/build_tasks.py) | Use the same track ID for `--track` and the YAML `domain`. Each item supplies `brief` and optional `assets`. Supply `--image` or set `run.image` at evaluation time. |
| [2D animation](../scripts/tasks/build_animation_tasks.py) | Each item supplies `title`, `prompt`, `category`, and `delivery` with `width`, `height`, `fps`, and `duration_seconds`. The duration is null only for the music video category (`歌曲MV`). Supply `--image`. |
| [Shopping](../scripts/tasks/build_shopping_tasks.py) | Each item supplies `prompt`. See the [shopping tool definitions](_templates/shopping/tools.json) for the three read-only operations. |

For Travel planning, `--track travel_planning --source <file.json>` also accepts a JSON array with `id` and `instruction` per item. The builder uses each instruction as the brief, with no file inputs.

The task builders accept references to external images. Those images must provide the tools, files and verifier commands expected by the template. The reference alone does not supply the runtime.

For file inputs, place each file under `<assets directory>/<task ID>/<filename>`. Supply `filename`, `size` in bytes, and `sha256` for each entry in the task's `assets` list. An optional `assets.jsonl` beside the YAML file overrides the list for each ID it specifies. Each line contains an object with `id` and `assets`. The builder verifies file sizes and checksums before writing packages.

## What's in a task package

The shared builder uses the same `runner.create_task` function as the site.

- The **prompt** combines the track instructions and the task brief. The network policy describes which sites the agent can reach.
- The **constraints** capture checkable requirements such as aspect ratio.
- The **verifier** checks whether a submission is usable, for example whether the video plays. Judges assess its creative quality.

## Initial leaderboard settings

Every track used Claude Code 2.1.240, with WebSearch / WebFetch disabled (the shell retained network access; Travel planning had separate search tools). There was no turn limit, and neither briefs nor prompts stated a budget. All tracks shared the same execution budget of **6 hours per task, 32K max output tokens per turn, and 8 vCPUs / 64 GiB RAM**, at a reasoning effort of high. Platform failures (upstream 5xx, sandbox or archival failures) were retried automatically; runs the model itself failed to finish were not retried and were recorded as failures.
