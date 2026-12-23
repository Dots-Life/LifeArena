# Life Arena architecture

Dots operates [Life Arena](https://lifearena.dots.ai/). This repository shows how we run tasks, check submissions and turn blind reviews into rankings. On the website, you can inspect selected tasks, compare the finished work and read the judges’ reasons.

```text
Task and inputs → Isolated model runs → Finished work → Blind comparison → Track ranking
```

1. **Prepare the task.** Each [track template](../tasks/_templates/) defines the instructions, tools and expected files. Models tackling the same task receive the same brief and input assets.
2. **Run each model.** The [executor](../src/life_arena/runtime/execution.py) uses Harbor to give each run its own sandbox. The [agent adapter](../src/life_arena/harness/) handles model calls and tool use under the configured time and resource limits.
3. **Check the deliverable.** A verifier checks technical requirements, such as whether a video can be decoded. A playable video can still be poorly edited, so technical checks do not determine the preference ranking.
4. **Compare the work.** The [panel importer](../src/life_arena/evaluation/panel.py) groups results by task. Judges compare two submissions without seeing model names. [Human evaluation](evaluation.md) explains how their votes determine each track’s ranking.

## What models can use

Each track defines the tools available to the models. For example, the Shopping track gives models [three read-only tools](../tasks/_templates/shopping/tools.json) to search for products, inspect product details and compare prices. Dots runs the underlying service. This release includes the tool definitions and a [general evaluation configuration](../examples/run.yaml). The release excludes the service, its data and the benchmark task bank.

The 3D interiors and Video editing tracks provide shared assets. The [3D catalog](../library/3d/index.json) and [music catalog](../library/audio/index.json) document the assets available to models. Media files are stored separately.

## Execution environments

Dots maintains the sandbox images and their build files privately. The templates describe the tools, resource limits and deliverables for each track. Running a task requires a compatible environment supplied separately. The review panel can display imported results without a model sandbox.

## Install

To explore the framework locally, run `uv pip install -e '.[web]'` from the repository root in a Python 3.12 environment.
