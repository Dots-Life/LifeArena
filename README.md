<p align="center">
  <img src="docs/figures/gallery/hero.jpg" width="100%" alt="Life Arena">
</p>

<h1 align="center">Life Arena</h1>

<p align="center">
  <b>A Human-Preference Evaluation Platform for AI Agents in Everyday Life</b>
</p>

<p align="center">
  <a href="https://lifearena.dots.ai/">Website</a> ·
  <a href="#initial-leaderboard">Leaderboard</a>
</p>

## Introduction

Everyday life involves a wide range of subjective, consumer-facing creative and planning tasks, such as interior design, photo editing, video creation, and travel planning. These tasks rarely have a single objectively correct answer, and predefined rubrics or principles cannot fully capture individual preferences for what constitutes a good result.

**Life Arena** is an open platform for evaluating AI agents on subjective, long-horizon tasks in everyday life. Human judges compare pairs of final artifacts without knowing which model produced each one. We fit a Bradley-Terry model to these preferences to derive Elo rankings. The initial evaluation covered 336 tasks across six tracks and 12 models.

Across all evaluation rounds, 86 judges completed **approximately 129,000 blind reviews**. We used **21,593 votes** from those reviews to calculate the initial leaderboard.

### Key Features

**Real-world Life Tasks**

Agents tackle open-ended tasks across six tracks — 3D interiors, Travel planning, Photo editing, Video editing, 2D animation, and Shopping.

**Human Preference-based Ranking**

Collects anonymous pairwise comparisons of model-generated artifacts from diverse human judges, deriving Elo rankings through Bradley-Terry modeling.

**Initial Leaderboard**

Establishes an initial leaderboard through predefined evaluation tasks, standardized execution environments, and organized human evaluations.

**Open Evaluation & Transparency**

The repository provides the evaluation framework, task templates, and blind-review panel. The [Life Arena website](https://lifearena.dots.ai/) publishes selected tasks, model outputs, and reviewer comments.

**Continuously Evolving Platform**

Supports future evaluations of new models on a fixed task set. We also plan to collect user-submitted tasks and anonymous community votes.

## Initial Leaderboard

The [initial leaderboard](https://lifearena.dots.ai/#leaderboard) ranks entries separately for each track. The vote count above each ranking shows how many comparisons contributed to that track’s scores.

<p align="center">
  <img src="docs/figures/track-rankings-2x3-en.png" width="100%" alt="Per-track rankings">
</p>

_Elo scores are fitted separately for each track and are not directly comparable across tracks._

### Evaluation Tasks & Taxonomy

To balance task diversity and domain-specific coverage, each track is organized around a dedicated task taxonomy. The table shows how the 336 tasks and 21,593 leaderboard votes are distributed across the six tracks. Task prompts are based on real-world user requests and include the input assets required for execution.

<table width="100%">
<tr><th width="18%">Track</th><th width="8%">Tasks</th><th width="12%">Votes</th><th width="62%">Task Categories</th></tr>
<tr><td width="18%">3D interiors</td><td width="8%">67</td><td width="12%">4,534</td><td width="62%">Floor-plan-based design, photo-based redesign, free-form 3D creation, multi-view reconstruction, Blender scene editing and asset composition</td></tr>
<tr><td width="18%">Travel planning</td><td width="8%">50</td><td width="12%">2,833</td><td width="62%">Destination-specific itineraries, destination comparison, and itinerary revision under budget or unexpected constraints</td></tr>
<tr><td width="18%">Photo editing</td><td width="8%">60</td><td width="12%">3,586</td><td width="62%">Color correction, object removal, composition adjustment, image restoration, text decoration, and multi-image editing</td></tr>
<tr><td width="18%">Video editing</td><td width="8%">42</td><td width="12%">3,332</td><td width="62%">Vlog editing, pacing and speed transitions, subtitles, multi-source editing, music and sound effects</td></tr>
<tr><td width="18%">2D animation</td><td width="8%">57</td><td width="12%">3,523</td><td width="62%">Character stories, music videos, motion graphics, educational explainers, product promotion, and looping animations</td></tr>
<tr><td width="18%">Shopping</td><td width="8%">60</td><td width="12%">3,785</td><td width="62%">Product verification, dimensional compatibility, accessory selection, maintenance costs, channel risks, and multi-constraint trade-offs</td></tr>
<tr><td width="18%"><b>Total</b></td><td width="8%"><b>336</b></td><td width="12%"><b>21,593</b></td><td width="62%"></td></tr>
</table>

### Evaluated Models

The 12 models on the initial leaderboard are Claude Opus 5.5, DeepSeek V4.1 Flash (1017), Gemini 4 Argon, Gemini 4 Carbon, Gemini 4 Neon, GLM 5.3 Flash, GPT-6 Astra, HY4, Kimi K3.1 Pro, MiniMax M4, Qwen 3.8 Flash Next, and Qwen 3.8 Max. The Video editing track also includes human editors for comparison.

### Runtime Environment & Configuration

We used Claude Code 2.1.240 as the agent framework for all models. The framework's default reasoning level was set to high. We disabled the built-in WebSearch and WebFetch tools but kept native file operations and command-line tools enabled. A local LiteLLM adapter connected non-Claude models by translating API protocols without changing prompts or tool definitions.

Each track used a dedicated container image with unrestricted outbound network access. All tracks shared the same execution budget of **6 hours per task, 32K max output tokens per turn, and 8 vCPUs / 64 GiB RAM**. Infrastructure failures and HTTP 5xx errors from the model gateway triggered automatic retries. We did not retry model-side timeouts and retained any available artifacts for evaluation.

#### Cross-Harness Comparison

<p align="center">
  <img src="docs/figures/cross-harness.png" width="100%" alt="Cross-harness comparison between Claude Code and Codex">
</p>

To assess the impact of agent scaffolds on evaluation results, we conducted a supplementary comparison between Claude Code and Codex. Model-level peer win rates across the two scaffolds show a strong correlation (r = 0.82), indicating broadly consistent relative model performance. However, in same-model blind comparisons, Claude Code outputs achieved an overall win rate of 61.3%, compared with 38.7% for Codex. Based on its stronger artifact quality in this comparison, Claude Code was selected as the standardized harness for the final leaderboard evaluation.

### Human Judges

A total of **86 human judges** participated in the initial evaluation, including 60+ domain experts and experienced creators, as well as 10+ randomly recruited general users. This composition combines domain-specific expertise with broader consumer perspectives.

Three mechanisms were used to monitor evaluation quality:

- **Blind assignment and position randomization:** Model identities were hidden during evaluation. Pairings and left-right presentation orders were generated in advance using a fixed random seed.

- **Consistency checks:** Repeated evaluations were inserted after intervals of at least 15 minutes and 15 other matchups, with approximately half of the repeated pairs presented in reversed order. The observed repeat-vote agreement rate was **84.0%** (85.2% among decisive votes).

- **Mandatory review comments:** Judges were required to provide a reason for each vote. Model identities were revealed only after submission, and the median comment length was 26 Chinese characters.

Across independent reviews of the same model pairs, inter-rater agreement reached **62.9%** on decisive votes, exceeding the 55.9% expected from overall model preferences alone. The proportion of decisive votes favoring the left-hand artifact was 50.9%, indicating little left-right position bias.

During each evaluation, judges are presented with the original task and two model-generated artifacts side by side, with model identities hidden. They can inspect the artifacts, submit a preference, and provide written feedback before model identities are revealed.

### Scoring Methodology

Each track is evaluated independently using a Bradley-Terry (BT) model fitted to pairwise voting results, with scores mapped to an Elo scale based on 1500 points. A 100-point Elo difference corresponds to approximately 64% expected pairwise score (win = 1, draw = 0.5, loss = 0). One virtual win and one virtual loss are added per model as mild regularization. Per-track 95% confidence intervals are estimated using the fitted Fisher information matrix.

### Open-source Release

Dots operates Life Arena. This repository contains the evaluation framework, [task templates](tasks/README.md), technical checks, and [blind-review panel](docs/evaluation.md). See [the architecture overview](docs/architecture.md) for how these components work together.

The release excludes Dots’ sandbox images, image build files, private services, and benchmark data. Visit [Life Arena](https://lifearena.dots.ai/) for selected tasks, submissions, and reviews.

## Citation

If you use Life Arena in your research, please cite:

```bibtex
@misc{lifearena2026,
  title  = {Life Arena: A Human-Preference Evaluation Platform for AI Agents in Everyday Life},
  author = {Dots Studio},
  year   = {2026}
}
```

## Licensing

The [Apache License 2.0](LICENSE) covers the Life Arena framework. Third-party files and brand assets have separate terms. The table below describes the scope of each license. No license is granted here for unlisted paths.

| Path | Contents | License |
|---|---|---|
| `src/`, `scripts/`, `examples/`, `tests/` | Original framework code, task builders, example configurations and tests | Apache License 2.0. The viewer dependencies and brand assets under `src/` are excluded. |
| `tasks/_templates/` | Framework code in the six track templates | Apache License 2.0 |
| `library/audio/`, `library/3d/` | Indexes of third-party 3D, HDRI and audio assets | Indexes: Apache License 2.0. The assets themselves keep their own licenses — see [library/audio/NOTICE](library/audio/NOTICE) and [library/3d/NOTICE](library/3d/NOTICE). |
| `docs/`, `src/life_arena/webapp/static/brand/` | Documentation, figures and brand assets | © Dots Studio. Figures may be reused under CC BY 4.0. Logos and wordmarks are excluded from the licenses granted here. Model vendor marks shown in the figures belong to their respective owners. |

For task inputs and model outputs distributed through the Life Arena site, refer to the terms accompanying each release. Third-party assets retain their original licenses.

### Third-party files included in this repository

| Component | Location and license |
|---|---|
| Three.js r170 | [3D viewer](src/life_arena/webapp/static/vendor/THIRD_PARTY_NOTICES.md) · [MIT](src/life_arena/webapp/static/vendor/three.LICENSE.txt) |
| Draco 1.5.6 | [glTF decoders](src/life_arena/webapp/static/vendor/draco/) · [Apache License 2.0](src/life_arena/webapp/static/vendor/draco/LICENSE.txt) · [Authors](src/life_arena/webapp/static/vendor/draco/AUTHORS) |

### External dependencies

The following tools are external dependencies. Their licenses apply to the versions used.

| Component | License | How this project uses it |
|---|---|---|
| Harbor | Apache License 2.0 | Sandbox execution and evaluation logs |
| LiteLLM | MIT License | Local adapter translating API protocols for non-Claude models. `litellm/enterprise/` is under a separate commercial license; this project does not use it. |
| Blender | GNU General Public License v2.0 or later | Invoked as a separate process through the Blender command line; its code is neither linked nor modified |
| FFmpeg | [Depends on the build](https://ffmpeg.org/legal.html) · LGPL v2.1 or later, or GPL for builds with GPL components | Invoked as a separate process through the FFmpeg command line; its libraries are not linked |
| Docker Engine | Apache License 2.0 | Runs the track container images |
| Claude Code | Proprietary | Not distributed with this repository; users install it themselves |

## Acknowledgements

We sincerely thank the **86 human judges** who participated in the initial Life Arena evaluation for their time, careful assessments, and valuable feedback.

We also acknowledge the creators and contributors whose work made the evaluation tasks and runtime environments possible, including contributors to Wikimedia Commons, PeerTube, Internet Archive, and Flickr, as well as Poly Haven and Kevin MacLeod for their open assets.

Sandbox execution and evaluation logging use [Harbor](https://github.com/harbor-framework/harbor).
