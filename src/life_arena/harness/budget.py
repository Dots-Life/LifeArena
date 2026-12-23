"""Budgets, shared verbatim by every model in a Model Track run.

Fairness in this arena is not "we gave everyone the same prompt" -- it is "we
gave everyone the same *stopping rules*". Every limit lives here so a run's
metadata can record one object and a reviewer can diff two trials to prove the
only difference was the model.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from life_arena.core.arena_budget import OUTPUT_TOKENS_PER_TURN


@dataclass(frozen=True)
class Budget:
    """Hard limits on one trial."""

    #: No cap. The arena states one stopping rule -- the wall clock -- and the
    #: installed harnesses (Claude Code, Codex) run without a turn limit, so a
    #: step ceiling here would apply to the reference agent alone. Long tasks
    #: are stopped by time, not by a count that only one harness can see.
    max_steps: int | None = None
    #: 40 minutes, derived by working backwards from the E2B Hobby cap of one
    #: hour for the *whole sandbox*, which expires without warning:
    #:
    #:     90s create + setup | 2700s [agent].timeout_sec | 420s verifier
    #:     | 60s collect  =  3270s of 3600s
    #:
    #: This value sits 5 minutes under harbor's own kill so the agent stops
    #: itself and writes a complete trajectory, instead of being killed and
    #: leaving one that ends mid-step.
    wall_clock_sec: float = 2400.0
    #: Per tool call, inside the sandbox. Rendering is the slow one.
    tool_timeout_sec: int = 600
    #: Per reply, not per trial. 4096 squeezed reasoning models -- on most
    #: providers the thinking tokens come out of this same allowance, so a long
    #: deliberation left no room for the command it was deliberating about, and
    #: the reply arrived truncated. Fixed for every entrant rather than derived
    #: from the models in the match: a cap that changes with the opponent makes
    #: two battles incomparable, and near a model's own ceiling it stops being a
    #: cap at all -- a repetition loop would burn the whole trial budget.
    max_output_tokens: int = OUTPUT_TOKENS_PER_TURN
    #: Images attached to a single observation.
    max_images_per_observation: int = 4
    #: Images attached across the whole trial.
    max_total_images: int = 40
    #: Native audio/video are disabled in the default track until every entrant
    #: route supports them. These budgets make the transport reproducible when
    #: a future fixed track enables it.
    max_total_audio: int = 6
    max_total_video: int = 4
    #: How many past observations keep their images before being replaced by a
    #: text placeholder. Images dominate context; without this the window fills
    #: with stale frames the model has already reasoned about.
    keep_recent_image_observations: int = 3
    #: Same idea for command output. Without it the conversation grows by
    #: roughly 2k tokens every step and never shrinks, so raising the step
    #: budget just moves the failure from "out of steps" to "out of context" --
    #: at 120 steps that is a quarter-million tokens, and most models here stop
    #: at 128k. Older outputs collapse to one line naming the command and its
    #: exit code, which is what a person scrolling back actually looks for.
    keep_recent_text_observations: int = 12

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BudgetTracker:
    budget: Budget
    steps: int = 0
    total_tokens: int = 0
    images_attached: int = 0
    audio_attached: int = 0
    video_attached: int = 0
    started_at: float = field(default_factory=time.monotonic)

    @property
    def elapsed_sec(self) -> float:
        return time.monotonic() - self.started_at

    @property
    def remaining_wall_clock_sec(self) -> float:
        return max(0.0, self.budget.wall_clock_sec - self.elapsed_sec)

    @property
    def remaining_images(self) -> int:
        return max(0, self.budget.max_total_images - self.images_attached)

    @property
    def remaining_audio(self) -> int:
        return max(0, self.budget.max_total_audio - self.audio_attached)

    @property
    def remaining_video(self) -> int:
        return max(0, self.budget.max_total_video - self.video_attached)

    def exhausted(self) -> str | None:
        """Return the stop reason if a step or wall-clock limit has been reached."""
        b = self.budget
        if b.max_steps is not None and self.steps >= b.max_steps:
            return f"step budget exhausted ({b.max_steps} steps)"
        if self.elapsed_sec >= b.wall_clock_sec:
            return f"wall-clock budget exhausted ({b.wall_clock_sec:.0f}s)"
        return None

    def record_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.total_tokens += prompt_tokens + completion_tokens

    def summary(self) -> dict:
        return {
            "steps": self.steps,
            "total_tokens": self.total_tokens,
            "images_attached": self.images_attached,
            "audio_attached": self.audio_attached,
            "video_attached": self.video_attached,
            "elapsed_sec": round(self.elapsed_sec, 1),
        }
