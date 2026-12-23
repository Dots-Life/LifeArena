"""Worker capacity and scheduling for evaluation."""

from __future__ import annotations

from pydantic import Field, model_validator

from life_arena.core.model_profile import Settings


class SchedulerProfile(Settings):
    workers: int = Field(default=1, ge=1)
    trials_per_worker: int = Field(default=4, ge=1)
    concurrency: int | None = Field(default=None, ge=1)
    prepare_concurrency: int = Field(default=2, ge=1)
    archive_concurrency: int = Field(default=2, ge=1)
    export_concurrency: int = Field(default=2, ge=1)
    max_attempts: int = Field(default=5, ge=1)

    @model_validator(mode="after")
    def capacity(self):
        if (
            self.concurrency is not None
            and self.concurrency > self.workers * self.trials_per_worker
        ):
            raise ValueError("concurrency exceeds the configured worker capacity")
        return self

    def worker_slots(self, worker_id: int) -> int:
        total = self.concurrency or self.workers * self.trials_per_worker
        return max(
            0, min(self.trials_per_worker, total - worker_id * self.trials_per_worker)
        )
