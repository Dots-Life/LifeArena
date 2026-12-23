"""Shared admission capacity; lowering it never interrupts active trials."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path


class ExecutionControl:
    def __init__(self, context, path, capacity):
        self.path = str(path)
        self.limit = context.Value("i", capacity)
        self.active = context.Value("i", 0)
        self.sequence = context.Value("q", 0)

    async def acquire(self):
        while True:
            with self.active.get_lock():
                if self.active.value < self.limit.value:
                    self.active.value += 1
                    return
            await asyncio.sleep(0.1)

    def release(self):
        with self.active.get_lock():
            self.active.value -= 1

    def endpoint(self, model):
        state = json.loads(Path(self.path).read_text())
        routes = state.get("routes", {}).get(model, [])
        if not routes:
            return None
        with self.sequence.get_lock():
            sequence = self.sequence.value
            self.sequence.value += 1
        return routes[sequence % len(routes)]
