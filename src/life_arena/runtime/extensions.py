"""Optional post-execution work; extensions cannot replace the execution loop."""

from __future__ import annotations

import importlib
import json
from pathlib import Path


class ExecutionExtension:
    #: Whether resume may regrade model-completed trials itself. By default,
    #: pending verifications require explicit recovery.
    regrades_on_resume = False

    def controls(self, plan):
        return None

    def prepare_attempt(self, plan):
        return plan

    def trial_created(self, plan, directory):
        pass

    def validate(self, plan, *, live):
        pass

    def run_metadata(self, plan):
        return {}

    def after_trial(self, directory):
        value = json.loads((Path(directory) / "execution-result.json").read_text())
        return {
            "state": "passed" if value["state"] == "completed" else "rejected",
            "reason": value.get("reason", "ok"),
        }

    def publish(self, runs, destination):
        return None


def load_extension(reference):
    if reference is None:
        return ExecutionExtension()
    module, symbol = reference.split(":", 1)
    extension = getattr(importlib.import_module(module), symbol)()
    if not isinstance(extension, ExecutionExtension):
        raise TypeError("run extensions must implement ExecutionExtension")
    return extension
