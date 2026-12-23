"""Evaluation results: keep every trial's state and verifier scores, including zero."""

from __future__ import annotations

import os
from pathlib import Path

from life_arena.runtime.extensions import ExecutionExtension


class EvaluationResults(ExecutionExtension):
    """Evaluation keeps scores including zero; it does not publish training data."""

    regrades_on_resume = True

    def validate(self, plan, *, live):
        if not live:
            return
        for item in plan.trials:
            if policy := item.trial.agent.kwargs.get("model_policy"):
                reference = policy["profile"]["credential"]["env"]
                if not os.environ.get(reference):
                    raise ValueError(
                        f"credential reference is unavailable: {reference}"
                    )
            if route := item.trial.agent.kwargs.get("model_route"):
                if not (
                    route.get("endpoint")
                    or os.environ.get(route.get("endpoint_env", ""))
                ):
                    raise ValueError(
                        f"model endpoint reference is unavailable: {route.get('endpoint_env')}"
                    )
                if not (
                    route.get("placeholder")
                    or os.environ.get(route.get("credential_env", ""))
                ):
                    raise ValueError(
                        f"credential reference is unavailable: {route.get('credential_env')}"
                    )

    def after_trial(self, directory):
        import json

        directory = Path(directory)
        manifest = json.loads((directory / "execution-manifest.json").read_text())
        execution = json.loads((directory / "execution-result.json").read_text())
        native = (
            json.loads((directory / "result.json").read_text())
            if (directory / "result.json").is_file()
            else {}
        )
        row = {
            "trial_id": directory.name,
            "identity": manifest["identity"],
            "repeat_index": manifest["repeat_index"],
            "state": execution["state"],
            "scores": (native.get("verifier_result") or {}).get("rewards"),
            "exception_info": native.get("exception_info")
            or execution.get("exception_info"),
            "started_at": native.get("started_at"),
            "finished_at": native.get("finished_at") or execution.get("finished_at"),
            "trial_dir": str(directory),
            "capture": False,
        }
        return {
            "state": "passed" if execution["state"] == "completed" else "rejected",
            "evaluation": row,
        }

    def publish(self, runs, destination):
        import json
        import uuid

        from life_arena.runtime.execution import atomic_json

        chosen = {}
        for run in runs:
            for path in sorted(
                (Path(run) / "trials").glob("*/postprocess-result.json")
            ):
                record = json.loads(path.read_text())
                row = record.get("evaluation")
                if row is None:
                    continue
                key = json.dumps([row["identity"], row["repeat_index"]], sort_keys=True)
                prior = chosen.get(key)
                rank = lambda item: (
                    item["state"] == "completed",
                    item.get("finished_at") or "",
                    item["trial_id"],
                )
                if prior is None or rank(row) > rank(prior):
                    chosen[key] = row
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / "results.jsonl"
        pending = destination / ("." + uuid.uuid4().hex + ".partial")
        try:
            with pending.open("w") as output:
                for row in chosen.values():
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
        result = {
            "state": "published" if chosen else "empty",
            "result_count": len(chosen),
            "primary_output": str(path),
        }
        atomic_json(destination / "index.json", result)
        return result
