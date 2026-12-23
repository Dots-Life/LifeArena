"""Bind external recoveries to their frozen source and original selection."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def manifest(directory):
    raw = (Path(directory) / "run-manifest.json").read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def selected_jobs(value, plan):
    valid = {(i, n) for i, task in enumerate(plan.trials) for n in range(task.repeats)}
    if "selected_jobs" not in value:
        return valid  # Legacy full-plan executions did not save this field.
    jobs = value["selected_jobs"]
    if not isinstance(jobs, list) or any(
        not isinstance(pair, (list, tuple)) or len(pair) != 2
        or any(type(part) is not int for part in pair) for pair in jobs
    ):
        raise ValueError("invalid frozen selected_jobs")
    result = {tuple(pair) for pair in jobs}
    if len(result) != len(jobs) or not result <= valid:
        raise ValueError("frozen selected_jobs must be unique original task/repeat pairs")
    return result


def link_path(source, destination):
    key = hashlib.sha256(str(Path(destination).resolve()).encode()).hexdigest()
    return Path(source) / "recovery-links" / (key + ".json")


def _check_relation(source, destination, child_plan, child_jobs):
    from .recovery import _behavior, plan_from_manifest
    value, digest = manifest(source)
    parent_plan = plan_from_manifest(value)
    if _behavior(parent_plan) != _behavior(child_plan):
        raise ValueError("external recovery changes frozen execution behavior")
    if not set(child_jobs) <= selected_jobs(value, parent_plan):
        raise ValueError("external recovery expands its source selected_jobs")
    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("a recovery cannot refer to itself")
    return digest


def _check_selection(path, source, source_digest, jobs):
    raw = Path(path).read_bytes()
    value = json.loads(raw)
    recorded_source = value.get("source_run") or (value.get("source_runs") or [None])[0]
    if (not recorded_source or Path(recorded_source).resolve() != Path(source).resolve()
        or value.get("source_manifest_sha256") != source_digest
        or value.get("jobs") != [list(pair) for pair in jobs]):
        raise ValueError("recovery selection does not match its frozen source and selected_jobs")
    return hashlib.sha256(raw).hexdigest()


def bind_source(plan, source):
    result = plan.model_copy(deep=True)
    result.metadata["recovery_source"] = {
        "source_run": str(Path(source).resolve()),
        "source_manifest_sha256": manifest(source)[1],
    }
    return result


def register(source, plan, jobs, selection_file, *, existing=False):
    """Call under recovery_lock after checking every source process has stopped.

    Existing runs additionally need their original selection file; only new
    association sidecars are written, never frozen manifests or model records.
    """
    from .execution import atomic_json
    from .recovery import plan_from_manifest
    source, destination = Path(source).resolve(), Path(plan.output_dir).resolve()
    jobs = [tuple(pair) for pair in jobs]
    if destination in recovery_ancestors(source):
        raise ValueError("cyclic recovery association")
    digest = _check_relation(source, destination, plan, jobs)
    selection_file = Path(selection_file).resolve()
    proof_sha = _check_selection(selection_file, source, digest, jobs)
    value = {
        "schema_version": 1, "source_manifest_sha256": digest,
        "output_dir": str(destination), "execution_plan_sha256": plan.sha256,
        "selected_jobs": [list(pair) for pair in jobs],
        "selection_file": str(selection_file), "selection_sha256": proof_sha,
    }
    path = link_path(source, destination)
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError("recovery destination is already registered with different evidence")
    if existing:
        child, child_sha = manifest(destination)
        frozen = plan_from_manifest(child)
        declared_parent = frozen.metadata.get("recovery_source")
        expected_parent = {"source_run": str(source), "source_manifest_sha256": digest}
        if declared_parent is not None and declared_parent != expected_parent:
            raise ValueError("existing recovery has a different frozen parent")
        if frozen.sha256 != plan.sha256 or selected_jobs(child, frozen) != set(jobs):
            raise ValueError("existing recovery differs from its selection and plan")
        parent_receipt = {
            "source_run": str(source), "source_manifest_sha256": digest,
            "run_manifest_sha256": child_sha,
        }
        parent_path = destination / "recovery-parent.json"
        if parent_path.exists() and json.loads(parent_path.read_text()) != parent_receipt:
            raise ValueError("existing recovery has a different parent association")
        atomic_json(parent_path, parent_receipt)
    else:
        expected_parent = {"source_run": str(source), "source_manifest_sha256": digest}
        if plan.metadata.get("recovery_source") != expected_parent:
            raise ValueError("new recovery plan is missing its frozen parent association")
    atomic_json(path, value)
    return path


def linked_run(source, path):
    """Validate the complete binding before making any child attempts visible."""
    from .recovery import plan_from_manifest
    value = json.loads(Path(path).read_text())
    destination = Path(value["output_dir"]).resolve()
    child, _ = manifest(destination)  # Missing/partial targets fail closed.
    plan = plan_from_manifest(child)
    jobs = selected_jobs(child, plan)
    digest = _check_relation(source, destination, plan, jobs)
    if (value.get("schema_version") != 1 or value.get("source_manifest_sha256") != digest
        or value.get("execution_plan_sha256") != plan.sha256
        or value.get("selected_jobs") != child.get("selected_jobs")
        or Path(path).resolve() != link_path(source, destination).resolve()):
        raise ValueError("external recovery registration no longer matches its frozen evidence")
    proof = _check_selection(value["selection_file"], source, digest, child["selected_jobs"])
    if proof != value.get("selection_sha256"):
        raise ValueError("external recovery selection evidence changed")
    return destination


def recovery_ancestors(directory):
    """Return the checked lineage, nearest first; cycles fail before mutation."""
    from .recovery import plan_from_manifest
    current, seen, lineage = Path(directory).resolve(), set(), []
    while current not in seen:
        seen.add(current)
        lineage.append(current)
        value, digest = manifest(current)
        receipt = value.get("execution_plan", {}).get("metadata", {}).get("recovery_source")
        sidecar = current / "recovery-parent.json"
        if receipt is None and sidecar.exists():
            receipt = json.loads(sidecar.read_text())
            if receipt.get("run_manifest_sha256") != digest:
                raise ValueError("recovery parent sidecar no longer matches its run manifest")
        if receipt is not None:
            parent = Path(receipt["source_run"]).resolve()
            if manifest(parent)[1] != receipt.get("source_manifest_sha256"):
                raise ValueError("recovery parent manifest changed")
            if linked_run(parent, link_path(parent, current)) != current:
                raise ValueError("recovery parent registration differs")
        elif current.parent.name == "recoveries" and (current.parent.parent / "run-manifest.json").is_file():
            parent = current.parent.parent.resolve()
            plan = plan_from_manifest(value)
            _check_relation(parent, current, plan, selected_jobs(value, plan))
        else:
            return lineage
        current = parent
    raise ValueError("cyclic recovery parent association")


def recovery_root(directory):
    """Find the common lock/scan root after checking every parent binding."""
    return recovery_ancestors(directory)[-1]
