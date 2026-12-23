"""Locate trial records in the common layout and historical Harbor jobs."""

from pathlib import Path


def trial_directories(job_dir):
    job_dir = Path(job_dir)
    root = job_dir / "trials" if (job_dir / "trials").is_dir() else job_dir
    return [p for p in root.iterdir() if p.is_dir()] if root.is_dir() else []


def trial_files(job_dir, relative):
    for trial in selected_trials(job_dir):
        path = trial / relative
        if path.is_file():
            yield path


def has_execution_plan(job_dir):
    """Recognize the public launch contract, including controller startup."""
    import json
    from life_arena.core.config_io import read_mapping

    job_dir = Path(job_dir)
    manifest = job_dir / "run-manifest.json"
    if manifest.is_file():
        return "execution_plan" in json.loads(manifest.read_text())
    config = job_dir.parent / ".configs" / (job_dir.name + ".yaml")
    return config.is_file() and "trials" in read_mapping(config)


def selected_trials(job_dir):
    """Presentation uses exactly the successful/latest attempts selected by recovery."""
    import json

    job_dir = Path(job_dir)
    manifest = job_dir / "run-manifest.json"
    if manifest.is_file() and "execution_plan" in json.loads(manifest.read_text()):
        from life_arena.runtime.recovery import ledger

        return [
            Path(item["path"])
            for item in ledger(job_dir, strict=False)["items"]
            if item["path"]
        ]
    return trial_directories(job_dir)
