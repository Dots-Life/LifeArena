"""Did a finished trial deliver what its brief asked for?

This is the ``judge`` that ``life_arena.runtime.trial_outcome.classify`` takes:
it separates ``success`` from ``fail-model`` once a trial has a verifier
result. The published leaderboards were scored with these exact rules, so a
local run that is put on the panel is classified the same way.

The verifier's score is the wrong question here. These tasks have no ground
truth and their constraints are nearly always satisfiable; what separates a
delivery from a non-delivery is cruder and more reliable: did the run stop for
a normal reason, and did it leave a whole artifact behind?

Which files count as the artifact is **not** decided here. It is asked of
``life_arena.webapp.domains``, the same source the panel and the verifier read,
so a domain that changes its deliverable changes this check with it.

The verifier's verdict is read too, where it exists, but only as a veto: it
grades the copy inside the sandbox and cannot see a download that stopped early
and left truncated bytes on the final path.

The one thing that verdict may overrule is the clean-stop rule. An agent that
completes the task and then loses its very last model call leaves a truncated
*process*, not a truncated delivery; a verifier that ran and scored every
component is proof the work was done, because Harbor only grades after the
agent phase returns and the deliverables are collected.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

#: The only outcome that means the agent stopped because it was done.
#: ``infra_failed`` (timeouts, provider 4xx/429) and ``budget_exhausted``
#: both leave a truncated trajectory: the tail is missing, so the final
#: assistant turns teach the model to stop mid-task.
NORMAL_OUTCOME = "model_finished"


@dataclass(frozen=True)
class Verdict:
    keep: bool
    reason: str
    artifacts: tuple[str, ...] = ()


def _stopped_cleanly(run_dir: Path) -> tuple[bool, str]:
    """Did the agent reach the end of its own accord?

    Two harness families write two different records. Arena's own reference
    agent writes ``agent/outcome.json``; the installed agents --
    Claude Code and Codex, driven through harbor -- never write that file, and
    their record is ``exception_info`` in the trial's ``result.json``. Reading
    only the first rejects every run these harnesses produce, including the
    ones that finished and delivered.

    The distinction ``exception_info`` draws is the one that matters here: an
    agent stopped by a rate limit or a dropped connection leaves a trajectory
    whose tail is missing, and a run can hold a finished artifact and still
    have been cut off after producing it.
    """
    result = run_dir / "result.json"
    try:
        data = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    else:
        info = data.get("exception_info")
        if not info:
            return True, ""
        return False, str(info.get("exception_type") or "unknown exception")

    legacy = run_dir / "agent" / "outcome.json"
    try:
        data = json.loads(legacy.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, "neither result.json nor outcome.json is readable"
    outcome = data.get("outcome") or "?"
    if outcome == NORMAL_OUTCOME:
        return True, ""
    return False, f"{outcome} ({(data.get('stop_reason') or '')[:80]})"


def _output_dir(run_dir: Path) -> Path:
    return run_dir / "artifacts" / "output"


#: Boxes an MP4 must have arrived with. ``moov`` is the index; encoders that
#: do not write faststart put it last, so a transfer cut short produces a file
#: of plausible size with no ``moov`` at all -- the exact thing ffprobe means
#: by "moov atom not found".
_MP4_INDEX = b"moov"


def mp4_is_complete(path: Path) -> bool:
    """Did the whole MP4 arrive?

    Read rather than decoded: walking the top-level boxes answers the question
    at a few seeks, while ffprobe would be a subprocess per file and this runs
    over every trial in a workspace.

    Two ways a file fails. It can end before its index -- 117 of 2869
    deliverables in our runs did, every one of them a download that stopped
    early without raising, so the truncated bytes landed on the final path and
    passed every "does the file exist" check we had, including this gate's
    previous version. Or a box can claim more bytes than the file holds, which
    is the same accident caught one layer down when the encoder did write the
    index first.
    """
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            offset = 0
            seen_index = False
            while offset < size:
                header = handle.read(8)
                if len(header) < 8:
                    return False        # a box header split by the cut
                box = int.from_bytes(header[:4], "big")
                kind = header[4:8]
                if box == 1:            # 64-bit length, in the 8 bytes after
                    extended = handle.read(8)
                    if len(extended) < 8:
                        return False
                    box = int.from_bytes(extended, "big")
                elif box == 0:          # "to end of file" -- nothing follows
                    box = size - offset
                if box < 8 or offset + box > size:
                    return False        # claims more than the file holds
                if kind == _MP4_INDEX:
                    seen_index = True
                offset += box
                handle.seek(offset)
            return seen_index
    except OSError:
        return False


def _video_edit_ok(out: Path) -> tuple[bool, tuple[str, ...]]:
    final = out / "final.mp4"
    if not (final.exists() and final.stat().st_size > 0):
        return False, ()
    if not mp4_is_complete(final):
        return False, ()
    return True, (str(final.relative_to(out)),)


#: A glb's container signature, and the floor under which arena's own verifier
#: calls the export broken rather than small. Same constants as
#: ``life_arena.domains.interior_3d.verify`` -- duplicated because they
#: describe the bytes, which this module has to read for itself; the *file
#: list* is what must not be duplicated, and is not.
_GLB_MAGIC = b"glTF"
_GLB_FLOOR_BYTES = 100 * 1024


def _glb_arrived(path: Path, ceiling: int) -> bool:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            magic = handle.read(len(_GLB_MAGIC))
    except OSError:
        return False
    if magic != _GLB_MAGIC or size < _GLB_FLOOR_BYTES:
        return False
    return not (ceiling and size > ceiling)


def _arrived(path: Path, ceiling: int = 0) -> bool:
    """Is this deliverable whole, as it sits on *our* disk?

    A download can stop early after the verifier has graded the sandbox copy.

    Formats are checked where a cut is invisible otherwise -- an mp4 missing
    its index, a glb missing its signature. Anything else is judged on being
    non-empty, which is all a PNG's failure mode needs.
    """
    if not path.is_file() or path.stat().st_size == 0:
        return False
    suffix = path.suffix.lower()
    if suffix == ".mp4":
        return mp4_is_complete(path)
    if suffix == ".glb":
        return _glb_arrived(path, ceiling)
    return True


#: The editable project a domain's brief asks the entrant to save beside the
#: deliverable -- Blender's .blend for interiors. Arena's DomainSpec names the
#: serialized *summary* (scene.json) but not this, so it is the one file this
#: module still has to name; ``project_state_filename`` is read for the
#: summary and stays the spec's business.
_PROJECT_FILE = {"interior_3d": "scene.blend"}


def _project_file(spec) -> str:
    return _PROJECT_FILE.get(spec.key, "")


def _spec(domain: str):
    """Arena's delivery spec for a domain, or None if it has none.

    Imported inside the function for the reason arena's own domain registry
    gives: this module is also read by the viewer and by salvage passes, and
    pulling in the webapp at import time is cost none of them need.
    """
    from life_arena.webapp.domains import get
    try:
        return get(domain)
    except KeyError:
        return None


def _verifier_vetoed(run_dir: Path) -> str:
    """What arena's own grader said, when it ran.

    A veto, never the whole answer: these scores describe the copy inside the
    sandbox and say nothing about whether the bytes survived the trip here. An
    absent or unreadable reward.json is not a rejection -- plenty of runs worth
    keeping never had a verifier stage at all.
    """
    try:
        rewards = json.loads(
            (run_dir / "verifier" / "reward.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return ""
    if not isinstance(rewards, dict):
        return ""
    for key in ("export_success", "glb_valid"):
        value = rewards.get(key)
        if isinstance(value, (int, float)) and value <= 0:
            return key
    return ""


def _delivered(out: Path, spec) -> tuple[bool, tuple[str, ...]]:
    """Everything the brief asked for, checked on our copy.

    The bar here is the brief's, not the verifier's, and the two differ. Arena
    grades a run that delivered only the hero image -- ``required_artifacts``
    defaults to it alone, and the .blend is one scored component among
    several. But the brief tells the entrant to deliver four things, and a run
    that skipped one did not finish the task it was given, whatever score it
    collected.

    The brief calls scene.blend and scene.json "the record of how the image
    was made", so the project state (.blend) is required; scene.json is
    recorded but not required, because the dump is a tool call that can fail
    for reasons the design never touched.

    Several stills, not one: "one image rarely shows whether a space works" is
    the brief's own reason, so a single render is an unfinished delivery.
    """
    from life_arena.webapp.domains import primary_artifact

    artifact = spec.artifact
    required = [(primary_artifact(spec, out), 0)]
    if getattr(artifact, "model3d", None):
        required.append((out / artifact.model3d.filename,
                         artifact.model3d.max_bytes))
    project_state = _project_file(spec)
    if project_state:
        required.append((out / project_state, 0))
    for path, ceiling in required:
        if not _arrived(path, ceiling):
            return False, ()

    extras = []
    if artifact.extra_glob:
        extras = sorted(p for p in out.glob(artifact.extra_glob)
                        if p.stat().st_size > 0)
        if not extras:
            return False, ()

    found = [path.name for path, _ in required]
    found += [p.name for p in extras[:3]]
    state = out / spec.project_state_filename
    if spec.project_state_filename and state.is_file() and state.stat().st_size > 0:
        found.append(state.name)
    return True, tuple(found)


def _verifier_passed_everything(run_dir: Path) -> bool:
    """Arena graded the delivery and every component scored.

    Stronger than the absence of a veto: it requires that the verifier stage
    actually ran, that it produced numbers, and that none of them is zero.
    Harbor only reaches that stage after the agent phase returns and the
    deliverables have been collected, so a run that gets here finished its
    work -- whatever happened to the process afterwards.
    """
    try:
        rewards = json.loads(
            (run_dir / "verifier" / "reward.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return False
    if not isinstance(rewards, dict) or not rewards:
        return False
    scores = [v for v in rewards.values() if isinstance(v, (int, float))]
    return len(scores) == len(rewards) and all(s > 0 for s in scores)


def judge(run_dir: Path, domain: str) -> Verdict:
    clean, why = _stopped_cleanly(run_dir)
    if not clean and not _verifier_passed_everything(run_dir):
        return Verdict(False, f"did not stop cleanly: {why}")

    out = _output_dir(run_dir)
    if not out.exists():
        return Verdict(False, "no artifacts/output directory")

    spec = _spec(domain)
    if spec is None:
        return Verdict(False, f"arena has no delivery spec for domain {domain!r}")

    vetoed = _verifier_vetoed(run_dir)
    if vetoed:
        return Verdict(False, f"arena's verifier scored {vetoed}=0")

    ok, artifacts = _delivered(out, spec)
    if not ok:
        return Verdict(False, f"missing or truncated deliverable for {domain}")
    return Verdict(True, "ok", artifacts)
