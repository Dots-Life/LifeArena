"""Build external task packages and read finished trial artifacts."""

from __future__ import annotations
from life_arena.runtime.paths import selected_trials

import json
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from life_arena.core import network_policy
from life_arena.domains import registry as domain_registry
from life_arena.harness import model_catalog, prompts, registry as harness_registry
from life_arena.webapp import domains
from life_arena.webapp.asset_store import StoredAsset
from life_arena.webapp.store import Store
from life_arena.webapp.task_inputs import safe_filename as safe_filename, save_task_inputs

REPO = Path(__file__).resolve().parents[3]
TEMPLATES = REPO / "tasks" / "_templates"
VENV_BIN = REPO / ".venv" / "bin"

# Resolve sandbox, network and timeout defaults from the shared runtime policy.
from life_arena.runtime.defaults import (  # noqa: F401 -- also re-exported for callers of the runner
    BACKEND_TIMEOUTS, SANDBOX_BACKENDS, FALLBACK_BACKEND, backend_timeouts,
    _effective_limits, budget_overrides, default_backend,
)


def sandbox_backend(name=None):
    from life_arena.runtime.defaults import sandbox_backend as resolve
    try:
        return resolve(name)
    except ValueError as error:
        raise RunnerError(str(error)) from error


def backend_choices() -> list[dict]:
    """The backends this deployment can actually start, for the picker.

    A backend whose credentials are missing is listed and disabled with the
    reason, not hidden: "E2B is not in the list" reads like the feature was
    never built, while "缺少 E2B_API_KEY" is something a person can fix.
    """
    out = []
    for key, spec in SANDBOX_BACKENDS.items():
        missing = [name for name in spec["required_env"] if not os.environ.get(name)]
        out.append({
            "key": key,
            "label": spec["label"],
            "blurb": spec["blurb"],
            "available": not missing,
            "unavailable_reason": (
                f"部署缺少：{', '.join(missing)}" if missing else None
            ),
            # The entrant is told the truth about egress either way; surfacing
            # it here is what keeps "换个后端" from looking like a free choice.
            "enforces_network": network_policy.is_enforced(key),
        })
    return out


# Only an HTTP 404 conclusively identifies a missing route.
_ROUTE_ABSENT = 404
_PROBE_TIMEOUT_SEC = 4


class RunnerError(RuntimeError):
    pass


def preflight(
    models: list[str] | tuple[str, ...] = (),
    *,
    harness: str = "reference",
    probe_gateways: bool = False,
    sandbox: str | None = None,
) -> list[str]:
    """Missing prerequisites, as human-readable lines.

    ``probe_gateways`` asks the gateways whether they serve the protocol this
    pairing needs, which costs a network round trip per distinct endpoint. Off
    by default because the first thing the page loads calls this to render its
    banner, and an unreachable gateway would hold that up for the full timeout
    on every refresh -- measured at 8 seconds before this was made opt-in. The
    launch paths turn it on: there a round trip is free next to the image build
    it prevents, and the answer has to be current rather than cheap.
    """
    problems = []
    required = dict(sandbox_backend(sandbox)["required_env"])
    spec = harness_registry.get(harness)
    # The web runner has no run-config model profile, so every harness --
    # the reference adapter directly, the installed CLIs through the relay --
    # reaches each model through its catalog route.
    for model in models:
        route = model_catalog.entry_for(model).route
        required[route.api_key_env] = f"{route.key} model gateway credential"
        required[route.api_base_env] = f"{route.key} model gateway endpoint"
    required.update({name: f"{spec.label} connection" for name in spec.required_env})
    # Command-line callers from before the catalog still get the original
    # useful checks when they do not supply a roster.
    if not models:
        route = model_catalog.DEFAULT_ROUTE
        required.update({
            route.api_key_env: "model gateway",
            route.api_base_env: "model gateway endpoint",
        })
    for var, why in required.items():
        if not os.environ.get(var):
            problems.append(f"{var} is not set ({why})")
    if not (VENV_BIN / "harbor").exists():
        problems.append(f"harbor CLI not found at {VENV_BIN / 'harbor'}")
    # Only worth asking once the endpoints are configured at all -- with the
    # base url missing there is nothing to probe, and the line above already
    # says so more precisely.
    if probe_gateways and not problems:
        problems.extend(unserved_protocols(models, spec))
    return problems


def gateway_url(model: str, spec: harness_registry.HarnessSpec) -> str | None:
    """The endpoint a battle on this pairing will actually call.

    ``None`` when the route's base url is unset; that is a separate problem
    with its own message.
    """
    base = os.environ.get(model_catalog.entry_for(model).route.api_base_env, "")
    base = base.rstrip("/")
    if not base:
        return None
    path = spec.endpoint_path(model)
    # Gateway base urls usually carry the version already.
    if base.endswith("/v1") and path.startswith("v1/"):
        path = path[3:]
    return f"{base}/{path}"


def _route_absent(url: str, api_key: str | None = None) -> bool:
    """Whether the gateway says it does not route this path.

    Deliberately one-sided on 404: a timeout, a DNS failure or a 500 could mean
    anything, and refusing a battle over a transient blip would cost more than
    the sandbox this check exists to save. Anything that is not a clear 404 lets
    the battle through to fail on its own terms.

    A 404 is a question, not a verdict, because this gateway dispatches on the
    credential *before* it routes: an anonymous POST lands on a default vhost
    and 404s a path that serves a real model perfectly well with a key
    (measured -- /v1/messages answers 404 anonymously, 500 with the key). So the
    first probe carries no credential (the answer must not depend on which key
    the caller holds, and callers with no key can still ask), but a 404 is
    re-asked with the route's declared credential; only a 404 *with* the key
    means the path is truly absent.
    """
    def status(key: str | None) -> int | None:
        headers = {"content-type": "application/json"}
        if key:
            headers["authorization"] = f"Bearer {key}"
        request = urllib.request.Request(
            url, data=b"{}", headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=_PROBE_TIMEOUT_SEC):
                return None
        except urllib.error.HTTPError as exc:
            return exc.code
        except Exception:  # noqa: BLE001
            return None

    if status(None) != _ROUTE_ABSENT:
        return False
    if not api_key:
        return True
    return status(api_key) == _ROUTE_ABSENT


def unserved_protocols(
    models: list[str] | tuple[str, ...], spec: harness_registry.HarnessSpec
) -> list[str]:
    """Identify unsupported gateway protocols before starting a sandbox."""
    problems: list[str] = []
    seen: dict[str, str | None] = {}
    for m in models:
        url = gateway_url(m, spec)
        if not url:
            continue
        # Probe with the route's own credential, because this gateway routes on
        # it: without the key a served path answers 404 and reads as absent.
        key = os.environ.get(model_catalog.entry_for(m).route.api_key_env, "")
        seen.setdefault(url, key or None)
    for url, key in seen.items():
        if _route_absent(url, key):
            problems.append(
                f"{url} 答 404：这个网关不服务这个协议。"
                f"{spec.label} 需要它才能跑；请检查网关地址，或换一个该网关服务的模型。"
            )
    return problems


def create_task(store: Store, *, task_id: str, domain_key: str, brief: str,
                uploads: list[StoredAsset], track: str = "bash",
                harness: str = "reference", sandbox: str | None = None, image: str | None = None,
                system_prompt_extra: str = "", system_prompt_replace: str = "",
                wall_clock_sec: int = 0, max_steps: int = 0,
                preserve_asset_paths: bool = False, allow_empty_assets: bool = False) -> Path:
    spec = domains.get(domain_key)
    if not spec.available:
        raise RunnerError(f"{spec.label}还不能运行：{spec.unavailable_reason}")
    if not uploads and not allow_empty_assets:
        raise RunnerError("至少上传一个素材")

    template = TEMPLATES / spec.task_template
    if not template.exists():
        raise RunnerError(f"no task template for domain {domain_key!r} at {template}")

    task_dir = store.tasks_dir / task_id
    if task_dir.exists():
        shutil.rmtree(task_dir)
    shutil.copytree(template, task_dir)

    try:
        inputs = save_task_inputs(
            task_dir, spec=spec, brief=brief, uploads=uploads,
            preserve_asset_paths=preserve_asset_paths, allow_empty_assets=allow_empty_assets)
    except ValueError as error:
        raise RunnerError(str(error)) from error
    # Every domain extracts what its own deliverable can be checked against --
    # a render has no duration. Dispatched rather than branched here so adding
    # a domain does not mean editing the launcher.
    (task_dir / "tests" / "constraints.json").write_text(
        json.dumps(
            domain_registry.constraints_from_brief(brief, domain_key),
            indent=2, ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    backend = (sandbox or default_backend()).lower()
    sandbox_backend(backend)  # refuse an unknown name before anything is written

    # Per-battle budget overrides (debug console). Written before the timeout is
    # baked into task.toml, since _apply_backend_timeouts reads it back.
    overrides = budget_overrides(wall_clock_sec=wall_clock_sec, max_steps=max_steps)
    if overrides:
        (task_dir / "budget.json").write_text(
            json.dumps(overrides), encoding="utf-8"
        )

    _apply_backend_timeouts(task_dir, backend)
    _apply_track_policy(task_dir, track)
    _apply_prebuilt_images(task_dir, backend, domain_key, image)

    # Debug-phase overrides, written as sidecar files the launcher reads back.
    # Kept out of task.toml / the manifest so they are easy to spot and cannot
    # be mistaken for part of the reproducible task definition. Replace wins over
    # extra if both are somehow set. Only meaningful for the reference harness
    # (the installed CLIs carry their own system prompt).
    if harness == "reference":
        if system_prompt_replace:
            (task_dir / "system_prompt_replace.txt").write_text(
                system_prompt_replace, encoding="utf-8"
            )
        elif system_prompt_extra:
            (task_dir / "system_prompt_extra.txt").write_text(
                system_prompt_extra, encoding="utf-8"
            )

    harness_spec = harness_registry.get(harness)
    if harness != "reference":
        # No pacing cap goes into the prompt, so the template depends only on
        # the backend's network reach and the domain.
        (task_dir / "harness_prompt.j2").write_text(
            prompts.build_installed_harness_template(
                backend=backend, domain=domain_key,
            ),
            encoding="utf-8",
        )

    # Vendor the toolset into this task's build context.
    _vendor_library(task_dir, domain_key)
    _vendor_toolset(task_dir, domain_key)

    # The backend is part of what a result ran under, not a deployment detail.
    # Backends do not present the same sandbox -- different leases, budgets
    # and, with an explicit image, a prebuilt image rather than this task's
    # Dockerfile. Two battles that differ in all that and record neither
    # cannot be compared, which is the whole reason this manifest exists.
    manifest = {
        **inputs,
        "task_id": task_id,
        "track": track,
        "harness": harness_spec.key,
        "harness_version": harness_spec.version,
        "sandbox": backend,
        "sandbox_image": image,
    }
    (task_dir / "arena_task.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return task_dir


def _apply_backend_timeouts(task_dir: Path, backend: str) -> None:
    """Raise harbor's own kill to sit above this backend's budget.

    The template ships E2B's number because that is the tighter of the two and
    a task directory has to be runnable as-is. On a backend whose lease is not
    the constraint, leaving it there would make harbor cancel the agent before
    our budget ever gets a chance to stop it cleanly -- turning every long run
    into ``infra_failed``.
    """
    limits = _effective_limits(backend, task_dir)
    toml_path = task_dir / "task.toml"
    lines = toml_path.read_text(encoding="utf-8").splitlines(keepends=True)
    section = None
    for i, line in enumerate(lines):
        bare = line.strip()
        if bare.startswith("[") and bare.endswith("]"):
            section = bare
            continue
        # Only the agent's own timeout: the verifier has a separate one under
        # [verifier], and [verifier.environment] carries unrelated keys.
        if section == "[agent]" and bare.startswith("timeout_sec = "):
            current = int(bare.split("=", 1)[1])
            # Raise only. A template that already gives the agent more time
            # than this backend's budget is not the case this exists for: our
            # own budget stops the run well before harbor would.
            if limits["agent_timeout_sec"] > current:
                lines[i] = f"timeout_sec = {limits['agent_timeout_sec']}\n"
            break
    toml_path.write_text("".join(lines), encoding="utf-8")


def _apply_track_policy(task_dir: Path, track: str) -> None:
    """Allow package installs in the agent environment only."""
    if track != "bash":
        return

    import toml

    toml_path = task_dir / "task.toml"
    config = toml.loads(toml_path.read_text(encoding="utf-8"))
    environment = config.get("environment", {})
    if environment.get("network_mode") != "no-network":
        return
    environment["network_mode"] = "allowlist"
    environment["allowed_hosts"] = list(network_policy.flat())
    toml_path.write_text(toml.dumps(config), encoding="utf-8")


def _apply_prebuilt_images(task_dir: Path, backend: str, domain: str, image_ref: str | None = None) -> None:
    """Point the task at an explicit prebuilt image.

    Keep any existing task or verifier definition. For an external image,
    Harbor needs a minimal reference file to avoid copying the entire
    environment directory into the agent's working directory.
    """
    if image_ref is None:
        return
    for directory in ("environment", "tests"):
        dockerfile = task_dir / directory / "Dockerfile"
        if not dockerfile.exists():
            dockerfile.write_text(f"FROM {image_ref}\n", encoding="utf-8")
    toml_path = task_dir / "task.toml"
    import toml
    task_config = toml.loads(toml_path.read_text(encoding="utf-8"))
    task_config.setdefault("environment", {})["docker_image"] = image_ref
    toml_path.write_text(toml.dumps(task_config), encoding="utf-8")


def _vendor_library(task_dir: Path, domain_key: str) -> None:
    """Populate the build context with shared assets, using hard links where possible."""
    library_dir = domains.get(domain_key).library_dir
    dest = task_dir / "environment" / "library"
    if dest.exists():
        shutil.rmtree(dest)
    if not library_dir:
        return
    source = REPO / library_dir
    # The public checkout contains the catalog and attribution. Media files
    # can be provided separately by the sandbox operator.
    for name in ("index.json", "manifest.json", "NOTICE"):
        if not (source / name).is_file():
            raise RunnerError(f"缺少素材库文件 {library_dir}/{name}")
    shutil.copytree(
        source,
        dest,
        copy_function=_link_or_copy,
        ignore=shutil.ignore_patterns("__pycache__", "*.py", "*.pyc"),
    )


def _link_or_copy(source: str, destination: str) -> str:
    """Hardlink one library file, with a per-file cross-filesystem fallback.

    A library can itself span filesystems (for example metadata in a checkout
    and music through a shared-volume symlink). Retrying the whole tree after
    one link fails leaves a partially linked destination and turns subsequent
    copies into SameFileError. The fallback therefore belongs at file scope.
    """
    try:
        os.link(source, destination)
        return destination
    except OSError:
        return shutil.copy2(source, destination)


def _vendor_toolset(task_dir: Path, domain_key: str) -> None:
    """Vendor the code the sandbox needs -- and only this domain's.

    Shipping every domain would put the video verifier's ffmpeg imports into a
    Blender image where they cannot resolve. It also leaks: an entrant reading
    /opt/life_arena would find the other domain's checks. The domain registry
    imports lazily for exactly this reason.
    """
    source = REPO / "src" / "life_arena"
    other = [d for d in domain_registry.DOMAINS if d != domain_key]
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", *other)
    # Harbor's separate verifier treats tests/ as an independent image build
    # context. It therefore needs its own copy of the deterministic verifier;
    # relying on environment/life_arena works in shared mode and fails only
    # after a long agent run, which is exactly the failure this prevents.
    for dest in (
        task_dir / "environment" / "life_arena",
        task_dir / "tests" / "life_arena",
    ):
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        for name in ("__init__.py", "core", "domains", "runtime"):
            src = source / name
            if src.is_dir():
                shutil.copytree(src, dest / name, ignore=ignore)
            else:
                shutil.copy2(src, dest / name)


def _harbor_env(sandbox: str, domain: str) -> dict[str, str]:
    """Environment for the ``harbor run`` subprocess.

    The reference harness builds its system prompt, its toolset and its
    readiness check *inside* this subprocess, and all three depend on facts it
    cannot be passed as arguments:

      * the backend, because its budget and what the network paragraph may
        promise depend on it;
      * the domain, because the sandbox, the deliverable and the tool
        description are not the same for a video and a render.

    Without these the prompt would describe whatever the deployment defaults to
    while the sandbox was something else, and nothing downstream would notice --
    the manifest records what we *meant*. That is the drift these two modules
    exist to catch, so the values travel with the process that acts on them.
    """
    return {**os.environ, "ARENA_SANDBOX": sandbox, "ARENA_DOMAIN": domain}


def _harbor_job(*args, **kwargs):
    from life_arena.runtime.inputs import build_job
    return build_job(*args, **kwargs)


def _harbor_argv(task_dir: Path, model: str, job_name: str, jobs_dir: Path,
                 *, track: str = "bash", harness: str = "reference",
                 sandbox: str | None = None, install_only: bool = False) -> list[str]:
    from life_arena.runtime.inputs import job_plan, write_run_plan
    job = _harbor_job(task_dir, model, job_name, jobs_dir, track=track,
                      harness=harness, sandbox=sandbox, install_only=install_only)
    return write_run_plan(job_plan(job,harness=harness,model=model), VENV_BIN / "python")


def collect(job_dir: Path, domain_key: str) -> dict[str, Any]:
    """Find what a finished run left behind."""
    spec = domains.get(domain_key)
    out: dict[str, Any] = {}
    trials = selected_trials(job_dir)
    if not trials:
        return out
    trial = trials[0]

    output = trial / "artifacts" / "output"
    artifact = domains.primary_artifact(spec, output)
    if artifact.is_file() and artifact.stat().st_size:
        out["artifact_path"] = str(artifact)
    if spec.artifact.motion:
        motion = output / spec.artifact.motion.filename
        if motion.exists() and motion.stat().st_size > 0:
            out["motion_path"] = str(motion)
    if spec.artifact.model3d:
        exported = output / spec.artifact.model3d.filename
        if exported.exists() and exported.stat().st_size > 0:
            out["model3d_path"] = str(exported)
    if spec.artifact.extra_glob:
        # Sorted so the order a judge sees is stable across reloads and equal
        # for both sides; the hero is excluded because it is served separately.
        out["extra_artifact_paths"] = [
            str(p) for p in sorted(output.glob(spec.artifact.extra_glob))
            if p.is_file() and p != artifact
        ]
    # A domain without project state names none; joining "" would point at
    # the output directory itself and report it as the state file.
    state = trial / "artifacts" / "output" / spec.project_state_filename
    if spec.project_state_filename and state.exists():
        out["project_state_path"] = str(state)
    traj = trial / "agent" / "trajectory.json"
    if traj.exists():
        out["trajectory_path"] = str(traj)
        out["stats"] = _stats(traj)
    reward = trial / "verifier" / "reward.json"
    if reward.exists():
        try:
            out["rewards"] = json.loads(reward.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return out


def _stats(trajectory_path: Path) -> dict[str, Any]:
    try:
        t = json.loads(trajectory_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    fm = t.get("final_metrics") or {}
    extra = fm.get("extra") or {}
    tool_calls = sum(
        len(s.get("tool_calls") or []) for s in t.get("steps") or []
    )
    return {
        "steps": fm.get("total_steps"),
        "input_tokens": fm.get("total_prompt_tokens"),
        "output_tokens": fm.get("total_completion_tokens"),
        "tool_calls": tool_calls,
        "images": extra.get("images_attached"),
        "elapsed_sec": extra.get("elapsed_sec"),
        "stop_reason": t.get("notes"),
        "agent_name": (t.get("agent") or {}).get("name"),
        "agent_version": (t.get("agent") or {}).get("version"),
    }
