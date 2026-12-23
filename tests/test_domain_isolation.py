"""A second domain must not be able to reach into the first.

The value of the interior-design domain, architecturally, is that it proves the
seams are real. These tests are those seams: each one failed at some point
while the domain was being added, and each failure would have been discovered
inside a sandbox rather than here.
"""

from __future__ import annotations

import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from life_arena.core import sandbox_manifest
from life_arena.domains import registry
from life_arena.harness import prompts
from life_arena.webapp import domains, runner

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = registry.DOMAINS
#: The domains the reference harness can run; the rest have no toolset,
#: sandbox manifest or domain prompt of their own.
REFERENCE_DOMAINS = tuple(d for d in DOMAINS if d not in registry.INSTALLED_ONLY)


def test_the_harness_names_no_domain_of_its_own():
    """It used to `import life_arena.domains.video_edit.tools` directly.

    That made the one layer which is supposed to be identical across domains
    depend on one of them -- and it would have been the first thing to break a
    second domain.
    """
    source = (ROOT / "src/life_arena/harness/reference_agent.py").read_text("utf-8")
    for domain in DOMAINS:
        assert f"domains.{domain}" not in source, \
            f"the harness imports {domain} directly again"


def test_each_domain_gets_its_own_everything(monkeypatch):
    for domain in REFERENCE_DOMAINS:
        monkeypatch.setenv("ARENA_DOMAIN", domain)
        assert registry.current() == domain
        assert registry.tools().TOOL_SCHEMA_VERSION
        assert sandbox_manifest.get().domain == domain
        assert prompts.domain_prompt().domain == domain
    # An unknown value falls back rather than raising: this is read while a
    # prompt is being built, and a typo in a deployment variable should not
    # take a run down before it starts.
    monkeypatch.setenv("ARENA_DOMAIN", "papercraft")
    assert registry.current() == registry.DEFAULT_DOMAIN


@pytest.mark.parametrize("domain", DOMAINS)
def test_a_task_image_carries_only_its_own_domain(domain, tmp_path):
    """Vendoring both would ship code that cannot import.

    The video verifier imports nothing Blender has, and the Blender image has
    no ffmpeg. It also leaks: an entrant reading /opt/life_arena would find the
    other domain's checks.
    """
    task_dir = tmp_path / domain
    shutil.copytree(ROOT / "tasks/_templates" / domain, task_dir)
    runner._vendor_toolset(task_dir, domain)
    for root in (task_dir / "environment/life_arena", task_dir / "tests/life_arena"):
        present = {p.name for p in (root / "domains").iterdir() if p.is_dir()}
        assert domain in present
        assert present & set(DOMAINS) == {domain}, present


@pytest.mark.parametrize("domain", DOMAINS)
def test_the_template_is_self_consistent(domain):
    """task.toml, the verifier entry point and the DomainSpec must agree."""
    template = ROOT / "tasks/_templates" / domain
    config = tomllib.loads((template / "task.toml").read_text("utf-8"))
    assert config["metadata"]["domain"] == domain
    spec = domains.get(domain)
    assert spec.task_template == domain

    entry = (template / "environment/bin/creation-verify").read_text("utf-8")
    assert f"life_arena.domains.{domain}.verify" in entry
    # The separate verifier builds from tests/ as its own context, so it needs
    # its own copy rather than relying on environment/.
    assert entry == (template / "tests/bin/creation-verify").read_text("utf-8")

    constraints = (template / "tests/constraints.json").read_text("utf-8")
    # photo_edit finds its deliverable by pattern (final.* or final_NN.*) and
    # travel_planning checks a fixed set of files, so their constraints name
    # no file.
    if domain not in ("photo_edit", "travel_planning"):
        assert spec.artifact.filename in constraints


@pytest.mark.parametrize("domain", DOMAINS)
def test_the_library_a_domain_points_at_exists(domain):
    """The prompt names a library directory; it has to be there with metadata."""
    if not domains.get(domain).library_dir:
        pytest.skip(f"{domain} has no shared library")
    library = ROOT / domains.get(domain).library_dir
    assert (library / "index.json").is_file()
    assert (library / "manifest.json").is_file()
    assert (library / "NOTICE").is_file()
    # Small enough that an entrant can `cat` it in one command without
    # spending its context on the catalogue. 24 KB is roughly 6k tokens --
    # still cheap next to a 3M-token budget, and it buys 40 pieces with their
    # measured dimensions, which is 40 imports an entrant does not have to do
    # just to find out how tall a chair is.
    assert (library / "index.json").stat().st_size < 24_576, \
        "index.json is read whole by the entrant; it must stay cheap"


def test_each_domain_prompt_carries_its_own_version():
    """Editing one domain's prose must not mark the other's runs as new.

    The template's shape is shared and versioned once; each domain's own
    paragraphs are versioned separately. Folding them into a single number is
    how an edit to the interior brief would show up as a change to every
    recorded video run.
    """
    versions = {d: prompts.domain_prompt(d).version for d in REFERENCE_DOMAINS}
    assert all(versions.values()), versions
    assert prompts.SYSTEM_PROMPT_VERSION


def test_the_interior_library_index_describes_what_is_actually_there():
    """The prompt promises measured dimensions; the index has to carry them."""
    import json as _json

    index = _json.loads(
        (ROOT / "library/3d/index.json").read_text(encoding="utf-8")
    )
    assert index["hdri"], "the HDRI section is what the world lighting comes from"
    models = index["models"]
    assert len(models) >= 20, len(models)
    for m in models:
        assert m["gltf"].startswith("models/")
        assert len(m["size_m"]) == 3 and all(v > 0 for v in m["size_m"]), m
        assert m["category"] in {"seating", "table", "storage", "lighting", "plant", "decor"}
    prompt = prompts.build_system_prompt(domain="interior_3d")
    assert "index.json" in prompt and "metres" in prompt


@pytest.mark.parametrize("domain, catalog", [
    ("video_edit", "audio"),
    ("interior_3d", "3d"),
])
def test_task_gets_only_its_own_library_at_the_sandbox_path(tmp_path, domain, catalog):
    runner._vendor_library(tmp_path, domain)
    source = ROOT / "library" / catalog
    packaged = tmp_path / "environment" / "library"
    assert sandbox_manifest.LIBRARY_DIR == "/task/library"
    for name in ("index.json", "manifest.json", "NOTICE"):
        assert (packaged / name).read_bytes() == (source / name).read_bytes()
    assert (packaged / "library.json").exists() == (catalog == "audio")
    assert not (packaged / "audio").exists()
    assert not (packaged / "3d").exists()


def test_the_scene_dumper_is_where_arena_scene_dump_looks_for_it():
    """A path typo here is a failure the entrant meets, not the build."""
    script = (
        ROOT / "tasks/_templates/interior_3d/environment/bin/arena-scene-dump"
    ).read_text("utf-8")
    referenced = "/opt/life_arena/life_arena/domains/interior_3d/scene_dump.py"
    assert referenced in script
    # /opt/life_arena is PYTHONPATH, and the package is copied under it.
    assert (ROOT / "src/life_arena/domains/interior_3d/scene_dump.py").is_file()


@pytest.mark.skipif(shutil.which("blender") is None, reason="Blender 不在 PATH 上")
def test_the_scene_dumper_runs_inside_a_real_blender(tmp_path):
    """Only runs where Blender exists -- CI does not have it, the image does.

    Kept because everything else about scene.json is tested against fixtures,
    and a fixture cannot notice that a bpy attribute was renamed.
    """
    blend = tmp_path / "s.blend"
    out = tmp_path / "scene.json"
    subprocess.run(
        ["blender", "-b", "--factory-startup", "-noaudio", "--python-expr",
         f"import bpy; bpy.ops.wm.save_as_mainfile(filepath='{blend}')"],
        check=True, capture_output=True, timeout=300,
    )
    subprocess.run(
        ["blender", "-b", str(blend), "--factory-startup", "-noaudio", "-P",
         str(ROOT / "src/life_arena/domains/interior_3d/scene_dump.py"), "--", str(out)],
        check=True, capture_output=True, timeout=300,
    )
    import json

    scene = json.loads(out.read_text("utf-8"))
    assert scene["schema"] == "life-arena/interior_3d/scene@1"
    assert scene["cameras"], "the factory scene has a camera"


# -- the front end ----------------------------------------------------------
# Asserted by reading the source, the same way test_base_path.py catches a
# site-absolute fetch: there is no JS test runner here, and both of these are
# mistakes that only show up in production, in one domain.

STATIC = ROOT / "src/life_arena/webapp/static"


def test_every_viewer_says_what_counts_as_having_seen_it():
    """The vote stays shut until both sides have been looked at.

    That gate used to be wired to the <video> element's play and timeupdate
    events, which an <img> never fires -- so an interior-design battle was
    permanently unvotable while looking perfectly healthy. Each viewer answers
    the question in its own medium's terms instead.
    """
    viewers = (STATIC / "viewers.js").read_text("utf-8")
    registered = viewers.split("const VIEWERS = {", 1)[1].split("\n};", 1)[0]
    names = [line.split(":")[0].strip() for line in registered.splitlines() if ":" in line]
    # Which viewers exist is test_every_domain_s_viewer_is_registered's
    # question, derived from the DomainSpecs. Repeating the list here as a
    # literal only meant it had to be edited whenever the real one moved.
    # One whenSeen per registered viewer.
    assert viewers.count("whenSeen") >= len(names), \
        "a viewer without whenSeen can never be marked as seen"

    panel_js = (STATIC / "panel.js").read_text("utf-8")
    assert "v.whenSeen(seen)" in panel_js
    assert 'addEventListener("play", () => markSeen' not in panel_js, \
        "the seen gate must not be wired to a video-only event again"


def test_every_domain_names_its_deliverable():
    """"成片" is the video domain's noun. An interior render is 效果图."""
    for domain in DOMAINS:
        assert domains.get(domain).artifact.label


def test_every_domain_s_viewer_is_registered():
    """A DomainSpec naming a viewer the frontend lacks renders a placeholder."""
    viewers = (STATIC / "viewers.js").read_text("utf-8")
    registered = viewers.split("const VIEWERS = {", 1)[1].split("\n};", 1)[0]
    for domain in DOMAINS:
        key = domains.get(domain).artifact.viewer
        assert f"{key}:" in registered, f"{domain} wants a {key!r} viewer that is not registered"


def test_mount_viewer_hands_the_viewer_everything_it_was_given():
    """It used to destructure a fixed set of names and drop the rest.

    That is how the extra viewpoints shipped dead: the call site passed
    ``extraSrcs``, the viewer was written to read it, every test passed, and
    the option was thrown away in between. Anything a call site sends must
    reach the viewer, including options added after this line was written.
    """
    viewers = (STATIC / "viewers.js").read_text("utf-8")
    body = viewers.split("export function mountViewer(", 1)[1].split("\n}", 1)[0]
    assert ".mount(host, options)" in body, \
        "mountViewer must forward the whole options object, not a named subset"


def test_the_model3d_is_reachable_and_required_by_its_own_check():
    """人评保留 glb 路由；glb_valid 仍是交付物自己的判据。"""
    from life_arena.webapp.app import app

    paths = app.openapi()["paths"]
    assert "/api/panel/runs/{run_id}/model3d" in paths

    exporting = [d for d in DOMAINS if domains.get(d).artifact.model3d]
    assert exporting, "nothing declares a 3D export; this test is watching an empty room"
    for domain in exporting:
        spec = domains.get(domain).artifact
        assert spec.filename != spec.model3d.filename
    from life_arena.domains.interior_3d.verify import ZERO_KEYS
    assert "glb_valid" in ZERO_KEYS and "turntable_valid" not in ZERO_KEYS

def test_a_deliverable_of_several_images_is_all_reachable():
    """An interior brief asks for several viewpoints; one image is not the entry.

    The extras used to be collected into the job directory and then have no
    route and no UI, so a judge saw the hero and nothing else -- judging a
    photograph rather than a design.
    """
    from life_arena.webapp.app import app

    paths = app.openapi()["paths"]
    assert "/api/panel/runs/{run_id}/artifact/{index}" in paths

    spec = domains.get("interior_3d").artifact
    assert spec.extra_glob and not spec.extra_glob.startswith("/")
    assert not domains.get("video_edit").artifact.extra_glob, \
        "one video is one deliverable; do not invent extras for it"

    panel_js = (STATIC / "panel.js").read_text("utf-8")
    viewers = (STATIC / "viewers.js").read_text("utf-8")
    assert "extraSrcs" in panel_js and "extraSrcs" in viewers
    # Indexed, never named: a filename the entrant chose can hint at which
    # model made it, and this is served before the reveal.
    assert "/artifact/${i}" in panel_js


def test_the_extra_shots_are_counted_not_named_before_the_reveal():
    from life_arena.webapp.panel import PanelRun

    state = PanelRun(run_id="r", task_id="t", model="secret-model", harness="reference", sandbox="docker",
                      artifact_path="/tmp/final.png",
                      extra_artifact_paths=["/tmp/view_02.png", "/tmp/view_03.png"])
    payload = state.blind_json()
    assert payload["extra_artifacts"] == 2
    blob = repr(payload)
    assert "view_02" not in blob and "secret-model" not in blob
