"""The interior-design verifier's flags must fire, and only for real defects.

A verifier whose checks never fire is decoration, and one that fires on a
legitimate choice is worse than none -- it teaches entrants to avoid the
choice. So each case here is a render built to be *definitely* wrong in one
specific way, plus a good one that must come back clean.

The images are synthesised with Pillow rather than rendered with Blender. What
is under test is the reading of a PNG, and requiring a 1.5 GB Blender to run
the suite would mean these checks stopped being run.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from life_arena.domains.interior_3d.verify import (
    DEFAULT_CAMERA_LOCATION,
    verify,
)

WIDTH, HEIGHT = 160, 90


def _write(path: Path, array: np.ndarray, mode: str = "RGB") -> None:
    Image.fromarray(array.astype("uint8"), mode).save(path)


def _room_like(width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """Something with the variation a photograph of a room has."""
    rng = np.random.default_rng(7)
    base = np.linspace(40, 210, width, dtype="float32")
    array = np.repeat(base[None, :], height, axis=0)
    array = array + rng.normal(0, 18, size=(height, width))
    stacked = np.stack([array, array * 0.92, array * 0.78], axis=2)
    return np.clip(stacked, 0, 255)


def _scene(meshes: int = 6, camera=(2.6, -3.4, 1.6)) -> dict:
    return {
        "schema": "life-arena/interior_3d/scene@1",
        "mesh_count": meshes,
        "light_count": 1,
        "objects": [{"name": f"m{i}", "type": "MESH"} for i in range(meshes)],
        "cameras": [{"name": "cam", "location": list(camera), "is_active": True}],
    }


def test_mixed_object_entries_do_not_crash_or_invent_geometry(render):
    scene=_scene(meshes=0)
    scene['objects']=['bad entry',None,{'type':'MESH'}]
    scene['cameras']=['bad camera',{'location':['bad',1,2]}]
    (render/'scene.json').write_text(json.dumps(scene))
    result=verify(render,{})
    assert result['details']['invalid_object_entries']==2
    assert result['details']['mesh_count']==1
    assert 'scene_objects_invalid' in result['details']['flags']


def test_invalid_object_entries_alone_are_not_geometry(render):
    scene=_scene(meshes=0);scene['objects']=['mesh-name',None]
    (render/'scene.json').write_text(json.dumps(scene))
    assert verify(render,{})['rewards']['geometry_present']==0

def test_invalid_counts_return_structured_flags(render):
    scene=_scene(meshes=0);scene['mesh_count']={'bad':'type'};scene['light_count']='bad'
    (render/'scene.json').write_text(json.dumps(scene))
    result=verify(render,{})
    assert result['rewards']['geometry_present']==0
    assert set(result['details']['invalid_count_fields'])=={'mesh_count','light_count'}

def test_host_blend_receipt_is_opt_in_and_preserves_presence_check(render,monkeypatch):
    (render/'scene.blend').unlink()
    (render/'.life-arena-blend-receipt.json').write_text(json.dumps({
        'schema':'life-arena/host-blend-receipt@1','file':'scene.blend',
        'bytes':12345,'source':'host_collected_artifact'}))
    monkeypatch.delenv('LIFE_ARENA_VERIFIER_BLEND_METADATA_ONLY',raising=False)
    assert verify(render,{})['rewards']['scene_saved']==0
    monkeypatch.setenv('LIFE_ARENA_VERIFIER_BLEND_METADATA_ONLY','1')
    result=verify(render,{})
    assert result['rewards']['scene_saved']==1 and result['details']['scene_blend_bytes']==12345
    (render/'.life-arena-blend-receipt.json').write_text('{"bytes":true}')
    assert verify(render,{})['rewards']['scene_saved']==0


#: Enough of a glTF-binary header for the signature check, padded past the
#: floor: the verifier does not parse, and the realistic failure is an empty
#: or truncated export.
GLB_BLOB = b"glTF" + b"\x02\x00\x00\x00" + b"\0" * (120 * 1024)


@pytest.fixture
def render(tmp_path):
    """A clean render with its record beside it."""
    _write(tmp_path / "final.png", _room_like())
    (tmp_path / "scene.blend").write_bytes(b"BLENDER-FAKE" * 64)
    (tmp_path / "scene.json").write_text(json.dumps(_scene()), encoding="utf-8")
    (tmp_path / "scene.glb").write_bytes(GLB_BLOB)
    return tmp_path


def test_a_sound_render_passes_everything(render):
    result = verify(render, {"required_artifacts": ["final.png"]}, render)
    assert result["details"]["flags"] == []
    assert all(v == 1.0 for v in result["rewards"].values()), result["rewards"]
    assert len(result["rewards"]) == 12


def test_grayscale_render_with_alpha_uses_visible_luminance(render):
    array = np.zeros((HEIGHT, WIDTH, 2), dtype="uint8")
    array[:, :WIDTH // 2] = [80, 255]
    array[:, WIDTH // 2:] = [200, 0]
    Image.fromarray(array).save(render / "final.png")
    result = verify(render, {}, render)
    assert result["details"]["mode"] == "LA"
    assert result["details"]["luma_mean"] == 80
    assert result["details"]["transparent_fraction"] == 0.5
    assert result["rewards"]["not_blank_score"] == 0.0
    assert result["rewards"]["opaque_background"] == 0.0


def test_a_missing_render_reports_the_same_shape(tmp_path):
    """A failed trial and a passing one must have the same keys.

    Harbor reads reward.json as a flat map; omitting keys on failure would make
    a failed run look like a run of a different task.
    """
    good = verify(tmp_path, {}, tmp_path)
    _write(tmp_path / "final.png", _room_like())
    bad = verify(tmp_path, {}, tmp_path)
    assert set(good["rewards"]) == set(bad["rewards"])
    assert all(v == 0.0 for v in good["rewards"].values())


def test_a_missing_glb_is_a_missing_deliverable(render):
    """1.3 起 glb 是必交件：判官在里面亲手转相机看空间。"""
    (render / "scene.glb").unlink()
    result = verify(render, {}, render)
    assert "glb_absent" in result["details"]["flags"]
    assert result["rewards"]["glb_valid"] == 0.0


@pytest.mark.parametrize(
    "content, flag",
    [(b"", "glb_broken"),
     (b"not a gltf at all" + b"\0" * 200000, "glb_broken"),
     (b"glTF" + b"\0" * 64, "glb_broken"),          # 有头没身子
     (b"glTF" + b"\0" * (201 * 1024 * 1024), "glb_oversize")],
    ids=["empty", "not-gltf", "header-only", "oversize"],
)
def test_a_glb_the_browser_cannot_use_is_caught(render, content, flag):
    """空壳、假格式、截断、超载——判官打不开的承诺都要扣。"""
    (render / "scene.glb").write_bytes(content)
    result = verify(render, {}, render)
    assert flag in result["details"]["flags"]
    assert result["rewards"]["glb_valid"] == 0.0


def test_a_blank_render_is_caught(render):
    """Cycles producing nothing, a camera in the void, no lights at all."""
    _write(render / "final.png", np.full((HEIGHT, WIDTH, 3), 8.0))
    result = verify(render, {}, render)
    assert "blank_render" in result["details"]["flags"]
    assert result["rewards"]["not_blank_score"] == 0.0


def test_a_dark_but_real_render_is_not_called_blank(render):
    """A moody interior is a choice, not a defect.

    This is the line the thresholds exist to draw: darkness is not penalised,
    only the absence of an image is.
    """
    _write(render / "final.png", _room_like() * 0.22)
    result = verify(render, {}, render)
    assert result["details"]["flags"] == []
    assert result["rewards"]["not_blank_score"] == 1.0
    assert result["rewards"]["exposure_valid"] == 1.0


def test_blown_highlights_are_caught(render):
    """The classic mis-set sun: an interior lit at 100x comes back white."""
    array = _room_like()
    array[:, : int(WIDTH * 0.8)] = 255.0
    _write(render / "final.png", array)
    result = verify(render, {}, render)
    assert "blown_highlights" in result["details"]["flags"]
    assert result["rewards"]["exposure_valid"] == 0.0


def test_a_transparent_background_is_caught_and_not_double_reported(render):
    """film_transparent left on cuts the world out of the picture.

    Its RGB is 0 wherever alpha is, so counting those pixels would also report
    crushed shadows -- two flags for one mistake, the second pointing at the
    wrong thing. Exposure is measured over visible pixels only.
    """
    rgba = np.dstack([_room_like(), np.full((HEIGHT, WIDTH), 255.0)])
    rgba[:, : int(WIDTH * 0.9), :] = 0.0  # transparent, and therefore black
    _write(render / "final.png", rgba, mode="RGBA")
    result = verify(render, {}, render)
    flags = result["details"]["flags"]
    assert "transparent_background" in flags
    assert "crushed_shadows" not in flags, flags
    assert result["rewards"]["opaque_background"] == 0.0


def test_an_untouched_default_camera_is_caught(render):
    """An entrant that never placed a camera renders Blender's startup view."""
    (render / "scene.json").write_text(
        json.dumps(_scene(camera=DEFAULT_CAMERA_LOCATION)), encoding="utf-8"
    )
    result = verify(render, {}, render)
    assert "default_camera" in result["details"]["flags"]
    assert result["rewards"]["camera_placed"] == 0.0


def test_an_empty_scene_is_caught(render):
    (render / "scene.json").write_text(json.dumps(_scene(meshes=0)), encoding="utf-8")
    result = verify(render, {}, render)
    assert "no_geometry" in result["details"]["flags"]
    assert result["rewards"]["geometry_present"] == 0.0


def test_a_missing_record_is_reported_but_not_scored_against(render):
    """Not checkable is not the same as failed.

    scene.json is one command away, so its absence says nothing about the room
    that was designed. Scoring it zero would rank entrants by whether they read
    the last line of the brief.
    """
    (render / "scene.json").unlink()
    result = verify(render, {}, render)
    assert "scene_json_absent" in result["details"]["flags"]
    assert result["rewards"]["geometry_present"] == 1.0
    assert result["rewards"]["camera_placed"] == 1.0
    # The .blend is a separate fact and is still scored: it either came with
    # the render or it did not.
    assert result["rewards"]["scene_saved"] == 1.0
    (render / "scene.blend").unlink()
    assert verify(render, {}, render)["rewards"]["scene_saved"] == 0.0


def test_stated_resolution_and_aspect_are_checked(render):
    _write(render / "final.png", _room_like(320, 180))
    assert verify(render, {"resolution": [320, 180]}, render)["rewards"]["resolution_valid"] == 1.0
    assert verify(render, {"resolution": [1920, 1080]}, render)["rewards"]["resolution_valid"] == 0.0
    assert verify(render, {"aspect_ratio": [16, 9]}, render)["rewards"]["aspect_ratio_valid"] == 1.0
    assert verify(render, {"aspect_ratio": [9, 16]}, render)["rewards"]["aspect_ratio_valid"] == 0.0
    # Unstated stays unscored rather than guessed at.
    assert verify(render, {}, render)["rewards"]["resolution_valid"] == 1.0


def test_a_corrupt_png_is_the_entrants_failure(render):
    (render / "final.png").write_bytes(b"not a png at all")
    result = verify(render, {}, render)
    assert result["rewards"]["image_valid"] == 0.0
    assert "does not decode" in result["details"]["error"]


def test_a_missing_pillow_is_our_failure_and_must_not_be_scored(render, monkeypatch):
    """The distinction the whole file turns on.

    An image built without Pillow is our bug. Reporting it as image_valid=0
    would file it under the entrant's name and leave a run in the record that
    looks like a broken render.
    """
    import builtins

    real_import = builtins.__import__

    def fail_on_pil(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("No module named 'PIL'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_on_pil)
    with pytest.raises(ImportError):
        verify(render, {}, render)


# -- budget headroom --------------------------------------------------------

def test_a_tool_call_cannot_outlive_the_wall_clock_budget():
    from life_arena.harness.budget import Budget, BudgetTracker

    budget = Budget()
    tracker = BudgetTracker(budget)

    # Fresh: the tool ceiling is what binds.
    assert tracker.remaining_wall_clock_sec == pytest.approx(budget.wall_clock_sec, abs=1)
    fresh = min(600, budget.tool_timeout_sec, max(1, int(tracker.remaining_wall_clock_sec)))
    assert fresh == budget.tool_timeout_sec

    # Ninety seconds left: the budget is what binds, and the sum cannot exceed
    # the wall clock any more.
    tracker.started_at -= budget.wall_clock_sec - 90
    left = int(tracker.remaining_wall_clock_sec)
    assert 80 <= left <= 95, left
    clamped = min(600, budget.tool_timeout_sec, max(1, left))
    assert clamped == left
    assert tracker.elapsed_sec + clamped <= budget.wall_clock_sec + 2

    # Past the budget: still a positive timeout, so the call fails fast and the
    # loop stops on its own terms rather than hanging.
    tracker.started_at -= 1000
    assert tracker.remaining_wall_clock_sec == 0.0
    assert max(1, int(tracker.remaining_wall_clock_sec)) == 1


def test_the_four_clocks_stay_in_order():
    """Only the innermost is a budget; the rest are backstops.

        budget.wall_clock_sec < [agent].timeout_sec < side_timeout_sec < lease

    The order decides how a slow run is *classified*, not just when it ends.
    Our budget tripping first means the agent stops between steps and files a
    complete trajectory -- a real result. Harbor's ``wait_for`` tripping first
    means the agent is cancelled mid-step and the trial is recorded as
    ``infra_failed``, which shuts voting on a battle whose deliverable may be
    complete. Battle a4c94579377e lost its b side exactly that way.

    The gaps are load-bearing too: the budget is checked between steps, so a
    call started just under it can overrun by a whole ``tool_timeout_sec``.
    """
    import tomllib
    from pathlib import Path as _Path

    from life_arena.harness.budget import Budget
    from life_arena.webapp import runner

    root = _Path(__file__).resolve().parents[1]
    tool_timeout = Budget().tool_timeout_sec

    for backend, limits in runner.BACKEND_TIMEOUTS.items():
        wall = limits["wall_clock_sec"]
        agent = limits["agent_timeout_sec"]
        side = limits["side_timeout_sec"]
        assert wall < agent < side, (backend, limits)
        assert side - agent >= tool_timeout, (
            f"{backend}: the outer kill must leave room for the verifier"
        )
        if limits["renewable_lease"]:
            # Nothing external forces the numbers here, so the gap carries a
            # whole tool timeout and the ordering holds even if the clamp in
            # reference_agent were removed.
            assert agent - wall >= tool_timeout, (
                f"{backend}: a renewable lease has no excuse for a thin margin"
            )
        else:
            # Keep the sandbox timeout within the account limit.
            assert 0 < agent - wall < tool_timeout, (backend, limits)
            import inspect

            from life_arena.harness import reference_agent

            assert "remaining_wall_clock_sec" in inspect.getsource(
                reference_agent.CreationReferenceAgent._invoke
            ), "a non-renewable lease depends on the clamp; it is gone"

    # Every track ships the arena's six-hour budget, the same number the README
    # states; the launcher only raises it further when a backend allows more.
    for domain in ("video_edit", "interior_3d", "photo_edit", "travel_planning", "shopping"):
        config = tomllib.loads(
            (root / f"tasks/_templates/{domain}/task.toml").read_text("utf-8")
        )
        assert config["agent"]["timeout_sec"] == 21600, domain
        assert config["environment"]["cpus"] == 8, domain
        assert config["environment"]["memory_mb"] == 65536, domain


def test_the_launcher_raises_the_task_s_timeout_for_the_chosen_backend(tmp_path):
    """Leaving the template's number on Docker would cancel every long run."""
    import shutil
    import tomllib
    from pathlib import Path as _Path

    from life_arena.webapp import runner

    root = _Path(__file__).resolve().parents[1]
    template = tomllib.loads(
        (root / "tasks/_templates/interior_3d/task.toml").read_text("utf-8")
    )
    for backend in ("e2b", "docker"):
        task = tmp_path / backend
        shutil.copytree(root / "tasks/_templates/interior_3d", task)
        runner._apply_backend_timeouts(task, backend)
        config = tomllib.loads((task / "task.toml").read_text("utf-8"))
        # Raise only: a backend whose budget is tighter than the template (E2B's
        # one-hour lease) must not shorten a task that is meant to run for six.
        assert config["agent"]["timeout_sec"] == max(
            template["agent"]["timeout_sec"],
            runner.BACKEND_TIMEOUTS[backend]["agent_timeout_sec"],
        ), backend
        # The verifier's own timeout must not be collateral damage.
        assert config["verifier"]["timeout_sec"] == 420
