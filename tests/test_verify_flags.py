"""Check video geometry and diagnostic flags independently of human preferences."""

import shutil
import subprocess

import pytest

from life_arena.domains.video_edit.verify import verify

needs_media_tools = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg and ffprobe"
)


def _clip(path, w, h, *, rotate=None, silent=False, seconds=1):
    tone = "anullsrc=r=44100:cl=stereo" if silent else "sine=f=440:r=44100"
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "lavfi", "-i", f"testsrc=size={w}x{h}:rate=15:duration={seconds}",
           "-f", "lavfi", "-i", tone, "-t", str(seconds),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"]
    if rotate is not None:
        cmd += ["-metadata:s:v:0", f"rotate={rotate}"]
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path


def _run(tmp_path, sources, output):
    assets, out = tmp_path / "assets", tmp_path / "out"
    assets.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    for i, (w, h, rot) in enumerate(sources):
        _clip(assets / f"src{i}.mp4", w, h, rotate=rot)
    _clip(out / "final.mp4", *output[:2], rotate=output[2], silent=len(output) > 3)
    return verify(out, {}, assets)


@needs_media_tools
def test_portrait_sources_landscape_export_is_flagged(tmp_path):
    r = _run(tmp_path, [(1080, 1920, None)], (1920, 1080, None))
    assert "orientation_mismatch" in r["details"]["flags"]
    assert r["rewards"]["orientation_consistent"] == 0.0


@needs_media_tools
def test_matching_orientation_is_not_flagged(tmp_path):
    r = _run(tmp_path, [(1080, 1920, None)], (1080, 1920, None))
    assert r["details"]["flags"] == []


@pytest.mark.parametrize("stream,expected", [
    ({"width": 1920, "height": 1080}, "landscape"),
    ({"width": 1080, "height": 1920}, "portrait"),
    ({"width": 1080, "height": 1080}, "square"),
    # A stream-copy export of phone footage: stored landscape, displays
    # portrait. `ffprobe stream=width,height` prints 3840x2160 here and the
    # export is still correct -- this pair is the whole point of the check.
    ({"width": 3840, "height": 2160,
      "side_data_list": [{"rotation": -90}]}, "portrait"),
    ({"width": 3840, "height": 2160,
      "side_data_list": [{"rotation": 180}]}, "landscape"),
    # Pre-7.x files carry it as a tag instead.
    ({"width": 1920, "height": 1080, "tags": {"rotate": "270"}}, "portrait"),
    ({"width": 0, "height": 0}, None),
])
def test_orientation_reads_rotation_not_stored_size(stream, expected):
    from life_arena.domains.video_edit.verify import _orientation
    assert _orientation(stream) == expected


@pytest.mark.parametrize("metadata,portrait", [
    ({}, False),
    ({"side_data_list": [{"rotation": 90}]}, True),
    ({"side_data_list": [{"rotation": 180}]}, False),
    ({"side_data_list": [{"rotation": 270}]}, True),
    ({"side_data_list": [{"rotation": -90}]}, True),
    ({"tags": {"rotate": "90"}}, True),
])
def test_resolution_and_aspect_ratio_use_display_size(tmp_path, monkeypatch, metadata, portrait):
    from life_arena.domains.video_edit import verify as module

    (tmp_path / "final.mp4").write_bytes(b"fixture")
    stream = {"codec_type": "video", "width": 1920, "height": 1080, **metadata}
    probe = {"streams": [stream], "format": {"duration": "10"}}
    monkeypatch.setattr(module, "_ffprobe", lambda _: probe)
    monkeypatch.setattr(module, "_black_intervals", lambda _: [])
    constraints = {"resolution": [1080, 1920], "aspect_ratio": [9, 16]}
    result = verify(tmp_path, constraints, tmp_path / "assets")
    assert result["details"]["output_orientation"] == ("portrait" if portrait else "landscape")
    assert result["details"]["resolution"] == ("1080x1920" if portrait else "1920x1080")
    assert result["rewards"]["resolution_valid"] == float(portrait)
    assert result["rewards"]["aspect_ratio_valid"] == float(portrait)


@needs_media_tools
def test_mixed_sources_never_flag_orientation(tmp_path):
    """The acceptance case mixes portrait phone clips with a landscape drone
    shot. Either canvas is a real decision, so we must not punish one."""
    sources = [(1080, 1920, None), (1920, 1080, None)]
    for out in [(1080, 1920, None), (1920, 1080, None)]:
        assert _run(tmp_path, sources, out)["details"]["flags"] == []


@needs_media_tools
def test_silent_master_is_flagged(tmp_path):
    r = _run(tmp_path, [(1080, 1920, None)], (1080, 1920, None, "silent"))
    assert "silent_audio" in r["details"]["flags"]
    assert r["rewards"]["audio_not_silent"] == 0.0


@needs_media_tools
def test_flags_do_not_touch_the_quality_rewards(tmp_path):
    """A flagged run still passes the gate: it is shown, and a human votes."""
    r = _run(tmp_path, [(1080, 1920, None)], (1920, 1080, None))
    assert r["rewards"]["export_success"] == 1.0
    assert r["rewards"]["video_stream_valid"] == 1.0


def test_black_titles_and_credits_are_not_treated_as_damage(monkeypatch, tmp_path):
    from life_arena.domains.video_edit import verify as module

    monkeypatch.setattr(module, "_black_intervals", lambda _: [(0, 8), (52, 60)])
    ratio, interior = module._black_diagnostics(tmp_path / "unused.mp4", 60)
    assert ratio == 16 / 60
    assert interior == []


def test_severe_black_run_in_the_middle_is_still_caught(monkeypatch, tmp_path):
    from life_arena.domains.video_edit import verify as module

    monkeypatch.setattr(module, "_black_intervals", lambda _: [(20, 26)])
    _, interior = module._black_diagnostics(tmp_path / "unused.mp4", 60)
    assert interior == [(20, 26)]


def test_almost_entirely_black_video_is_not_exempt_as_titles(monkeypatch, tmp_path):
    from life_arena.domains.video_edit import verify as module

    monkeypatch.setattr(module, "_black_intervals", lambda _: [(0, 59)])
    ratio, interior = module._black_diagnostics(tmp_path / "unused.mp4", 60)
    assert ratio > 0.95
    assert interior == []  # the separate mostly_black guard catches this case
