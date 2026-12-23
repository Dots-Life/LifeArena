"""The video track exposes one shell with a fixed tool schema."""

import pytest

from life_arena.domains.video_edit.tools import (
    TOOLSET,
    ToolContext,
    ToolError,
    dispatch,
    toolset_fingerprint,
)


# -- the action space ------------------------------------------------------


def test_the_only_tool_is_a_shell():
    # The whole design rests on this: no vocabulary of ours between the model
    # and the material. A second tool here means someone reintroduced one.
    assert TOOLSET.names == ["bash"]


def test_the_shell_can_return_images_without_adding_an_editing_tool():
    spec = TOOLSET.get("bash")
    assert spec.returns_images is True
    image_paths = spec.parameters["properties"]["image_paths"]
    assert image_paths["type"] == "array"
    assert image_paths["items"]["type"] == "string"


def test_fingerprint_is_stable_and_non_empty():
    assert toolset_fingerprint() == toolset_fingerprint()
    assert len(toolset_fingerprint()) == 16


def test_unknown_tool_lists_the_valid_ones(tmp_path):
    ctx = ToolContext(tmp_path, tmp_path, tmp_path)
    with pytest.raises(ToolError, match="bash"):
        dispatch(ctx, "insert_clip", {})


def test_typo_in_an_argument_name_is_rejected_not_ignored(tmp_path):
    # Silently dropping an unknown kwarg would let a model believe it set a
    # timeout when it did nothing.
    ctx = ToolContext(tmp_path, tmp_path, tmp_path)
    with pytest.raises(ToolError, match="timout_sec"):
        dispatch(ctx, "bash", {"command": "true", "timout_sec": 5})


def test_missing_required_argument_is_named(tmp_path):
    ctx = ToolContext(tmp_path, tmp_path, tmp_path)
    with pytest.raises(ToolError, match="command"):
        dispatch(ctx, "bash", {})


def test_empty_command_is_refused(tmp_path):
    ctx = ToolContext(tmp_path, tmp_path, tmp_path)
    with pytest.raises(ToolError, match="empty"):
        dispatch(ctx, "bash", {"command": "   "})


def test_image_paths_must_be_absolute(tmp_path):
    ctx = ToolContext(tmp_path, tmp_path, tmp_path)
    with pytest.raises(ToolError, match="absolute"):
        dispatch(ctx, "bash", {"command": "true", "image_paths": ["frame.jpg"]})


def test_bash_returns_exit_code_and_streams(tmp_path):
    ctx = ToolContext(tmp_path, tmp_path, tmp_path)
    out = dispatch(ctx, "bash", {"command": "echo hi; echo oops >&2; exit 3"})
    assert out["exit_code"] == 3
    assert "hi" in out["stdout"]
    assert "oops" in out["stderr"]


def test_runaway_output_is_truncated_not_returned_whole(tmp_path):
    from life_arena.domains.video_edit.tools import MAX_SHELL_OUTPUT

    ctx = ToolContext(tmp_path, tmp_path, tmp_path)
    out = dispatch(ctx, "bash", {"command": "head -c 200000 /dev/zero | tr '\\0' 'x'"})
    assert len(out["stdout"]) < MAX_SHELL_OUTPUT + 200


def test_timeout_is_reported_rather_than_hanging(tmp_path):
    ctx = ToolContext(tmp_path, tmp_path, tmp_path)
    out = dispatch(ctx, "bash", {"command": "sleep 5", "timeout_sec": 1})
    assert out["timed_out"] is True
