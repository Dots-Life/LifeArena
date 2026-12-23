"""The animation question bank builds into Harbor packs the evaluator can load."""
import importlib.util
import json
import tomllib
from pathlib import Path

import pytest
import yaml

from life_arena.evaluation import tasks as task_library

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_animation_tasks", ROOT / "scripts/tasks/build_animation_tasks.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

IMAGE = "registry.example/life-arena@sha256:" + "0" * 64


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """A two-task bank: the repository ships the builder, not a question set."""
    path = tmp_path_factory.mktemp("bank") / "tasks.yaml"
    path.write_text(yaml.safe_dump({"tasks": [
        {"id": "MV01", "title": "MV", "category": builder.MV, "prompt": "测试输入-MV",
         "delivery": {"duration_seconds": None, "width": 1920, "height": 1080, "fps": 24}},
        {"id": "KT01", "title": "知识", "category": "知识解释", "prompt": "测试输入-KT",
         "delivery": {"duration_seconds": 30, "width": 1920, "height": 1080, "fps": 24}},
    ]}, allow_unicode=True), "utf-8")
    return path


@pytest.fixture(scope="module")
def library(tmp_path_factory, source):
    out = tmp_path_factory.mktemp("animation") / "packs"
    builder.build(source, out, IMAGE)
    return out / "tasks"


def test_every_question_becomes_a_loadable_pack(library):
    loaded = {t.task_id: t for t in task_library.load_all(library)}
    assert len(loaded) == 2
    for task_id, task in loaded.items():
        d = library / task_id
        config = tomllib.loads((d / "task.toml").read_text("utf-8"))
        assert task.domain == config["metadata"]["domain"] == "animation"
        assert config["metadata"]["origin"] == "animation-arena"
        assert config["environment"]["docker_image"] == IMAGE
        assert config["verifier"]["environment"]["docker_image"] == IMAGE
        assert (d / "instruction.md").read_text("utf-8") == task.brief + "\n"
        # One prompt per pack: the runtime falls back to harness_prompt.j2 when
        # no harness_prompt-<harness>.j2 exists (runtime/inputs.py).
        assert (d / "harness_prompt.j2").is_file()
        assert not list(d.glob("harness_prompt-*.j2"))
        assert task.assets == ()


def test_song_mv_prompt_allows_audio_and_asks_for_its_source(library):
    mv = (library / "MV01" / "harness_prompt.j2").read_text("utf-8")
    other = (library / "KT01" / "harness_prompt.j2").read_text("utf-8")
    assert "audio-source.json" in mv and "audio-source.json" not in other
    assert "/opt/animation/public-runtime" in mv and "/opt/animation/public-runtime" in other
    assert mv.rstrip().endswith("{{ instruction }}") and other.rstrip().endswith("{{ instruction }}")
    assert "时长由你选择的歌曲片段决定" in (library / "MV01" / "instruction.md").read_text("utf-8")
    constraints = json.loads((library / "MV01" / "tests" / "constraints.json").read_text("utf-8"))
    assert constraints["duration_seconds"] is None


def test_brief_matches_the_panel_format():
    task = {"prompt": "测试输入-AN", "category": "知识与机制解释",
            "delivery": {"duration_seconds": 30, "width": 1920, "height": 1080, "fps": 24}}
    assert builder.brief(task) == "测试输入-AN\n\n成片：30秒，1920×1080，24fps。"


@pytest.mark.parametrize("ids", [None, ["KT01"]])
def test_duplicate_source_ids_rejected_before_packaging(tmp_path, source, ids):
    data = yaml.safe_load(source.read_text("utf-8"))
    data["tasks"].append({**data["tasks"][0], "prompt": "duplicate"})
    bank = tmp_path / "duplicate.yaml"
    bank.write_text(yaml.safe_dump(data), encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="题号重复"):
        builder.build(bank, out, IMAGE, ids=ids)
    assert not out.exists()


def test_refuses_to_overwrite_or_build_unknown_ids(tmp_path, source):
    with pytest.raises(KeyError):
        builder.build(source, tmp_path / "a", IMAGE, ["NOPE"])
    (tmp_path / "b").mkdir()
    with pytest.raises(FileExistsError):
        builder.build(source, tmp_path / "b", IMAGE, ["MV01"])
