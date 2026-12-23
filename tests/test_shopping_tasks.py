"""The shopping builder packages external inputs for evaluation."""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from life_arena.evaluation import tasks as task_library

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/tasks/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = _load("build_shopping_tasks")


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    """A two-task bank: the repository ships the builder, not a question set."""
    source = tmp_path_factory.mktemp("bank") / "tasks.yaml"
    source.write_text(yaml.safe_dump({"tasks": [
        {"id": "SH01", "title": "比价", "prompt": "测试输入-SH01"},
        {"id": "SH02", "title": "尺寸", "prompt": "测试输入-SH02"},
    ]}, allow_unicode=True), "utf-8")
    out = tmp_path_factory.mktemp("shopping") / "pack"
    builder.build(source, out)
    return out


def test_every_question_becomes_a_loadable_pack(pack):
    loaded = {t.task_id: t for t in task_library.load_all(pack / "agent" / "input")}
    manifest = json.loads((pack / "agent" / "import-manifest.json").read_text())
    assert len(loaded) == 2 and sorted(loaded) == sorted(manifest["task_ids"])
    for task_id, task in loaded.items():
        d = pack / "agent" / "input" / task_id
        assert task.domain == "shopping" and task.assets == ()
        assert (d / "instruction.md").read_text("utf-8") == task.brief
        assert (d / "harness_prompt.j2").read_text("utf-8").startswith("{{ instruction }}")
    assert not (pack / "operator").exists()


@pytest.mark.parametrize("ids", [None, ["SH01"]])
def test_duplicate_source_ids_rejected_before_packaging(tmp_path, ids):
    bank = tmp_path / "duplicate.yaml"
    bank.write_text(yaml.safe_dump({"tasks": [
        {"id": "SH01", "prompt": "first"}, {"id": "SH01", "prompt": "second"},
    ]}), encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="题号重复"):
        builder.build(bank, out, ids=ids)
    assert not out.exists()


def test_tool_list_matches_the_service_contract():
    tools = json.loads((ROOT / "tasks/_templates/shopping/tools.json").read_text("utf-8"))
    assert [t["name"] for t in tools] == ["search_ecom", "fetch_product", "search_smzdm"]
    assert tools[1]["inputSchema"]["properties"]["product_ids"]["maxItems"] == 12
    for tool in tools:
        assert tool["inputSchema"]["type"] == "object"
