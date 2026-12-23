"""External inputs build through the site's task path."""
import hashlib
import importlib.util
import json
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_tasks", ROOT / "scripts/tasks/build_tasks.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


@pytest.mark.parametrize("domain", ["interior_3d", "travel_planning", "photo_edit", "video_edit"])
def test_packaged_verifier_stays_offline(tmp_path, domain):
    from life_arena.core import network_policy

    source = tmp_path / "tasks.yaml"
    source.write_text(yaml.safe_dump({"domain": domain, "tasks": [{"id": "T1", "brief": "fixture"}]}))
    task = builder.build(domain, tmp_path / "out", source=source)[0]
    config = tomllib.loads((task / "task.toml").read_text())
    verifier = config["verifier"]["environment"]
    assert verifier["network_mode"] == "no-network"
    assert not verifier.get("allowed_hosts")
    agent = config["environment"]
    if domain == "travel_planning":
        assert agent["network_mode"] == "public"
        assert not agent.get("allowed_hosts")
    else:
        assert agent["network_mode"] == "allowlist"
        assert agent["allowed_hosts"] == list(network_policy.flat())


def test_wrong_domain_rejected_before_packaging(tmp_path):
    source = tmp_path / "tasks.yaml"
    source.write_text(yaml.safe_dump({"domain": "video_edit", "tasks": [{"id": "T1", "brief": "fixture"}]}))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="interior_3d.*video_edit"):
        builder.build("interior_3d", out, source=source)
    assert not out.exists()


def test_duplicate_selected_ids_rejected_before_packaging(tmp_path):
    source = tmp_path / "tasks.yaml"
    source.write_text(yaml.safe_dump({"domain": "video_edit", "tasks": [{"id": "T1", "brief": "fixture"}]}))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="题号重复"):
        builder.build("video_edit", out, source=source, ids=["T1", "T1"])
    assert not out.exists()


def test_travel_builds_with_the_site_prompt(tmp_path):
    from life_arena.harness import prompts

    source = tmp_path / "tasks.yaml"
    source.write_text(yaml.safe_dump({"domain": "travel_planning", "tasks": [{
        "id": "TR003", "brief": "测试输入-TR"}]}, allow_unicode=True), "utf-8")
    written = builder.build("travel_planning", tmp_path / "out", source=source,
                            image="registry.example/t@sha256:" + "0" * 64, ids=["TR003"])
    task = written[0]
    assert (task / "harness_prompt.j2").read_text("utf-8") == prompts.build_installed_harness_template(
        backend="docker", domain="travel_planning")
    assert json.loads((task / "arena_task.json").read_text())["task_id"] == "TR003"


def test_travel_json_uses_the_same_package_as_yaml(tmp_path):
    source = tmp_path / "travel.json"
    row = {"id": "fixture-01", "instruction": "测试输入-TR"}
    source.write_text(json.dumps([row]), "utf-8")
    bank = tmp_path / "travel.yaml"
    bank.write_text(yaml.safe_dump({"domain": "travel_planning", "tasks": [
        {"id": row["id"], "brief": row["instruction"]}]}), "utf-8")
    image = "registry.example/travel:fixture"
    expected = builder.build("travel_planning", tmp_path / "yaml", source=bank, image=image)[0]
    (tmp_path / "assets.jsonl").write_text(json.dumps({"id": row["id"], "assets": [
        {"filename": "other.jpg"}]}), "utf-8")
    out = tmp_path / "json"
    assert builder.main(["--track", "travel_planning", "--source", str(source),
                         "--image", image, "--out", str(out)]) == 0
    actual = out / "tasks" / row["id"]
    for name in ("arena_task.json", "instruction.md", "harness_prompt.j2", "task.toml"):
        assert (actual / name).read_bytes() == (expected / name).read_bytes()

    source.write_text(json.dumps([row, row]), "utf-8")
    with pytest.raises(ValueError, match="题号重复"):
        builder.build("travel_planning", tmp_path / "duplicate", source=source)


def _one_photo_bank(tmp_path, content: bytes, sha: str):
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "tasks.yaml"
    source.write_text(yaml.safe_dump({"domain": "photo_edit", "tasks": [{
        "id": "PE99", "brief": "测试输入-PE",
        "assets": [{"filename": "photo_01.jpg", "sha256": sha, "size": len(content)}]}]},
        allow_unicode=True), "utf-8")
    assets = tmp_path / "assets" / "PE99"
    assets.mkdir(parents=True)
    (assets / "photo_01.jpg").write_bytes(content)
    return source, tmp_path / "assets"


def test_assets_are_checked_against_the_bank(tmp_path):
    content = b"\xff\xd8\xff" + b"0" * 64
    source, assets = _one_photo_bank(tmp_path, content, hashlib.sha256(content).hexdigest())
    task = builder.build("photo_edit", tmp_path / "out", assets_dir=assets, source=source)[0]
    assert (task / "environment" / "assets" / "photo_01.jpg").read_bytes() == content

    bad_source, bad_assets = _one_photo_bank(tmp_path / "bad", content, "0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        builder.build("photo_edit", tmp_path / "bad-out", assets_dir=bad_assets, source=bad_source)


def test_asset_manifest_is_read_beside_external_yaml(tmp_path):
    source = tmp_path / "input.yaml"
    source.write_text(yaml.safe_dump({"domain": "photo_edit", "tasks": [
        {"id": "a", "brief": "fixture-a"}, {"id": "b", "brief": "fixture-b", "assets": [{"filename": "b.jpg"}]}
    ]}), "utf-8")
    entry = {"filename": "a.jpg", "size": 1, "sha256": "0" * 64}
    source.with_name("assets.jsonl").write_text(json.dumps({"id": "a", "assets": [entry]}), "utf-8")
    _, registered = builder.load("photo_edit", source)
    assert registered == {"a": [entry], "b": [{"filename": "b.jpg"}]}
    with pytest.raises(FileNotFoundError, match="a.jpg"):
        builder.build("photo_edit", tmp_path / "out", source=source, assets_dir=tmp_path)
    assert not (tmp_path / "out").exists()


def test_build_help_lists_only_public_track_ids(capsys):
    with pytest.raises(SystemExit) as exit_info:
        builder.main(["--help"])
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "{interior_3d,travel_planning,photo_edit,video_edit}" in help_text
    assert "_v2" not in help_text
