"""创建任务的素材契约：合法空输入、目录保持、路径冲突与缺失文件。"""

import hashlib
import json

import pytest
from harbor.models.task.task import Task
from life_arena.webapp import runner
from life_arena.webapp.asset_store import StoredAsset
from life_arena.webapp.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "store")


def asset(tmp_path, name, content=b"source material"):
    digest = hashlib.sha256(content).hexdigest()
    blob = tmp_path / digest
    if blob.exists():
        assert blob.read_bytes() == content
    else:
        blob.write_bytes(content)
        blob.chmod(0o444)
    return StoredAsset(digest[:16], name, digest, len(content), blob)


def create(store, uploads, **options):
    return runner.create_task(
        store, task_id="fixture", domain_key="interior_3d",
        brief="测试输入-3D。", uploads=uploads,
        harness="claude-code", sandbox="docker", image="registry.test/3d:fixed",
        **options,
    )


def test_explicit_empty_asset_task_is_a_valid_harbor_task(store):
    directory = create(store, [], allow_empty_assets=True)
    manifest = json.loads((directory / "arena_task.json").read_text())
    assert manifest["assets"] == []
    task = Task(directory)
    assert "测试输入-3D" in task.instruction
    assert task.config.environment.docker_image == "registry.test/3d:fixed"
    assert (directory / "harness_prompt.j2").is_file()


def test_upload_entry_still_requires_assets_unless_explicit(store):
    with pytest.raises(runner.RunnerError, match="至少上传一个素材"):
        create(store, [])


def test_package_paths_and_material_bytes_survive_creation(store, tmp_path):
    files = [
        asset(tmp_path, "scene/start.blend", b"blend with //textures/albedo.png"),
        asset(tmp_path, "scene/textures/albedo.png", b"texture"),
        asset(tmp_path, "scene/textures/material.mtlx", b"<materialx/>"),
    ]
    directory = create(store, files, preserve_asset_paths=True)
    manifest = json.loads((directory / "arena_task.json").read_text())
    assert [a["filename"] for a in manifest["assets"]] == [a.filename for a in files]
    assets = directory / "environment/assets"
    for source in files:
        target = assets / source.filename
        assert target.read_bytes() == source.blob_path.read_bytes()
        assert target.stat().st_ino == source.blob_path.stat().st_ino
    assert (assets / "scene/start.blend").parent.joinpath("textures/albedo.png").read_bytes() == b"texture"
    assert Task(directory).config.environment.docker_image == "registry.test/3d:fixed"


@pytest.mark.parametrize("name", [
    "", ".", "../outside.png", "/tmp/outside.png", "a/../../outside.png",
    "a\\b.png", "a//b.png", "a/./b.png", "a/", "a\x00b.png",
])
def test_package_rejects_unsafe_or_noncanonical_paths(store, tmp_path, name):
    with pytest.raises(runner.RunnerError, match="invalid task asset path"):
        create(store, [asset(tmp_path, name)], preserve_asset_paths=True)


@pytest.mark.parametrize("names", [
    ("textures/a.png", "textures/a.png"),
    ("textures", "textures/a.png"),
    ("textures/a.png", "textures"),
])
def test_package_rejects_duplicate_and_file_directory_conflicts(store, tmp_path, names):
    files = [asset(tmp_path, name) for name in names]
    with pytest.raises(runner.RunnerError, match="conflicting task asset path"):
        create(store, files, preserve_asset_paths=True)


def test_declared_but_missing_asset_is_not_treated_as_empty(store, tmp_path):
    missing = StoredAsset("missing", "scene/input.blend", "0" * 64, 1, tmp_path / "absent")
    with pytest.raises(FileNotFoundError):
        create(store, [missing], preserve_asset_paths=True, allow_empty_assets=True)


def test_default_upload_still_sanitizes_and_disambiguates(store, tmp_path):
    source = asset(tmp_path, "nested/参考图.png")
    directory = create(store, [source, source, source])
    rows = json.loads((directory / "arena_task.json").read_text())["assets"]
    names = [row["filename"] for row in rows]
    assert len(set(names)) == 3
    assert names[0] == "参考图.png"
    assert all("/" not in name for name in names)


def test_default_upload_still_checks_domain_extensions(store, tmp_path):
    with pytest.raises(runner.RunnerError, match="不接受"):
        create(store, [asset(tmp_path, "material.mtlx")])
