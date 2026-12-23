"""Optional photo imports keep naming, ordering and required delivery separate."""

from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from life_arena.webapp import domains


def _image(path: Path) -> None:
    Image.new("RGB", (8, 8), "red").save(path)


@pytest.fixture
def output_dir(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    return output


@pytest.mark.parametrize("hero", ["final.jpg", "final.JPEG", "final.PNG", "final.WeBp"])
def test_photo_hero_only_has_no_extras(output_dir, hero):
    _image(output_dir / hero)
    assert domains.PHOTO_EDIT.artifact.extra_glob == ""
    assert domains.collect_extra_artifacts(domains.PHOTO_EDIT, output_dir) == []


def test_photo_formats_and_large_numbers_have_numeric_order(output_dir):
    for name in ("final.jpg", "final.JPEG", "final.PNG", "final.webp"):
        _image(output_dir / name)
    expected = ["final_02.jpg", "final_03.JPEG", "final_10.PnG",
                "final_99.WeBp", "final_100.JPG"]
    for name in reversed(expected):
        _image(output_dir / name)
    assert domains.collect_extra_artifacts(domains.PHOTO_EDIT, output_dir) == [
        output_dir / name for name in expected
    ]


def test_photo_gaps_and_equal_numbers_use_filename_tiebreak(output_dir):
    _image(output_dir / "final.jpg")
    expected = ["final_002.webp", "final_02.jpg", "final_02.png",
                "final_07.jpeg", "final_10.png"]
    for name in reversed(expected):
        _image(output_dir / name)
    assert domains.collect_extra_artifacts(domains.PHOTO_EDIT, output_dir) == [
        output_dir / name for name in expected
    ]


def test_photo_ignores_reserved_numbers_nonimages_backups_and_empty_files(output_dir):
    for name in ("final.jpg", "final_00.png", "final_01.jpg", "final_2.jpg",
                 "Final_16.jpg", "FINAL_17.png", "final_14.tiff", "final_15.gif",
                 "final_20_backup.png", "backup_final_21.png", "final_02.webp"):
        _image(output_dir / name)
    for name in ("final_18.txt", "final_19.jpg.bak", "final_25.mp4"):
        (output_dir / name).write_bytes(b"not an image")
    (output_dir / "final_22.jpg").mkdir()
    _image(output_dir / "final_22.jpg" / "final_23.jpg")
    (output_dir / "final_24.jpg").touch()
    assert domains.collect_extra_artifacts(domains.PHOTO_EDIT, output_dir) == [
        output_dir / "final_02.webp"
    ]


def test_photo_without_unnumbered_hero_keeps_existing_helper_semantics(output_dir):
    for name in ("final_00.jpg", "final_01.png", "final_02.jpg", "final_100.webp"):
        _image(output_dir / name)
    assert domains.collect_extra_artifacts(domains.PHOTO_EDIT, output_dir) == []


@pytest.mark.parametrize("is_file", [False, True])
def test_photo_missing_or_nondirectory_output_is_empty(tmp_path, is_file):
    output = tmp_path / "output"
    if is_file:
        output.write_bytes(b"not a directory")
    assert domains.collect_extra_artifacts(domains.PHOTO_EDIT, output) == []


def test_photo_review_alias_uses_task_template(output_dir):
    spec = replace(domains.PHOTO_EDIT, key="retouch_review", available=False)
    _image(output_dir / "final.jpg")
    _image(output_dir / "final_03.PNG")
    assert spec.to_json()["task_template"] == "photo_edit" and spec.artifact.extra_glob == ""
    assert domains.collect_extra_artifacts(spec, output_dir) == [output_dir / "final_03.PNG"]


@pytest.mark.parametrize("spec,prefix", [
    (domains.INTERIOR_3D, "view"), (domains.get("interior_3d_v2"), "view"),
    (domains.TRAVEL_PLANNING, "page"),
])
def test_other_domains_keep_glob_order_and_empty_candidates(output_dir, spec, prefix):
    _image(output_dir / spec.artifact.filename)
    _image(output_dir / "final_02.jpg")
    for number in (2, 10, 1):
        (output_dir / f"{prefix}_{number}.png").write_bytes(b"image" if number != 2 else b"")
    (output_dir / f"{prefix}_3.png").mkdir()
    (output_dir / f"{prefix}_4.jpg").write_bytes(b"wrong extension")
    expected = [output_dir / f"{prefix}_{number}.png" for number in (1, 10, 2)]
    assert domains.collect_extra_artifacts(spec, output_dir) == expected


def test_other_domain_glob_excludes_its_primary(output_dir):
    spec = replace(
        domains.INTERIOR_3D, artifact=replace(domains.INTERIOR_3D.artifact, extra_glob="*.png"),
    )
    for name in ("final.png", "view_02.png"):
        _image(output_dir / name)
    assert domains.collect_extra_artifacts(spec, output_dir) == [output_dir / "view_02.png"]


def test_domain_without_extras_has_no_candidates(output_dir):
    (output_dir / "final.mp4").write_bytes(b"video")
    _image(output_dir / "final_02.png")
    assert domains.collect_extra_artifacts(domains.VIDEO_EDIT, output_dir) == []
