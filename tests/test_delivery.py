"""evaluation.delivery：一次 trial 有没有交出完整的成品。"""
from __future__ import annotations

import json

from life_arena.evaluation import delivery


def _box(kind: bytes, body: bytes) -> bytes:
    # 一个 box 的长度字段含 8 字节头本身
    return (8 + len(body)).to_bytes(4, "big") + kind + body


MP4 = _box(b"ftyp", b"isom" + b"\0" * 8) + _box(b"mdat", b"\0" * 4096) + _box(b"moov", b"\0" * 256)


def _run(tmp_path, *, exception=None, rewards=None, files=None):
    run = tmp_path / "trial"
    out = run / "artifacts" / "output"
    out.mkdir(parents=True)
    info = {"exception_type": exception} if exception else None
    (run / "result.json").write_text(json.dumps({"exception_info": info}))
    if rewards is not None:
        (run / "verifier").mkdir()
        (run / "verifier" / "reward.json").write_text(json.dumps(rewards))
    for name, data in (files or {}).items():
        (out / name).write_bytes(data)
    return run


def test_a_truncated_mp4_does_not_count_as_a_deliverable(tmp_path):
    """下载中途停下、没报错时，最终路径上是一份大小像样但缺索引的文件。"""
    whole = tmp_path / "final.mp4"
    # 不做 faststart 的编码器把索引 moov 放在最后，所以截断在媒体之后任何位置都会丢索引
    whole.write_bytes(MP4)
    assert delivery.mp4_is_complete(whole)
    whole.write_bytes(MP4[: len(MP4) - 200])
    assert not delivery.mp4_is_complete(whole)


def test_a_box_claiming_more_than_the_file_holds_is_incomplete(tmp_path):
    final = tmp_path / "final.mp4"
    final.write_bytes((4096).to_bytes(4, "big") + b"moov" + b"\0" * 64)
    assert not delivery.mp4_is_complete(final)


def test_a_clean_run_with_a_whole_video_is_delivered(tmp_path):
    verdict = delivery.judge(_run(tmp_path, files={"final.mp4": MP4}), "video_edit")
    assert verdict.keep and verdict.artifacts == ("final.mp4",)


def test_a_cut_off_run_counts_only_when_the_verifier_scored_everything(tmp_path):
    run = _run(tmp_path, exception="AgentTimeoutError", rewards={"a": 1, "b": 0},
               files={"final.mp4": MP4})
    assert not delivery.judge(run, "video_edit").keep
    (run / "verifier" / "reward.json").write_text(json.dumps({"a": 1, "b": 1}))
    assert delivery.judge(run, "video_edit").keep


def test_the_verifier_can_veto_a_broken_export(tmp_path):
    run = _run(tmp_path, rewards={"export_success": 0}, files={"final.mp4": MP4})
    verdict = delivery.judge(run, "video_edit")
    assert not verdict.keep and "export_success" in verdict.reason


def test_an_interior_delivery_needs_its_model_project_and_extra_views(tmp_path):
    glb = b"glTF" + b"\0" * (100 * 1024)
    files = {"final.png": b"png", "scene.glb": glb, "view_1.png": b"png"}
    run = _run(tmp_path, files=files)
    assert not delivery.judge(run, "interior_3d").keep  # 少了 scene.blend
    (run / "artifacts/output/scene.blend").write_bytes(b"blend")
    assert delivery.judge(run, "interior_3d").keep
    (run / "artifacts/output/scene.glb").write_bytes(b"glTF" + b"\0" * 10)  # 小于下限，算导出坏了
    assert not delivery.judge(run, "interior_3d").keep


def test_an_unknown_domain_is_never_delivered(tmp_path):
    verdict = delivery.judge(_run(tmp_path, files={"final.mp4": MP4}), "no_such_domain")
    assert not verdict.keep
