"""Deterministic checks on the delivered video.

What this file is allowed to measure: whether the artifact exists, is a valid
MP4, has the requested duration/resolution/aspect, is not mostly black, is not
clipping, and satisfies constraints the brief stated in machine-checkable terms.

What it must never measure: aesthetics, pacing, narrative, creativity. Those go
to human pairwise comparison. A number that pretends to score them would be
worse than no number, because it would get optimised against.

The ``flags`` in the details are a different kind of statement from the rewards:
they say "this is definitely wrong", never "this is how good it is". A run that
raises one is still shown and still voted on -- a video lying on its side ought
to lose, and letting the judge say so is more honest than deciding it for them.

Every check yields a float in [0, 1]; Harbor reads them from
``/logs/verifier/reward.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

#: A black run in the middle must be plainly broken, not a normal cut or fade.
#: Leading and trailing runs are reported but exempt because title and credit
#: cards are legitimate creative choices.
MIN_SEVERE_INTERIOR_BLACK_SEC = 2.0
#: dBFS above which we call the master clipped.
CLIP_DBFS = -0.5
#: Peak below this means the track carries no audible signal at all. Not a
#: threshold to tune: -70 dBFS is silence by any measure, and the point is to
#: catch a muted export, not to judge how loud a mix should be.
SILENCE_DBFS = -70.0


def _ffprobe(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        return {}
    return json.loads(proc.stdout or "{}")


def _black_intervals(path: Path) -> list[tuple[float, float]]:
    """Return complete blackdetect intervals as (start, end)."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-i", str(path), "-vf",
         "blackdetect=d=0.2:pix_th=0.10", "-f", "null", "-"],
        capture_output=True, text=True, timeout=900,
    )
    return [
        (float(start), float(end))
        for start, end in re.findall(
            r"black_start:(\d+\.?\d*).*?black_end:(\d+\.?\d*)", proc.stderr
        )
    ]


def _black_diagnostics(path: Path, duration: float) -> tuple[float, list[tuple[float, float]]]:
    if duration <= 0:
        return 1.0, []
    intervals = _black_intervals(path)
    total = sum(max(0.0, end - start) for start, end in intervals)
    severe = max(MIN_SEVERE_INTERIOR_BLACK_SEC, duration * 0.05)
    interior = [
        (start, end) for start, end in intervals
        if start > 0.5 and end < duration - 0.5 and end - start >= severe
    ]
    return min(1.0, total / duration), interior


def _peak_dbfs(path: Path) -> float | None:
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-i", str(path), "-af", "volumedetect",
         "-f", "null", "-"],
        capture_output=True, text=True, timeout=900,
    )
    m = re.search(r"max_volume:\s*(-?\d+\.?\d*) dB", proc.stderr)
    return float(m.group(1)) if m else None


def _rotation(stream: dict[str, Any]) -> int:
    """Degrees ffmpeg will rotate this stream by on decode.

    Phone video is routinely stored landscape with a rotation tag, so the
    stored width/height say the opposite of what a viewer sees. Reading the
    display rotation keeps all geometry checks consistent.
    """
    for entry in stream.get("side_data_list") or []:
        if "rotation" in entry:
            try:
                return int(float(entry["rotation"])) % 360
            except (TypeError, ValueError):
                return 0
    try:
        return int(float((stream.get("tags") or {}).get("rotate", 0))) % 360
    except (TypeError, ValueError):
        return 0


def _display_size(stream: dict[str, Any]) -> tuple[int, int]:
    """Apply the display rotation to the dimensions stored in the video stream."""
    w, h = int(stream.get("width") or 0), int(stream.get("height") or 0)
    return (h, w) if _rotation(stream) in (90, 270) else (w, h)


def _orientation(stream: dict[str, Any]) -> str | None:
    w, h = _display_size(stream)
    if not w or not h:
        return None
    return "square" if w == h else ("portrait" if h > w else "landscape")


def _source_orientations(assets_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not assets_dir.is_dir():
        return out
    for path in sorted(assets_dir.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        video = next(
            (s for s in _ffprobe(path).get("streams", [])
             if s.get("codec_type") == "video"), None
        )
        if video and (orientation := _orientation(video)):
            out[path.name] = orientation
    return out


def verify(output_dir: Path, constraints: dict[str, Any],
           assets_dir: Path | None = None) -> dict[str, Any]:
    final = output_dir / "final.mp4"
    rewards: dict[str, float] = {}
    details: dict[str, Any] = {}

    rewards["export_success"] = 1.0 if final.exists() and final.stat().st_size > 0 else 0.0
    if not rewards["export_success"]:
        # Nothing else is measurable. Report zeros rather than omitting keys, so
        # a failed trial and a passing one have the same shape.
        for key in ("duration_valid", "resolution_valid", "aspect_ratio_valid",
                    "video_stream_valid", "audio_stream_valid", "black_frame_score",
                    "audio_clipping_score", "artifact_complete",
                    "orientation_consistent", "audio_not_silent"):
            rewards[key] = 0.0
        details["error"] = f"{final} missing or empty"
        return {"rewards": rewards, "details": details}

    meta = _ffprobe(final)
    streams = meta.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(meta.get("format", {}).get("duration", 0.0) or 0.0)

    rewards["video_stream_valid"] = 1.0 if video and duration > 0 else 0.0
    rewards["audio_stream_valid"] = 1.0 if audio else 0.0

    lo, hi = constraints.get("duration_range", [0.5, 36000])
    rewards["duration_valid"] = 1.0 if lo <= duration <= hi else 0.0
    details["duration"] = round(duration, 3)
    details["duration_range"] = [lo, hi]

    width, height = _display_size(video or {})
    details["resolution"] = f"{width}x{height}"

    want = constraints.get("resolution")
    rewards["resolution_valid"] = (
        1.0 if want is None else float([width, height] == list(want))
    )

    want_ar = constraints.get("aspect_ratio")  # e.g. [9, 16]
    if want_ar and height:
        actual = width / height
        target = want_ar[0] / want_ar[1]
        rewards["aspect_ratio_valid"] = 1.0 if abs(actual - target) < 0.02 else 0.0
        details["aspect_ratio"] = round(actual, 4)
    else:
        rewards["aspect_ratio_valid"] = 1.0

    black, interior_black = _black_diagnostics(final, duration)
    details["black_ratio"] = round(black, 4)
    details["severe_interior_black_intervals"] = [
        [round(start, 3), round(end, 3)] for start, end in interior_black
    ]
    details["mostly_black"] = black >= 0.95
    rewards["black_frame_score"] = (
        0.0 if interior_black or details["mostly_black"] else 1.0
    )

    if audio:
        peak = _peak_dbfs(final)
        details["peak_dbfs"] = peak
        rewards["audio_clipping_score"] = (
            1.0 if peak is None or peak <= CLIP_DBFS else 0.0
        )
    else:
        rewards["audio_clipping_score"] = 0.0

    # -- negative flags: "this is definitely wrong", never a quality score ----
    flags: list[str] = []

    sources = _source_orientations(assets_dir or Path("/task/assets"))
    details["source_orientations"] = sources
    out_orientation = _orientation(video) if video else None
    details["output_orientation"] = out_orientation
    distinct = set(sources.values()) - {"square"}
    # Only meaningful when the sources agree. The acceptance case deliberately
    # mixes portrait phone clips with a landscape drone shot, and there either
    # choice of canvas is defensible -- flagging it would punish a real
    # decision.
    if len(distinct) == 1 and out_orientation and out_orientation not in distinct | {"square"}:
        flags.append("orientation_mismatch")
    rewards["orientation_consistent"] = 0.0 if "orientation_mismatch" in flags else 1.0

    if audio:
        peak = details.get("peak_dbfs")
        if peak is not None and peak <= SILENCE_DBFS:
            flags.append("silent_audio")
    rewards["audio_not_silent"] = 0.0 if "silent_audio" in flags else 1.0

    details["flags"] = flags

    required = constraints.get("required_artifacts", ["final.mp4"])
    present = [name for name in required if (output_dir / name).exists()]
    rewards["artifact_complete"] = len(present) / len(required) if required else 1.0
    details["artifacts_present"] = present

    return {"rewards": rewards, "details": details}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="creation-verify")
    ap.add_argument("--output-dir", default="/output")
    ap.add_argument("--constraints", default="{}",
                    help="JSON object, or @/path/to/file.json")
    ap.add_argument("--report", default="/logs/verifier/reward.json")
    ap.add_argument("--assets-dir", default="/task/assets",
                    help="source material, for checks that compare against it")
    args = ap.parse_args(argv)

    raw = args.constraints
    if raw.startswith("@"):
        raw = Path(raw[1:]).read_text(encoding="utf-8")
    constraints = json.loads(raw or "{}")

    result = verify(Path(args.output_dir), constraints, Path(args.assets_dir))

    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    # Harbor reads reward.json as a flat {name: number} map.
    report.write_text(json.dumps(result["rewards"], indent=2), encoding="utf-8")
    (report.parent / "verifier_details.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
