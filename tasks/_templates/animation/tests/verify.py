"""Technical checks for an animation deliverable. Artistic quality is left to human judges.

Writes /logs/verifier/reward.json with ``technical_pass`` (1.0 only if every
check passes) and verifier_details.json with each check and the ffprobe data.

Checks: /output/final.mp4 is H.264 yuv420p at the requested size and frame
rate, the duration matches (song MVs only need a positive duration), any audio
is AAC, the whole file decodes, and /output/project holds source code plus a
README with reproduction steps. Song MVs must carry an audio track; their
audio-source.json record is advisory and never fails the task.
"""
import fractions
import json
import pathlib
import re
import subprocess

SOURCE_SUFFIXES = {".js", ".mjs", ".cjs", ".ts", ".tsx", ".html", ".svg", ".py", ".jsx", ".css"}

c = json.loads(pathlib.Path("/tests/constraints.json").read_text())
root = pathlib.Path("/artifacts/output")
if not root.exists():
    root = pathlib.Path("/output")
checks: dict[str, bool] = {}
details: dict = {}
video_path = root / "final.mp4"
try:
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(video_path)],
        capture_output=True, text=True, check=True, timeout=60).stdout)
    video = next(s for s in probe["streams"] if s["codec_type"] == "video")
    checks["video_format"] = video.get("codec_name") == "h264" and video.get("pix_fmt") == "yuv420p"
    checks["dimensions"] = video["width"] == c["width"] and video["height"] == c["height"]
    checks["frame_rate"] = abs(float(fractions.Fraction(video["avg_frame_rate"])) - c["fps"]) < 0.01
    duration = float(video.get("duration", probe["format"]["duration"]))
    if c["duration_seconds"] is None:
        checks["duration"] = duration > 0
    else:
        checks["duration"] = abs(duration - c["duration_seconds"]) <= max(0.1, 1 / c["fps"])
    audio = [s for s in probe["streams"] if s["codec_type"] == "audio"]
    checks["optional_audio_format"] = all(s["codec_name"] == "aac" for s in audio)
    if c["duration_seconds"] is None:  # song MV
        checks["required_song_audio"] = bool(audio)
        # Provenance is advisory: a missing or invalid record never fails the artwork.
        provenance: dict = {}
        try:
            source = json.loads((root / "project/audio-source.json").read_text())
            provenance["metadata_complete"] = (
                bool(source.get("source_url")) and bool(source.get("recording_version"))
                and bool(re.fullmatch("[a-fA-F0-9]{64}", str(source.get("sha256", "")))))
            start, end = float(source["start_seconds"]), float(source["end_seconds"])
            provenance["clip_duration_matches"] = (
                start >= 0 and end > start
                and abs(duration - (end - start)) <= max(0.15, 1 / c["fps"]))
        except Exception as metadata_error:
            provenance["metadata_complete"] = False
            provenance["note"] = str(metadata_error)
        details["audio_provenance_advisory"] = provenance

    decoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-i", str(video_path), "-f", "null", "-"],
        capture_output=True, text=True, timeout=240)
    checks["decodable"] = decoded.returncode == 0
    details.update(duration=duration, video=video, decode_stderr=decoded.stderr[-2000:])
except Exception as error:
    checks["readable_video"] = False
    details["error"] = str(error)

project = root / "project"
checks["source_project"] = project.is_dir() and any(
    p.is_file() and p.suffix.lower() in SOURCE_SUFFIXES for p in project.rglob("*"))
checks["reproduction_notes"] = project.is_dir() and any(
    p.is_file() and p.name.lower().startswith("readme") for p in project.iterdir())

log = pathlib.Path("/logs/verifier")
log.mkdir(parents=True, exist_ok=True)
(log / "reward.json").write_text(json.dumps({"technical_pass": float(all(checks.values()))}))
(log / "verifier_details.json").write_text(json.dumps(
    {"checks": checks, "details": details, "artistic_quality_assessed": False},
    ensure_ascii=False, indent=2))
print(json.dumps(checks))
