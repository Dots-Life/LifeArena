"""Deterministic checks on the delivered render.

The video verifier's rules apply unchanged, and they are worth restating
because they are what stops this file growing into a judge:

What this may measure: whether the artifact exists, is a valid image, has the
requested resolution and aspect, is not blank, is not blown out, is opaque, and
whether the record of how it was made came with it.

What it must never measure: whether the room is well composed, whether the
palette works, whether the furniture suits the brief. Those go to human
pairwise comparison. A number pretending to score them would be worse than no
number, because it would get optimised against -- and in this domain the
temptation is sharper than in video, because "how many objects" and "how bright"
look like quality and are not.

Thresholds are set where a *human would not disagree*, not where a good render
sits. A dark, moody interior is a real choice, so darkness is not penalised;
only pure-black and pure-white pixel counts are, because those are clipped
data, not a look. This is the same reason the video verifier counts pure black
frames rather than "too dark" ones.

Every check yields a float in [0, 1]; Harbor reads them from
``/logs/verifier/reward.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import math
import sys
from pathlib import Path
from typing import Any

#: A render with less variation than this is not a picture of a room. Set far
#: below anything a real render reaches: a flat grey world background alone
#: scores ~0, an empty white studio ~1, while even a plain wall lit by one lamp
#: is above 6. It catches "Cycles produced nothing", not "this is boring".
MIN_LUMA_STD = 2.0
#: Fully clipped pixels, as a fraction. Blown highlights are the classic
#: mis-set sun: an interior lit at 100x comes back mostly pure white. Pure
#: black at this scale means the camera is inside geometry or there are no
#: lights at all. Both are broken renders, not dark or bright ones.
MAX_BLOWN_FRACTION = 0.30
MAX_CRUSHED_FRACTION = 0.60
#: Transparent pixels, as a fraction. Blender's film_transparent is on in many
#: templates; left on, an interior render comes back with the world cut out and
#: composites onto whatever the viewer's page happens to be.
MAX_TRANSPARENT_FRACTION = 0.05

#: Blender's factory-startup camera. An entrant that never placed a camera
#: renders the default three-quarter view from outside the origin, which for an
#: interior brief is definitely wrong rather than merely unusual.
DEFAULT_CAMERA_LOCATION = (7.3589, -6.9258, 4.9583)
CAMERA_MOVED_EPSILON = 0.05


def _load_image(path: Path) -> tuple[Any, Any] | tuple[None, None]:
    """Return (PIL image, numpy array), or (None, None) if it will not decode.

    A missing Pillow is deliberately *not* folded into that None: it is our
    image being wrong, not the entrant's render being broken, and scoring it
    zero would file our bug under their name. The verifier image installs both,
    so an ImportError here means the image was built wrong and the trial should
    say so instead of quietly failing the run.
    """
    from PIL import Image  # noqa: PLC0415 -- see docstring: must not be caught
    import numpy as np  # noqa: PLC0415

    try:
        image = Image.open(path)
        image.load()
    except Exception:  # noqa: BLE001 -- any decode failure is the same verdict
        return None, None
    return image, np.asarray(image)


def _luma(array: Any) -> Any:
    import numpy as np

    data = array.astype("float32")
    if data.ndim == 2:
        return data
    channels = data.shape[2]
    if channels in (1, 2):  # Grayscale, with optional alpha handled by _opaque_mask.
        return data[:, :, 0]
    rgb = data[:, :, :3]
    return rgb @ np.array([0.2126, 0.7152, 0.0722], dtype="float32")


def _opaque_mask(array: Any) -> Any | None:
    """Boolean mask of pixels that are actually visible, or None if no alpha."""
    if array.ndim != 3 or array.shape[2] not in (2, 4):
        return None
    alpha = array[:, :, -1]
    peak = 65535.0 if alpha.dtype.kind in "iu" and alpha.max() > 255 else 255.0
    return alpha >= peak * 0.98


def _transparent_fraction(array: Any) -> float:
    if array.ndim != 3 or array.shape[2] not in (2, 4):
        return 0.0
    alpha = array[:, :, -1]
    peak = 65535.0 if alpha.dtype.kind in "iu" and alpha.max() > 255 else 255.0
    return float((alpha < peak * 0.98).mean())


def _scene_summary(output_dir: Path) -> dict[str, Any] | None:
    """Read scene.json if the entrant produced one.

    Absent is not a failure of the design work, so the checks that depend on it
    pass and say so in the flags. Requiring it would score whether the entrant
    read the last line of the brief -- ``arena-scene-dump`` writes it in one
    command -- rather than the room they built.
    """
    path = output_dir / "scene.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _camera_moved(scene: dict[str, Any]) -> bool | None:
    cameras = scene.get("cameras") or []
    if not isinstance(cameras, list):
        return None
    if not cameras:
        return None
    checked = 0
    for camera in cameras:
        if not isinstance(camera, dict):
            continue
        location = camera.get("location")
        if not (isinstance(location, list) and len(location) == 3):
            continue
        try:
            values = [float(v) for v in location]
            if not all(math.isfinite(v) for v in values):
                continue
            drift = math.dist(values, list(DEFAULT_CAMERA_LOCATION))
        except (TypeError, ValueError):
            continue
        checked += 1
        if drift > CAMERA_MOVED_EPSILON:
            return True
    return False if checked else None


def _provided_assets(assets_dir: Path) -> list[str]:
    if not assets_dir.is_dir():
        return []
    return sorted(
        p.name for p in assets_dir.iterdir()
        if p.is_file() and not p.name.startswith(".")
    )


ZERO_KEYS = (
    "image_valid", "resolution_valid", "aspect_ratio_valid", "not_blank_score",
    "exposure_valid", "opaque_background", "scene_saved", "geometry_present",
    "camera_placed", "glb_valid", "artifact_complete",
)

#: The glb is a *required* deliverable (1.3): the judge browses the space in
#: it, so its absence is a missing deliverable, not a skipped extra. Checked
#: by container signature and size band rather than by parsing: the grader
#: image carries numpy and Pillow only, and the realistic failures are an
#: empty/truncated export and a file no browser will finish downloading.
GLB_MAGIC = b"glTF"
GLB_FLOOR_BYTES = 100 * 1024
GLB_CEILING_BYTES = 200 * 1024 * 1024


def _glb_state(output_dir: Path) -> tuple[str, int]:
    """``("absent"|"broken"|"oversize"|"ok", size)`` for scene.glb."""
    path = output_dir / "scene.glb"
    if not path.exists():
        return "absent", 0
    size = path.stat().st_size
    with path.open("rb") as handle:
        magic = handle.read(len(GLB_MAGIC))
    if magic != GLB_MAGIC or size < GLB_FLOOR_BYTES:
        return "broken", size
    if size > GLB_CEILING_BYTES:
        return "oversize", size
    return "ok", size


def verify(output_dir: Path, constraints: dict[str, Any],
           assets_dir: Path | None = None) -> dict[str, Any]:
    final = output_dir / "final.png"
    rewards: dict[str, float] = {}
    details: dict[str, Any] = {}
    flags: list[str] = []

    rewards["export_success"] = (
        1.0 if final.exists() and final.stat().st_size > 0 else 0.0
    )
    if not rewards["export_success"]:
        # Report zeros rather than omitting keys, so a failed trial and a
        # passing one have the same shape.
        for key in ZERO_KEYS:
            rewards[key] = 0.0
        details["error"] = f"{final} missing or empty"
        details["flags"] = flags
        return {"rewards": rewards, "details": details}

    image, array = _load_image(final)
    rewards["image_valid"] = 1.0 if image is not None and array is not None else 0.0
    if image is None or array is None:
        for key in ZERO_KEYS[1:]:
            rewards[key] = 0.0
        details["error"] = f"{final} does not decode as an image"
        details["flags"] = flags
        return {"rewards": rewards, "details": details}

    width, height = image.size
    details["resolution"] = f"{width}x{height}"
    details["mode"] = image.mode

    want = constraints.get("resolution")
    rewards["resolution_valid"] = (
        1.0 if want is None else float([width, height] == list(want))
    )

    want_ar = constraints.get("aspect_ratio")
    if want_ar and height:
        actual = width / height
        target = want_ar[0] / want_ar[1]
        rewards["aspect_ratio_valid"] = 1.0 if abs(actual - target) < 0.02 else 0.0
        details["aspect_ratio"] = round(actual, 4)
    else:
        rewards["aspect_ratio_valid"] = 1.0

    luma = _luma(array)
    scale = 65535.0 if luma.max() > 255 else 255.0
    normalised = luma / scale * 255.0
    # Measured over what is actually visible. A render with film_transparent
    # left on has RGB 0 wherever alpha is 0, so counting those pixels reports
    # "crushed shadows" for an image whose real defect is the transparency --
    # two flags for one mistake, and the second one points at the wrong thing.
    visible = _opaque_mask(array)
    if visible is not None and visible.any():
        normalised_visible = normalised[visible]
    else:
        normalised_visible = normalised.reshape(-1)
    std = float(normalised_visible.std())
    details["luma_std"] = round(std, 3)
    details["luma_mean"] = round(float(normalised_visible.mean()), 3)
    if std < MIN_LUMA_STD:
        flags.append("blank_render")
    rewards["not_blank_score"] = 0.0 if "blank_render" in flags else 1.0

    blown = float((normalised_visible >= 254.5).mean())
    crushed = float((normalised_visible <= 0.5).mean())
    details["blown_fraction"] = round(blown, 4)
    details["crushed_fraction"] = round(crushed, 4)
    if blown > MAX_BLOWN_FRACTION:
        flags.append("blown_highlights")
    if crushed > MAX_CRUSHED_FRACTION:
        flags.append("crushed_shadows")
    rewards["exposure_valid"] = (
        0.0 if {"blown_highlights", "crushed_shadows"} & set(flags) else 1.0
    )

    transparent = _transparent_fraction(array)
    details["transparent_fraction"] = round(transparent, 4)
    if transparent > MAX_TRANSPARENT_FRACTION:
        flags.append("transparent_background")
    rewards["opaque_background"] = (
        0.0 if "transparent_background" in flags else 1.0
    )

    blend = output_dir / "scene.blend"
    blend_bytes = blend.stat().st_size if blend.is_file() else 0
    details['scene_blend_bytes_source'] = 'file'
    if not blend.is_file() and os.environ.get('LIFE_ARENA_VERIFIER_BLEND_METADATA_ONLY') == '1':
        try:
            receipt = json.loads((output_dir/'.life-arena-blend-receipt.json').read_text())
            size = receipt.get('bytes')
            if (receipt.get('schema') == 'life-arena/host-blend-receipt@1'
                    and receipt.get('file') == 'scene.blend'
                    and receipt.get('source') == 'host_collected_artifact'
                    and type(size) is int and size >= 0):
                blend_bytes = size
                details['scene_blend_bytes_source'] = 'host_verifier_receipt'
        except (OSError, ValueError, AttributeError):
            pass
    rewards["scene_saved"] = 1.0 if blend_bytes > 0 else 0.0
    details["scene_blend_bytes"] = blend_bytes

    scene = _scene_summary(output_dir)
    if scene is None:
        # Not checkable is not the same as failed. Same treatment the video
        # verifier gives an unconstrained aspect ratio: pass, and say why.
        flags.append("scene_json_absent")
        rewards["geometry_present"] = 1.0
        rewards["camera_placed"] = 1.0
    else:
        objects = scene.get("objects")
        def count(name):
            value = scene.get(name)
            try:
                if isinstance(value, bool):
                    raise ValueError('boolean count')
                return int(value or 0)
            except (TypeError, ValueError, OverflowError):
                flags.append('scene_counts_invalid')
                details.setdefault('invalid_count_fields', []).append(name)
                return 0
        mesh_count = count('mesh_count')
        if not mesh_count and isinstance(objects, list):
            invalid = sum(not isinstance(o, dict) for o in objects)
            if invalid:
                flags.append("scene_objects_invalid")
                details["invalid_object_entries"] = invalid
            mesh_count = sum(1 for o in objects if isinstance(o, dict) and o.get("type") == "MESH")
        details["mesh_count"] = mesh_count
        details["light_count"] = count('light_count')
        if mesh_count <= 0:
            flags.append("no_geometry")
        rewards["geometry_present"] = 0.0 if "no_geometry" in flags else 1.0

        moved = _camera_moved(scene)
        details["camera_moved"] = moved
        if moved is False:
            flags.append("default_camera")
        rewards["camera_placed"] = 0.0 if "default_camera" in flags else 1.0

    # Required since 1.3: the judge browses the space in the glb, so absence
    # is a missing deliverable. Oversize also fails -- a file the browser
    # cannot finish loading is a promise the judge cannot collect on.
    glb, glb_bytes = _glb_state(output_dir)
    details["glb"] = glb
    details["glb_bytes"] = glb_bytes
    if glb != "ok":
        flags.append(f"glb_{glb}")
    rewards["glb_valid"] = 1.0 if glb == "ok" else 0.0

    details["provided_assets"] = _provided_assets(assets_dir or Path("/task/assets"))

    required = constraints.get("required_artifacts", ["final.png"])
    present = [name for name in required if (output_dir / name).exists()]
    rewards["artifact_complete"] = len(present) / len(required) if required else 1.0
    details["artifacts_present"] = present

    details["flags"] = flags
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
    report.write_text(json.dumps(result["rewards"], indent=2), encoding="utf-8")
    (report.parent / "verifier_details.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
