"""Deterministic checks on the delivered photos.

The same rule as the other two verifiers: measure whether the deliverable is
there and is a sound image of the requested shape, never whether the edit is
good. Skin that looks retouched, a sky that looks swapped, a grid that reads
well -- all of that goes to the human vote.

The deliverable is ``final.<ext>``; a brief that wants a set puts the picture
to be seen first there and the rest in ``final_02.<ext>`` onwards. The hero is
required and the extras are not, because how many pictures "a grid" or "a few
versions" means in plain words is not something a parser should guess at --
whether the set is the right size is the human vote's business.

No exposure check, unlike the render verifier: a high-key photo with half its
pixels at 255 is a real look in photography, where for a Cycles render it
meant a mis-set sun. Only a blank picture is flagged.

Every check yields a float in [0, 1]; Harbor reads them from
``/logs/verifier/reward.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

#: What a deliverable may be. Formats a browser shows without help: the
#: judge sees these files as they are, so HEIC or TIFF would be a picture the
#: panel cannot display.
EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
DELIVERABLE = re.compile(r"^final(?:_(\d{2,}))?(\.[A-Za-z]+)$")

#: Below this luma spread a picture is a flat fill, not a photo. Far under
#: anything real: a foggy grey sky still has texture above 3.
MIN_LUMA_STD = 2.0

ZERO_KEYS = (
    "image_valid", "not_blank_score", "resolution_valid", "aspect_ratio_valid",
    "artifact_complete",
)


def deliverables(output_dir: Path) -> list[Path]:
    """The hero first, then final_NN.<ext> by number. Empty without a hero.

    An entrant that delivered only ``final_02.jpg`` has not delivered: the
    cover is the picture the judge is shown, so a set without one is as
    incomplete as no files at all.
    """
    found: list[tuple[int, Path]] = []
    if not output_dir.is_dir():
        return []
    for path in output_dir.iterdir():
        match = DELIVERABLE.match(path.name)
        if not match or not path.is_file() or match.group(2).lower() not in EXTENSIONS:
            continue
        found.append((int(match.group(1)) if match.group(1) else 0, path))
    ordered = [path for _, path in sorted(found, key=lambda item: (item[0], item[1].name))]
    if not ordered or DELIVERABLE.match(ordered[0].name).group(1) is not None:
        return []
    return ordered


def _inspect(path: Path) -> dict[str, Any]:
    """Decode one picture. A missing Pillow is our image being wrong, so it is
    not caught: scoring it zero would file our bug under the entrant's name."""
    from PIL import Image  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    info: dict[str, Any] = {"file": path.name, "bytes": path.stat().st_size}
    try:
        image = Image.open(path)
        image.load()
    except Exception:  # noqa: BLE001 -- any decode failure is the same verdict
        info["valid"] = False
        return info
    info.update(valid=True, size=list(image.size), mode=image.mode, format=image.format)
    rgb = np.asarray(image.convert("RGB"), dtype="float32")
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype="float32")
    info["luma_std"] = round(float(luma.std()), 3)
    return info


def verify(output_dir: Path, constraints: dict[str, Any]) -> dict[str, Any]:
    rewards: dict[str, float] = {}
    details: dict[str, Any] = {}
    flags: list[str] = []

    files = [p for p in deliverables(output_dir) if p.stat().st_size > 0]
    rewards["export_success"] = 1.0 if files else 0.0
    if not files:
        # Zeros rather than missing keys, so a failed trial and a passing one
        # have the same shape.
        for key in ZERO_KEYS:
            rewards[key] = 0.0
        details["error"] = f"no final{'|'.join(EXTENSIONS)} in {output_dir}"
        details["flags"] = flags
        return {"rewards": rewards, "details": details}

    items = [_inspect(path) for path in files]
    details["deliverables"] = items
    valid = [item for item in items if item["valid"]]
    rewards["image_valid"] = len(valid) / len(items)
    if len(valid) < len(items):
        flags.append("undecodable_image")

    blank = [item["file"] for item in valid if item["luma_std"] < MIN_LUMA_STD]
    if blank:
        flags.append("blank_image")
        details["blank"] = blank
    rewards["not_blank_score"] = (len(valid) - len(blank)) / len(items)

    want = constraints.get("resolution")
    if want is None:
        rewards["resolution_valid"] = 1.0
    else:
        hits = sum(1 for item in valid if item["size"] == list(want))
        rewards["resolution_valid"] = hits / len(items)

    want_ar = constraints.get("aspect_ratio")
    if want_ar:
        target = want_ar[0] / want_ar[1]
        hits = sum(
            1 for item in valid
            if item["size"][1] and abs(item["size"][0] / item["size"][1] - target) < 0.02
        )
        rewards["aspect_ratio_valid"] = hits / len(items)
    else:
        rewards["aspect_ratio_valid"] = 1.0

    rewards["artifact_complete"] = 1.0
    details["artifacts_present"] = [item["file"] for item in items]
    details["flags"] = flags
    return {"rewards": rewards, "details": details}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="creation-verify")
    ap.add_argument("--output-dir", default="/output")
    ap.add_argument("--constraints", default="{}",
                    help="JSON object, or @/path/to/file.json")
    ap.add_argument("--report", default="/logs/verifier/reward.json")
    args = ap.parse_args(argv)

    raw = args.constraints
    if raw.startswith("@"):
        raw = Path(raw[1:]).read_text(encoding="utf-8")
    constraints = json.loads(raw or "{}")

    result = verify(Path(args.output_dir), constraints)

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
