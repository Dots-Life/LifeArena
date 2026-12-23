"""Deterministic checks on a delivered travel plan.

The same rule as the other verifiers: whether the deliverable is there and
sound, never whether the plan is good. Wrong opening hours, a day that cannot
be walked, a pretty page that hides a gap -- all of that goes to the human
vote.

The task asks for five things in /output: final.png (the overview),
page_01.png onwards (the detail pages, at least one), plan.md (the research
and the plan), sources.json (an array of {url, title, accessed_at}) and
source/ (the code that drew the pictures). All five are required, and one
score says whether they are: ``export_success`` is zero for a missing plan or source file, however good its pictures are.

Harbor reads the score from ``/logs/verifier/reward.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

#: Shortest side a page may have. Below it the text the task asks for cannot
#: be read at the size it is shown.
MIN_SIDE = 600


def _image_error(path: Path) -> str | None:
    """A missing Pillow is our image being wrong, so it is not caught."""
    from PIL import Image  # noqa: PLC0415

    try:
        with Image.open(path) as image:
            if image.format != "PNG" or min(image.size) < MIN_SIDE:
                return f"{path.name}: expected a PNG at least {MIN_SIDE}px on each side"
            image.verify()
    except Exception:  # noqa: BLE001 -- any decode failure is the same verdict
        return f"{path.name}: invalid or missing image"
    return None


def _sources_valid(path: Path) -> bool:
    try:
        sources = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(sources, list) and bool(sources) and all(
        isinstance(s, dict) and all(isinstance(s.get(k), str) and s[k].strip()
                                    for k in ("url", "title", "accessed_at"))
        for s in sources)


def verify(output_dir: Path) -> dict[str, Any]:
    errors: list[str] = []
    pages = sorted(output_dir.glob("page_*.png"))
    if not pages:
        errors.append("no detail page (page_01.png onwards)")
    for path in [output_dir / "final.png", *pages]:
        if (error := _image_error(path)) is not None:
            errors.append(error)
    plan = output_dir / "plan.md"
    if not plan.is_file() or not plan.read_text(encoding="utf-8").strip():
        errors.append("missing or empty plan.md")
    if not _sources_valid(output_dir / "sources.json"):
        errors.append("missing or malformed sources.json")
    source = output_dir / "source"
    if not source.is_dir() or not any(p.is_file() for p in source.rglob("*")):
        errors.append("missing source/ with the code that drew the pictures")
    return {
        "rewards": {"export_success": 0.0 if errors else 1.0},
        "details": {"errors": errors, "pages": [p.name for p in pages]},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="creation-verify")
    ap.add_argument("--output-dir", default="/output")
    ap.add_argument("--constraints", default="{}",
                    help="accepted for the shared test.sh; this domain extracts none")
    ap.add_argument("--report", default="/logs/verifier/reward.json")
    args = ap.parse_args(argv)

    result = verify(Path(args.output_dir))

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
