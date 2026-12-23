"""Capabilities described to the agent for each track.

Prompts and runtime readiness checks share these declarations. The sandbox
images that implement them are managed separately.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

ASSETS_DIR = "/task/assets"
LIBRARY_DIR = "/task/library"
WORK_DIR = "/work"
OUTPUT_DIR = "/output"

#: Where fonts live, and what each one is for. Chinese briefs rendered through
#: DejaVu come out as tofu, and every deterministic check still passes -- the
#: file is valid, the duration is right, there are no black frames. Silent
#: failure that our own checks cannot see is the worst kind, so the CJK face is
#: part of the environment, not an optional extra. Shared by both domains:
#: Blender's text objects and its UI overlays hit the same wall.
FONTS: tuple[tuple[str, str], ...] = (
    ("/usr/share/fonts/truetype/dejavu/", "DejaVu, Latin"),
    ("/usr/share/fonts/opentype/noto/", "Noto Sans CJK, Chinese/Japanese/Korean"),
)


@dataclass(frozen=True)
class SandboxManifest:
    """One domain's sandbox, as both prose and a runnable check."""

    domain: str
    #: import name -> pip distribution. Named because an entrant types the
    #: import, not the distribution: ``import cv2``, never
    #: ``import opencv_python_headless``.
    python_imports: dict[str, str]
    #: Lines that come before the python stack, describing the domain's own
    #: engine. Written out rather than generated because what matters about
    #: ffmpeg (which filters it was built with) and about Blender (which render
    #: engine, and that it is CPU-only) are not the same kind of fact.
    lead: tuple[str, ...]
    #: Additional tools available inside the sandbox.
    tail: tuple[str, ...]
    #: Shell predicates joined with ``&&``. ``CreationReferenceAgent.setup``
    #: runs these before the first model call, so a mismatch costs one line of
    #: output instead of a confusing mid-run failure.
    readiness: tuple[str, ...]
    fonts: tuple[tuple[str, str], ...] = FONTS

    def describe(self) -> str:
        """The software list as the model should read it."""
        imports = ", ".join(sorted(self.python_imports))
        lines = [*self.lead, f"  python3 with {imports}", *self.tail]
        lines += [f"  {path}  {what}" for path, what in self.fonts]
        lines.append("  the usual GNU userland")
        return "\n".join(lines)

    def readiness_check(self) -> str:
        return " && ".join([*self.readiness, "echo ARENA_ENV_OK"])


VIDEO_EDIT = SandboxManifest(
    domain="video_edit",
    python_imports={
        "numpy": "numpy",
        "PIL": "pillow",
        "av": "av",
        "cv2": "opencv-python-headless",
        "moviepy": "moviepy",
        "soundfile": "soundfile",
        "faster_whisper": "faster-whisper",
    },
    lead=("  ffmpeg and ffprobe (with libx264, aac, drawtext)",),
    tail=(
        "  arena-job for starting, inspecting, waiting for and cancelling long processes",
    ),
    readiness=(
        "ffmpeg -hide_banner -filters | grep -q drawtext",
        "python3 -c 'import numpy, PIL, av, cv2, moviepy, soundfile'",
        "command -v arena-job >/dev/null",
        "test -d /task/assets",
    ),
)

#: Blender API version expected by the 3D tools.
BLENDER_VERSION = "4.5.13"

INTERIOR_3D = SandboxManifest(
    domain="interior_3d",
    python_imports={
        "numpy": "numpy",
        "PIL": "pillow",
        "OpenImageIO": "openimageio",
    },
    lead=(
        f"  blender {BLENDER_VERSION} -- headless, Cycles on CPU "
        "(`blender -b scene.blend -P script.py`)",
        "  bpy inside Blender's own python; the system python3 is separate",
    ),
    tail=(
        "  arena-job for starting, inspecting, waiting for and cancelling long processes",
        "  arena-scene-dump to write scene.json out of a .blend, for the record",
    ),
    readiness=(
        "blender --version | grep -q 'Blender'",
        "python3 -c 'import numpy, PIL'",
        "command -v arena-job >/dev/null",
        "command -v arena-scene-dump >/dev/null",
        "test -d /task/assets",
    ),
)

#: Model locations expected inside a compatible photo editing sandbox.
PHOTO_MODELS_DIR = "/opt/models/photo"
REMBG_MODELS_DIR = "/opt/models/rembg"

PHOTO_EDIT = SandboxManifest(
    domain="photo_edit",
    python_imports={
        "numpy": "numpy",
        "PIL": "pillow",
        "cv2": "opencv-python-headless",
        "skimage": "scikit-image",
        "scipy": "scipy",
        "onnxruntime": "onnxruntime",
        "rembg": "rembg",
        "mediapipe": "mediapipe",
        "rawpy": "rawpy",
        "pillow_heif": "pillow-heif",
    },
    lead=(
        "  ImageMagick (`magick`) and exiftool",
        "  darktable-cli, for developing RAW files",
    ),
    tail=(
        "  ONNX and MediaPipe weights for inpainting, sky masks, colourising and face",
        f"  landmarks in {PHOTO_MODELS_DIR} (its README.md says what each one is);",
        f"  rembg's isnet-general-use and birefnet-general-lite in {REMBG_MODELS_DIR}",
        "  arena-job for starting, inspecting, waiting for and cancelling long processes",
    ),
    readiness=(
        "magick -version >/dev/null",
        "darktable-cli --version >/dev/null",
        "python3 -c 'import numpy, PIL, cv2, skimage, onnxruntime, rembg'",
        "command -v arena-job >/dev/null",
        "test -d /task/assets",
    ),
    fonts=(
        *FONTS,
        ("/usr/share/fonts/truetype/noto/", "Noto Color Emoji"),
    ),
)

MANIFESTS: dict[str, SandboxManifest] = {
    m.domain: m for m in (VIDEO_EDIT, INTERIOR_3D, PHOTO_EDIT)
}
DEFAULT_DOMAIN = VIDEO_EDIT.domain


def get(domain: str | None = None) -> SandboxManifest:
    """The manifest for ``domain``, defaulting to what the subprocess was told.

    ``ARENA_DOMAIN`` is the fallback for the same reason ``ARENA_SANDBOX`` is:
    the reference harness renders its prompt inside ``harbor run``, where there
    is no argument to pass.
    """
    key = (domain or os.environ.get("ARENA_DOMAIN", DEFAULT_DOMAIN)).lower()
    return MANIFESTS.get(key, MANIFESTS[DEFAULT_DOMAIN])


# -- module-level shims -----------------------------------------------------
# Kept so callers that predate the per-domain split keep working and read the
# domain from the environment, which is what they want in the subprocess.

def describe(domain: str | None = None) -> str:
    return get(domain).describe()


def readiness_check(domain: str | None = None) -> str:
    return get(domain).readiness_check()
