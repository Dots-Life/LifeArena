"""Track templates, deliverables and viewers shared by builders and the panel."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from life_arena.domains.photo_edit import verify as photo_verify


@dataclass(frozen=True)
class MotionSpec:
    """A moving version of the same deliverable, shown beside the stills.

    Separate from ``ArtifactSpec`` because it is optional and the artifact is
    not: a run that produces no turntable is still a complete entry, the judge
    just gets fewer angles. It is not a separate *viewer*, though -- a still and
    a turntable are the same design seen two ways, so the artifact's viewer
    shows both and the judge never has to choose which one to look at.
    """

    filename: str
    media_type: str
    label: str



@dataclass(frozen=True)
class Model3DSpec:
    """An inspectable 3D export of the same deliverable.

    Different from ``MotionSpec`` in kind, not just format: a turntable shows
    the space the way the entrant chose to show it, a glb hands the judge the
    camera. The viewer cuts it open (clipping plane) and drops into the
    entrant's own recorded camera positions, so a properly roofed house --
    which is what honest interior lighting requires -- is still browsable
    from inside.
    """

    filename: str
    media_type: str
    label: str
    #: The hard ceiling the brief states; the verifier flags above it. A glb
    #: the browser cannot load is a promise the judge cannot collect on.
    max_bytes: int = 200 * 1024 * 1024

@dataclass(frozen=True)
class ArtifactSpec:
    """The thing humans compare."""

    filename: str
    media_type: str
    #: Key into the frontend's viewer registry. Not a filename, not a MIME
    #: type: how it should be *presented*. Two domains may share a viewer.
    viewer: str
    label: str
    #: Glob for further files that are part of the same deliverable, matched
    #: inside the collected output directory and shown after the hero.
    #:
    #: An interior brief asks for several viewpoints because one image cannot
    #: show whether a room works -- and a judge who only sees the hero is
    #: judging a photograph rather than a design. Empty for a domain whose
    #: deliverable really is one file.
    extra_glob: str = ""
    extra_label: str = ""
    #: Set when the domain can also deliver the same thing in motion.
    motion: "MotionSpec | None" = None
    #: Set when the domain delivers an inspectable 3D export.
    model3d: "Model3DSpec | None" = None


@dataclass(frozen=True)
class Track:
    """The environment a domain is run in.

    There is one per domain now. Two used to exist -- a semantic toolset and a
    shell -- and letting both run meant supervision covered only the entrants
    who chose the declarative path, so the scoring varied by method rather than
    by result. The type survives because a second *environment* (a GPU render
    box, say) is a real prospect; a second *vocabulary* is not.
    """

    key: str
    label: str
    blurb: str
    available: bool = True


@dataclass(frozen=True)
class AssetKind:
    key: str
    label: str
    extensions: tuple[str, ...]
    accept: str  # for the file input's accept attribute


@dataclass(frozen=True)
class DomainSpec:
    key: str
    label: str
    tagline: str
    artifact: ArtifactSpec
    asset_kinds: tuple[AssetKind, ...]
    #: Serialized creative state produced alongside the artifact. Inspecting it
    #: is how a reviewer sees *how* a model worked, not just what it made.
    project_state_filename: str
    project_state_label: str
    task_template: str
    #: Repo directory vendored into this domain's image as /task/library.
    #: Per domain because the libraries have nothing in common -- 137 MB of
    #: music beds in a Blender sandbox would be dead weight the prompt then has
    #: to explain away.
    library_dir: str
    brief_placeholder: str
    tracks: tuple[Track, ...] = ()
    #: Domains whose execution backend does not exist yet are advertised but
    #: not selectable -- being explicit about what is coming beats hiding it.
    available: bool = True
    unavailable_reason: str | None = None
    #: Imported task sets retain empty/nested attachments; legacy indices stay flat.
    preserve_asset_paths: bool = False
    #: Imported videos historically omit timeline.json; keep that separate from
    #: the live runner's project-state collection without duplicating filenames.
    import_project_state: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def accepted_extensions(self) -> tuple[str, ...]:
        return tuple(e for kind in self.asset_kinds for e in kind.extensions)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


VIDEO_EDIT = DomainSpec(
    key="video_edit",
    label="视频剪辑",
    tagline="把一批素材剪成一支成片。",
    artifact=ArtifactSpec(
        filename="final.mp4",
        media_type="video/mp4",
        viewer="video",
        label="成片",
    ),
    asset_kinds=(
        AssetKind("video", "视频", (".mp4", ".mov", ".mkv", ".webm"), "video/*"),
        AssetKind("image", "图片", (".jpg", ".jpeg", ".png", ".webp"), "image/*"),
        AssetKind("audio", "音频", (".mp3", ".wav", ".m4a", ".aac"), "audio/*"),
    ),
    project_state_filename="timeline.json",
    project_state_label="时间线",
    import_project_state=False,
    task_template="video_edit",
    library_dir="library/audio",
    tracks=(
        Track("bash", "沙箱",
              "一个装好 ffmpeg 与 python 媒体栈的 Linux 沙箱，工具只有 shell。"
              "怎么剪完全由模型决定。"),
    ),
    brief_placeholder="请填写剪辑需求、时长和画面比例。",
)

#: Runnable. The GPU that this was waiting on turned out not to be required:
#: Cycles renders on CPU, and measured on 16 cores a 960x540 preview at 32
#: samples takes 4.2 seconds. What a GPU would buy is bigger final renders, not
#: the domain existing -- so the honest limit is render budget, which the brief
#: and the wall clock already express, rather than "blocked on a backend".
INTERIOR_3D = DomainSpec(
    key="interior_3d",
    label="3D 装修",
    tagline="布置家具与灯光，再渲染出效果图。",
    artifact=ArtifactSpec(
        filename="final.png",
        media_type="image/png",
        viewer="image",
        label="效果图",
        extra_glob="view_*.png",
        extra_label="其它机位",
        # The turntable video is gone: it cost Cycles render time to show a
        # fixed orbit, while a glb hands the judge the camera itself. The
        # roof problem -- honest lighting wants a closed house -- is solved
        # in the viewer (clipping plane + the entrant's own camera presets),
        # not by asking the model to deliver an open-top variant.
        model3d=Model3DSpec(
            filename="scene.glb",
            media_type="model/gltf-binary",
            label="3D 模型",
        ),
    ),
    asset_kinds=(
        AssetKind("floorplan", "户型图", (".png", ".jpg", ".jpeg", ".svg"), "image/*"),
        AssetKind("model", "三维模型", (".glb", ".gltf", ".obj", ".fbx"), ".glb,.gltf,.obj,.fbx"),
        AssetKind("texture", "材质贴图", (".png", ".jpg", ".jpeg", ".exr"), "image/*"),
        AssetKind("reference", "参考图", (".png", ".jpg", ".jpeg", ".webp"), "image/*"),
    ),
    project_state_filename="scene.json",
    project_state_label="场景",
    task_template="interior_3d",
    preserve_asset_paths=True,
    library_dir="library/3d",
    tracks=(Track("bash", "沙箱",
                  "一个装好 Blender 的 Linux 沙箱，Cycles 跑在 CPU 上，工具只有 shell。"
                  "怎么建模、布光、渲染完全由模型决定。"),),
    brief_placeholder="请填写空间用途、布局和风格要求。",
    extra={"planned_viewers": ["image", "turntable"]},
)

#: Ordinary people retouching their own photos. The deliverable is final.jpg;
#: a brief that asks for a set (a 3x3 grid post) puts the cover there and the
#: rest in final_02.jpg onwards. Those extras are deliberately *not* declared
#: as ``extra_glob``: the evaluator treats a declared glob as part of the required
#: delivery, which would fail every single-picture brief. Optional review
#: extras are selected separately by ``collect_extra_artifacts``.
#: No project state: an edit has no scene file to keep. No library either --
#: the weights the sandbox needs are fetched into /opt/models, not vendored.
PHOTO_EDIT = DomainSpec(
    key="photo_edit",
    label="图片编辑",
    tagline="把自己拍的照片修好、排好，拿去发或者打印。",
    artifact=ArtifactSpec(
        filename="final.jpg",
        media_type="image/jpeg",
        viewer="image",
        label="成图",
    ),
    asset_kinds=(
        AssetKind("image", "照片", (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif",
                                    ".tif", ".tiff"), "image/*"),
        AssetKind("raw", "RAW 原片", (".dng", ".cr2", ".cr3", ".nef", ".arw", ".orf",
                                      ".rw2", ".raf"), ".dng,.cr2,.cr3,.nef,.arw,.orf,.rw2,.raf"),
    ),
    project_state_filename="",
    project_state_label="",
    task_template="photo_edit",
    library_dir="",
    tracks=(Track("bash", "沙箱",
                  "一个装好 ImageMagick、darktable 和 python 图像栈的 Linux 沙箱，"
                  "另有去物体、抠图、天空、上色、人脸关键点的模型权重，工具只有 shell。"),),
    brief_placeholder="请填写需要调整的内容和输出规格。",
)

#: Planning a trip from a traveller's request: research first, then the plan
#: laid out as pictures drawn by code. Several images per entry: a judge gets
#: final.png (the overview) as the main image and page_01.png, page_02.png ...
#: (the detail pages, sorted by name) as the extras. ``extra_glob`` also makes
#: the pages part of the required delivery -- the brief asks for at least one.
#: plan.md, sources.json and source/ are required by the verifier but not
#: shown: the panel serves a project state as JSON, which a markdown plan is
#: not. No uploads and no library: a brief is all the entrant gets.
TRAVEL_PLANNING = DomainSpec(
    key="travel_planning",
    label="旅行规划",
    tagline="查资料把行程规划好，再用代码排成图文并茂的行程图。",
    artifact=ArtifactSpec(
        filename="final.png",
        media_type="image/png",
        viewer="image",
        label="行程总览",
        extra_glob="page_*.png",
        extra_label="细节页",
    ),
    asset_kinds=(),
    project_state_filename="",
    project_state_label="",
    task_template="travel_planning",
    library_dir="",
    tracks=(Track("bash", "沙箱",
                  "一个连着公网的 Linux 沙箱，装好中文字体、Chromium 与 Playwright，"
                  "另有网页搜索、网页读取和小红书、地点、天气、路线查询工具。"),),
    brief_placeholder="请填写出发地、目的地、日期和预算。",
)

# 电商解题沿用 native packs + managed MCP；此声明只供已有成品人评。
SHOPPING = DomainSpec(
    key="shopping", label="电商", tagline="核对商品证据，比较选购建议。",
    artifact=ArtifactSpec(filename="review.json", media_type="application/json",
                          viewer="shopping", label="选购建议与商品证据"),
    asset_kinds=(), project_state_filename="", project_state_label="",
    task_template="shopping", library_dir="", brief_placeholder="",
    available=False, unavailable_reason="用 scripts/tasks/build_shopping_tasks.py 生成题包、跑完后导入",
    preserve_asset_paths=True,
)

ANIMATION = DomainSpec(
    key="animation", label="2D 视频创作", tagline="分镜、角色与动画。",
    artifact=VIDEO_EDIT.artifact,
    asset_kinds=(), project_state_filename="", project_state_label="",
    task_template="animation", library_dir="", brief_placeholder="",
    available=False, unavailable_reason="用 scripts/tasks/build_animation_tasks.py 生成题包、跑完后导入",
    preserve_asset_paths=True,
)

# Keep the public order identical to the website's track selector.
DOMAINS = {d.key: d for d in (
    INTERIOR_3D, TRAVEL_PLANNING, PHOTO_EDIT, VIDEO_EDIT, ANIMATION, SHOPPING,
)}
DEFAULT_DOMAIN = INTERIOR_3D.key

# Historical votes are keyed by the original review group, never by its label.
LEGACY_INTERIOR = replace(
    INTERIOR_3D, key="interior_3d_v2", label="3D 装修（历史分组）", available=False,
    unavailable_reason="该榜单只导入已完成的评测，不支持站内运行",
)


def primary_artifact(spec: DomainSpec, output_dir: Path) -> Path:
    """Prefer the declared cover and accept the photo verifier's other formats."""
    default = output_dir / spec.artifact.filename
    if spec.task_template == "photo_edit":
        # Choose from directory entries to preserve case on all filesystems.
        covers = [p for p in photo_verify.deliverables(output_dir)
                  if photo_verify.DELIVERABLE.match(p.name).group(1) is None and p.stat().st_size]
        if covers:
            return next((p for p in covers if p.name == default.name), covers[0])
    return default


def collect_extra_artifacts(spec: DomainSpec, output_dir: Path) -> list[Path]:
    """Select review extras without changing the domain's required delivery.

    Photo sets use the verifier's naming and ordering, including its hero
    requirement. Other domains retain glob ordering and empty files; callers
    that already require nonempty files (such as sweep imports) still filter.
    """
    if spec.task_template == "photo_edit":
        return [
            path for path in photo_verify.deliverables(output_dir)
            if (number := photo_verify.DELIVERABLE.match(path.name).group(1)) is not None
            and int(number) >= 2 and path.stat().st_size > 0
        ]
    if not spec.artifact.extra_glob:
        return []
    artifact = output_dir / spec.artifact.filename
    return [
        path for path in sorted(output_dir.glob(spec.artifact.extra_glob))
        if path.is_file() and path != artifact
    ]


def get(key: str) -> DomainSpec:
    if key == LEGACY_INTERIOR.key:
        return LEGACY_INTERIOR
    if key not in DOMAINS:
        raise KeyError(f"unknown domain {key!r}; known: {', '.join(DOMAINS)}")
    return DOMAINS[key]


def _review_spec(entry: dict[str, str], *, existing: bool = False) -> DomainSpec:
    if not isinstance(entry, dict) or set(entry) != {"key", "label", "source_domain"}:
        raise ValueError("评审分组必须且只能包含 key、label、source_domain")
    key, label, source = entry["key"], entry["label"], entry["source_domain"]
    if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", key):
        raise ValueError("分组 key 须以小写字母开头，只含小写字母、数字、_、-，最长 64 字符")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("分组 label 不能为空")
    if not isinstance(source, str) or source not in DOMAINS or DOMAINS[source].task_template != source:
        raise ValueError(f"source_domain 必须是已有基础类型：{source!r}")
    # Old registrations shared a player with editing. Preserve group IDs and
    # use the correct task template without migrating any votes.
    if existing and source == "video_edit" and key == ANIMATION.key:
        return ANIMATION
    if source == "video_edit" and key in ("animation_v2", "video_edit_v2"):
        source = ANIMATION.key if key == "animation_v2" else VIDEO_EDIT.key
        label = f"{DOMAINS[source].label}（历史分组）"
    if key in DOMAINS or key == LEGACY_INTERIOR.key:
        raise ValueError(f"分组 {key!r} 已存在，不能覆盖")
    return replace(DOMAINS[source], key=key, label=label, available=False,
                   unavailable_reason="该榜单只导入已完成的评测，不支持站内运行",
                   preserve_asset_paths=True)


def load(data_root: Path, *, include_legacy: bool = False) -> dict[str, DomainSpec]:
    """Built-ins plus this site's immutable registrations; no global mutation."""
    result = dict(DOMAINS)
    if include_legacy:
        result[LEGACY_INTERIOR.key] = LEGACY_INTERIOR
    directory = Path(data_root) / "panel_domains"
    if directory.exists():
        for path in sorted(directory.iterdir()):
            if path.name.startswith("."):
                continue  # Registration's unpublished temporary file.
            entry = json.loads(path.read_text(encoding="utf-8"))
            spec = _review_spec(entry, existing=True)
            if path.name != f"{spec.key}.json":
                raise ValueError(f"分组文件名与 key 不一致：{path}")
            if spec is ANIMATION:
                continue
            if spec.key in result:
                raise ValueError(f"分组 {spec.key!r} 已存在，不能覆盖")
            result[spec.key] = spec
    return result


def register(data_root: Path, *, key: str, label: str, source_domain: str) -> DomainSpec:
    """Add one import-only group, atomically and without replacing a file."""
    entry = {"key": key, "label": label, "source_domain": source_domain}
    spec = _review_spec(entry)
    if key in load(data_root):
        raise ValueError(f"分组 {key!r} 已存在，不能覆盖")
    directory = Path(data_root) / "panel_domains"
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                     prefix=".register-") as temporary:
        json.dump(entry, temporary, ensure_ascii=False, indent=2)
        temporary.write("\n")
        temporary.flush()
        # link is atomic and refuses an existing destination, including another
        # registration that won the race after load(). No read-modify-write file.
        os.link(temporary.name, directory / f"{key}.json")
    return spec
