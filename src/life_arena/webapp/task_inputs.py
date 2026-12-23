"""Save task inputs without preparing an execution environment."""
from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from life_arena.webapp.asset_store import AssetStore, StoredAsset
from life_arena.webapp.domains import DomainSpec


UNSAFE_NAME = re.compile('[' + re.escape('\\/:*?"<>|$`&;\'') + r'\x00-\x1f\s]+')


def safe_filename(name: str) -> str:
    """Clean stem and suffix separately, preserving Unicode and extensions."""
    original = Path(name).name
    suffix = Path(original).suffix
    stem = original[: len(original) - len(suffix)] if suffix else original
    clean_stem = UNSAFE_NAME.sub("_", stem).strip("._ ") or "asset"
    clean_suffix = UNSAFE_NAME.sub("", suffix)
    if clean_suffix and not clean_suffix.startswith("."):
        clean_suffix = "." + clean_suffix
    return clean_stem[: 80 - len(clean_suffix)] + clean_suffix


def save_task_inputs(task_dir: Path, *, spec: DomainSpec, brief: str,
                     uploads: list[StoredAsset], preserve_asset_paths: bool = False,
                     allow_empty_assets: bool = False) -> dict:
    """Write the brief and attachments, returning their shared manifest fields.

    The caller owns task-directory creation and execution-only metadata. Imported
    results need neither a runnable template nor a sandbox image.
    """
    if not uploads and not allow_empty_assets:
        raise ValueError("至少上传一个素材")
    allowed = set(spec.accepted_extensions)
    written, named = [], []
    used_names: set[str] = set()
    for asset in uploads:
        if preserve_asset_paths:
            relative = PurePosixPath(asset.filename)
            if (not asset.filename or not relative.parts or relative.is_absolute()
                    or ".." in relative.parts or "\\" in asset.filename
                    or str(relative) != asset.filename or "\x00" in asset.filename):
                raise ValueError(f"invalid task asset path: {asset.filename!r}")
            safe = str(relative)
            if (safe in used_names or any(
                    safe.startswith(name + "/") or name.startswith(safe + "/")
                    for name in used_names)):
                raise ValueError(f"conflicting task asset path: {safe}")
        else:
            safe = safe_filename(asset.filename)
        if not preserve_asset_paths and Path(safe).suffix.lower() not in allowed:
            raise ValueError(
                f"{asset.filename}：{spec.label}不接受 {Path(safe).suffix or '无扩展名'} 类型。"
                f"可用：{', '.join(sorted(allowed))}"
            )
        if safe in used_names:
            stem, suffix = Path(safe).stem, Path(safe).suffix
            candidate = f"{stem}_{asset.sha256[:8]}{suffix}"
            serial = 2
            while candidate in used_names:
                candidate = f"{stem}_{asset.sha256[:8]}_{serial}{suffix}"
                serial += 1
            safe = candidate
        used_names.add(safe)
        named.append((asset, safe))
        written.append({"filename": safe, "original_filename": asset.filename,
                        "sha256": asset.sha256, "size": asset.size})

    assets_dir = task_dir / "environment" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for asset, safe in named:
        (assets_dir / safe).parent.mkdir(parents=True, exist_ok=True)
        AssetStore.materialize(asset, assets_dir / safe)
    pointer = "\n\nYour source material is in `/task/assets`." if spec.asset_kinds else ""
    (task_dir / "instruction.md").write_text(f"{brief.strip()}{pointer}\n", encoding="utf-8")
    return {"domain": spec.task_template, "brief": brief, "assets": written}
