"""Content-addressed local material for task packaging and import."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StoredAsset:
    asset_id: str
    filename: str
    sha256: str
    size: int
    blob_path: Path
    reused: bool = False

    def public_json(self) -> dict[str, object]:
        return {
            "asset_id": self.asset_id,
            "filename": self.filename,
            "sha256": self.sha256,
            "size": self.size,
            "reused": self.reused,
        }


class AssetStore:
    def __init__(self, root: Path):
        self.root = Path(root) / "assets"
        self.blobs = self.root / "sha256"
        self.receipts = self.root / "receipts"
        for path in (self.blobs, self.receipts):
            path.mkdir(parents=True, exist_ok=True)

    def _blob_path(self, digest: str) -> Path:
        return self.blobs / digest[:2] / digest

    @staticmethod
    def materialize(asset: StoredAsset, destination: Path) -> None:
        """Hardlink without changing source permissions; copy across filesystems.

        ``copy2`` raises ``SameFileError`` -- a ``shutil.Error``, not an
        ``OSError`` -- when the destination is already a link to this blob, so
        an existing correct destination has to be recognised before the
        fallback rather than caught after it.
        """
        try:
            os.link(asset.blob_path, destination)
            return
        except FileExistsError:
            if destination.samefile(asset.blob_path):
                return  # already materialised; nothing to redo
            destination.unlink()
            os.link(asset.blob_path, destination)
            return
        except OSError:
            pass
        # Different filesystem: copy, replacing whatever is there. The blob is
        # 0444, and so is anything materialised from it, so the destination
        # has to go before copy2 can open it for writing.
        destination.unlink(missing_ok=True)
        shutil.copy2(asset.blob_path, destination)
        destination.chmod(0o444)
