"""Paths shared by the task builders and the review panel."""

import threading
from pathlib import Path

_LOCK = threading.RLock()


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.tasks_dir = self.root / "tasks"
        self.db_path = self.root / "arena.sqlite3"
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
