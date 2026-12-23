"""把外面跑好的一批 run 导进评审台。实现在 ``life_arena.webapp.import_sweep``。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from life_arena.webapp.import_sweep import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
