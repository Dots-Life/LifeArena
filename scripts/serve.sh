#!/usr/bin/env bash
# Start the human evaluation panel.
#
#   bash scripts/serve.sh          then open http://127.0.0.1:8000/panel
#
# Model evaluation runs separately; the panel only serves imported results.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${HERE}/src:${PYTHONPATH:-}"

# A git worktree has no .venv of its own; fall back to the one in the main
# checkout so `serve.sh` works from a branch worktree without a second install.
UVICORN="${HERE}/.venv/bin/uvicorn"
if [ ! -x "$UVICORN" ]; then
  MAIN="$(git -C "$HERE" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
  [ -n "$MAIN" ] && UVICORN="$(dirname "$MAIN")/.venv/bin/uvicorn"
fi

# PORT is what process supervisors and the editor's preview assign; ARENA_PORT
# stays the explicit override for a human picking a port on purpose.
exec "$UVICORN" life_arena.webapp.app:app \
  --host "${ARENA_HOST:-127.0.0.1}" --port "${ARENA_PORT:-${PORT:-8000}}" "$@"
