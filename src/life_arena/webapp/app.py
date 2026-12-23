"""Life Arena human evaluation panel for imported tasks and artifacts."""

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from life_arena.webapp import panel_api
from life_arena.webapp.auth import install_basic_auth
from life_arena.webapp.panel import PanelStore
from life_arena.webapp.panel_auth import PanelAuth
from life_arena.webapp.store import Store

REPO = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(os.environ.get("ARENA_DATA", REPO / "arena_data"))
STATIC = Path(__file__).parent / "static"


def _base_path() -> str:
    """Where this app is mounted, as the proxy in front of it sees things.

    The shared hostname routes by path prefix and forwards it unchanged, so the
    app has to answer on ``/life_arena/...`` rather than at the root. Starlette
    strips ``root_path`` before matching, which has a useful second effect:
    every route keeps working unprefixed too. The deployer's health check talks
    to 127.0.0.1:8000 directly, with no proxy in between to add the prefix, and
    a rollback loop over a 404 on /healthz is not a failure mode worth having.
    """
    raw = os.environ.get("ARENA_BASE_PATH", "").strip().strip("/")
    return f"/{raw}" if raw else ""


BASE_PATH = _base_path()
ARENA_MODE = os.environ.get("ARENA_MODE", "panel").strip().lower() or "panel"
if ARENA_MODE != "panel":
    raise RuntimeError(
        f"ARENA_MODE must be panel or unset; web evaluation has been removed, got {ARENA_MODE!r}"
    )

log = logging.getLogger("uvicorn.error")
store = Store(DATA_ROOT)
panel_store = PanelStore(store.db_path)
panel_auth = PanelAuth(store.db_path)


def _running_version() -> str:
    """Which code version this server process is running."""
    try:
        head = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5)
        sha = head.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        sha = "unknown"
    return sha


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ = panel_store.domains  # Validate and freeze this site's registry before serving.
    log.warning("life-arena %s starting (mode=%s, data=%s)",
                _running_version(), ARENA_MODE, DATA_ROOT)
    yield


app = FastAPI(
    title="Life Arena",
    docs_url="/api/docs",
    openapi_url="/openapi.json",
    lifespan=lifespan,
    root_path=BASE_PATH,
)

if install_basic_auth(app):
    log.info("basic auth: enabled (ARENA_BASIC_AUTH is set)")


if BASE_PATH:
    @app.middleware("http")
    async def _redirect_the_mount_root_without_naming_a_scheme(
        request: Request, call_next
    ):
        """Keep a slashless proxy prefix from changing the scheme or asset base."""
        if request.scope["path"] == BASE_PATH:
            return RedirectResponse(f"{BASE_PATH}/", status_code=308)
        return await call_next(request)


@app.get("/healthz", include_in_schema=False)
def healthz() -> dict[str, str]:
    return {"status": "ok"}


class _NoStoreStatic(StaticFiles):
    """Serve frontend assets without caching stale code or styles."""

    def file_response(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-store, must-revalidate"
        return response


def _asset_version() -> str:
    """Fingerprint of the front-end files, for cache-busting URLs.

    ``no-store`` only stops *future* caching; a copy the browser already holds
    keeps being served for the same URL. Versioning the URL is what actually
    guarantees an edit shows up, so the header and this belt-and-braces pair
    are both needed.
    """
    digest = hashlib.sha256()
    for name in sorted(p.name for p in STATIC.glob("*.*")):
        digest.update(name.encode())
        digest.update(str((STATIC / name).stat().st_mtime_ns).encode())
    return digest.hexdigest()[:10]


# Resolve per request so tests and embedded callers can replace the stores.
app.include_router(panel_api.build_router(
    store=lambda: store,
    pstore_of=lambda: panel_store,
    pauth_of=lambda: panel_auth,
))


@app.get("/panel", include_in_schema=False)
def panel_page() -> HTMLResponse:
    return panel_api.panel_page(STATIC, _asset_version())


@app.get("/", include_in_schema=False)
def index() -> RedirectResponse:
    return RedirectResponse(f"{BASE_PATH}/panel", status_code=307)


app.mount("/", _NoStoreStatic(directory=STATIC, html=True), name="static")
