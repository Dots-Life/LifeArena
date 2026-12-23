"""Optional HTTP Basic authentication in front of the review panel."""

from __future__ import annotations

import base64
import binascii
import os
import secrets

from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response

CHALLENGE = {"WWW-Authenticate": 'Basic realm="Life Arena"'}


def _split(credential: str) -> tuple[str, str]:
    user, _, password = credential.partition(":")
    return user, password


def install_basic_auth(app: FastAPI) -> bool:
    """Gate every request behind `ARENA_BASIC_AUTH=user:password`.

    Returns whether the gate was installed, so the caller can log it.
    """
    configured = os.environ.get("ARENA_BASIC_AUTH", "").strip()
    if not configured:
        return False

    want_user, want_password = _split(configured)

    @app.middleware("http")
    async def _require_basic_auth(request: Request, call_next) -> Response:
        if request.url.path == "/healthz":
            return await call_next(request)
        header = request.headers.get("authorization", "")
        scheme, _, payload = header.partition(" ")
        if scheme.lower() == "basic":
            try:
                got_user, got_password = _split(
                    base64.b64decode(payload, validate=True).decode("utf-8")
                )
            except (binascii.Error, UnicodeDecodeError):
                got_user, got_password = "", ""
            # Both halves always compared, so timing doesn't leak the username.
            ok_user = secrets.compare_digest(got_user, want_user)
            ok_password = secrets.compare_digest(got_password, want_password)
            if ok_user and ok_password:
                return await call_next(request)

        return PlainTextResponse("unauthorized", status_code=401, headers=CHALLENGE)

    return True
