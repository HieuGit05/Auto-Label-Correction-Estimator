"""Pieces for serving the demo beyond localhost (`alce serve --public`).

- optional password: HTTP Basic with the code from ALCE_DEMO_ACCESS_CODE (any user name)
- the built React app is served from the same origin, its `/api/...` calls reach the API
- per-client request caps and pruning of old visitor uploads
"""

from __future__ import annotations

import base64
import binascii
import os
import secrets
import shutil
import time
from collections import deque
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

API_PREFIX = "/api"


class SlidingWindowLimiter:
    """At most `limit` events per client within `window_seconds`."""

    def __init__(self, limit: int, window_seconds: float = 3600, clock=time.time):
        self.limit = limit
        self.window_seconds = window_seconds
        self.clock = clock
        self.events: dict[str, deque] = {}
        self.lock = Lock()

    def acquire(self, client: str, detail: str = "Too many requests. Try again later.") -> None:
        with self.lock:
            now = self.clock()
            recent = self.events.setdefault(client, deque())
            while recent and now - recent[0] >= self.window_seconds:
                recent.popleft()
            if len(recent) >= self.limit:
                raise HTTPException(429, detail)
            recent.append(now)

    def release(self, client: str) -> None:
        """Give back the newest slot of `client` (the work it was taken for did not happen)."""
        with self.lock:
            recent = self.events.get(client)
            if recent:
                recent.pop()


class UploadLimiter:
    """Per-visitor cap plus one cap for the whole server, so a caller who changes address
    (or many callers) still cannot run unlimited inference."""

    def __init__(self, per_client_per_hour: int, total_per_hour: int, clock=time.time):
        self.per_client = SlidingWindowLimiter(per_client_per_hour, clock=clock)
        self.total = SlidingWindowLimiter(total_per_hour, clock=clock)

    def acquire(self, client: str) -> None:
        self.per_client.acquire(client, "Upload limit reached.")
        try:
            self.total.acquire("server", "The upload budget of this demo is used up for now.")
        except HTTPException:
            self.per_client.release(client)
            raise


def access_code_accepted(header: str | None, code: str) -> bool:
    if not header or not header.lower().startswith("basic "):
        return False
    try:
        decoded = base64.b64decode(header[6:].strip(), validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return False
    _, _, password = decoded.partition(":")
    return secrets.compare_digest(password.encode(), code.encode())


def install_access_code(app: FastAPI, environment_variable: str) -> bool:
    """Ask for the demo password on every request when the variable is set. True if enabled."""
    code = os.environ.get(environment_variable, "")
    if not code:
        return False

    @app.middleware("http")
    async def require_access_code(request: Request, call_next):
        if request.url.path in ("/health", API_PREFIX + "/health") or access_code_accepted(
            request.headers.get("authorization"), code
        ):
            return await call_next(request)
        return Response(
            status_code=401,
            headers={"WWW-Authenticate": 'Basic realm="ALCE demo", charset="UTF-8"'},
        )

    return True


def install_api_prefix(app: FastAPI) -> None:
    """The built frontend calls `/api/...` (the Vite proxy prefix in development)."""

    @app.middleware("http")
    async def strip_api_prefix(request: Request, call_next):
        path = request.scope["path"]
        if path == API_PREFIX or path.startswith(API_PREFIX + "/"):
            request.scope["path"] = path[len(API_PREFIX) :] or "/"
            request.scope["raw_path"] = request.scope["path"].encode()
        return await call_next(request)


def install_frontend(app: FastAPI, directory: Path) -> None:
    """Serve the Vite build; unknown paths get index.html so client-side routes reload."""
    root = Path(directory).resolve()
    index = root / "index.html"
    if not index.is_file():
        raise FileNotFoundError(f"{index} is missing: run `npm run build` in frontend/")
    api_roots = ("web", "health", "predict", "metrics", "docs", "openapi.json", "redoc")

    @app.get("/{requested_path:path}", include_in_schema=False)
    def frontend(requested_path: str):
        if requested_path.split("/", 1)[0] in api_roots:
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        candidate = (root / requested_path).resolve()
        if requested_path and candidate.is_file() and candidate.is_relative_to(root):
            headers = (
                {"Cache-Control": "public, max-age=31536000, immutable"}
                if requested_path.startswith("assets/")
                else {}
            )
            return FileResponse(candidate, headers=headers)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


_prune_lock = Lock()


def prune_uploads(directory: Path, keep: int) -> int:
    """Delete all but the newest `keep` visitor uploads. Returns how many were removed."""
    directory = Path(directory)
    if not directory.is_dir():
        return 0
    with _prune_lock:  # two uploads finishing together must not delete under each other
        dated = []
        for path in directory.iterdir():
            if not (path.name.startswith("upload-") and path.is_dir()):
                continue
            try:
                dated.append((path.stat().st_mtime, path))
            except FileNotFoundError:  # removed by another process meanwhile
                continue
        dated.sort(key=lambda item: item[0], reverse=True)
        for _, path in dated[keep:]:
            shutil.rmtree(path, ignore_errors=True)
        return max(len(dated) - keep, 0)
