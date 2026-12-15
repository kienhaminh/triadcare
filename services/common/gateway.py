"""Shared authenticated imaging gateway (FastAPI app factory).

One factory builds the analyze-only gateway each inference service exposes:
bearer-token middleware, ``/health``, ``POST /v1/studies/{case_id}/analyze``,
then the MCP SSE app mounted at ``/``. Services pass only their title,
analyze tool, modality, and env-var prefix; ``run_gateway`` takes the default port.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

_CASE_ID_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")


def normalize_case_id(case_id: str) -> str:
    normalized = case_id.strip().upper()
    if not normalized or len(normalized) > 64 or any(
        char not in _CASE_ID_CHARS for char in normalized
    ):
        raise HTTPException(status_code=400, detail="invalid study id")
    return normalized


def parse_allowed_case_ids() -> frozenset[str]:
    return frozenset(
        value.strip().upper()
        for value in os.environ.get("IMAGING_ALLOWED_CASE_IDS", "").split(",")
        if value.strip()
    )


def require_allowed_case(case_id: str, allowed_case_ids: frozenset[str]) -> str:
    normalized = normalize_case_id(case_id)
    if not allowed_case_ids or normalized not in allowed_case_ids:
        raise HTTPException(status_code=404, detail="study not available")
    return normalized


class GatewayAuthMiddleware(BaseHTTPMiddleware):
    """Protect all data and MCP routes while leaving health checks probeable."""

    def __init__(self, app, auth_token: str):
        super().__init__(app)
        self._auth_token = auth_token

    async def dispatch(self, request: Request, call_next):
        if request.url.path == "/health":
            return await call_next(request)
        if not self._auth_token:
            return await call_next(request)
        if request.headers.get("authorization") != f"Bearer {self._auth_token}":
            return JSONResponse(
                status_code=401,
                content={"detail": "missing or invalid gateway token"},
            )
        return await call_next(request)


def build_gateway_app(
    *,
    title: str,
    analyze_fn: Callable[..., dict],
    modality: str,
    env_prefix: str,
    mcp,
    extra_routes: Callable[[FastAPI], None] | None = None,
) -> FastAPI:
    """Build one service's gateway app.

    ``extra_routes`` runs after the shared routes and before the MCP mount so
    REST routes keep matching first.
    """
    data_root = Path(os.environ.get(f"{env_prefix}_DATA_ROOT", "/data/dlbs"))
    auth_token = os.environ.get("IMAGING_GATEWAY_TOKEN", "").strip()
    allowed_case_ids = parse_allowed_case_ids()

    app = FastAPI(title=title, version="0.1.0")
    app.add_middleware(GatewayAuthMiddleware, auth_token=auth_token)

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "data_root_mounted": data_root.is_dir(),
            "allowlist_configured": bool(allowed_case_ids),
            "alias_configured": bool(os.environ.get("IMAGING_CASE_ALIASES", "").strip()),
        }

    @app.post("/v1/studies/{case_id}/analyze")
    def analyze(case_id: str):
        allowed_case_id = require_allowed_case(case_id, allowed_case_ids)
        try:
            return analyze_fn(
                patient_id="local-gateway",
                case_id=allowed_case_id,
                modality=modality,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="study analysis failed") from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail="study analysis unavailable") from exc

    if extra_routes is not None:
        extra_routes(app)

    # mounted at "/" -- must come after the REST routes so Starlette matches health/preview first
    app.mount("/", mcp.sse_app(mount_path="/"))
    return app


def run_gateway(app: FastAPI, *, env_prefix: str, port: int) -> None:
    uvicorn.run(
        app,
        host=os.environ.get(f"{env_prefix}_MCP_HOST", "0.0.0.0"),
        port=int(os.environ.get(f"{env_prefix}_MCP_PORT", str(port))),
    )
