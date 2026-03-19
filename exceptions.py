"""
Domain-specific exceptions and FastAPI handlers.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class AppError(Exception):
    """Base class for application-level errors."""

    status_code: int = 500
    detail: str = "Application error"

    def __init__(self, detail: str | None = None):
        super().__init__(detail or self.detail)
        if detail:
            self.detail = detail


class DocumentTooLarge(AppError):
    status_code = 413
    detail = "Document exceeds the maximum allowed size."


class UnsupportedFormat(AppError):
    status_code = 415
    detail = "Unsupported document format."


class SessionNotFound(AppError):
    status_code = 404
    detail = "Session not found."


class DocumentNotFound(AppError):
    status_code = 404
    detail = "Document not found."


class IndexCorrupted(AppError):
    status_code = 500
    detail = "Persisted index could not be loaded."


class RateLimited(AppError):
    status_code = 429
    detail = "Too many requests. Please slow down."


# ---------------------------------------------------------------------------
# FastAPI integration
# ---------------------------------------------------------------------------

def register_exception_handlers(app: FastAPI) -> None:
    """Register handlers for all known AppError subclasses."""

    async def _handle(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.__class__.__name__, "detail": exc.detail},
        )

    for cls in (
        DocumentTooLarge,
        UnsupportedFormat,
        SessionNotFound,
        DocumentNotFound,
        IndexCorrupted,
        RateLimited,
        AppError,
    ):
        app.add_exception_handler(cls, _handle)
