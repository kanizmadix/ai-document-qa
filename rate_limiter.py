"""
In-memory rate limiter middleware for FastAPI.

Sliding-window per client IP. Trips with HTTP 429 once the configured
per-minute budget is exhausted.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from threading import Lock

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from config import settings


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.time()
        cutoff = now - 60.0
        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.per_minute:
                retry_after = int(60 - (now - bucket[0])) + 1
                return False, max(retry_after, 1)
            bucket.append(now)
            return True, 0


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, per_minute: int | None = None, exempt_paths: tuple[str, ...] = ("/health",)):
        super().__init__(app)
        self._limiter = RateLimiter(per_minute or settings.RATE_LIMIT_PER_MINUTE)
        self._exempt = exempt_paths

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable],
    ):
        if any(request.url.path.startswith(p) for p in self._exempt):
            return await call_next(request)

        client_ip = (request.client.host if request.client else "anonymous") or "anonymous"
        allowed, retry_after = self._limiter.allow(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "error": "RateLimited",
                    "detail": "Too many requests; slow down.",
                    "retry_after": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )
        return await call_next(request)
