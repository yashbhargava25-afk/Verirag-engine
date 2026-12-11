"""Sliding-window in-memory rate limiter for FastAPI endpoints."""

import asyncio
import time
from collections import defaultdict, deque

from app.core.exceptions import RateLimitExceededError


class RateLimiter:
    """Async sliding-window rate limiter keyed by user ID or client IP."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> None:
        """Record a request for `key` or raise RateLimitExceededError."""
        now = time.monotonic()
        cutoff = now - self.window_seconds

        async with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                raise RateLimitExceededError(retry_after=retry_after)

            bucket.append(now)
