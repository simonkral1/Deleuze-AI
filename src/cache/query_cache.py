from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

import cachetools
try:
    import redis
except ImportError:  # pragma: no cover
    redis = None  # type: ignore


class QueryCache:
    """Unified interface for caching retrieval results."""

    def __init__(self, ttl_seconds: int = 600, max_entries: int = 512) -> None:
        self.ttl_seconds = ttl_seconds
        redis_url = os.getenv("REDIS_URL") or os.getenv("UPSTASH_REDIS_URL")
        self._redis = None
        if redis_url and redis:
            self._redis = redis.from_url(redis_url, decode_responses=True)
        self._local_cache: cachetools.LRUCache[str, tuple[float, Any]] = cachetools.LRUCache(
            maxsize=max_entries
        )

    def get(self, key: str) -> Optional[Any]:
        if self._redis:
            value = self._redis.get(key)
            if value is None:
                return None
            return json.loads(value)
        entry = self._local_cache.get(key)
        if not entry:
            return None
        expires_at, payload = entry
        if expires_at < time.time():
            del self._local_cache[key]
            return None
        return payload

    def set(self, key: str, value: Any) -> None:
        if self._redis:
            self._redis.setex(key, self.ttl_seconds, json.dumps(value))
            return
        expires_at = time.time() + self.ttl_seconds
        self._local_cache[key] = (expires_at, value)


__all__ = ["QueryCache"]

