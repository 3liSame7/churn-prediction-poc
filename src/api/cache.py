"""
Lightweight in-memory TTL + LRU cache using only the Python stdlib.

Usage:
    cache = TTLCache(maxsize=256, ttl_seconds=300)
    cache.get(key)          # returns value or None
    cache.set(key, value)   # stores with automatic expiry
    cache.stats()           # {"hits": ..., "misses": ..., "size": ...}
"""

import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Any, Optional


class TTLCache:
    """Thread-safe LRU cache with per-entry TTL expiration.

    Parameters
    ----------
    maxsize : int
        Maximum number of entries before the oldest is evicted.
    ttl_seconds : int
        How many seconds each entry stays valid (default 5 min).
    """

    def __init__(self, maxsize: int = 256, ttl_seconds: int = 300):
        self._maxsize = maxsize
        self._ttl = ttl_seconds
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    # ── public API ──────────────────────────────────────────────
    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            value, expires_at = entry
            if time.monotonic() > expires_at:
                # expired → evict
                del self._store[key]
                self._misses += 1
                return None
            # move to end (most-recently used)
            self._store.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (value, time.monotonic() + self._ttl)
            # evict oldest if over capacity
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> dict:
        with self._lock:
            return {
                "size": len(self._store),
                "maxsize": self._maxsize,
                "ttl_seconds": self._ttl,
                "hits": self._hits,
                "misses": self._misses,
            }

    # ── helpers ─────────────────────────────────────────────────
    @staticmethod
    def make_key(obj: Any) -> str:
        """Deterministic hash key from a JSON-serialisable object."""
        raw = json.dumps(obj, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()


# ── singleton caches (one per concern) ──────────────────────────
predict_cache = TTLCache(maxsize=512, ttl_seconds=600)   # 10 min
chat_cache = TTLCache(maxsize=256, ttl_seconds=300)      # 5 min
