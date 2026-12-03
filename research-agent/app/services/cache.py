import time
from typing import Any


class ResearchCache:
    def __init__(self, ttl_seconds: int) -> None:
        self.ttl_seconds = ttl_seconds
        self._entries: dict[str, tuple[float, dict[str, Any]]] = {}

    def get(self, key: str) -> dict[str, Any] | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if expires_at <= time.monotonic():
            del self._entries[key]
            return None
        return value.copy()

    def set(self, key: str, value: dict[str, Any]) -> None:
        if self.ttl_seconds > 0:
            now = time.monotonic()
            self._entries = {
                entry_key: entry
                for entry_key, entry in self._entries.items()
                if entry[0] > now
            }
            self._entries[key] = (now + self.ttl_seconds, value.copy())

    def clear(self) -> None:
        self._entries.clear()

