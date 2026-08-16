"""Record/replay for model calls.

This exists because of a documented property of the upstream provider:
Featherless accepts a ``seed`` parameter but warns that it is *"not reliable, as
we use multiple servers"*. There is therefore **no way to make a live call
reproducible**. If a research cycle is to be re-runnable — and a judged demo had
better be — reproducibility has to come from recording what the model said, not
from asking it nicely to say the same thing twice.

So every successful call is written here, keyed by a hash of everything that
could change the answer. Offline mode then replays from this store, which makes
the whole pipeline runnable on a plane, on venue wifi, or after the quota is
gone.

The key deliberately includes the response schema. Two calls with identical
prompts but different expected shapes are different calls, and must not share a
cached answer.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CACHE_VERSION = "1"
"""Bump when the request encoding changes, to invalidate stale entries."""


def cache_key(
    *,
    model: str,
    messages: list[dict[str, str]],
    schema: dict[str, Any] | None,
    temperature: float,
    max_tokens: int,
) -> str:
    """A stable fingerprint of everything that could change the response."""
    payload = {
        "v": CACHE_VERSION,
        "model": model,
        "messages": messages,
        "schema": schema,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True)
class CachedResponse:
    """One recorded model reply, plus enough context to audit it later."""

    key: str
    model: str
    content: str
    recorded_at: str
    provider: str
    usage: dict[str, Any] | None = None
    attempt: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "model": self.model,
            "content": self.content,
            "recorded_at": self.recorded_at,
            "provider": self.provider,
            "usage": self.usage,
            "attempt": self.attempt,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CachedResponse:
        return cls(
            key=data["key"],
            model=data["model"],
            content=data["content"],
            recorded_at=data.get("recorded_at", ""),
            provider=data.get("provider", "unknown"),
            usage=data.get("usage"),
            attempt=data.get("attempt", 1),
        )


class ResponseCache:
    """A directory of recorded replies, one JSON file per call."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def path_for(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> CachedResponse | None:
        path = self.path_for(key)
        if not path.exists():
            return None
        try:
            return CachedResponse.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, KeyError):
            return None

    def put(
        self,
        key: str,
        *,
        model: str,
        content: str,
        provider: str,
        usage: dict[str, Any] | None = None,
        attempt: int = 1,
    ) -> CachedResponse:
        self.directory.mkdir(parents=True, exist_ok=True)
        entry = CachedResponse(
            key=key,
            model=model,
            content=content,
            recorded_at=datetime.now(timezone.utc).isoformat(),
            provider=provider,
            usage=usage,
            attempt=attempt,
        )
        self.path_for(key).write_text(
            json.dumps(entry.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return entry

    def __len__(self) -> int:
        return len(list(self.directory.glob("*.json"))) if self.directory.exists() else 0


__all__ = ["CACHE_VERSION", "CachedResponse", "ResponseCache", "cache_key"]
