"""A small disk cache for retrieved documents.

Retrieval is the slow, rate-limited, quota-consuming part of a cycle, and the
things it fetches — a 2022 abstract, a guideline page — do not change between
runs. Caching them means development iterations cost nothing, demo rehearsals
never depend on venue wifi, and NCBI is not hammered with identical queries.

Entries are plain JSON keyed by a hash of the request, so the cache is
inspectable: if a citation looks wrong, the payload it came from is right there
on disk.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

DEFAULT_TTL_SECONDS = 7 * 24 * 3600
"""Literature does not change hour to hour; a week is a sane default."""


def _key(namespace: str, identity: str) -> str:
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
    return f"{namespace}-{digest}"


class DiskCache:
    """JSON payloads on disk, namespaced, with an optional freshness window."""

    def __init__(self, directory: str | Path, ttl_seconds: float | None = DEFAULT_TTL_SECONDS) -> None:
        self.directory = Path(directory)
        self.ttl_seconds = ttl_seconds

    def path_for(self, namespace: str, identity: str) -> Path:
        return self.directory / f"{_key(namespace, identity)}.json"

    def get(self, namespace: str, identity: str) -> Any | None:
        path = self.path_for(namespace, identity)
        if not path.exists():
            return None
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        if self.ttl_seconds is not None:
            age = time.time() - envelope.get("stored_at", 0)
            if age > self.ttl_seconds:
                return None
        return envelope.get("payload")

    def set(self, namespace: str, identity: str, payload: Any) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        envelope = {"namespace": namespace, "identity": identity, "stored_at": time.time(), "payload": payload}
        self.path_for(namespace, identity).write_text(
            json.dumps(envelope, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def __len__(self) -> int:
        return len(list(self.directory.glob("*.json"))) if self.directory.exists() else 0


__all__ = ["DEFAULT_TTL_SECONDS", "DiskCache"]
