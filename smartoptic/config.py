"""Configuration and secrets loading.

Every credential is read from the environment. Nothing is hardcoded, and no
default ever contains a real key.

Optionality is deliberate and differs per provider:

* ``FEATHERLESS_API_KEY`` is required to run a research cycle.
* ``FALLBACK_API_KEY`` is optional: any OpenAI-compatible endpoint, tried only
  when the primary fails.
* ``SUPABASE_URL`` / ``SUPABASE_KEY`` are required only for real ingest and the
  triage write-back; the synthetic path runs without them.
* ``FIRECRAWL_API_KEY`` is always optional — absent, the Literature Agent
  degrades to abstract-only mode (see implementation.md Step 5a).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs"
CACHE_DIR = DATA_DIR / "cache"


class ConfigError(RuntimeError):
    """Raised when a required credential is missing at the point of use."""


def _get(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


@dataclass(frozen=True)
class Settings:
    featherless_api_key: str | None = None
    featherless_base_url: str = "https://api.featherless.ai/v1"
    featherless_model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"

    # Optional second OpenAI-compatible provider, tried only if the primary
    # fails. Same signature, so swapping providers is configuration, not code.
    fallback_api_key: str | None = None
    fallback_base_url: str = "https://openrouter.ai/api/v1"
    fallback_model: str = "meta-llama/llama-3.1-8b-instruct"

    supabase_url: str | None = None
    supabase_key: str | None = None

    firecrawl_api_key: str | None = None
    firecrawl_base_url: str = "https://api.firecrawl.dev/v2"

    ncbi_api_key: str | None = None
    ncbi_email: str | None = None

    guideline_urls: tuple[str, ...] = (
        # Grey literature PubMed cannot reach: rescreening intervals and referral
        # criteria published as guidance pages rather than indexed papers. A
        # short, explicit list — never an open crawl of a domain.
        "https://www.aao.org/education/preferred-practice-pattern/pediatric-eye-evaluations-ppp",
        "https://www.who.int/news-room/fact-sheets/detail/blindness-and-visual-impairment",
        "https://aapos.org/glossary/amblyopia",
    )

    llm_offline: bool = False
    request_timeout: float = 60.0

    data_dir: Path = field(default=DATA_DIR)
    runs_dir: Path = field(default=RUNS_DIR)
    cache_dir: Path = field(default=CACHE_DIR)

    @property
    def firecrawl_enabled(self) -> bool:
        return self.firecrawl_api_key is not None

    @property
    def supabase_enabled(self) -> bool:
        return self.supabase_url is not None and self.supabase_key is not None

    def require_featherless(self) -> str:
        if not self.featherless_api_key:
            raise ConfigError(
                "FEATHERLESS_API_KEY is not set. Copy .env.example to .env and add your key, "
                "or run with SMARTOPTIC_LLM_OFFLINE=1 to replay cached responses."
            )
        return self.featherless_api_key

    def require_supabase(self) -> tuple[str, str]:
        if not self.supabase_enabled:
            raise ConfigError(
                "SUPABASE_URL and SUPABASE_KEY are required for VisionCheck ingest. "
                "Use the synthetic generator instead if you do not have them."
            )
        return self.supabase_url, self.supabase_key  # type: ignore[return-value]

    def ensure_dirs(self) -> None:
        for directory in (self.data_dir, self.runs_dir, self.cache_dir):
            directory.mkdir(parents=True, exist_ok=True)


def _path(name: str, default: Path) -> Path:
    """Let a run be pointed somewhere else.

    Without this, an experiment against a local or throwaway endpoint writes its
    responses into the repository's own cache, where a fabricated recording can
    later be mistaken for a real one.
    """
    raw = _get(name)
    return Path(raw).expanduser() if raw else default


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process. Call ``get_settings.cache_clear()`` in tests."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings(
        featherless_api_key=_get("FEATHERLESS_API_KEY"),
        featherless_base_url=_get("FEATHERLESS_BASE_URL") or "https://api.featherless.ai/v1",
        featherless_model=_get("FEATHERLESS_MODEL") or "meta-llama/Meta-Llama-3.1-8B-Instruct",
        fallback_api_key=_get("FALLBACK_API_KEY"),
        fallback_base_url=_get("FALLBACK_BASE_URL") or "https://openrouter.ai/api/v1",
        fallback_model=_get("FALLBACK_MODEL") or "meta-llama/llama-3.1-8b-instruct",
        supabase_url=_get("SUPABASE_URL"),
        supabase_key=_get("SUPABASE_KEY"),
        firecrawl_api_key=_get("FIRECRAWL_API_KEY"),
        firecrawl_base_url=_get("FIRECRAWL_BASE_URL") or "https://api.firecrawl.dev/v2",
        ncbi_api_key=_get("NCBI_API_KEY"),
        ncbi_email=_get("NCBI_EMAIL"),
        llm_offline=_get("SMARTOPTIC_LLM_OFFLINE") in {"1", "true", "True"},
        data_dir=_path("SMARTOPTIC_DATA_DIR", DATA_DIR),
        runs_dir=_path("SMARTOPTIC_RUNS_DIR", RUNS_DIR),
        cache_dir=_path("SMARTOPTIC_CACHE_DIR", CACHE_DIR),
    )


__all__ = ["ConfigError", "Settings", "get_settings", "PROJECT_ROOT", "DATA_DIR", "RUNS_DIR", "CACHE_DIR"]
