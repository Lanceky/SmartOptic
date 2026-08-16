"""Smoke test for the model seam: does a real call round-trip, and does replay work?

Run it three ways:

    python -m smartoptic.llm.smoke            # live if a key is set, else replay
    python -m smartoptic.llm.smoke --offline  # replay only; fails loudly on a miss
    python -m smartoptic.llm.smoke --check    # config report, no network

The second form is the one that matters before a demo: it proves the pipeline
runs with the network unplugged.
"""

from __future__ import annotations

import argparse
import sys

from pydantic import BaseModel, Field

from smartoptic.config import ConfigError, get_settings
from smartoptic.llm.client import CacheMissError, LLMClient, LLMError


class ScreeningNote(BaseModel):
    """A trivial shape, chosen so a small model can hit it reliably."""

    model_config = {"extra": "forbid"}

    summary: str = Field(description="One sentence, plain English")
    confidence: float = Field(ge=0, le=1, description="0 to 1")
    keywords: list[str] = Field(default_factory=list, max_length=5)


PROMPT = (
    "A school vision screening app scores a child's acuity from as few as three "
    "taps before the test terminates. In one sentence, state the risk this poses "
    "to the reported result. Give a confidence between 0 and 1, and up to five "
    "keywords."
)


def check() -> int:
    settings = get_settings()
    print(f"featherless key : {'set' if settings.featherless_api_key else 'MISSING'}")
    print(f"featherless model: {settings.featherless_model}")
    print(f"fallback key    : {'set' if settings.fallback_api_key else 'not configured'}")
    print(f"offline mode    : {settings.llm_offline}")
    client = LLMClient(settings)
    print(f"cache directory : {client.cache.directory}")
    print(f"recorded calls  : {len(client.cache)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Round-trip a Pydantic model through the LLM seam")
    parser.add_argument("--offline", action="store_true", help="replay only; never touch the network")
    parser.add_argument("--check", action="store_true", help="print configuration and exit")
    parser.add_argument("--cycle-id", default=None, help="write a trace to runs/<cycle_id>/llm/")
    args = parser.parse_args()

    if args.check:
        return check()

    settings = get_settings()
    offline = True if args.offline else None

    try:
        with LLMClient(settings, offline=offline, cycle_id=args.cycle_id) as client:
            note = client.complete(PROMPT, ScreeningNote, label="smoke-test")
            call = client.calls[-1]

            print(f"summary   : {note.summary}")
            print(f"confidence: {note.confidence}")
            print(f"keywords  : {', '.join(note.keywords) or '(none)'}")
            print(
                f"source    : {'replayed from cache' if call.replayed else 'live call, now recorded'}"
                f"  ({call.provider}, {call.attempts} attempt(s), {call.duration_s:.2f}s)"
            )
            if call.replayed:
                print("network   : not required")
            if client.trace_dir():
                print(f"trace     : {client.trace_dir()}")
    except CacheMissError as exc:
        print(f"cache miss: {exc}", file=sys.stderr)
        return 2
    except ConfigError as exc:
        print(f"not configured: {exc}", file=sys.stderr)
        return 3
    except LLMError as exc:
        print(f"failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
