"""LLM access. Every model call in the project passes through :mod:`smartoptic.llm.client`.

Keeping this a single seam is what makes the provider swappable, the audit
trace complete, and the demo runnable with the network off.
"""

from smartoptic.llm.client import (
    CacheMissError,
    LLMClient,
    LLMError,
    LLMTransportError,
    LLMValidationError,
    complete,
)

__all__ = [
    "CacheMissError",
    "LLMClient",
    "LLMError",
    "LLMTransportError",
    "LLMValidationError",
    "complete",
]
