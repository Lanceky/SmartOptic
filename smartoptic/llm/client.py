"""The one seam through which every model call in SmartOptic passes.

Nothing else in the project may talk to a model. That constraint is what makes
the provider swappable, the trace complete, and the demo runnable offline.

**Structured output is enforced here, not hoped for.** Featherless supports
OpenAI's ``response_format={"type": "json_object"}``, which guarantees
syntactically valid JSON — but it does *not* support ``json_schema`` mode, so
nothing upstream constrains the shape. The contract is therefore closed on this
side: the requested Pydantic schema is injected into the prompt, the reply is
parsed and validated locally, and a failure is retried exactly once with the
validation error fed back. A second failure raises. At no point does this module
degrade to scraping prose for numbers — a malformed answer is an error, not an
invitation to guess.

**Reproducibility comes from recording, not from ``seed``.** The provider
documents ``seed`` as unreliable because requests are spread across servers, so
every successful reply is written to a cache keyed by the full request. Offline
mode replays it. This is what lets a cycle be re-run identically.

Note the free tier allows only about two concurrent connections and 15B-parameter
models, so callers should stay sequential; there is no connection-pooling
cleverness here on purpose.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from smartoptic.config import Settings, get_settings
from smartoptic.llm.cache import ResponseCache, cache_key

T = TypeVar("T", bound=BaseModel)

DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.0

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
TRANSPORT_ATTEMPTS = 3
BACKOFF_SECONDS = 2.0


class LLMError(RuntimeError):
    """Base class for every failure originating in the model layer."""


class LLMTransportError(LLMError):
    """The provider could not be reached, or refused the request."""


class LLMValidationError(LLMError):
    """The model replied, but never in the shape the caller requires."""

    def __init__(self, message: str, *, raw: str, errors: str) -> None:
        super().__init__(message)
        self.raw = raw
        self.errors = errors


class CacheMissError(LLMError):
    """Offline mode was asked for a call that was never recorded."""


@dataclass(frozen=True)
class Provider:
    """An OpenAI-compatible endpoint. Swapping providers is constructing another."""

    name: str
    base_url: str
    api_key: str
    model: str

    @property
    def chat_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            # Featherless asks callers to identify themselves; harmless elsewhere.
            "HTTP-Referer": "https://github.com/Lanceky/SmartOptic",
            "X-Title": "SmartOptic",
        }


@dataclass
class CallRecord:
    """One completed call, kept for the trace the dossier will show."""

    label: str
    provider: str
    model: str
    key: str
    attempts: int
    replayed: bool
    duration_s: float
    messages: list[dict[str, str]]
    raw_response: str
    parsed: dict[str, Any] | None = None
    error: str | None = None
    usage: dict[str, Any] | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "timestamp": self.timestamp,
            "provider": self.provider,
            "model": self.model,
            "cache_key": self.key,
            "attempts": self.attempts,
            "replayed": self.replayed,
            "duration_s": round(self.duration_s, 3),
            "usage": self.usage,
            "messages": self.messages,
            "raw_response": self.raw_response,
            "parsed": self.parsed,
            "error": self.error,
        }


# --------------------------------------------------------------------------
# JSON extraction — models wrap their answers in all sorts of things
# --------------------------------------------------------------------------


def extract_json(text: str) -> str:
    """Pull the first complete JSON object out of a model reply.

    ``json_object`` mode makes this *usually* unnecessary, but not always: some
    models still emit a fenced block or a sentence of preamble, and a fallback
    provider may not support the mode at all. String literals are tracked so a
    brace inside a quoted value cannot terminate the scan early.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        parts = stripped.split("```")
        if len(parts) >= 2:
            fenced = parts[1]
            if fenced.startswith("json"):
                fenced = fenced[4:]
            stripped = fenced.strip()

    start = stripped.find("{")
    if start == -1:
        raise LLMValidationError(
            "model reply contained no JSON object", raw=text, errors="no '{' found"
        )

    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(stripped)):
        ch = stripped[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return stripped[start : i + 1]

    raise LLMValidationError(
        "model reply contained an unterminated JSON object", raw=text, errors="unbalanced braces"
    )


def schema_prompt(response_model: type[BaseModel]) -> str:
    """Describe the required shape in the prompt, since the API cannot enforce it."""
    schema = response_model.model_json_schema()
    return (
        "Respond with a single JSON object and nothing else. No prose, no code "
        "fences, no explanation. The object must validate against this JSON Schema:\n"
        f"{json.dumps(schema, indent=2)}"
    )


# --------------------------------------------------------------------------
# The client
# --------------------------------------------------------------------------


class LLMClient:
    """Sends prompts, returns validated Pydantic objects, records everything."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        offline: bool | None = None,
        cycle_id: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.offline = self.settings.llm_offline if offline is None else offline
        self.cycle_id = cycle_id
        self.cache = ResponseCache(self.settings.cache_dir / "llm")
        self._client = client
        self.calls: list[CallRecord] = []

    # -- providers ---------------------------------------------------------

    def primary(self) -> Provider:
        return Provider(
            name="featherless",
            base_url=self.settings.featherless_base_url,
            api_key=self.settings.require_featherless(),
            model=self.settings.featherless_model,
        )

    def secondary(self) -> Provider | None:
        """An optional OpenAI-compatible backup behind the identical signature."""
        if not self.settings.fallback_api_key:
            return None
        return Provider(
            name="fallback",
            base_url=self.settings.fallback_base_url,
            api_key=self.settings.fallback_api_key,
            model=self.settings.fallback_model,
        )

    # -- transport ---------------------------------------------------------

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.settings.request_timeout)
        return self._client

    def _post(self, provider: Provider, payload: dict[str, Any]) -> dict[str, Any]:
        """POST with backoff on transient failures, and clear messages on the rest."""
        last: Exception | None = None

        for attempt in range(1, TRANSPORT_ATTEMPTS + 1):
            try:
                response = self._http().post(
                    provider.chat_url, headers=provider.headers(), json=payload
                )
            except httpx.RequestError as exc:
                last = LLMTransportError(
                    f"{provider.name}: could not reach {provider.chat_url}: {exc}"
                )
                if attempt < TRANSPORT_ATTEMPTS:
                    time.sleep(BACKOFF_SECONDS * attempt)
                    continue
                raise last from exc

            if response.status_code == 200:
                return response.json()

            detail = _error_detail(response)
            if response.status_code == 401:
                raise LLMTransportError(
                    f"{provider.name}: rejected the API key (401). Check FEATHERLESS_API_KEY. {detail}"
                )
            if response.status_code == 403:
                raise LLMTransportError(
                    f"{provider.name}: model '{provider.model}' is not available on this plan, or "
                    f"is gated on Hugging Face and must be accepted there first (403). {detail}"
                )
            if response.status_code == 404:
                raise LLMTransportError(
                    f"{provider.name}: model '{provider.model}' was not found (404). {detail}"
                )
            if response.status_code in RETRYABLE_STATUS and attempt < TRANSPORT_ATTEMPTS:
                # 429 here means concurrent-unit exhaustion, not a token quota;
                # the free tier allows about two in flight, so waiting works.
                time.sleep(BACKOFF_SECONDS * attempt)
                last = LLMTransportError(f"{provider.name}: HTTP {response.status_code}. {detail}")
                continue

            raise LLMTransportError(f"{provider.name}: HTTP {response.status_code}. {detail}")

        raise last or LLMTransportError(f"{provider.name}: request failed")

    def _send(
        self, messages: list[dict[str, str]], temperature: float, max_tokens: int
    ) -> tuple[str, Provider, dict[str, Any] | None]:
        """Try the primary provider, then the secondary if one is configured."""
        providers: list[Provider] = []
        primary_error: Exception | None = None
        try:
            providers.append(self.primary())
        except Exception as exc:  # a missing key is recoverable if a fallback exists
            primary_error = exc

        backup = self.secondary()
        if backup is not None:
            providers.append(backup)
        if not providers:
            raise primary_error or LLMTransportError("no provider configured")

        last: Exception | None = primary_error
        for provider in providers:
            payload = {
                "model": provider.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
            }
            try:
                data = self._post(provider, payload)
            except LLMTransportError as exc:
                last = exc
                continue

            try:
                content = data["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                last = LLMTransportError(f"{provider.name}: unexpected response shape: {data}")
                continue
            return content, provider, data.get("usage")

        raise last or LLMTransportError("every configured provider failed")

    # -- the public seam ---------------------------------------------------

    def complete(
        self,
        prompt: str,
        response_model: type[T],
        *,
        system: str | None = None,
        label: str = "call",
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> T:
        """Send ``prompt``, return a validated ``response_model`` instance.

        Raises :class:`LLMValidationError` if two attempts both fail to produce
        the required shape, and :class:`LLMTransportError` if no provider could
        be reached. It never returns a partially-parsed or best-effort object.
        """
        schema = response_model.model_json_schema()
        base_system = system or "You are a careful research assistant."
        messages = [
            {"role": "system", "content": f"{base_system}\n\n{schema_prompt(response_model)}"},
            {"role": "user", "content": prompt},
        ]

        started = time.perf_counter()
        attempts = 0
        raw = ""
        last_error: LLMValidationError | None = None

        while attempts < 2:
            attempts += 1
            key = cache_key(
                model=self._cache_model_name(),
                messages=messages,
                schema=schema,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            raw, provider_name, usage, replayed = self._obtain(
                key, messages, temperature, max_tokens, label
            )

            try:
                parsed = response_model.model_validate_json(extract_json(raw))
            except (ValidationError, LLMValidationError) as exc:
                errors = exc.json() if isinstance(exc, ValidationError) else exc.errors
                last_error = LLMValidationError(
                    f"{label}: model output did not match {response_model.__name__}",
                    raw=raw,
                    errors=str(errors),
                )
                if attempts >= 2:
                    break
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            "That response was rejected by the schema validator with these "
                            f"errors:\n{errors}\n\nReturn the corrected JSON object only. "
                            "Every required field must be present and correctly typed."
                        ),
                    },
                ]
                continue

            self._record(
                CallRecord(
                    label=label,
                    provider=provider_name,
                    model=self._cache_model_name(),
                    key=key,
                    attempts=attempts,
                    replayed=replayed,
                    duration_s=time.perf_counter() - started,
                    messages=messages,
                    raw_response=raw,
                    parsed=parsed.model_dump(mode="json"),
                    usage=usage,
                )
            )
            return parsed

        assert last_error is not None
        self._record(
            CallRecord(
                label=label,
                provider=self._cache_model_name(),
                model=self._cache_model_name(),
                key="",
                attempts=attempts,
                replayed=False,
                duration_s=time.perf_counter() - started,
                messages=messages,
                raw_response=raw,
                error=str(last_error.errors),
            )
        )
        raise last_error

    # -- helpers -----------------------------------------------------------

    def _cache_model_name(self) -> str:
        """Cache keys follow the configured model, not whichever provider answered."""
        return self.settings.featherless_model

    def _obtain(
        self,
        key: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        label: str,
    ) -> tuple[str, str, dict[str, Any] | None, bool]:
        """Replay if we can, call the network if we must, record either way."""
        cached = self.cache.get(key)
        if cached is not None:
            return cached.content, f"{cached.provider} (replay)", cached.usage, True

        if self.offline:
            raise CacheMissError(
                f"{label}: offline mode is on and this exact call was never recorded "
                f"(key {key}). Run once with a live FEATHERLESS_API_KEY to record it, "
                f"or check that the prompt has not changed since recording."
            )

        content, provider, usage = self._send(messages, temperature, max_tokens)
        self.cache.put(
            key, model=provider.model, content=content, provider=provider.name, usage=usage
        )
        return content, provider.name, usage, False

    def _record(self, record: CallRecord) -> None:
        self.calls.append(record)
        directory = self.trace_dir()
        if directory is None:
            return
        directory.mkdir(parents=True, exist_ok=True)
        index = len(list(directory.glob("*.json"))) + 1
        safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in record.label)
        path = directory / f"{index:03d}-{safe}.json"
        path.write_text(json.dumps(record.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    def trace_dir(self) -> Path | None:
        if self.cycle_id is None:
            return None
        return self.settings.runs_dir / self.cycle_id / "llm"

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _error_detail(response: httpx.Response) -> str:
    """Featherless does not document an error schema, so read it defensively."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:300]
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error)
        if error:
            return str(error)
        if "message" in body:
            return str(body["message"])
    return json.dumps(body)[:300]


def complete(prompt: str, response_model: type[T], **kwargs: Any) -> T:
    """Module-level convenience for one-off calls."""
    label = kwargs.pop("label", "call")
    cycle_id = kwargs.pop("cycle_id", None)
    with LLMClient(cycle_id=cycle_id) as client:
        return client.complete(prompt, response_model, label=label, **kwargs)


__all__ = [
    "CacheMissError",
    "CallRecord",
    "LLMClient",
    "LLMError",
    "LLMTransportError",
    "LLMValidationError",
    "Provider",
    "complete",
    "extract_json",
    "schema_prompt",
]
