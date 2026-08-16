"""Tests for the model seam.

Every case here runs against a mock transport, so the suite needs no API key and
no network. What is being guarded is the seam's promises: validated objects or a
raised error (never a best-effort dict), exactly one repair attempt, a recording
of every call, and an offline mode that fails loudly rather than inventing an
answer.
"""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import BaseModel, Field

from smartoptic.config import ConfigError, Settings
from smartoptic.llm.cache import ResponseCache, cache_key
from smartoptic.llm.client import (
    CacheMissError,
    LLMClient,
    LLMTransportError,
    LLMValidationError,
    extract_json,
    schema_prompt,
)


class Note(BaseModel):
    model_config = {"extra": "forbid"}

    summary: str
    confidence: float = Field(ge=0, le=1)
    keywords: list[str] = Field(default_factory=list)


VALID = {"summary": "three taps is not a measurement", "confidence": 0.8, "keywords": ["acuity"]}


def settings_for(tmp_path, **overrides) -> Settings:
    base = dict(
        featherless_api_key="test-key",
        featherless_model="test/model",
        data_dir=tmp_path / "data",
        runs_dir=tmp_path / "runs",
        cache_dir=tmp_path / "cache",
        request_timeout=5.0,
    )
    base.update(overrides)
    return Settings(**base)


def transport_returning(*bodies: object, capture: list | None = None) -> httpx.MockTransport:
    """Replies with each body in turn; ints are treated as error status codes."""
    queue = list(bodies)

    def handler(request: httpx.Request) -> httpx.Response:
        if capture is not None:
            capture.append(json.loads(request.content))
        body = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(body, int):
            return httpx.Response(body, json={"error": {"message": "upstream said no"}})
        content = body if isinstance(body, str) else json.dumps(body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"total_tokens": 42},
            },
        )

    return httpx.MockTransport(handler)


def client_with(tmp_path, transport: httpx.MockTransport, **kwargs) -> LLMClient:
    settings = kwargs.pop("settings", None) or settings_for(tmp_path)
    return LLMClient(settings, client=httpx.Client(transport=transport), **kwargs)


# --------------------------------------------------------------------------
# JSON extraction — models decorate their answers in predictable ways
# --------------------------------------------------------------------------


def test_extract_json_passes_through_a_bare_object():
    assert json.loads(extract_json('{"a": 1}')) == {"a": 1}


def test_extract_json_unwraps_a_fenced_block():
    assert json.loads(extract_json('```json\n{"a": 1}\n```')) == {"a": 1}


def test_extract_json_ignores_preamble_prose():
    assert json.loads(extract_json('Sure! Here is the JSON:\n{"a": 1}')) == {"a": 1}


def test_extract_json_is_not_fooled_by_braces_inside_strings():
    raw = '{"summary": "a } brace", "n": 1}'
    assert json.loads(extract_json(raw)) == {"summary": "a } brace", "n": 1}


def test_extract_json_handles_nested_objects():
    raw = 'text {"outer": {"inner": {"deep": true}}} trailing'
    assert json.loads(extract_json(raw)) == {"outer": {"inner": {"deep": True}}}


def test_extract_json_rejects_a_reply_with_no_object():
    with pytest.raises(LLMValidationError):
        extract_json("I cannot help with that.")


def test_extract_json_rejects_an_unterminated_object():
    with pytest.raises(LLMValidationError):
        extract_json('{"a": 1')


def test_schema_prompt_carries_the_field_names():
    prompt = schema_prompt(Note)
    assert "summary" in prompt and "confidence" in prompt


# --------------------------------------------------------------------------
# The happy path and the request we actually send
# --------------------------------------------------------------------------


def test_complete_returns_a_validated_model(tmp_path):
    with client_with(tmp_path, transport_returning(VALID)) as client:
        note = client.complete("prompt", Note)
    assert isinstance(note, Note)
    assert note.confidence == 0.8


def test_request_asks_for_json_object_mode(tmp_path):
    """json_schema mode is undocumented upstream; json_object is what works."""
    sent: list = []
    with client_with(tmp_path, transport_returning(VALID, capture=sent)) as client:
        client.complete("prompt", Note)
    assert sent[0]["response_format"] == {"type": "json_object"}
    assert sent[0]["model"] == "test/model"
    assert sent[0]["temperature"] == 0.0


def test_the_schema_is_sent_in_the_prompt(tmp_path):
    sent: list = []
    with client_with(tmp_path, transport_returning(VALID, capture=sent)) as client:
        client.complete("prompt", Note)
    system = sent[0]["messages"][0]["content"]
    assert "confidence" in system and "JSON Schema" in system


def test_fenced_output_still_validates(tmp_path):
    fenced = f"```json\n{json.dumps(VALID)}\n```"
    with client_with(tmp_path, transport_returning(fenced)) as client:
        assert client.complete("prompt", Note).summary == VALID["summary"]


# --------------------------------------------------------------------------
# Repair: exactly one retry, then an honest failure
# --------------------------------------------------------------------------


def test_a_bad_response_is_retried_once_with_the_error_fed_back(tmp_path):
    sent: list = []
    bad = {"summary": "missing confidence"}
    with client_with(tmp_path, transport_returning(bad, VALID, capture=sent)) as client:
        note = client.complete("prompt", Note)

    assert note.confidence == 0.8
    assert len(sent) == 2
    repair = sent[1]["messages"][-1]["content"]
    assert "rejected by the schema validator" in repair
    assert client.calls[-1].attempts == 2


def test_two_failures_raise_rather_than_degrade(tmp_path):
    bad = {"summary": "no confidence field"}
    with client_with(tmp_path, transport_returning(bad)) as client:
        with pytest.raises(LLMValidationError) as exc:
            client.complete("prompt", Note)
    assert "did not match Note" in str(exc.value)
    assert exc.value.raw


def test_out_of_range_values_are_rejected_not_clamped(tmp_path):
    """Validation is the contract; a 1.5 confidence must never be silently kept."""
    bad = {"summary": "x", "confidence": 1.5}
    with client_with(tmp_path, transport_returning(bad)) as client:
        with pytest.raises(LLMValidationError):
            client.complete("prompt", Note)


def test_prose_only_replies_never_become_data(tmp_path):
    with client_with(tmp_path, transport_returning("I think confidence is high.")) as client:
        with pytest.raises(LLMValidationError):
            client.complete("prompt", Note)


# --------------------------------------------------------------------------
# Recording and replay — the only reproducibility available to us
# --------------------------------------------------------------------------


def test_a_successful_call_is_recorded(tmp_path):
    settings = settings_for(tmp_path)
    with client_with(tmp_path, transport_returning(VALID), settings=settings) as client:
        client.complete("prompt", Note)
        assert len(client.cache) == 1


def test_a_recorded_call_replays_without_the_network(tmp_path):
    settings = settings_for(tmp_path)
    with client_with(tmp_path, transport_returning(VALID), settings=settings) as client:
        first = client.complete("prompt", Note)

    def explode(request: httpx.Request) -> httpx.Response:
        raise AssertionError("offline replay must not touch the network")

    with client_with(
        tmp_path, httpx.MockTransport(explode), settings=settings, offline=True
    ) as replay:
        second = replay.complete("prompt", Note)

    assert second == first
    assert replay.calls[-1].replayed is True


def test_offline_mode_fails_loudly_on_an_unrecorded_call(tmp_path):
    with client_with(tmp_path, transport_returning(VALID), offline=True) as client:
        with pytest.raises(CacheMissError) as exc:
            client.complete("never recorded", Note)
    assert "never recorded" in str(exc.value)


def test_replay_reproduces_a_repair_sequence_not_just_the_final_answer(tmp_path):
    """A recorded cycle that needed a retry must replay the retry too.

    Both attempts are keyed separately, so offline mode walks the same path —
    bad reply, validation failure, corrected reply — rather than jumping to the
    answer. The trace a judge sees offline is the trace that really happened.
    """
    settings = settings_for(tmp_path)
    bad = {"summary": "missing confidence"}
    with client_with(tmp_path, transport_returning(bad, VALID), settings=settings) as client:
        live = client.complete("prompt", Note)
        assert client.calls[-1].attempts == 2

    def explode(request: httpx.Request) -> httpx.Response:
        raise AssertionError("offline replay must not touch the network")

    with client_with(
        tmp_path, httpx.MockTransport(explode), settings=settings, offline=True
    ) as replay:
        assert replay.complete("prompt", Note) == live
        assert replay.calls[-1].attempts == 2
        assert replay.calls[-1].replayed is True


def test_a_changed_prompt_is_a_different_recording(tmp_path):
    settings = settings_for(tmp_path)
    with client_with(tmp_path, transport_returning(VALID), settings=settings) as client:
        client.complete("prompt one", Note)
    with client_with(
        tmp_path, transport_returning(VALID), settings=settings, offline=True
    ) as replay:
        with pytest.raises(CacheMissError):
            replay.complete("prompt two", Note)


def test_the_response_schema_is_part_of_the_cache_key():
    """Same words, different required shape, must not share an answer."""

    class Other(BaseModel):
        summary: str

    messages = [{"role": "user", "content": "same"}]
    a = cache_key(
        model="m", messages=messages, schema=Note.model_json_schema(), temperature=0.0, max_tokens=10
    )
    b = cache_key(
        model="m", messages=messages, schema=Other.model_json_schema(), temperature=0.0, max_tokens=10
    )
    assert a != b


def test_cache_survives_a_corrupt_entry(tmp_path):
    cache = ResponseCache(tmp_path / "llm")
    cache.put("abc", model="m", content="{}", provider="test")
    cache.path_for("abc").write_text("not json", encoding="utf-8")
    assert cache.get("abc") is None


# --------------------------------------------------------------------------
# The trace the dossier will show
# --------------------------------------------------------------------------


def test_a_cycle_id_writes_a_trace_file(tmp_path):
    settings = settings_for(tmp_path)
    with client_with(
        tmp_path, transport_returning(VALID), settings=settings, cycle_id="cycle-1"
    ) as client:
        client.complete("prompt", Note, label="literature")
        trace_dir = client.trace_dir()

    files = list(trace_dir.glob("*.json"))
    assert len(files) == 1
    logged = json.loads(files[0].read_text())
    assert logged["label"] == "literature"
    assert logged["parsed"]["summary"] == VALID["summary"]
    assert logged["messages"][1]["content"] == "prompt"


def test_a_failure_is_traced_too(tmp_path):
    settings = settings_for(tmp_path)
    with client_with(
        tmp_path, transport_returning({"summary": "x"}), settings=settings, cycle_id="cycle-2"
    ) as client:
        with pytest.raises(LLMValidationError):
            client.complete("prompt", Note, label="hypothesis")
        trace_dir = client.trace_dir()

    logged = json.loads(next(trace_dir.glob("*.json")).read_text())
    assert logged["error"]
    assert logged["parsed"] is None


def test_no_cycle_id_means_no_trace_directory(tmp_path):
    with client_with(tmp_path, transport_returning(VALID)) as client:
        client.complete("prompt", Note)
        assert client.trace_dir() is None
        assert len(client.calls) == 1


# --------------------------------------------------------------------------
# Transport errors carry an actionable message
# --------------------------------------------------------------------------


def test_bad_key_says_which_variable_to_fix(tmp_path):
    with client_with(tmp_path, transport_returning(401)) as client:
        with pytest.raises(LLMTransportError, match="FEATHERLESS_API_KEY"):
            client.complete("prompt", Note)


def test_forbidden_model_explains_the_plan_limit(tmp_path):
    with client_with(tmp_path, transport_returning(403)) as client:
        with pytest.raises(LLMTransportError, match="not available on this plan"):
            client.complete("prompt", Note)


def test_missing_model_is_named(tmp_path):
    with client_with(tmp_path, transport_returning(404)) as client:
        with pytest.raises(LLMTransportError, match="test/model"):
            client.complete("prompt", Note)


def test_rate_limit_is_retried_then_surfaced(tmp_path, monkeypatch):
    monkeypatch.setattr("smartoptic.llm.client.BACKOFF_SECONDS", 0.0)
    calls: list = []
    with client_with(tmp_path, transport_returning(429, capture=calls)) as client:
        with pytest.raises(LLMTransportError, match="429"):
            client.complete("prompt", Note)
    assert len(calls) == 3


def test_a_transient_error_recovers_on_retry(tmp_path, monkeypatch):
    monkeypatch.setattr("smartoptic.llm.client.BACKOFF_SECONDS", 0.0)
    with client_with(tmp_path, transport_returning(503, VALID)) as client:
        assert client.complete("prompt", Note).confidence == 0.8


def test_network_failure_is_wrapped_with_the_url(tmp_path, monkeypatch):
    monkeypatch.setattr("smartoptic.llm.client.BACKOFF_SECONDS", 0.0)

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host", request=request)

    with client_with(tmp_path, httpx.MockTransport(refuse)) as client:
        with pytest.raises(LLMTransportError, match="could not reach"):
            client.complete("prompt", Note)


def test_a_missing_key_names_the_offline_escape_hatch(tmp_path):
    settings = settings_for(tmp_path, featherless_api_key=None)
    with client_with(tmp_path, transport_returning(VALID), settings=settings) as client:
        with pytest.raises(ConfigError, match="SMARTOPTIC_LLM_OFFLINE"):
            client.complete("prompt", Note)


# --------------------------------------------------------------------------
# The optional second provider
# --------------------------------------------------------------------------


def test_the_fallback_provider_takes_over_when_the_primary_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("smartoptic.llm.client.BACKOFF_SECONDS", 0.0)
    settings = settings_for(
        tmp_path,
        featherless_base_url="https://primary.invalid/v1",
        fallback_api_key="backup-key",
        fallback_base_url="https://backup.invalid/v1",
        fallback_model="backup/model",
    )
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if "primary" in str(request.url):
            return httpx.Response(500, json={"error": {"message": "down"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(VALID)}}]})

    with client_with(tmp_path, httpx.MockTransport(handler), settings=settings) as client:
        note = client.complete("prompt", Note)

    assert note.confidence == 0.8
    assert any("backup.invalid" in url for url in seen)


def test_the_fallback_can_stand_in_when_no_primary_key_exists(tmp_path):
    settings = settings_for(
        tmp_path, featherless_api_key=None, fallback_api_key="backup-key"
    )
    with client_with(tmp_path, transport_returning(VALID), settings=settings) as client:
        assert client.complete("prompt", Note).confidence == 0.8


def test_no_fallback_configured_means_none(tmp_path):
    with client_with(tmp_path, transport_returning(VALID)) as client:
        assert client.secondary() is None
