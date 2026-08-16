"""Tests for the console's non-UI logic.

Streamlit widgets are not tested here — the parts worth testing are the trace
tail (which must never drop or duplicate a line, or show a half-written one)
and the credential status, which is what tells a viewer the run was degraded.
"""

from __future__ import annotations

import json
from pathlib import Path

import smartoptic.app
from smartoptic.app import _format_event, _key_status, _read_new_events
from smartoptic.config import get_settings


def append(path, event: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")
        handle.flush()


def test_a_missing_trace_yields_nothing_and_does_not_raise(tmp_path):
    events, offset = _read_new_events(tmp_path / "absent.jsonl", 0)
    assert events == [] and offset == 0


def test_events_are_read_once_each(tmp_path):
    path = tmp_path / "trace.jsonl"
    append(path, {"stage": "literature", "event": "started"})
    append(path, {"stage": "literature", "event": "completed"})

    events, offset = _read_new_events(path, 0)
    assert [e["event"] for e in events] == ["started", "completed"]

    again, offset_again = _read_new_events(path, offset)
    assert again == [] and offset_again == offset


def test_appended_events_are_picked_up_from_the_stored_offset(tmp_path):
    path = tmp_path / "trace.jsonl"
    append(path, {"stage": "literature", "event": "started"})
    _, offset = _read_new_events(path, 0)

    append(path, {"stage": "analysis", "event": "completed"})
    events, _ = _read_new_events(path, offset)
    assert [e["stage"] for e in events] == ["analysis"]


def test_a_half_written_line_is_not_shown_until_it_is_complete(tmp_path):
    """The orchestrator flushes per line, but a reader can still land mid-write."""
    path = tmp_path / "trace.jsonl"
    append(path, {"stage": "literature", "event": "started"})
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"stage": "analysis", "eve')
        handle.flush()

    events, offset = _read_new_events(path, 0)
    assert [e["stage"] for e in events] == ["literature"]

    with path.open("a", encoding="utf-8") as handle:
        handle.write('nt": "completed"}\n')
    later, _ = _read_new_events(path, offset)
    assert [e["stage"] for e in later] == ["analysis"]


def test_non_ascii_payloads_do_not_desynchronise_the_offset(tmp_path):
    """µ, ⚠ and ± all appear in real traces; a char/byte mix-up truncates lines."""
    path = tmp_path / "trace.jsonl"
    append(path, {"stage": "analysis", "event": "completed", "note": "±0.6 logMAR ⚠ µ"})
    _, offset = _read_new_events(path, 0)

    append(path, {"stage": "verdict", "event": "completed"})
    events, _ = _read_new_events(path, offset)
    assert [e["stage"] for e in events] == ["verdict"]


def test_a_corrupt_line_is_skipped_rather_than_killing_the_stream(tmp_path):
    path = tmp_path / "trace.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        handle.write("not json\n")
        handle.write(json.dumps({"stage": "verdict", "event": "completed"}) + "\n")

    events, _ = _read_new_events(path, 0)
    assert [e["stage"] for e in events] == ["verdict"]


def test_failures_are_shown_with_their_reason(tmp_path):
    text = _format_event({"stage": "hypothesis", "event": "failed", "error": "ConfigError: no key"})
    assert "❌" in text and "ConfigError: no key" in text


def test_degraded_stages_carry_their_note(tmp_path):
    text = _format_event({"stage": "hypothesis", "event": "degraded", "note": "seed hypothesis"})
    assert "⚠️" in text and "seed hypothesis" in text


def test_timing_is_shown_when_recorded():
    assert "(9.1s)" in _format_event(
        {"stage": "literature", "event": "completed", "duration_s": 9.067}
    )


def test_an_unknown_event_still_renders():
    assert "mystery" in _format_event({"stage": "mystery", "event": "wat"})


def test_key_status_names_the_consequence_of_a_missing_key(monkeypatch):
    """A viewer must be able to tell a degraded run from a full one."""
    for name, present, consequence in _key_status():
        if not present:
            assert consequence


def test_the_console_runs_a_cycle_and_shows_the_dossier(tmp_path, monkeypatch):
    """End to end through Streamlit's own runner: button click to rendered report."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("SMARTOPTIC_RUNS_DIR", str(tmp_path / "runs"))
    get_settings.cache_clear()

    app = AppTest.from_file(str(Path(smartoptic.app.__file__)), default_timeout=240)
    app.run()
    assert not app.exception

    app.sidebar.slider[0].set_value(50)
    app.sidebar.checkbox[0].set_value(True)  # no network in the test suite
    app.button[0].click().run()

    assert not app.exception
    text = "\n".join(block.value for block in app.markdown)
    assert "These results come from simulated data" in text
    assert "No language model chose it." in text
    assert len(app.get("imgs")) == 1, "the chart must be rendered, not just linked"
    assert len(app.get("download_button")) == 3

    get_settings.cache_clear()
