"""The SmartOptic console: run a cycle and watch it happen.

This is deliberately a thin window onto artifacts that already exist. It runs
the orchestrator in a worker thread and tails ``runs/<cycle_id>/trace.jsonl``
while it executes — the trace is flushed per line precisely so that this works
— then renders the dossier the orchestrator already wrote.

Nothing is computed here. If the console shows a number, that number is in
``cycle.json`` and was produced by :mod:`smartoptic.analysis`. A demo UI that
formats its own results is a place where the report and the analysis can
quietly disagree, and this project's whole claim is that they cannot.

Run it with::

    streamlit run smartoptic/app.py
"""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import streamlit as st

from smartoptic.config import get_settings
from smartoptic.orchestrator import DEFAULT_QUESTION, Orchestrator, new_cycle_id

POLL_SECONDS = 0.35

STAGE_ICONS = {
    "started": "▶",
    "completed": "✅",
    "failed": "❌",
    "degraded": "⚠️",
    "skipped": "⏭",
    "halted": "🛑",
    "finished": "🏁",
}


def _run_cycle(params: dict, out: queue.Queue) -> None:
    """Worker thread: run one cycle, hand back the run directory or the error."""
    try:
        from smartoptic.ingest.synthetic import PopulationConfig, generate

        sessions = generate(
            PopulationConfig(n_participants=params["participants"], seed=params["seed"])
        )
        orchestrator = Orchestrator(cycle_id=params["cycle_id"])
        cycle = orchestrator.run(
            sessions,
            params["question"],
            skip_literature=params["skip_literature"],
        )
        out.put(("done", {"run_dir": str(orchestrator.run_dir), "errors": cycle.errors}))
    except Exception as exc:  # surfaced in the UI rather than only in the console
        out.put(("crashed", f"{exc.__class__.__name__}: {exc}"))


def _format_event(event: dict) -> str:
    icon = STAGE_ICONS.get(event.get("event", ""), "·")
    stage = event.get("stage", "?")
    parts = [f"{icon} **{stage}** — {event.get('event', '')}"]

    if (seconds := event.get("duration_s")) is not None:
        parts.append(f"({seconds:.1f}s)")
    if error := event.get("error"):
        parts.append(f"\n\n> ❌ {error}")
    if note := event.get("note"):
        parts.append(f"\n\n> {note}")
    return " ".join(parts)


def _read_new_events(path: Path, offset: int) -> tuple[list[dict], int]:
    """Read whole lines appended since byte ``offset``. A partial line waits.

    Binary mode on purpose: the trace contains non-ASCII (µ, ⚠, ±), and text-mode
    seek offsets are opaque cookies, not byte counts. Advancing only past complete
    lines is what makes tailing a file that is still being written safe.
    """
    if not path.exists():
        return [], offset

    with path.open("rb") as handle:
        handle.seek(offset)
        chunk = handle.read()

    complete, newline, _ = chunk.rpartition(b"\n")
    if not newline:
        return [], offset

    events = []
    for line in complete.split(b"\n"):
        if line.strip():
            try:
                events.append(json.loads(line.decode("utf-8")))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
    return events, offset + len(complete) + 1


def _key_status() -> list[tuple[str, bool, str]]:
    settings = get_settings()
    return [
        (
            "Featherless (LLM)",
            bool(settings.featherless_api_key),
            "hypothesis and prose fall back to the deterministic path",
        ),
        (
            "Firecrawl (full text)",
            bool(settings.firecrawl_api_key),
            "literature runs in abstract-only mode",
        ),
    ]


def sidebar() -> dict:
    st.sidebar.title("SmartOptic")
    st.sidebar.caption("An AI co-scientist for vision screening data.")

    question = st.sidebar.text_input("Research question", value=DEFAULT_QUESTION)
    participants = st.sidebar.slider("Simulated participants", 50, 1000, 400, step=50)
    skip_literature = st.sidebar.checkbox("Skip literature retrieval", value=False)
    seed = st.sidebar.number_input("Seed", value=42, step=1)

    st.sidebar.divider()
    st.sidebar.subheader("Credentials")
    for name, present, consequence in _key_status():
        if present:
            st.sidebar.success(f"{name}: set")
        else:
            st.sidebar.warning(f"{name}: not set — {consequence}")

    st.sidebar.divider()
    st.sidebar.caption(
        "Every run writes a trace, a cycle record and a dossier to "
        f"`{get_settings().runs_dir}`."
    )

    return {
        "question": question,
        "participants": int(participants),
        "skip_literature": skip_literature,
        "seed": int(seed),
    }


def render_run(run_dir: Path) -> None:
    """Show the artifacts a finished cycle left behind."""
    dossier = run_dir / "dossier.md"
    chart = run_dir / "chart.png"
    cycle_json = run_dir / "cycle.json"

    if not dossier.exists():
        st.error(
            "No dossier was written for this cycle. The trace above records where it "
            "stopped; nothing has been rendered in its place."
        )
        return

    text = dossier.read_text(encoding="utf-8")
    marker = "![Misclassification by method and engagement](chart.png)"

    if chart.exists() and marker in text:
        before, _, after = text.partition(marker)
        st.markdown(before)
        st.image(str(chart))
        st.markdown(after)
    else:
        st.markdown(text)

    st.divider()
    columns = st.columns(3)
    for column, path, label in zip(
        columns,
        (dossier, cycle_json, run_dir / "trace.jsonl"),
        ("dossier.md", "cycle.json", "trace.jsonl"),
    ):
        if path.exists():
            column.download_button(
                f"Download {label}",
                path.read_bytes(),
                file_name=label,
                use_container_width=True,
            )


def main() -> None:
    st.set_page_config(page_title="SmartOptic", page_icon="👁", layout="wide")
    params = sidebar()

    st.title("👁 SmartOptic")
    st.caption(
        "Literature → hypothesis → analysis → verdict, with every step recorded. "
        "The verdict is computed from the statistics; the model only writes the prose."
    )

    if st.button("Run a research cycle", type="primary"):
        st.session_state.pop("run_dir", None)
        cycle_id = new_cycle_id()
        results: queue.Queue = queue.Queue()

        worker = threading.Thread(
            target=_run_cycle,
            args=({**params, "cycle_id": cycle_id}, results),
            daemon=True,
        )
        worker.start()

        trace_path = get_settings().runs_dir / cycle_id / "trace.jsonl"
        st.subheader("Trace")
        st.caption(f"`{trace_path}` — written as it happens, not reconstructed afterwards.")
        log = st.container(border=True)

        offset, outcome = 0, None
        with st.spinner(f"Running cycle {cycle_id}…"):
            while True:
                events, offset = _read_new_events(trace_path, offset)
                for event in events:
                    log.markdown(_format_event(event))

                if outcome is not None:
                    break
                try:
                    outcome = results.get(timeout=POLL_SECONDS)
                except queue.Empty:
                    continue
                time.sleep(POLL_SECONDS)  # let the last lines land before the final read

        kind, payload = outcome
        if kind == "crashed":
            st.error(f"The cycle crashed before it could record a result: {payload}")
            return

        st.session_state["run_dir"] = payload["run_dir"]

    run_dir = st.session_state.get("run_dir")
    if run_dir:
        st.divider()
        render_run(Path(run_dir))
    else:
        st.info(
            "Press **Run a research cycle** to start. With no API keys set the cycle still "
            "completes end to end: the hypothesis falls back to the seed, the literature "
            "stage degrades to abstract-only, and every fallback is labelled as one."
        )


if __name__ == "__main__":
    main()
