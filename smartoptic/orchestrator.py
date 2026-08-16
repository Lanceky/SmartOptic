"""The orchestrator: one command runs a cycle, and the trace proves it happened.

``context.md`` §6 makes the trace non-negotiable, and the reason is adversarial
rather than decorative. A research pipeline whose output is a well-written
document is indistinguishable, from the outside, from a well-written document.
The trace is what separates them: every stage records its inputs, its outputs,
how long it took, and — most importantly — what went wrong.

Two design choices follow from that:

* **Errors are events, not exceptions.** A stage that fails writes a
  ``failed`` record and the cycle either degrades or halts deliberately. Nothing
  here should produce a stack trace in front of an audience, and nothing should
  quietly skip a stage without leaving a mark.
* **Degradation is declared.** Literature is optional; the Analyst is not. If
  the literature stage fails the cycle continues with an ungrounded hypothesis
  and says so. If the Analyst fails there is no result, so the cycle halts
  rather than reporting a number it never computed.

The trace is JSONL, flushed per line, so it can be tailed while a cycle runs —
Step 7's console streams this file directly.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from smartoptic.config import Settings, get_settings
from smartoptic.schemas import (
    AnalysisResult,
    Hypothesis,
    LiteratureSummary,
    ResearchCycle,
    SessionRecord,
)

MAX_TRACE_STRING = 600
"""Long strings are truncated in the trace and flagged, never dropped silently."""

DEFAULT_QUESTION = "psychometric function visual acuity children screening"
"""Kept in keyword form deliberately.

PubMed matches long natural-language phrases poorly — the sentence-shaped
version of this exact question returns zero results while these five terms
return twelve. A query that silently retrieves nothing is worse than a blunt
one.
"""


def new_cycle_id() -> str:
    """Sortable and unique: a timestamp for humans, a suffix against collisions."""
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"


def _truncate(value: Any) -> Any:
    """Shrink payloads for the trace without pretending they were short.

    Full texts and abstracts run to tens of kilobytes; writing them into every
    record would make the file unreadable. So they are cut — but the cut is
    marked inline, so nobody mistakes a truncated record for the whole thing.
    """
    if isinstance(value, str):
        if len(value) > MAX_TRACE_STRING:
            return value[:MAX_TRACE_STRING] + f"… [truncated, {len(value)} chars total]"
        return value
    if isinstance(value, dict):
        return {k: _truncate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_truncate(v) for v in value]
    return value


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, (set, frozenset)):
        return sorted(str(v) for v in value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


@dataclass
class Trace:
    """Append-only JSONL record of a cycle. Flushed per line so it can be tailed."""

    path: Path
    echo: bool = False
    events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def write(self, stage: str, event: str, **payload: Any) -> dict[str, Any]:
        record = {
            "at": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "event": event,
            **{k: _truncate(_jsonable(v)) for k, v in payload.items()},
        }
        self.events.append(record)
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()
        if self.echo:
            detail = record.get("error") or record.get("note") or ""
            duration = record.get("duration_s")
            stamp = f" ({duration}s)" if duration is not None else ""
            suffix = f" — {detail}" if detail else ""
            print(f"  [{stage}] {event}{stamp}{suffix}", flush=True)
        return record

    @contextmanager
    def stage(self, name: str, **inputs: Any) -> Iterator[dict[str, Any]]:
        """Record a stage's start, duration, and outcome — including failure."""
        self.write(name, "started", inputs=inputs)
        started = time.monotonic()
        box: dict[str, Any] = {}
        try:
            yield box
        except Exception as exc:
            self.write(
                name,
                "failed",
                duration_s=round(time.monotonic() - started, 3),
                error=f"{exc.__class__.__name__}: {exc}",
            )
            raise
        else:
            self.write(
                name,
                "completed",
                duration_s=round(time.monotonic() - started, 3),
                output=box.get("output"),
                notes=box.get("notes") or [],
            )

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


@dataclass
class Orchestrator:
    """Sequences Literature → Hypothesis → Analyst → Verdict for one cycle."""

    settings: Settings = field(default_factory=get_settings)
    cycle_id: str = field(default_factory=new_cycle_id)
    echo: bool = False

    def __post_init__(self) -> None:
        self.run_dir = self.settings.runs_dir / self.cycle_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trace = Trace(self.run_dir / "trace.jsonl", echo=self.echo)

    # -- stages ------------------------------------------------------------

    def _literature(self, question: str, cycle: ResearchCycle) -> LiteratureSummary | None:
        """Optional. A failure here costs grounding, not the cycle."""
        from smartoptic.agents.literature import LiteratureAgent

        try:
            with self.trace.stage("literature", question=question) as box:
                with LiteratureAgent(settings=self.settings) as agent:
                    summary = agent.review(question, cycle_id=self.cycle_id)
                box["output"] = summary
                box["notes"] = summary.notes
                return summary
        except Exception as exc:
            cycle.errors.append(f"literature stage failed: {exc.__class__.__name__}: {exc}")
            self.trace.write(
                "literature",
                "degraded",
                note="continuing without literature; the hypothesis will be ungrounded",
            )
            return None

    def _hypothesis(
        self,
        sessions: Sequence[SessionRecord],
        literature: LiteratureSummary | None,
        cycle: ResearchCycle,
    ) -> Hypothesis:
        """Optional only because a documented seed hypothesis can stand in."""
        from smartoptic.agents.hypothesis import SEED_HYPOTHESIS, HypothesisAgent

        try:
            with self.trace.stage(
                "hypothesis",
                n_sessions=len(sessions),
                literature_available=literature is not None,
            ) as box:
                hypothesis, notes = HypothesisAgent(settings=self.settings).propose(
                    sessions, literature, cycle_id=self.cycle_id
                )
                box["output"] = hypothesis
                box["notes"] = notes
                cycle.errors.extend(n for n in notes if "rejected as untestable" in n)
                return hypothesis
        except Exception as exc:
            cycle.errors.append(f"hypothesis stage failed: {exc.__class__.__name__}: {exc}")
            self.trace.write(
                "hypothesis", "degraded", note="using the seed hypothesis from context.md §5"
            )
            return SEED_HYPOTHESIS

    def _analysis(
        self, sessions: Sequence[SessionRecord], hypothesis: Hypothesis
    ) -> AnalysisResult:
        """Not optional. Without a computed result there is no research cycle."""
        from smartoptic.agents.analyst import analyse

        with self.trace.stage("analysis", n_sessions=len(sessions), claim=hypothesis.claim) as box:
            result = analyse(
                sessions,
                claim=hypothesis.claim,
                chart_path=self.run_dir / "chart.png",
            )
            box["output"] = result
            box["notes"] = result.notes
            return result

    def _verdict(
        self,
        hypothesis: Hypothesis,
        literature: LiteratureSummary | None,
        analysis: AnalysisResult,
        cycle: ResearchCycle,
    ) -> Any:
        """Step 7. Absent for now, and recorded as absent rather than skipped."""
        try:
            from smartoptic.agents.verdict import VerdictAgent
        except ImportError:
            self.trace.write(
                "verdict",
                "skipped",
                note="the verdict agent is not implemented yet (Step 7); this cycle "
                "stops at the computed result",
            )
            return None

        try:
            with self.trace.stage("verdict", claim=hypothesis.claim) as box:
                verdict = VerdictAgent(settings=self.settings).judge(
                    hypothesis, analysis, literature, cycle_id=self.cycle_id
                )
                box["output"] = verdict
                return verdict
        except Exception as exc:
            cycle.errors.append(f"verdict stage failed: {exc.__class__.__name__}: {exc}")
            self.trace.write("verdict", "degraded", note="no verdict was reached")
            return None

    # -- the cycle ---------------------------------------------------------

    def run(
        self,
        sessions: Sequence[SessionRecord],
        question: str = DEFAULT_QUESTION,
        *,
        skip_literature: bool = False,
    ) -> ResearchCycle:
        """Run one cycle to completion. Records every hop, including failures."""
        cycle = ResearchCycle(cycle_id=self.cycle_id)
        self.trace.write(
            "cycle",
            "started",
            cycle_id=self.cycle_id,
            question=question,
            n_sessions=len(sessions),
            offline=self.settings.llm_offline,
        )

        try:
            if skip_literature:
                self.trace.write("literature", "skipped", note="disabled for this run")
            else:
                cycle.literature = self._literature(question, cycle)

            cycle.hypothesis = self._hypothesis(sessions, cycle.literature, cycle)

            try:
                cycle.analysis = self._analysis(sessions, cycle.hypothesis)
            except Exception as exc:
                cycle.errors.append(f"analysis stage failed: {exc.__class__.__name__}: {exc}")
                self.trace.write(
                    "cycle",
                    "halted",
                    note="the analysis stage is required; halting with no result rather "
                    "than reporting one that was never computed",
                )
                return self._finish(cycle)

            cycle.verdict = self._verdict(cycle.hypothesis, cycle.literature, cycle.analysis, cycle)
            return self._finish(cycle)
        finally:
            self.trace.close()

    def _finish(self, cycle: ResearchCycle) -> ResearchCycle:
        cycle.completed_at = datetime.now(timezone.utc)
        (self.run_dir / "cycle.json").write_text(
            cycle.model_dump_json(indent=2), encoding="utf-8"
        )

        try:
            from smartoptic import dossier

            path = dossier.write(cycle, self.run_dir)
            self.trace.write("dossier", "completed", path=path, bytes=path.stat().st_size)
        except Exception as exc:
            cycle.errors.append(f"dossier rendering failed: {exc.__class__.__name__}: {exc}")
            self.trace.write(
                "dossier",
                "failed",
                error=f"{exc.__class__.__name__}: {exc}",
                note="the cycle's results survive in cycle.json",
            )

        self.trace.write(
            "cycle",
            "finished",
            errors=cycle.errors,
            has_analysis=cycle.analysis is not None,
            has_verdict=cycle.verdict is not None,
        )
        return cycle


def main(argv: list[str] | None = None) -> int:
    """CLI: run one complete research cycle and show where the trace landed."""
    import argparse

    from smartoptic.ingest.synthetic import PopulationConfig, generate

    parser = argparse.ArgumentParser(description="Run one SmartOptic research cycle")
    parser.add_argument("-n", "--participants", type=int, default=400)
    parser.add_argument("-q", "--question", default=DEFAULT_QUESTION)
    parser.add_argument("--skip-literature", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    sessions = generate(PopulationConfig(n_participants=args.participants, seed=args.seed))

    orchestrator = Orchestrator(echo=not args.quiet)
    print(f"cycle {orchestrator.cycle_id} — {len(sessions)} sessions")
    cycle = orchestrator.run(sessions, args.question, skip_literature=args.skip_literature)

    print(f"\ntrace : {orchestrator.trace.path}")
    print(f"cycle : {orchestrator.run_dir / 'cycle.json'}")
    dossier_path = orchestrator.run_dir / "dossier.md"
    if dossier_path.exists():
        print(f"dossier: {dossier_path}")

    if cycle.hypothesis:
        print(f"\nhypothesis: {cycle.hypothesis.claim}")
    if cycle.analysis:
        effect = cycle.analysis.effect_size
        print(f"effect    : {effect:+.1f} pp" if effect is not None else "effect    : not computed")
        print(f"n sessions: {cycle.analysis.n_sessions}")
        print(f"chart     : {cycle.analysis.chart_path}")
    else:
        print("\nno analysis was produced — see the trace")

    if cycle.errors:
        print("\nerrors recorded:")
        for err in cycle.errors:
            print(f"  - {err}")
    return 0 if cycle.analysis is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["DEFAULT_QUESTION", "Orchestrator", "Trace", "new_cycle_id"]
