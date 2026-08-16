"""Tests for the Hypothesis Agent, the trace, and the orchestrator.

The properties under test are the ones a demo cannot afford to get wrong:

* a hypothesis the Analyst cannot execute is rejected, not run;
* a missing key degrades the cycle instead of ending it;
* a required stage that fails halts the cycle rather than letting a dossier be
  written around a result that was never computed;
* every hop appears in the trace, failures included.

No key and no network are needed — the model is injected.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from smartoptic.agents.hypothesis import (
    CAPABILITIES,
    SEED_HYPOTHESIS,
    DataProfile,
    HypothesisAgent,
    TestMethod,
    _Proposal,
    check_executable,
    profile_data,
)
from smartoptic.config import Settings
from smartoptic.llm.client import LLMTransportError
from smartoptic.orchestrator import Orchestrator, Trace, new_cycle_id
from smartoptic.schemas import (
    Citation,
    ConsensusPoint,
    DataSource,
    Direction,
    LiteratureSummary,
    SessionRecord,
    SourceType,
    TrialRecord,
)


def settings_for(tmp_path, **overrides) -> Settings:
    base = dict(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        runs_dir=tmp_path / "runs",
    )
    base.update(overrides)
    return Settings(**base)


def make_session(
    sid: str = "s1",
    *,
    n_trials: int = 6,
    truth: float | None = 0.2,
    engaged: bool | None = True,
    response_time: bool = False,
    age_band: str | None = None,
) -> SessionRecord:
    trials = [
        TrialRecord(
            session_id=sid,
            trial_index=i,
            difficulty=0.5 - 0.1 * i,
            correct=i % 2 == 0,
            response_time_ms=800.0 if response_time else None,
        )
        for i in range(n_trials)
    ]
    return SessionRecord(
        session_id=sid,
        source=DataSource.SYNTHETIC,
        screened_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        trials=trials,
        true_threshold_logmar=truth,
        engaged=engaged,
        age_band=age_band,
    )


# --------------------------------------------------------------------------
# Profiling the data that is actually loaded
# --------------------------------------------------------------------------


def test_profile_counts_sessions_and_strata():
    profile = profile_data([make_session("a"), make_session("b", engaged=False)])
    assert profile.n_sessions == 2
    assert profile.strata == {"all": 2, "engaged": 1, "disengaged": 1}


def test_profile_detects_a_populated_trial_stream():
    profile = profile_data([make_session(n_trials=5)])
    assert "trials" in profile.populated
    assert profile.n_with_trials == 1
    assert profile.median_trials == 5


def test_profile_does_not_claim_fields_the_instrument_never_records():
    """VisionCheck records no response times and no age. The profile must agree."""
    profile = profile_data([make_session()])
    assert "response_time_ms" not in profile.populated
    assert "age_band" not in profile.populated
    assert "response_time_ms" in profile.describe()


def test_profile_notices_response_times_when_they_do_appear():
    """The day the app logs them, this flips on its own."""
    profile = profile_data([make_session(response_time=True)])
    assert "response_time_ms" in profile.populated


def test_profile_without_ground_truth_offers_no_variables():
    profile = profile_data([make_session(truth=None)])
    assert profile.available_variables == set()


def test_profile_of_nothing_is_empty():
    profile = profile_data([])
    assert profile.n_sessions == 0
    assert profile.available_variables == set()


# --------------------------------------------------------------------------
# Executability — the point of the whole module
# --------------------------------------------------------------------------


def proposal(**overrides) -> _Proposal:
    base = dict(
        claim="fitting beats thresholding",
        variable="confident_error_rate",
        expected_direction=Direction.DECREASE,
        test_method=TestMethod.MISCLASSIFICATION_COMPARISON.value,
    )
    base.update(overrides)
    return _Proposal(**base)


def test_a_runnable_proposal_passes():
    assert check_executable(proposal(), profile_data([make_session()])) == []


def test_an_unimplemented_test_method_is_rejected():
    problems = check_executable(
        proposal(test_method="randomised_controlled_trial"), profile_data([make_session()])
    )
    assert problems
    assert "not implemented" in problems[0]


def test_a_variable_the_analyst_cannot_measure_is_rejected():
    """The classic failure: a fine question about data that does not exist."""
    problems = check_executable(
        proposal(variable="reaction_time"), profile_data([make_session()])
    )
    assert any("reaction_time" in p for p in problems)


def test_rejection_reasons_name_the_runnable_alternatives():
    """These strings are the model's only chance to correct itself."""
    problems = check_executable(proposal(variable="iq"), profile_data([make_session()]))
    assert any("confident_error_rate" in p for p in problems)


def test_a_proposal_is_rejected_when_ground_truth_is_missing():
    problems = check_executable(proposal(), profile_data([make_session(truth=None)]))
    assert any("true_threshold_logmar" in p for p in problems)


def test_a_proposal_is_rejected_when_no_sessions_are_loaded():
    assert check_executable(proposal(), DataProfile()) != []


def test_every_capability_declares_what_it_needs():
    for capability in CAPABILITIES.values():
        assert capability.requires
        assert capability.outcomes


# --------------------------------------------------------------------------
# The agent's retry and fallback behaviour
# --------------------------------------------------------------------------


class FakeLLM:
    """Returns each queued payload in turn; raises what it is given."""

    def __init__(self, *payloads):
        self.payloads = list(payloads)
        self.prompts: list[str] = []

    def complete(self, prompt, response_model, **kwargs):
        self.prompts.append(prompt)
        payload = self.payloads.pop(0)
        if isinstance(payload, Exception):
            raise payload
        return response_model(**payload)

    def close(self):
        pass


GOOD = {
    "claim": "fitting beats thresholding on disengaged sessions",
    "variable": "confident_error_rate",
    "expected_direction": "decrease",
    "test_method": "misclassification_comparison",
    "rationale": "the staircase starves the data",
    "grounded_in": [],
}

UNTESTABLE = {
    "claim": "slower children are misclassified more often",
    "variable": "reaction_time",
    "expected_direction": "increase",
    "test_method": "misclassification_comparison",
    "grounded_in": [],
}


def test_a_good_proposal_is_returned_as_is(tmp_path):
    agent = HypothesisAgent(settings=settings_for(tmp_path), llm=FakeLLM(GOOD))
    hypothesis, notes = agent.propose([make_session()])
    assert hypothesis.variable == "confident_error_rate"
    assert notes == []


def test_an_untestable_proposal_is_sent_back_once(tmp_path):
    llm = FakeLLM(UNTESTABLE, GOOD)
    hypothesis, notes = HypothesisAgent(settings=settings_for(tmp_path), llm=llm).propose(
        [make_session()]
    )
    assert hypothesis.variable == "confident_error_rate"
    assert any("rejected as untestable" in n for n in notes)
    assert any("corrected it on retry" in n for n in notes)


def test_the_retry_prompt_states_the_specific_problem(tmp_path):
    llm = FakeLLM(UNTESTABLE, GOOD)
    HypothesisAgent(settings=settings_for(tmp_path), llm=llm).propose([make_session()])
    assert "COULD NOT BE RUN" in llm.prompts[1]
    assert "reaction_time" in llm.prompts[1]


def test_two_untestable_proposals_fall_back_to_the_seed(tmp_path):
    llm = FakeLLM(UNTESTABLE, UNTESTABLE)
    hypothesis, notes = HypothesisAgent(settings=settings_for(tmp_path), llm=llm).propose(
        [make_session()]
    )
    assert hypothesis == SEED_HYPOTHESIS
    assert any("using the seed hypothesis" in n for n in notes)


def test_an_unreachable_model_falls_back_to_the_seed(tmp_path):
    llm = FakeLLM(LLMTransportError("no route to host"))
    hypothesis, notes = HypothesisAgent(settings=settings_for(tmp_path), llm=llm).propose(
        [make_session()]
    )
    assert hypothesis == SEED_HYPOTHESIS
    assert any("model unavailable" in n for n in notes)


def test_the_fallback_is_labelled_as_a_fallback(tmp_path):
    """A substituted hypothesis that does not say so is a lie about provenance."""
    assert "seed hypothesis" in SEED_HYPOTHESIS.rationale.lower()


def test_proposing_with_no_sessions_raises(tmp_path):
    with pytest.raises(ValueError):
        HypothesisAgent(settings=settings_for(tmp_path), llm=FakeLLM(GOOD)).propose([])


def test_invented_grounding_pmids_are_dropped(tmp_path):
    literature = LiteratureSummary(
        question="q",
        consensus=[ConsensusPoint(statement="s", pmids=["111"])],
        citations=[Citation(pmid="111", title="Real", source_type=SourceType.PEER_REVIEWED)],
    )
    llm = FakeLLM({**GOOD, "grounded_in": ["111", "99999999"]})
    hypothesis, notes = HypothesisAgent(settings=settings_for(tmp_path), llm=llm).propose(
        [make_session()], literature
    )
    assert hypothesis.grounded_in == ["111"]
    assert any("99999999" in n for n in notes)


def test_grounding_is_dropped_when_no_literature_was_retrieved(tmp_path):
    llm = FakeLLM({**GOOD, "grounded_in": ["111"]})
    hypothesis, notes = HypothesisAgent(settings=settings_for(tmp_path), llm=llm).propose(
        [make_session()], None
    )
    assert hypothesis.grounded_in == []
    assert notes


def test_the_prompt_offers_only_retrieved_pmids(tmp_path):
    literature = LiteratureSummary(
        question="q",
        citations=[Citation(pmid="111", title="Real", source_type=SourceType.PEER_REVIEWED)],
    )
    llm = FakeLLM(GOOD)
    HypothesisAgent(settings=settings_for(tmp_path), llm=llm).propose([make_session()], literature)
    assert "111" in llm.prompts[0]


# --------------------------------------------------------------------------
# The trace
# --------------------------------------------------------------------------


def read_trace(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_trace_writes_one_json_object_per_line(tmp_path):
    trace = Trace(tmp_path / "t.jsonl")
    trace.write("cycle", "started", n=1)
    trace.write("cycle", "finished")
    trace.close()
    assert [r["event"] for r in read_trace(tmp_path / "t.jsonl")] == ["started", "finished"]


def test_trace_is_flushed_so_it_can_be_tailed_live(tmp_path):
    trace = Trace(tmp_path / "t.jsonl")
    trace.write("cycle", "started")
    assert read_trace(tmp_path / "t.jsonl")
    trace.close()


def test_trace_records_stage_duration(tmp_path):
    trace = Trace(tmp_path / "t.jsonl")
    with trace.stage("analysis", n=1) as box:
        box["output"] = {"ok": True}
    trace.close()
    completed = read_trace(tmp_path / "t.jsonl")[-1]
    assert completed["event"] == "completed"
    assert "duration_s" in completed


def test_trace_records_a_failure_and_reraises(tmp_path):
    trace = Trace(tmp_path / "t.jsonl")
    with pytest.raises(RuntimeError):
        with trace.stage("analysis"):
            raise RuntimeError("boom")
    trace.close()
    failed = read_trace(tmp_path / "t.jsonl")[-1]
    assert failed["event"] == "failed"
    assert "boom" in failed["error"]


def test_trace_marks_truncation_instead_of_hiding_it(tmp_path):
    trace = Trace(tmp_path / "t.jsonl")
    trace.write("literature", "completed", output={"full_text": "x" * 5000})
    trace.close()
    text = read_trace(tmp_path / "t.jsonl")[0]["output"]["full_text"]
    assert "truncated" in text
    assert "5000 chars total" in text


def test_trace_serialises_pydantic_models(tmp_path):
    trace = Trace(tmp_path / "t.jsonl")
    trace.write("hypothesis", "completed", output=SEED_HYPOTHESIS)
    trace.close()
    assert read_trace(tmp_path / "t.jsonl")[0]["output"]["variable"] == "confident_error_rate"


def test_cycle_ids_are_unique_and_sortable():
    ids = [new_cycle_id() for _ in range(5)]
    assert len(set(ids)) == 5
    assert all(i.startswith("20") for i in ids)


# --------------------------------------------------------------------------
# The orchestrator
# --------------------------------------------------------------------------


@pytest.fixture
def sessions():
    return [
        make_session(f"s{i}", truth=0.1 if i % 2 else 0.5, engaged=i % 3 != 0) for i in range(12)
    ]


def run_cycle(tmp_path, monkeypatch, sessions, **kwargs):
    """Run a cycle with the model stubbed out and literature skipped by default."""
    import smartoptic.agents.hypothesis as hyp

    monkeypatch.setattr(hyp, "LLMClient", lambda *a, **k: FakeLLM(GOOD))
    orchestrator = Orchestrator(settings=settings_for(tmp_path), cycle_id="test-cycle")
    kwargs.setdefault("skip_literature", True)
    cycle = orchestrator.run(sessions, **kwargs)
    return cycle, read_trace(orchestrator.run_dir / "trace.jsonl"), orchestrator


def test_cycle_completes_and_produces_analysis(tmp_path, monkeypatch, sessions):
    cycle, _, _ = run_cycle(tmp_path, monkeypatch, sessions)
    assert cycle.analysis is not None
    assert cycle.completed_at is not None


def test_trace_shows_every_hop(tmp_path, monkeypatch, sessions):
    _, trace, _ = run_cycle(tmp_path, monkeypatch, sessions)
    stages = {r["stage"] for r in trace}
    assert {"cycle", "literature", "hypothesis", "analysis", "verdict"} <= stages


def test_cycle_json_is_written(tmp_path, monkeypatch, sessions):
    cycle, _, orchestrator = run_cycle(tmp_path, monkeypatch, sessions)
    saved = json.loads((orchestrator.run_dir / "cycle.json").read_text())
    assert saved["cycle_id"] == cycle.cycle_id


def test_chart_is_written_into_the_run_directory(tmp_path, monkeypatch, sessions):
    _, _, orchestrator = run_cycle(tmp_path, monkeypatch, sessions)
    assert (orchestrator.run_dir / "chart.png").exists()


def test_the_verdict_stage_runs_and_is_recorded(tmp_path, monkeypatch, sessions):
    cycle, trace, _ = run_cycle(tmp_path, monkeypatch, sessions)
    verdict = [r for r in trace if r["stage"] == "verdict"]
    assert [r["event"] for r in verdict] == ["started", "completed"]
    assert cycle.verdict is not None


def test_the_verdict_status_comes_from_the_analysis_not_the_model(
    tmp_path, monkeypatch, sessions
):
    """The orchestrator must not be able to publish a status the numbers do not support."""
    from smartoptic.agents.verdict import decide_status

    cycle, _, _ = run_cycle(tmp_path, monkeypatch, sessions)
    expected = decide_status(cycle.hypothesis, cycle.analysis)
    assert cycle.verdict.status is expected.status


def test_a_dossier_is_written_for_every_cycle(tmp_path, monkeypatch, sessions):
    _, trace, orchestrator = run_cycle(tmp_path, monkeypatch, sessions)
    path = orchestrator.run_dir / "dossier.md"
    assert path.exists()
    assert [r["event"] for r in trace if r["stage"] == "dossier"] == ["completed"]


def test_a_dossier_failure_does_not_discard_the_cycle(tmp_path, monkeypatch, sessions):
    import smartoptic.dossier as dossier_module

    monkeypatch.setattr(
        dossier_module, "write", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("template gone"))
    )
    cycle, trace, orchestrator = run_cycle(tmp_path, monkeypatch, sessions)

    assert (orchestrator.run_dir / "cycle.json").exists()
    assert any("dossier rendering failed" in e for e in cycle.errors)
    assert [r["event"] for r in trace if r["stage"] == "dossier"] == ["failed"]


def test_a_failing_literature_stage_degrades_the_cycle(tmp_path, monkeypatch, sessions):
    import smartoptic.agents.literature as lit

    class Exploding:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def review(self, *a, **k):
            raise RuntimeError("pubmed is down")

    monkeypatch.setattr(lit, "LiteratureAgent", Exploding)
    cycle, trace, _ = run_cycle(tmp_path, monkeypatch, sessions, skip_literature=False)

    assert cycle.analysis is not None
    assert any("pubmed is down" in e for e in cycle.errors)
    assert any(r["event"] == "degraded" for r in trace if r["stage"] == "literature")


def test_a_failing_analysis_halts_the_cycle_cleanly(tmp_path, monkeypatch, sessions):
    """No analysis means no result. Halting beats reporting an uncomputed number."""
    import smartoptic.agents.analyst as analyst

    monkeypatch.setattr(
        analyst, "analyse", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fit exploded"))
    )
    cycle, trace, _ = run_cycle(tmp_path, monkeypatch, sessions)

    assert cycle.analysis is None
    assert any("fit exploded" in e for e in cycle.errors)
    assert any(r["event"] == "halted" for r in trace)
    assert trace[-1]["event"] == "finished"


def test_a_halted_cycle_still_writes_its_trace_and_cycle_json(tmp_path, monkeypatch, sessions):
    import smartoptic.agents.analyst as analyst

    monkeypatch.setattr(
        analyst, "analyse", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("nope"))
    )
    _, _, orchestrator = run_cycle(tmp_path, monkeypatch, sessions)
    assert (orchestrator.run_dir / "cycle.json").exists()
    assert (orchestrator.run_dir / "trace.jsonl").exists()


def test_hypothesis_reaches_the_analyst_as_the_claim(tmp_path, monkeypatch, sessions):
    cycle, _, _ = run_cycle(tmp_path, monkeypatch, sessions)
    assert cycle.analysis.hypothesis_claim == cycle.hypothesis.claim


def test_each_cycle_gets_its_own_directory(tmp_path, monkeypatch, sessions):
    settings = settings_for(tmp_path)
    a = Orchestrator(settings=settings)
    b = Orchestrator(settings=settings)
    assert a.run_dir != b.run_dir
