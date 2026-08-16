"""Tests for the Analyst core.

These guard the two claims Step 3 rests on: that ``threshold_rule`` really is
VisionCheck's rule (and not a strawman we built to lose), and that
``psychometric_fit`` refuses to answer when the data cannot support an answer.
A comparison against a misremembered baseline would be worthless, so the stop
rule gets tested harder than anything else here.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from smartoptic.agents.analyst import analyse
from smartoptic.analysis.misclassification import (
    compare,
    needs_referral,
    score_sessions,
)
from smartoptic.analysis.scoring import (
    MAX_RELIABLE_CI_WIDTH,
    psychometric_fit,
    snap_to_line,
    threshold_rule,
)
from smartoptic.ingest.synthetic import GUESS_RATE, LINE_LOGMAR, PopulationConfig, generate
from smartoptic.schemas import DataSource, SessionRecord, TrialRecord

EASY_TO_HARD = sorted(LINE_LOGMAR, reverse=True)


def make_session(
    pattern: list[tuple[float, bool]],
    *,
    session_id: str = "s1",
    truth: float | None = 0.0,
    engaged: bool | None = True,
) -> SessionRecord:
    """Build a session from an explicit (difficulty, correct) stream."""
    return SessionRecord(
        session_id=session_id,
        source=DataSource.SYNTHETIC,
        screened_at=datetime.now(UTC),
        true_threshold_logmar=truth,
        engaged=engaged,
        trials=[
            TrialRecord(session_id=session_id, trial_index=i, difficulty=d, correct=c)
            for i, (d, c) in enumerate(pattern)
        ],
    )


# --------------------------------------------------------------------------
# threshold_rule — must reproduce the app, including its flaws
# --------------------------------------------------------------------------


def test_threshold_rule_stops_on_two_consecutive_errors_and_reports_previous_line():
    line0, line1 = EASY_TO_HARD[0], EASY_TO_HARD[1]
    session = make_session(
        [(line0, True), (line1, False), (line1, False), (line1, True)]
    )
    assert threshold_rule(session).threshold_logmar == pytest.approx(line0)


def test_threshold_rule_stops_when_the_last_letter_of_a_line_is_missed():
    """Line N holds N letters; an error on the final one ends the test.

    Line index 1 has two letters, so the second response *is* the last letter.
    Missing it terminates and the app reports the line before it — which is how
    a child who read most of line 1 is recorded as only managing line 0. This
    quirk is the main reason the rule is pessimistic, so it must survive.
    """
    line0, line1, line2 = EASY_TO_HARD[0], EASY_TO_HARD[1], EASY_TO_HARD[2]
    session = make_session(
        [(line0, True), (line1, True), (line1, False), (line2, True)]
    )
    assert threshold_rule(session).threshold_logmar == pytest.approx(line0)


def test_threshold_rule_reports_the_deepest_line_when_nothing_terminates():
    lines = EASY_TO_HARD[:3]
    pattern = [(line, True) for line in lines]
    assert threshold_rule(make_session(pattern)).threshold_logmar == pytest.approx(lines[-1])


def test_threshold_rule_always_answers_even_from_a_single_trial():
    """The whole finding rests on this: the rule never defers."""
    session = make_session([(EASY_TO_HARD[0], False)])
    result = threshold_rule(session)
    assert result.is_confident
    assert result.threshold_logmar is not None


def test_threshold_rule_matches_the_score_the_app_stored():
    """Against real sessions we replay the stream; it must agree with the app."""
    sessions = generate(PopulationConfig(n_participants=60, seed=7))
    agreed = 0
    for session in sessions:
        if session.app_score_logmar is None:
            continue
        replayed = threshold_rule(session).threshold_logmar
        agreed += replayed == pytest.approx(session.app_score_logmar)
    assert agreed == sum(1 for s in sessions if s.app_score_logmar is not None)


# --------------------------------------------------------------------------
# psychometric_fit — must recover truth, and must know when it cannot
# --------------------------------------------------------------------------


def _simulate_trials(threshold: float, slope: float, seed: int, per_level: int = 40):
    rng = np.random.default_rng(seed)
    pattern: list[tuple[float, bool]] = []
    for level in LINE_LOGMAR:
        p = GUESS_RATE + (1 - GUESS_RATE - 0.02) / (
            1 + np.exp(-(level - threshold) / max(slope, 1e-6))
        )
        for _ in range(per_level):
            pattern.append((level, bool(rng.random() < p)))
    return pattern


def test_psychometric_fit_recovers_a_known_threshold():
    truth = 0.30
    session = make_session(_simulate_trials(truth, 0.10, seed=11), truth=truth)
    result = psychometric_fit(session)
    assert result.succeeded
    assert result.threshold_logmar == pytest.approx(truth, abs=0.08)


def test_psychometric_fit_ci_brackets_the_recovered_threshold():
    session = make_session(_simulate_trials(0.30, 0.10, seed=12), truth=0.30)
    result = psychometric_fit(session)
    assert result.ci_low is not None and result.ci_high is not None
    assert result.ci_low <= result.threshold_logmar <= result.ci_high
    assert result.reliable


def test_psychometric_fit_declines_on_starved_data():
    session = make_session([(EASY_TO_HARD[0], True), (EASY_TO_HARD[1], False)])
    result = psychometric_fit(session)
    assert not result.succeeded
    assert result.threshold_logmar is None
    assert result.reason is not None and "trials" in result.reason
    assert not result.is_confident


def test_psychometric_fit_declines_when_every_response_is_identical():
    pattern = [(level, True) for level in LINE_LOGMAR for _ in range(3)]
    result = psychometric_fit(make_session(pattern))
    assert not result.succeeded
    assert result.reason is not None


def test_psychometric_fit_declines_without_enough_difficulty_levels():
    pattern = [(EASY_TO_HARD[0], i % 2 == 0) for i in range(20)]
    result = psychometric_fit(make_session(pattern))
    assert not result.succeeded
    assert result.reason is not None


def test_a_wide_interval_is_not_treated_as_confident():
    """Succeeding is not the same as being usable — this is the honesty hinge."""
    noisy = make_session(_simulate_trials(0.3, 0.9, seed=13, per_level=2), truth=0.3)
    result = psychometric_fit(noisy)
    if result.succeeded and result.ci_low is not None:
        width = result.ci_high - result.ci_low
        assert result.is_confident == (width <= MAX_RELIABLE_CI_WIDTH)


# --------------------------------------------------------------------------
# snapping and referral semantics
# --------------------------------------------------------------------------


def test_snap_to_line_returns_a_line_the_app_can_report():
    for value in (-0.4, 0.0, 0.14, 0.31, 0.62, 1.4):
        assert snap_to_line(value) in LINE_LOGMAR


def test_referral_cutoff_is_worse_than_six_twelve():
    assert not needs_referral(0.3)
    assert needs_referral(0.31)
    assert not needs_referral(0.0)


# --------------------------------------------------------------------------
# comparison — deferrals must never be scored as successes
# --------------------------------------------------------------------------


def test_a_deferred_session_counts_as_deferred_not_correct():
    truth = 0.8  # clearly referable
    starved = make_session([(EASY_TO_HARD[0], False)], truth=truth)
    scored = score_sessions([starved], workers=1)
    assert len(scored) == 1
    assert scored[0].proposed_refer is None
    assert not scored[0].proposed_error

    comp = compare(scored, samples=50)
    assert comp.proposed.n_deferred == 1
    assert comp.proposed.n_confident == 0
    assert comp.proposed.confident_error_rate == 0.0
    assert comp.proposed.deferral_rate == 1.0


def test_high_deferral_raises_the_caveat():
    sessions = [
        make_session([(EASY_TO_HARD[0], False)], session_id=f"s{i}", truth=0.8) for i in range(10)
    ]
    comp = compare(score_sessions(sessions, workers=1), samples=50)
    assert any("CAVEAT" in note for note in comp.notes)


def test_sessions_without_ground_truth_are_skipped():
    session = SessionRecord(
        session_id="real1",
        source=DataSource.VISIONCHECK,
        screened_at=datetime.now(UTC),
        trials=[TrialRecord(session_id="real1", trial_index=0, difficulty=1.0, correct=True)],
    )
    assert score_sessions([session], workers=1) == []


def test_bootstrap_is_deterministic_for_a_given_seed():
    sessions = generate(PopulationConfig(n_participants=25, seed=3))
    scored = score_sessions(sessions, workers=1)
    a = compare(scored, samples=300, seed=99)
    b = compare(scored, samples=300, seed=99)
    assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)


def test_bootstrap_interval_brackets_the_observed_difference():
    scored = score_sessions(generate(PopulationConfig(n_participants=40, seed=4)), workers=1)
    comp = compare(scored, samples=400)
    assert comp.ci_low <= comp.difference <= comp.ci_high


def test_parallel_and_serial_scoring_agree():
    sessions = generate(PopulationConfig(n_participants=30, seed=5))
    serial = score_sessions(sessions, workers=1)
    parallel = score_sessions(sessions, workers=2)
    assert [s.session_id for s in serial] == [s.session_id for s in parallel]
    assert [s.proposed_refer for s in serial] == [s.proposed_refer for s in parallel]


# --------------------------------------------------------------------------
# the agent contract
# --------------------------------------------------------------------------


def test_analyse_returns_a_validated_result_and_writes_a_chart(tmp_path):
    sessions = generate(PopulationConfig(n_participants=40, seed=6))
    path = tmp_path / "chart.png"
    result = analyse(sessions, chart_path=path)

    assert result.n_sessions > 0
    assert result.effect_size is not None
    assert result.effect_ci_low is not None and result.effect_ci_high is not None
    assert result.effect_ci_low <= result.effect_size <= result.effect_ci_high
    assert result.contains_simulated_data
    assert DataSource.SYNTHETIC in result.data_sources
    assert path.exists() and path.stat().st_size > 0
    assert result.metrics


def test_analyse_refuses_when_there_is_no_ground_truth():
    session = SessionRecord(
        session_id="real2",
        source=DataSource.VISIONCHECK,
        screened_at=datetime.now(UTC),
        trials=[TrialRecord(session_id="real2", trial_index=0, difficulty=1.0, correct=True)],
    )
    with pytest.raises(ValueError, match="true_threshold_logmar"):
        analyse([session], chart_path=None)


def test_failed_fits_are_reported_not_hidden():
    sessions = generate(PopulationConfig(n_participants=40, seed=8))
    result = analyse(sessions, chart_path=None)
    assert result.failed_fits > 0
    assert result.failed_fits <= result.n_sessions
