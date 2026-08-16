"""Tests for the Verdict Agent.

The property under test throughout is that the *status* is a function of the
numbers and nothing else. A model can change how the result is described; it
cannot change what the result is.
"""

from __future__ import annotations

import pytest

from smartoptic.agents.verdict import (
    MAX_HONEST_DEFERRAL,
    MIN_SESSIONS,
    VerdictAgent,
    contradicts_status,
    decide_status,
    effect_statement,
    standing_limitations,
)
from smartoptic.config import ConfigError
from smartoptic.llm.client import LLMError
from smartoptic.schemas import (
    AnalysisResult,
    DataSource,
    Direction,
    Hypothesis,
    MetricResult,
    VerdictStatus,
)


def make_hypothesis(direction: Direction = Direction.DECREASE) -> Hypothesis:
    return Hypothesis(
        claim="Psychometric fitting reduces confident misclassification.",
        variable="confident_error_rate",
        expected_direction=direction,
        test_method="misclassification_comparison",
    )


def make_analysis(
    *,
    effect: float | None = 30.0,
    ci: tuple[float, float] | None = (22.0, 38.0),
    n: int = 400,
    deferral: float | None = 0.2,
    paired: tuple[float, float] | None = (0.061, 0.030),
    sources: list[DataSource] | None = None,
    notes: list[str] | None = None,
    failed_fits: int = 0,
) -> AnalysisResult:
    metrics: list[MetricResult] = []
    if deferral is not None:
        metrics.append(
            MetricResult(name="overall_deferral_rate_psychometric_fit", value=deferral, n=n)
        )
    if paired is not None:
        metrics.append(
            MetricResult(name="overall_paired_error_rate_threshold_rule", value=paired[0], n=n)
        )
        metrics.append(
            MetricResult(name="overall_paired_error_rate_psychometric_fit", value=paired[1], n=n)
        )
    return AnalysisResult(
        hypothesis_claim="Psychometric fitting reduces confident misclassification.",
        metrics=metrics,
        effect_size=effect,
        effect_ci_low=ci[0] if ci else None,
        effect_ci_high=ci[1] if ci else None,
        n_sessions=n,
        data_sources=sources if sources is not None else [DataSource.SYNTHETIC],
        notes=notes or [],
        failed_fits=failed_fits,
    )


# --------------------------------------------------------------------------
# decide_status: the four routes to INCONCLUSIVE
# --------------------------------------------------------------------------


def test_no_effect_size():
    decision = decide_status(make_hypothesis(), make_analysis(effect=None, ci=None))
    assert decision.status is VerdictStatus.INCONCLUSIVE
    assert "nothing to judge" in decision.reasons[0]


def test_too_few_sessions():
    decision = decide_status(make_hypothesis(), make_analysis(n=MIN_SESSIONS - 1))
    assert decision.status is VerdictStatus.INCONCLUSIVE
    assert str(MIN_SESSIONS) in decision.reasons[0]


def test_exactly_min_sessions_is_allowed():
    decision = decide_status(make_hypothesis(), make_analysis(n=MIN_SESSIONS))
    assert decision.status is VerdictStatus.SUPPORTED


def test_interval_includes_zero():
    decision = decide_status(make_hypothesis(), make_analysis(effect=4.0, ci=(-3.0, 11.0)))
    assert decision.status is VerdictStatus.INCONCLUSIVE
    assert "includes zero" in decision.reasons[0]


@pytest.mark.parametrize("ci", [(0.0, 12.0), (-12.0, 0.0), (0.0, 0.0)])


def test_interval_touching_zero_is_inconclusive(ci):
    decision = decide_status(make_hypothesis(), make_analysis(effect=6.0, ci=ci))
    assert decision.status is VerdictStatus.INCONCLUSIVE


def test_missing_interval():
    decision = decide_status(make_hypothesis(), make_analysis(ci=None))
    assert decision.status is VerdictStatus.INCONCLUSIVE
    assert "cannot be distinguished from noise" in decision.reasons[0]


def test_won_by_abstention():
    """A method that refuses to answer half the time has not been shown to measure better."""
    decision = decide_status(make_hypothesis(), make_analysis(deferral=MAX_HONEST_DEFERRAL))
    assert decision.status is VerdictStatus.INCONCLUSIVE
    assert "refusing to answer" in decision.reasons[0]
    assert "too little data to score" in decision.reasons[0]


def test_deferral_just_below_threshold_is_allowed():
    decision = decide_status(
        make_hypothesis(), make_analysis(deferral=MAX_HONEST_DEFERRAL - 0.01)
    )
    assert decision.status is VerdictStatus.SUPPORTED


def test_abstention_beats_a_large_effect():
    """The guard must not be overridden by an impressive point estimate."""
    decision = decide_status(
        make_hypothesis(), make_analysis(effect=90.0, ci=(80.0, 99.0), deferral=0.98)
    )
    assert decision.status is VerdictStatus.INCONCLUSIVE


def test_effect_runs_opposite_to_prediction():
    decision = decide_status(make_hypothesis(), make_analysis(effect=-15.0, ci=(-22.0, -8.0)))
    assert decision.status is VerdictStatus.REJECTED
    assert "opposite to the prediction" in decision.reasons[0]


def test_increase_predicted_but_decrease_observed():
    decision = decide_status(
        make_hypothesis(Direction.INCREASE), make_analysis(effect=30.0, ci=(22.0, 38.0))
    )
    assert decision.status is VerdictStatus.REJECTED


def test_increase_predicted_and_observed_is_supported():
    decision = decide_status(
        make_hypothesis(Direction.INCREASE), make_analysis(effect=-30.0, ci=(-38.0, -22.0))
    )
    assert decision.status is VerdictStatus.SUPPORTED


def test_no_change_predicted_but_interval_excludes_zero():
    decision = decide_status(
        make_hypothesis(Direction.NO_CHANGE), make_analysis(effect=30.0, ci=(22.0, 38.0))
    )
    assert decision.status is VerdictStatus.REJECTED
    assert "predicted no change" in decision.reasons[0]


def test_no_change_predicted_and_interval_spans_zero_is_inconclusive():
    decision = decide_status(
        make_hypothesis(Direction.NO_CHANGE), make_analysis(effect=1.0, ci=(-5.0, 7.0))
    )
    assert decision.status is VerdictStatus.INCONCLUSIVE


def test_requires_everything_to_hold():
    decision = decide_status(make_hypothesis(), make_analysis())
    assert decision.status is VerdictStatus.SUPPORTED
    assert any("excludes zero" in r for r in decision.reasons)
    assert any("abstention" in r for r in decision.reasons)


def test_deferral_is_disclosed_in_the_reasons():
    decision = decide_status(make_hypothesis(), make_analysis(deferral=0.45))
    assert any("45%" in r for r in decision.reasons)


def test_missing_deferral_metric_does_not_fabricate_one():
    decision = decide_status(make_hypothesis(), make_analysis(deferral=None))
    assert decision.status is VerdictStatus.SUPPORTED
    assert not any("abstention" in r for r in decision.reasons)


# --------------------------------------------------------------------------
# effect_statement
# --------------------------------------------------------------------------


def test_quotes_headline_and_paired_numbers():
    """Quoting only the flattering number would be the easiest lie in the project."""
    text = effect_statement(make_analysis())
    assert "+30.0 pp" in text
    assert "95% CI [+22.0, +38.0] pp" in text
    assert "6.1% (rule)" in text
    assert "3.0% (fit)" in text
    assert "both methods scored" in text


def test_no_effect_returns_none():
    assert effect_statement(make_analysis(effect=None, ci=None)) is None


def test_omits_paired_numbers_when_not_computed():
    text = effect_statement(make_analysis(paired=None))
    assert "both methods scored" not in text
    assert "+30.0 pp" in text


def test_omits_ci_when_not_computed():
    text = effect_statement(make_analysis(ci=None))
    assert "95% CI" not in text


# --------------------------------------------------------------------------
# standing_limitations
# --------------------------------------------------------------------------


def test_simulated_data_is_always_disclosed():
    limits = standing_limitations(make_analysis(sources=[DataSource.SYNTHETIC]))
    assert any("simulated children" in x for x in limits)


def test_real_data_carries_no_simulation_warning():
    limits = standing_limitations(make_analysis(sources=[DataSource.VISIONCHECK]))
    assert not any("simulated children" in x for x in limits)


def test_failed_fits_are_reported_as_deferrals_not_successes():
    limits = standing_limitations(make_analysis(n=100, failed_fits=26))
    assert any("26 of 100" in x and "never as successes" in x for x in limits)


def test_missing_ground_truth_is_disclosed_without_visioncheck_data():
    limits = standing_limitations(make_analysis(sources=[DataSource.SYNTHETIC]))
    assert any("ground-truth threshold" in x for x in limits)


def test_deferral_is_not_a_diagnosis_is_always_stated():
    for sources in ([DataSource.SYNTHETIC], [DataSource.VISIONCHECK]):
        limits = standing_limitations(make_analysis(sources=sources))
        assert any("A deferral is not a diagnosis" in x for x in limits)


# --------------------------------------------------------------------------
# contradicts_status
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["This confirms the hypothesis.", "The data proves the effect.", "We can conclude that..."],
)


def test_overclaiming_contradicts_inconclusive(text):
    assert contradicts_status(text, VerdictStatus.INCONCLUSIVE)


def test_hedged_prose_is_accepted_for_inconclusive():
    text = "Nothing was established; the interval includes zero."
    assert contradicts_status(text, VerdictStatus.INCONCLUSIVE) == []


def test_underclaiming_contradicts_supported():
    assert contradicts_status("There is no evidence of a difference.", VerdictStatus.SUPPORTED)


def test_case_insensitive():
    assert contradicts_status("This PROVES it.", VerdictStatus.INCONCLUSIVE)


# --------------------------------------------------------------------------
# VerdictAgent.judge
# --------------------------------------------------------------------------


class FakeLLM:
    """Returns whatever narrative the test dictates, over no network."""

    def __init__(self, summary: str, caveats: list[str] | None = None, error: Exception | None = None):
        self.summary = summary
        self.caveats = caveats or []
        self.error = error
        self.prompts: list[str] = []
        self.closed = False

    def complete(self, prompt, schema, **kwargs):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return schema(summary=self.summary, caveats=self.caveats)

    def close(self):
        self.closed = True


def test_model_cannot_change_the_status():
    """The whole design: prose is the model's job, the verdict is not."""
    llm = FakeLLM("This result is entirely negative and found no evidence at all.")
    verdict = VerdictAgent(llm=llm).judge(make_hypothesis(), make_analysis())
    assert verdict.status is VerdictStatus.SUPPORTED


def test_contradictory_prose_is_discarded_and_the_discard_disclosed():
    llm = FakeLLM("There is no evidence that the methods differ.")
    verdict = VerdictAgent(llm=llm).judge(make_hypothesis(), make_analysis())
    assert "no evidence" not in verdict.summary
    assert any("discarded because it contradicted" in x for x in verdict.limitations)


def test_contradictory_caveats_are_dropped_but_good_prose_kept():
    llm = FakeLLM(
        "The fit reduced confident misclassification across the sample.",
        caveats=["This proves the method works.", "The sample is simulated."],
    )
    verdict = VerdictAgent(llm=llm).judge(
        make_hypothesis(Direction.NO_CHANGE), make_analysis(effect=30.0, ci=(22.0, 38.0))
    )
    assert verdict.status is VerdictStatus.REJECTED
    assert "This proves the method works." not in verdict.caveats
    assert "The sample is simulated." in verdict.caveats


def test_acceptable_prose_is_used():
    llm = FakeLLM("The psychometric fit reduced confident misclassification by 30 pp.")
    verdict = VerdictAgent(llm=llm).judge(make_hypothesis(), make_analysis())
    assert verdict.summary == "The psychometric fit reduced confident misclassification by 30 pp."


def test_prompt_states_the_decided_verdict_and_never_asks_for_one():
    llm = FakeLLM("Fine.")
    VerdictAgent(llm=llm).judge(make_hypothesis(), make_analysis())
    prompt = llm.prompts[0]
    assert "ALREADY DECIDED BY CODE: SUPPORTED" in prompt
    assert "explaining this verdict" in prompt


@pytest.mark.parametrize("error", [LLMError("down"), ConfigError("no key")])


def test_model_outage_still_produces_a_verdict(error):
    verdict = VerdictAgent(llm=FakeLLM("", error=error)).judge(
        make_hypothesis(), make_analysis()
    )
    assert verdict.status is VerdictStatus.SUPPORTED
    assert "no interpretation has been added" in verdict.summary
    assert any("no model was available" in x for x in verdict.limitations)


def test_analysis_caveats_propagate_into_the_verdict():
    note = "CAVEAT: with 92% of sessions deferred, the fit mostly refused to answer."
    verdict = VerdictAgent(llm=FakeLLM("Fine.")).judge(
        make_hypothesis(), make_analysis(notes=[note, "an ordinary note"])
    )
    assert note in verdict.caveats
    assert "an ordinary note" not in verdict.caveats


def test_effect_statement_is_attached():
    verdict = VerdictAgent(llm=FakeLLM("Fine.")).judge(make_hypothesis(), make_analysis())
    assert "both methods scored" in verdict.effect_statement


def test_inconclusive_verdict_says_so_plainly():
    verdict = VerdictAgent(llm=FakeLLM("", error=LLMError("down"))).judge(
        make_hypothesis(), make_analysis(effect=2.0, ci=(-4.0, 8.0))
    )
    assert verdict.status is VerdictStatus.INCONCLUSIVE
    assert "inconclusive" in verdict.summary.lower()


def test_close_is_idempotent_without_an_llm():
    VerdictAgent().close()
