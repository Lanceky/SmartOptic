"""The Verdict Agent: the statistics decide, the model only explains.

Every other stage in this pipeline can afford to let the model be wrong, because
something downstream checks it. This one cannot — the verdict *is* the output.
So the model is never asked whether the hypothesis was supported.

:func:`decide_status` computes the status from the numbers alone: a pure,
deterministic, unit-tested function of the confidence interval, the deferral
rate, and the sample size. The model is then told what the status is and asked
to explain it in prose. That inverts the usual failure — a model asked to judge
its own pipeline's results will lean towards success, and no amount of prompt
wording reliably prevents it.

Three specific dishonesties this guards against:

* **Winning by abstention.** The psychometric fit can decline to score a session;
  the threshold rule always answers. On disengaged sessions the fit "wins" by
  refusing 98% of the time. That is a true and useful finding — three taps
  cannot be scored — but it is not "we measure better", so a high deferral rate
  forces the status to inconclusive.
* **Reading significance into an interval that crosses zero.** If the 95% CI
  includes 0 the result is inconclusive, regardless of the point estimate.
* **Prose contradicting the number.** The model's summary is checked against the
  computed status, and a contradiction is rejected rather than published.

``INCONCLUSIVE`` is a first-class outcome here, reachable by four separate
routes, and the fallback when the model is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from smartoptic.config import ConfigError, Settings, get_settings
from smartoptic.llm.client import LLMClient, LLMError
from smartoptic.schemas import (
    AnalysisResult,
    DataSource,
    Direction,
    Hypothesis,
    LiteratureSummary,
    Verdict,
    VerdictStatus,
)

MAX_HONEST_DEFERRAL = 0.5
"""Above this, an improvement is mostly refusal to answer, not better measurement."""

MIN_SESSIONS = 30
"""Below this, the bootstrap interval is not worth reading."""

CONTRADICTIONS: dict[VerdictStatus, tuple[str, ...]] = {
    VerdictStatus.INCONCLUSIVE: (
        "confirms",
        "confirmed",
        "demonstrates that",
        "proves",
        "clearly shows",
        "we can conclude",
        "strongly supports",
    ),
    VerdictStatus.REJECTED: ("supports the hypothesis", "confirms", "proves", "as predicted"),
    VerdictStatus.SUPPORTED: ("no evidence", "failed to find", "cannot be distinguished"),
}
"""Phrases whose presence would make the prose disagree with the computed status."""


@dataclass(frozen=True)
class StatusDecision:
    """A status plus the arithmetic that produced it."""

    status: VerdictStatus
    reasons: list[str]


def _metric(analysis: AnalysisResult, name: str) -> float | None:
    for metric in analysis.metrics:
        if metric.name == name:
            return metric.value
    return None


def decide_status(hypothesis: Hypothesis, analysis: AnalysisResult) -> StatusDecision:
    """Decide the verdict from the numbers. No model involved, by design."""
    reasons: list[str] = []

    effect = analysis.effect_size
    low, high = analysis.effect_ci_low, analysis.effect_ci_high

    if effect is None:
        return StatusDecision(
            VerdictStatus.INCONCLUSIVE,
            ["no effect size was computed, so there is nothing to judge"],
        )

    if analysis.n_sessions < MIN_SESSIONS:
        return StatusDecision(
            VerdictStatus.INCONCLUSIVE,
            [
                f"only {analysis.n_sessions} sessions were scored, below the {MIN_SESSIONS} "
                "needed for the interval to mean anything"
            ],
        )

    if low is None or high is None:
        return StatusDecision(
            VerdictStatus.INCONCLUSIVE,
            ["no confidence interval was computed, so the effect cannot be distinguished from noise"],
        )

    if low <= 0.0 <= high:
        return StatusDecision(
            VerdictStatus.INCONCLUSIVE,
            [
                f"the 95% interval [{low:+.1f}, {high:+.1f}] pp includes zero, so no "
                "difference between the methods was established"
            ],
        )

    deferral = _metric(analysis, "overall_deferral_rate_psychometric_fit")
    if deferral is not None and deferral >= MAX_HONEST_DEFERRAL:
        return StatusDecision(
            VerdictStatus.INCONCLUSIVE,
            [
                f"the psychometric fit declined to score {deferral:.0%} of sessions, so its "
                "lower error rate reflects refusing to answer rather than measuring better; "
                "the supportable claim is that these sessions carry too little data to score"
            ],
        )

    improved = effect > 0.0
    wanted_improvement = hypothesis.expected_direction is Direction.DECREASE

    if hypothesis.expected_direction is Direction.NO_CHANGE:
        return StatusDecision(
            VerdictStatus.REJECTED,
            [
                f"the hypothesis predicted no change, but the interval [{low:+.1f}, {high:+.1f}] "
                "pp excludes zero"
            ],
        )

    if improved != wanted_improvement:
        return StatusDecision(
            VerdictStatus.REJECTED,
            [
                f"the effect ran opposite to the prediction: {effect:+.1f} pp against an "
                f"expected {hypothesis.expected_direction.value} in {hypothesis.variable}"
            ],
        )

    reasons.append(
        f"the psychometric fit removed {effect:.1f} pp of confident misclassification, "
        f"95% CI [{low:+.1f}, {high:+.1f}] pp, which excludes zero"
    )
    if deferral is not None:
        reasons.append(
            f"it did so while declining to score {deferral:.0%} of sessions, below the "
            f"{MAX_HONEST_DEFERRAL:.0%} threshold at which an improvement is mostly abstention"
        )
    return StatusDecision(VerdictStatus.SUPPORTED, reasons)


def effect_statement(analysis: AnalysisResult) -> str | None:
    """State the headline number and the like-for-like number together.

    The headline figure lets the fit stay silent where the rule must guess. That
    is a real advantage, but it is a different question from "when both commit,
    who is right more often", and quoting only the flattering one would be the
    easiest lie in this project to tell.
    """
    if analysis.effect_size is None:
        return None

    parts = [
        f"{analysis.effect_size:+.1f} pp change in confident misclassification "
        f"across {analysis.n_sessions} eyes"
    ]
    if analysis.effect_ci_low is not None and analysis.effect_ci_high is not None:
        parts.append(f"95% CI [{analysis.effect_ci_low:+.1f}, {analysis.effect_ci_high:+.1f}] pp")

    paired_rule = _metric(analysis, "overall_paired_error_rate_threshold_rule")
    paired_fit = _metric(analysis, "overall_paired_error_rate_psychometric_fit")
    if paired_rule is not None and paired_fit is not None:
        parts.append(
            f"restricted to sessions both methods scored, {paired_rule:.1%} (rule) "
            f"vs {paired_fit:.1%} (fit)"
        )
    return "; ".join(parts)


def standing_limitations(analysis: AnalysisResult) -> list[str]:
    """Limitations that follow from the data itself, stated whatever the model says."""
    limits: list[str] = []

    if analysis.contains_simulated_data:
        limits.append(
            "These numbers come from simulated children, not real patients. The simulator "
            "encodes the assumption under test — that responses follow a psychometric "
            "function — so this measures internal consistency, not clinical validity."
        )
    if analysis.failed_fits:
        share = analysis.failed_fits / analysis.n_sessions if analysis.n_sessions else 0
        limits.append(
            f"The psychometric fit failed on {analysis.failed_fits} of {analysis.n_sessions} "
            f"eyes ({share:.0%}), mostly because VisionCheck's staircase stops after very few "
            "trials. Those sessions are counted as deferrals, never as successes."
        )
    if DataSource.VISIONCHECK not in analysis.data_sources:
        limits.append(
            "No real VisionCheck session carries a ground-truth threshold, so the "
            "misclassification rate has not been measured against a clinical reference."
        )
    limits.append(
        "A deferral is not a diagnosis. Sessions the fit declines to score still need a "
        "human decision; this work reallocates that decision, it does not remove it."
    )
    return limits


class _Narrative(BaseModel):
    """Prose only. The model is not asked for, and cannot set, the status."""

    model_config = {"extra": "forbid"}

    summary: str
    caveats: list[str] = Field(default_factory=list)


SYSTEM = (
    "You are a cautious methodologist writing the conclusion of a research "
    "report. The statistical verdict has already been decided by code and is "
    "given to you; your job is to explain it accurately, not to re-judge it. "
    "Do not overstate. Do not describe a result as confirmed or proven. If the "
    "verdict is inconclusive, say plainly that nothing was established. Write "
    "about what was measured, never about what it might mean clinically."
)


def contradicts_status(text: str, status: VerdictStatus) -> list[str]:
    """Phrases in the prose that disagree with the computed status."""
    lowered = text.lower()
    return [phrase for phrase in CONTRADICTIONS.get(status, ()) if phrase in lowered]


@dataclass
class VerdictAgent:
    """Assembles a verdict whose status came from arithmetic."""

    settings: Settings = field(default_factory=get_settings)
    llm: LLMClient | None = None

    def _prompt(
        self,
        hypothesis: Hypothesis,
        analysis: AnalysisResult,
        decision: StatusDecision,
        literature: LiteratureSummary | None,
    ) -> str:
        notes = "\n".join(f"- {n}" for n in analysis.notes) or "- none"
        grounding = "none retrieved"
        if literature and literature.consensus:
            grounding = "\n".join(
                f"- {p.statement} [PMID {', '.join(p.pmids)}]" for p in literature.consensus
            )

        return (
            f"HYPOTHESIS UNDER TEST\n{hypothesis.claim}\n\n"
            f"THE VERDICT, ALREADY DECIDED BY CODE: {decision.status.value.upper()}\n"
            + "\n".join(f"- {r}" for r in decision.reasons)
            + f"\n\nMEASURED RESULT\n{effect_statement(analysis) or 'no effect was computed'}\n\n"
            f"WHAT THE ANALYSIS ITSELF FLAGGED\n{notes}\n\n"
            f"LITERATURE GROUNDING\n{grounding}\n\n"
            "Write a 3-5 sentence summary explaining this verdict to a researcher, and "
            "list any caveats a reviewer would raise. Describe only what was measured. "
            "Do not restate the verdict as stronger than it is."
        )

    def _fallback(self, decision: StatusDecision, analysis: AnalysisResult) -> str:
        """A summary written from the numbers when no model is reachable."""
        return (
            f"Verdict: {decision.status.value}. "
            + " ".join(r[0].upper() + r[1:] + "." for r in decision.reasons)
            + " This summary was generated from the computed statistics because no "
            "language model was available; no interpretation has been added."
        )

    def judge(
        self,
        hypothesis: Hypothesis,
        analysis: AnalysisResult,
        literature: LiteratureSummary | None = None,
        *,
        cycle_id: str | None = None,
    ) -> Verdict:
        """Return a verdict whose status is a function of the data, not the prose."""
        decision = decide_status(hypothesis, analysis)
        caveats = list(decision.reasons)
        limitations = standing_limitations(analysis)

        for note in analysis.notes:
            if "CAVEAT" in note:
                caveats.append(note)

        summary = self._fallback(decision, analysis)

        try:
            llm = self.llm or LLMClient(self.settings, cycle_id=cycle_id)
            narrative = llm.complete(
                self._prompt(hypothesis, analysis, decision, literature),
                _Narrative,
                system=SYSTEM,
                label="verdict",
                max_tokens=900,
            )
        except (LLMError, ConfigError) as exc:
            limitations.append(
                f"The narrative summary was written from the statistics alone "
                f"({exc.__class__.__name__}); no model was available."
            )
            narrative = None

        if narrative is not None:
            conflicts = contradicts_status(narrative.summary, decision.status)
            if conflicts:
                # The status is not negotiable, so the prose is what gets dropped.
                limitations.append(
                    "The model's summary was discarded because it contradicted the "
                    f"computed verdict (matched {', '.join(repr(c) for c in conflicts)}); "
                    "the text below is generated from the statistics."
                )
            else:
                summary = narrative.summary
                caveats += [
                    c for c in narrative.caveats if not contradicts_status(c, decision.status)
                ]

        return Verdict(
            status=decision.status,
            summary=summary,
            effect_statement=effect_statement(analysis),
            caveats=caveats,
            limitations=limitations,
        )

    def close(self) -> None:
        if self.llm is not None:
            self.llm.close()


__all__ = [
    "MAX_HONEST_DEFERRAL",
    "MIN_SESSIONS",
    "StatusDecision",
    "VerdictAgent",
    "contradicts_status",
    "decide_status",
    "effect_statement",
    "standing_limitations",
]
