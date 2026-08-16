"""The Analyst: the only place in SmartOptic where a number is allowed to be born.

Every other agent talks to a language model. This one does not, and must not.
It reads sessions, runs both scorers, bootstraps the difference, draws the
figure, and hands back an :class:`AnalysisResult` whose every field came from
arithmetic. The writer downstream may only *describe* what is in this object.

Three habits keep it honest:

* the effect it reports is the **confident misclassification rate** difference,
  which counts a refusal to answer as a refusal, not as a success;
* ``failed_fits`` is surfaced rather than quietly dropped, because the number of
  sessions the new method could not score is part of the result;
* ``data_sources`` carries ``SYNTHETIC`` whenever simulated children were used,
  which is what forces the "simulated" label onto the dossier.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from smartoptic.analysis import chart
from smartoptic.analysis.misclassification import (
    Comparison,
    ScoredSession,
    compare_by_engagement,
    format_report,
    score_sessions,
)
from smartoptic.schemas import AnalysisResult, DataSource, MetricResult, ScoringMethod, SessionRecord

DEFAULT_CLAIM = (
    "Scoring VisionCheck acuity trials with a psychometric fit that declines "
    "unreliable sessions produces fewer confident misclassifications than the "
    "app's staircase rule."
)


def _metrics(comparisons: dict[str, Comparison]) -> list[MetricResult]:
    out: list[MetricResult] = []
    for key, comp in comparisons.items():
        out.append(
            MetricResult(
                name=f"{key}_confident_error_rate_threshold_rule",
                value=comp.baseline.confident_error_rate,
                n=comp.baseline.n_sessions,
                method=ScoringMethod.THRESHOLD_RULE,
            )
        )
        out.append(
            MetricResult(
                name=f"{key}_confident_error_rate_psychometric_fit",
                value=comp.proposed.confident_error_rate,
                n=comp.proposed.n_sessions,
                method=ScoringMethod.PSYCHOMETRIC_FIT,
            )
        )
        out.append(
            MetricResult(
                name=f"{key}_deferral_rate_psychometric_fit",
                value=comp.proposed.deferral_rate,
                n=comp.proposed.n_sessions,
                method=ScoringMethod.PSYCHOMETRIC_FIT,
            )
        )
        out.append(
            MetricResult(
                name=f"{key}_error_rate_reduction_pp",
                value=comp.improvement_pp,
                ci_low=-comp.ci_high * 100.0,
                ci_high=-comp.ci_low * 100.0,
                n=comp.baseline.n_sessions,
            )
        )
        if comp.paired_baseline_error_rate is not None:
            # The like-for-like comparison: only sessions both methods agreed to
            # score. The headline number lets the fit stay silent where the rule
            # must guess, which flatters it; a verdict that cites one without the
            # other is telling half the story.
            out.append(
                MetricResult(
                    name=f"{key}_paired_error_rate_threshold_rule",
                    value=comp.paired_baseline_error_rate,
                    n=comp.n_paired,
                    method=ScoringMethod.THRESHOLD_RULE,
                )
            )
        if comp.paired_proposed_error_rate is not None:
            out.append(
                MetricResult(
                    name=f"{key}_paired_error_rate_psychometric_fit",
                    value=comp.paired_proposed_error_rate,
                    n=comp.n_paired,
                    method=ScoringMethod.PSYCHOMETRIC_FIT,
                )
            )
        if comp.baseline.mae_logmar is not None:
            out.append(
                MetricResult(
                    name=f"{key}_mae_logmar_threshold_rule",
                    value=comp.baseline.mae_logmar,
                    n=comp.baseline.n_confident,
                    method=ScoringMethod.THRESHOLD_RULE,
                )
            )
        if comp.proposed.mae_logmar is not None:
            out.append(
                MetricResult(
                    name=f"{key}_mae_logmar_psychometric_fit",
                    value=comp.proposed.mae_logmar,
                    n=comp.proposed.n_confident,
                    method=ScoringMethod.PSYCHOMETRIC_FIT,
                )
            )
    return out


def _notes(comparisons: dict[str, Comparison], scored: Sequence[ScoredSession]) -> list[str]:
    notes: list[str] = []
    for comp in comparisons.values():
        for note in comp.notes:
            notes.append(f"{comp.label}: {note}")

    reasons: dict[str, int] = {}
    for item in scored:
        if item.proposed.reason:
            reasons[item.proposed.reason] = reasons.get(item.proposed.reason, 0) + 1
    if reasons:
        top = sorted(reasons.items(), key=lambda kv: -kv[1])[:4]
        notes.append(
            "psychometric fit declined for: "
            + "; ".join(f"{reason} ({count})" for reason, count in top)
        )
    return notes


def analyse(
    sessions: Sequence[SessionRecord],
    claim: str = DEFAULT_CLAIM,
    chart_path: str | Path | None = "runs/chart.png",
    workers: int | None = None,
) -> AnalysisResult:
    """Score every session both ways and return the computed result.

    Raises ``ValueError`` if no session carries ground truth, because without it
    there is nothing to be right or wrong about — better to fail loudly than to
    report an accuracy figure that was never measured.
    """
    scored = score_sessions(sessions, workers=workers)
    if not scored:
        raise ValueError(
            "no sessions carry true_threshold_logmar; misclassification cannot be "
            "measured against real VisionCheck data, only against simulated children"
        )

    comparisons = compare_by_engagement(scored)
    overall = comparisons["overall"]

    written: Path | None = None
    if chart_path is not None:
        written = chart.render(comparisons, chart_path)

    sources = sorted({s.source for s in sessions if s.true_threshold_logmar is not None})
    failed = sum(1 for s in scored if not s.proposed.succeeded)

    return AnalysisResult(
        hypothesis_claim=claim,
        metrics=_metrics(comparisons),
        effect_size=overall.improvement_pp,
        effect_ci_low=-overall.ci_high * 100.0,
        effect_ci_high=-overall.ci_low * 100.0,
        n_sessions=len(scored),
        data_sources=[DataSource(s) for s in sources],
        chart_path=str(written) if written else None,
        notes=_notes(comparisons, scored),
        failed_fits=failed,
    )


def main() -> None:
    """CLI: prove the acceptance criterion for Step 3 in one command."""
    import argparse

    from smartoptic.ingest.synthetic import PopulationConfig, generate

    parser = argparse.ArgumentParser(description="Run the SmartOptic analyst on simulated children")
    parser.add_argument("-n", "--participants", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chart", default="runs/chart.png")
    args = parser.parse_args()

    sessions = generate(PopulationConfig(n_participants=args.participants, seed=args.seed))
    scored = score_sessions(sessions)
    comparisons = compare_by_engagement(scored)
    print(format_report(comparisons))

    result = analyse(sessions, chart_path=args.chart)
    print(
        f"effect: {result.effect_size:+.1f} pp fewer confident misclassifications "
        f"(95% CI [{result.effect_ci_low:+.1f}, {result.effect_ci_high:+.1f}])"
    )
    print(f"sessions: {result.n_sessions}   fits that did not converge: {result.failed_fits}")
    print(f"chart: {result.chart_path}")
    if result.contains_simulated_data:
        print("data: SIMULATED — ground truth is known because these children are not real")


if __name__ == "__main__":
    main()
