"""The seed hypothesis, tested: does a psychometric fit misclassify less?

Design decisions worth defending, because they are what separate an honest
comparison from a flattering one:

**The outcome is a referral decision, not a number.** Screening exists to decide
who is seen again. A session is scored as needing referral when true acuity is
worse than ``REFERRAL_LOGMAR`` (0.3 logMAR ≈ 6/12), the usual school-screening
criterion. Comparing referral decisions rather than raw logMAR error keeps the
metric clinically meaningful.

**Estimates are snapped to Snellen lines.** The psychometric fit is continuous
and the staircase is not, so both are reduced to the lines the app can actually
report. The fit gets no credit for spurious precision.

**Declining to answer is scored, not hidden.** The psychometric method can
return "unreliable — rescreen", and the threshold rule cannot. Dropping those
sessions would compare the fit's easy cases against the rule's full caseload, so
the headline metric is the **confident misclassification rate**: of all
sessions, how often does a method state a referral decision that is wrong? A
deferral is not counted as correct — it is counted separately as a deferral,
and reported alongside, so the trade-off is visible rather than buried.

A paired comparison restricted to sessions both methods scored is reported too,
for readers who want the like-for-like number.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from smartoptic.analysis.scoring import ScoreResult, psychometric_fit, snap_to_line, threshold_rule
from smartoptic.schemas import SessionRecord

REFERRAL_LOGMAR = 0.3
"""Worse than 6/12 warrants a referral — the standard school-screening cutoff."""

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20260816

PARALLEL_THRESHOLD = 200
"""Below this many sessions the process pool costs more than it saves."""


def needs_referral(logmar: float) -> bool:
    return logmar > REFERRAL_LOGMAR


@dataclass(frozen=True)
class MethodOutcome:
    """How one method performed on one set of sessions."""

    method: str
    n_sessions: int
    n_confident: int
    n_deferred: int
    n_confident_errors: int
    false_referrals: int
    missed_referrals: int
    mae_logmar: float | None

    @property
    def confident_error_rate(self) -> float:
        """Share of all sessions given a confident but wrong referral decision."""
        return self.n_confident_errors / self.n_sessions if self.n_sessions else 0.0

    @property
    def deferral_rate(self) -> float:
        return self.n_deferred / self.n_sessions if self.n_sessions else 0.0

    @property
    def error_rate_among_confident(self) -> float:
        return self.n_confident_errors / self.n_confident if self.n_confident else 0.0


@dataclass(frozen=True)
class Comparison:
    """Both methods on the same sessions, plus the bootstrapped difference."""

    label: str
    baseline: MethodOutcome
    proposed: MethodOutcome
    difference: float
    ci_low: float
    ci_high: float
    paired_baseline_error_rate: float | None = None
    paired_proposed_error_rate: float | None = None
    n_paired: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def improvement_pp(self) -> float:
        """Percentage points of confident misclassification removed."""
        return -self.difference * 100.0

    @property
    def is_significant(self) -> bool:
        """The 95% interval for the difference excludes zero."""
        return self.ci_high < 0.0 or self.ci_low > 0.0


@dataclass(frozen=True)
class ScoredSession:
    """One session under both methods, retained so the chart can be rebuilt."""

    session_id: str
    engaged: bool | None
    truth_logmar: float
    truth_refer: bool
    baseline: ScoreResult
    proposed: ScoreResult
    baseline_refer: bool | None
    proposed_refer: bool | None

    @property
    def baseline_error(self) -> bool:
        return self.baseline_refer is not None and self.baseline_refer != self.truth_refer

    @property
    def proposed_error(self) -> bool:
        return self.proposed_refer is not None and self.proposed_refer != self.truth_refer


def _score_one(session: SessionRecord) -> ScoredSession | None:
    """Both scorers on one session. Module level so it survives pickling."""
    if session.true_threshold_logmar is None:
        return None

    baseline = threshold_rule(session)
    proposed = psychometric_fit(session)
    truth = session.true_threshold_logmar

    baseline_refer = (
        needs_referral(snap_to_line(baseline.threshold_logmar)) if baseline.is_confident else None
    )
    proposed_refer = (
        needs_referral(snap_to_line(proposed.threshold_logmar)) if proposed.is_confident else None
    )

    return ScoredSession(
        session_id=session.session_id,
        engaged=session.engaged,
        truth_logmar=truth,
        truth_refer=needs_referral(truth),
        baseline=baseline,
        proposed=proposed,
        baseline_refer=baseline_refer,
        proposed_refer=proposed_refer,
    )


def score_sessions(
    sessions: Sequence[SessionRecord], workers: int | None = None
) -> list[ScoredSession]:
    """Run both scorers over every session that carries ground truth.

    The psychometric fit is thousands of small optimisations, which is
    embarrassingly parallel and slow enough to be worth spreading over cores.
    Results are returned in input order so the output stays deterministic.
    """
    if workers is None:
        workers = min(os.cpu_count() or 1, 8)

    if workers <= 1 or len(sessions) < PARALLEL_THRESHOLD:
        return [s for s in (_score_one(session) for session in sessions) if s is not None]

    chunk = max(1, len(sessions) // (workers * 4))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(_score_one, sessions, chunksize=chunk)
        return [s for s in results if s is not None]


def _outcome(scored: Sequence[ScoredSession], method: str) -> MethodOutcome:
    is_baseline = method == "threshold_rule"
    n = len(scored)
    confident = 0
    errors = 0
    false_referrals = 0
    missed = 0
    abs_errors: list[float] = []

    for item in scored:
        decision = item.baseline_refer if is_baseline else item.proposed_refer
        result = item.baseline if is_baseline else item.proposed
        if decision is None:
            continue
        confident += 1
        if result.threshold_logmar is not None:
            abs_errors.append(abs(snap_to_line(result.threshold_logmar) - item.truth_logmar))
        if decision != item.truth_refer:
            errors += 1
            if decision:
                false_referrals += 1
            else:
                missed += 1

    return MethodOutcome(
        method=method,
        n_sessions=n,
        n_confident=confident,
        n_deferred=n - confident,
        n_confident_errors=errors,
        false_referrals=false_referrals,
        missed_referrals=missed,
        mae_logmar=float(np.mean(abs_errors)) if abs_errors else None,
    )


def _bootstrap_difference(
    scored: Sequence[ScoredSession], rng: np.random.Generator, samples: int
) -> tuple[float, float, float]:
    """Percentile bootstrap over sessions for the paired difference in error rate.

    Resampling whole sessions keeps the two methods paired, so the interval
    reflects uncertainty in the difference rather than in each rate separately.
    """
    baseline_errors = np.array([1.0 if s.baseline_error else 0.0 for s in scored])
    proposed_errors = np.array([1.0 if s.proposed_error else 0.0 for s in scored])
    n = len(scored)
    if n == 0:
        return 0.0, 0.0, 0.0

    observed = float(proposed_errors.mean() - baseline_errors.mean())
    draws = np.empty(samples)
    for i in range(samples):
        idx = rng.integers(0, n, n)
        draws[i] = proposed_errors[idx].mean() - baseline_errors[idx].mean()

    return observed, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def compare(
    scored: Sequence[ScoredSession],
    label: str = "all sessions",
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Comparison:
    """Compare both methods on one set of sessions."""
    rng = np.random.default_rng(seed)
    baseline = _outcome(scored, "threshold_rule")
    proposed = _outcome(scored, "psychometric_fit")
    difference, ci_low, ci_high = _bootstrap_difference(scored, rng, samples)

    paired = [s for s in scored if s.baseline_refer is not None and s.proposed_refer is not None]
    paired_baseline = (
        sum(1 for s in paired if s.baseline_error) / len(paired) if paired else None
    )
    paired_proposed = sum(1 for s in paired if s.proposed_error) / len(paired) if paired else None

    notes: list[str] = []
    if proposed.n_deferred > baseline.n_deferred:
        notes.append(
            f"the psychometric method declined to score {proposed.n_deferred} of {proposed.n_sessions} "
            f"sessions as unreliable; the threshold rule reported a number for all but "
            f"{baseline.n_deferred}"
        )
    if proposed.deferral_rate >= 0.5:
        notes.append(
            f"CAVEAT: with {proposed.deferral_rate:.0%} of sessions deferred, the fit's low error "
            f"rate here means it mostly refused to answer, NOT that it measured these children "
            f"accurately. The claim these data support is that the data are too sparse to score, "
            f"and that the rule states an answer anyway"
        )
    if baseline.n_confident_errors and baseline.missed_referrals == 0:
        notes.append(
            f"every one of the rule's {baseline.n_confident_errors} errors was an over-referral, "
            f"not a missed case: the staircase is systematically pessimistic, so the cost is "
            f"wasted clinic capacity rather than undetected disease"
        )
    if paired and paired_baseline is not None and paired_proposed is not None:
        notes.append(
            f"restricted to the {len(paired)} sessions both methods scored, error rates were "
            f"{paired_baseline:.1%} (rule) vs {paired_proposed:.1%} (fit)"
        )
        if len(paired) < 30:
            notes.append(
                f"the paired subset is only {len(paired)} sessions — too few to read anything into"
            )

    return Comparison(
        label=label,
        baseline=baseline,
        proposed=proposed,
        difference=difference,
        ci_low=ci_low,
        ci_high=ci_high,
        paired_baseline_error_rate=paired_baseline,
        paired_proposed_error_rate=paired_proposed,
        n_paired=len(paired),
        notes=notes,
    )


def compare_by_engagement(
    scored: Sequence[ScoredSession], samples: int = BOOTSTRAP_SAMPLES
) -> dict[str, Comparison]:
    """Overall plus the engaged/disengaged split, which is where the story is."""
    engaged = [s for s in scored if s.engaged is True]
    disengaged = [s for s in scored if s.engaged is False]

    results = {"overall": compare(scored, "all sessions", samples)}
    if engaged:
        results["engaged"] = compare(engaged, "engaged sessions", samples)
    if disengaged:
        results["disengaged"] = compare(disengaged, "disengaged sessions", samples)
    return results


def format_report(comparisons: dict[str, Comparison]) -> str:
    """Human-readable summary, printed by the CLI and shown in the console."""
    lines: list[str] = []
    for key, comp in comparisons.items():
        b, p = comp.baseline, comp.proposed
        lines.append(f"--- {comp.label} (n={b.n_sessions}) ---")
        lines.append(
            f"  threshold rule   confident {b.n_confident:4d}  deferred {b.n_deferred:4d}  "
            f"errors {b.n_confident_errors:4d}  rate {b.confident_error_rate:6.1%}  "
            f"(false refer {b.false_referrals}, missed {b.missed_referrals})"
        )
        lines.append(
            f"  psychometric fit confident {p.n_confident:4d}  deferred {p.n_deferred:4d}  "
            f"errors {p.n_confident_errors:4d}  rate {p.confident_error_rate:6.1%}  "
            f"(false refer {p.false_referrals}, missed {p.missed_referrals})"
        )
        lines.append(
            f"  difference {comp.improvement_pp:+.1f} pp  "
            f"95% CI [{-comp.ci_high * 100:+.1f}, {-comp.ci_low * 100:+.1f}] pp  "
            f"{'significant' if comp.is_significant else 'not significant'}"
        )
        if b.mae_logmar is not None and p.mae_logmar is not None:
            lines.append(f"  MAE logMAR  rule {b.mae_logmar:.3f}  fit {p.mae_logmar:.3f}")
        for note in comp.notes:
            lines.append(f"  note: {note}")
        lines.append("")
    return "\n".join(lines)


__all__ = [
    "BOOTSTRAP_SAMPLES",
    "Comparison",
    "MethodOutcome",
    "REFERRAL_LOGMAR",
    "ScoredSession",
    "compare",
    "compare_by_engagement",
    "format_report",
    "needs_referral",
    "score_sessions",
]
