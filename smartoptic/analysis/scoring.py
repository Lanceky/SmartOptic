"""Scoring methods: the app's staircase rule versus a psychometric fit.

This module is deliberately free of LLM calls and of any agent framing. It is
the computational core of the seed hypothesis, and every number the dossier
reports about scoring accuracy originates here.

**Baseline — `threshold_rule`.** VisionCheck's actual rule, read from
``VisualAcuityTest.tsx``: walk the Snellen lines from largest to smallest; stop
on the second consecutive error, or on an error at a line's last letter; report
the *previous* line. It is reproduced here rather than trusted from the stored
score so that both methods are evaluated on identical trial streams.

**Proposed — `psychometric_fit`.** Fit

    P(correct | x) = γ + (1 − γ − λ) · logistic(k · (x − θ))

to the full trial stream by maximum likelihood, with γ fixed at 0.25 (four
answer choices) and λ bounded. The threshold θ is reported at the standard
midpoint criterion. Using every response, including those the staircase would
have discarded, is the entire point: those trials carry information.

Two honesty requirements are enforced in code, not left to prose:

* A fit that does not converge, or that rests on too few trials or too little
  difficulty coverage, returns ``None`` with a stated reason. It never returns a
  silently wrong threshold.
* ``reliability`` is reported alongside every fit. A short, erratic session is
  flagged as unreliable rather than assigned a confident acuity — which is the
  honest answer for a child who was not engaging with the test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from smartoptic.protocol import GUESS_RATE, LINE_LOGMAR
from smartoptic.schemas import SessionRecord

MIN_TRIALS_FOR_FIT = 6
"""Below this, a three-parameter curve is not identifiable from the data."""

MIN_DIFFICULTY_LEVELS = 3
"""A curve needs coverage across difficulty, not many trials at one level."""

MAX_RELIABLE_CI_WIDTH = 0.6
"""A 95% interval wider than this spans most of the chart; it cannot be acted on."""

CHI2_95_1DF = 3.841
"""Profile-likelihood cutoff: 2·ΔNLL below this is inside the 95% interval."""

LAPSE_BOUNDS = (0.0, 0.5)
SLOPE_BOUNDS = (1.0, 60.0)
THRESHOLD_BOUNDS = (-0.4, 1.4)


@dataclass(frozen=True)
class ScoreResult:
    """One session scored by one method.

    ``threshold_logmar`` is None exactly when the method could not produce a
    defensible estimate; ``reason`` then says why.

    ``ci_low``/``ci_high`` bound the threshold via profile likelihood, and
    ``reliable`` is False when that interval is too wide to act on. A wide
    interval is the honest description of a session that ended after three
    taps — the estimate exists, but it should not drive a referral.
    """

    session_id: str
    threshold_logmar: float | None
    method: str
    ci_low: float | None = None
    ci_high: float | None = None
    reliable: bool = True
    slope: float | None = None
    lapse: float | None = None
    n_trials: int = 0
    reason: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.threshold_logmar is not None

    @property
    def ci_width(self) -> float | None:
        if self.ci_low is None or self.ci_high is None:
            return None
        return self.ci_high - self.ci_low

    @property
    def is_confident(self) -> bool:
        """Did this method commit to an actionable number?"""
        return self.succeeded and self.reliable


def _p_correct(x: np.ndarray, threshold: float, slope: float, lapse: float) -> np.ndarray:
    ceiling = 1.0 - lapse
    return GUESS_RATE + (ceiling - GUESS_RATE) / (1.0 + np.exp(-slope * (x - threshold)))


def _negative_log_likelihood(params: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    threshold, slope, lapse = params
    p = np.clip(_p_correct(x, threshold, slope, lapse), 1e-9, 1 - 1e-9)
    return float(-np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def threshold_rule(session: SessionRecord) -> ScoreResult:
    """Reproduce VisionCheck's staircase against the recorded trial stream."""
    trials = sorted(session.trials, key=lambda t: t.trial_index)
    if not trials:
        return ScoreResult(
            session_id=session.session_id,
            threshold_logmar=session.app_score_logmar,
            method="threshold_rule",
            n_trials=0,
            reason=None if session.app_score_logmar is not None else "no trials and no stored score",
        )

    # Group consecutive trials by difficulty — that is what a "line" is.
    lines: list[list] = []
    for trial in trials:
        if lines and math.isclose(lines[-1][0].difficulty, trial.difficulty, abs_tol=1e-9):
            lines[-1].append(trial)
        else:
            lines.append([trial])

    consecutive_errors = 0
    for line_idx, line in enumerate(lines):
        for position, trial in enumerate(line):
            if trial.correct:
                consecutive_errors = 0
                continue
            consecutive_errors += 1
            if consecutive_errors >= 2 or position == len(line) - 1:
                previous = lines[max(line_idx - 1, 0)][0].difficulty
                return ScoreResult(
                    session_id=session.session_id,
                    threshold_logmar=float(previous),
                    method="threshold_rule",
                    n_trials=len(trials),
                )
        consecutive_errors = 0

    return ScoreResult(
        session_id=session.session_id,
        threshold_logmar=float(lines[-1][0].difficulty),
        method="threshold_rule",
        n_trials=len(trials),
    )


def _profile_nll(theta: float, x: np.ndarray, y: np.ndarray) -> float:
    """Best achievable NLL with the threshold held at ``theta``."""
    outcome = minimize(
        lambda p: _negative_log_likelihood(np.array([theta, p[0], p[1]]), x, y),
        x0=np.array([18.0, 0.05]),
        method="L-BFGS-B",
        bounds=[SLOPE_BOUNDS, LAPSE_BOUNDS],
    )
    return float(outcome.fun) if outcome.success else math.inf


def _profile_ci(x: np.ndarray, y: np.ndarray, theta_hat: float, best_nll: float) -> tuple[float, float]:
    """95% confidence interval for the threshold by profile likelihood.

    Standard psychophysical practice: find the θ values whose deviance from the
    best fit reaches the χ²(1) 95% cutoff, re-fitting slope and lapse at each
    candidate. It assumes no asymptotic normality, which matters here because
    sessions can be very short.

    The profile deviance is monotonic moving away from the optimum, so each
    bound is located by bisection rather than by scanning a grid.
    """

    def exceeds(theta: float) -> bool:
        return 2.0 * (_profile_nll(theta, x, y) - best_nll) > CHI2_95_1DF

    def bisect(inside: float, outside: float) -> float:
        for _ in range(12):
            mid = 0.5 * (inside + outside)
            if exceeds(mid):
                outside = mid
            else:
                inside = mid
        return inside

    low_edge, high_edge = THRESHOLD_BOUNDS
    lower = bisect(theta_hat, low_edge) if exceeds(low_edge) else low_edge
    upper = bisect(theta_hat, high_edge) if exceeds(high_edge) else high_edge
    return lower, upper


def psychometric_fit(session: SessionRecord) -> ScoreResult:
    """Fit the psychometric function to the full trial stream by MLE."""
    trials = session.trials

    def fail(reason: str) -> ScoreResult:
        return ScoreResult(
            session_id=session.session_id,
            threshold_logmar=None,
            method="psychometric_fit",
            n_trials=len(trials),
            reason=reason,
        )

    if len(trials) < MIN_TRIALS_FOR_FIT:
        return fail(f"only {len(trials)} trials; need {MIN_TRIALS_FOR_FIT}")

    x = np.array([t.difficulty for t in trials], dtype=float)
    y = np.array([1.0 if t.correct else 0.0 for t in trials], dtype=float)

    if len(np.unique(x)) < MIN_DIFFICULTY_LEVELS:
        return fail(f"only {len(np.unique(x))} difficulty levels; need {MIN_DIFFICULTY_LEVELS}")
    if y.all() or not y.any():
        return fail("all responses identical; threshold is not bracketed")

    # Multi-start guards against the optimiser settling in a local minimum.
    best: tuple[float, np.ndarray] | None = None
    for theta0 in (0.0, 0.3, 0.6, 0.9):
        for slope0 in (8.0, 18.0, 35.0):
            outcome = minimize(
                _negative_log_likelihood,
                x0=np.array([theta0, slope0, 0.05]),
                args=(x, y),
                method="L-BFGS-B",
                bounds=[THRESHOLD_BOUNDS, SLOPE_BOUNDS, LAPSE_BOUNDS],
            )
            if outcome.success and (best is None or outcome.fun < best[0]):
                best = (float(outcome.fun), outcome.x)

    if best is None:
        return fail("optimiser did not converge from any starting point")

    threshold, slope, lapse = (float(v) for v in best[1])

    # A threshold pinned to the search boundary is an extrapolation, not a
    # measurement: the data did not bracket it.
    if not (THRESHOLD_BOUNDS[0] + 1e-3 < threshold < THRESHOLD_BOUNDS[1] - 1e-3):
        return fail("fitted threshold hit the parameter boundary; outside the tested range")

    ci_low, ci_high = _profile_ci(x, y, threshold, best[0])

    return ScoreResult(
        session_id=session.session_id,
        threshold_logmar=threshold,
        method="psychometric_fit",
        ci_low=ci_low,
        ci_high=ci_high,
        reliable=(ci_high - ci_low) <= MAX_RELIABLE_CI_WIDTH,
        slope=slope,
        lapse=lapse,
        n_trials=len(trials),
    )


def snap_to_line(logmar: float) -> float:
    """Snap a continuous estimate to the nearest Snellen line the app can report.

    Both methods are compared on the same discrete scale, so the psychometric
    fit gains no advantage merely from being continuous.
    """
    return float(min(LINE_LOGMAR, key=lambda line: abs(line - logmar)))


__all__ = [
    "MAX_RELIABLE_CI_WIDTH",
    "MIN_DIFFICULTY_LEVELS",
    "MIN_TRIALS_FOR_FIT",
    "ScoreResult",
    "psychometric_fit",
    "snap_to_line",
    "threshold_rule",
]
