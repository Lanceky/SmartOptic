"""Synthetic screening population with known true acuity thresholds.

This is not a stand-in for real data — it is the *measuring instrument* for
Step 3. Misclassification can only be computed against a known truth, and no
real screening dataset carries one. So we simulate participants whose true
acuity we chose, run VisionCheck's actual test protocol against them, and ask
which scoring method recovers the truth more often.

Fidelity to the real app matters, so the protocol below mirrors
``VisionCheck/components/VisionTests/VisualAcuityTest.tsx`` exactly:

* 8 Snellen lines at 3 m, 6/60 down to 6/6, with 1..8 Sloan letters per line
* 4 answer choices per letter, so the guess rate is 0.25
* the staircase stops after 2 consecutive errors on a line, or on an error at
  the end of a line, and records the *previous* line as the result
* each eye is tested separately

The response model is the standard psychometric function used throughout
psychophysics:

    P(correct | x) = γ + (1 − γ − λ) · logistic(k · (x − θ))

where ``x`` is the line's logMAR value, ``θ`` the participant's true threshold,
``k`` the slope, ``γ`` = 0.25 the guess rate, and ``λ`` the lapse rate. Because
larger logMAR means larger letters, P rises with x.

Disengagement — a child tapping through the test — is modelled as an elevated
lapse rate plus a shallower slope, with erratic response times. That subgroup is
the whole point: a threshold rule cannot tell "cannot see it" from "not trying",
and a psychometric fit can.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from smartoptic.ingest import store
from smartoptic.protocol import (
    DISTANCE_LINES,
    GUESS_RATE,
    LINE_LOGMAR,
    SLOAN_LETTERS,
    decimal_to_logmar,
)
from smartoptic.schemas import DataSource, Eye, SessionRecord, TestType, TrialRecord


@dataclass(frozen=True)
class PopulationConfig:
    """Knobs for the simulated population. Defaults are literature-plausible."""

    n_participants: int = 400
    disengaged_fraction: float = 0.15

    normal_fraction: float = 0.78
    normal_threshold_mean: float = 0.0
    normal_threshold_sd: float = 0.08
    reduced_threshold_mean: float = 0.38
    reduced_threshold_sd: float = 0.22

    interocular_correlation: float = 0.8
    interocular_sd: float = 0.06

    slope_mean: float = 18.0
    slope_sd: float = 4.0
    disengaged_slope_factor: float = 0.35

    lapse_engaged_mean: float = 0.03
    lapse_engaged_sd: float = 0.015
    lapse_disengaged_low: float = 0.20
    lapse_disengaged_high: float = 0.50

    rt_floor_ms: float = 700.0
    rt_peak_ms: float = 900.0
    rt_width_logmar: float = 0.25
    rt_noise_sigma: float = 0.22
    disengaged_rt_floor_ms: float = 420.0
    disengaged_rt_noise_sigma: float = 0.40
    disengaged_distraction_rate: float = 0.18
    disengaged_distraction_factor: tuple[float, float] = (3.0, 9.0)

    seed: int = 20260816


def psychometric(logmar: float, threshold: float, slope: float, lapse: float) -> float:
    """Probability of a correct response for one letter at ``logmar``."""
    ceiling = 1.0 - lapse
    return GUESS_RATE + (ceiling - GUESS_RATE) / (1.0 + math.exp(-slope * (logmar - threshold)))


def _sample_thresholds(rng: np.random.Generator, cfg: PopulationConfig, n: int) -> np.ndarray:
    """Bimodal population: mostly normal acuity, with a reduced-acuity tail."""
    is_normal = rng.random(n) < cfg.normal_fraction
    normal = rng.normal(cfg.normal_threshold_mean, cfg.normal_threshold_sd, n)
    reduced = rng.normal(cfg.reduced_threshold_mean, cfg.reduced_threshold_sd, n)
    thresholds = np.where(is_normal, normal, reduced)
    return np.clip(thresholds, -0.15, 1.15)


def _response_time_ms(
    rng: np.random.Generator,
    logmar: float,
    threshold: float,
    cfg: PopulationConfig,
    engaged: bool,
) -> float:
    """Response time peaks near threshold, where the discrimination is hardest.

    Very large letters are answered quickly, and letters far below threshold are
    also answered quickly because the child simply guesses.

    Disengaged sessions are modelled as a *mixture*, because that is what
    inattentive responding actually looks like: mostly fast reflexive taps, with
    occasional long pauses when attention wanders. The mixture is what produces
    the high within-session response-time variability that a threshold rule
    cannot see and the Analyst should be able to exploit.
    """
    distance = (logmar - threshold) / cfg.rt_width_logmar
    peak = cfg.rt_peak_ms * math.exp(-(distance**2))

    if engaged:
        mean = cfg.rt_floor_ms + peak
        value = mean * rng.lognormal(0.0, cfg.rt_noise_sigma)
    else:
        mean = cfg.disengaged_rt_floor_ms + 0.2 * peak
        value = mean * rng.lognormal(0.0, cfg.disengaged_rt_noise_sigma)
        if rng.random() < cfg.disengaged_distraction_rate:
            value *= rng.uniform(*cfg.disengaged_distraction_factor)

    return float(np.clip(value, 120.0, 15_000.0))


def _run_eye(
    rng: np.random.Generator,
    threshold: float,
    slope: float,
    lapse: float,
    engaged: bool,
    eye: Eye,
    session_id: str,
    cfg: PopulationConfig,
) -> tuple[list[TrialRecord], float]:
    """Run VisionCheck's staircase for one eye.

    Returns the trial stream and the logMAR the app's own rule would report.
    """
    trials: list[TrialRecord] = []
    index = 0
    consecutive_errors = 0

    for line_idx, (_, _, letter_count) in enumerate(DISTANCE_LINES):
        logmar = LINE_LOGMAR[line_idx]
        p_correct = psychometric(logmar, threshold, slope, lapse)

        for letter_pos in range(letter_count):
            correct = bool(rng.random() < p_correct)
            trials.append(
                TrialRecord(
                    session_id=session_id,
                    trial_index=index,
                    difficulty=logmar,
                    correct=correct,
                    response_time_ms=_response_time_ms(rng, logmar, threshold, cfg, engaged),
                    eye=eye,
                    optotype=SLOAN_LETTERS[int(rng.integers(len(SLOAN_LETTERS)))],
                )
            )
            index += 1

            if correct:
                consecutive_errors = 0
                continue

            consecutive_errors += 1
            if consecutive_errors >= 2 or letter_pos == letter_count - 1:
                return trials, LINE_LOGMAR[max(line_idx - 1, 0)]

        consecutive_errors = 0

    return trials, LINE_LOGMAR[-1]


def generate(cfg: PopulationConfig | None = None) -> list[SessionRecord]:
    """Generate one session per eye per participant."""
    cfg = cfg or PopulationConfig()
    rng = np.random.default_rng(cfg.seed)

    base_thresholds = _sample_thresholds(rng, cfg, cfg.n_participants)
    disengaged = rng.random(cfg.n_participants) < cfg.disengaged_fraction
    slopes = np.clip(rng.normal(cfg.slope_mean, cfg.slope_sd, cfg.n_participants), 5.0, 40.0)
    screening_start = datetime(2026, 1, 5, tzinfo=timezone.utc)
    age_bands = ("5-7", "8-10", "11-13", "14-16")

    sessions: list[SessionRecord] = []
    for i in range(cfg.n_participants):
        engaged = not bool(disengaged[i])
        participant_id = f"synthetic-p{i:05d}"
        screened_at = screening_start + timedelta(days=int(rng.integers(0, 200)))
        age_band = age_bands[int(rng.integers(len(age_bands)))]

        if engaged:
            lapse = float(np.clip(rng.normal(cfg.lapse_engaged_mean, cfg.lapse_engaged_sd), 0.0, 0.1))
            slope = float(slopes[i])
        else:
            lapse = float(rng.uniform(cfg.lapse_disengaged_low, cfg.lapse_disengaged_high))
            slope = float(slopes[i] * cfg.disengaged_slope_factor)

        for eye in (Eye.RIGHT, Eye.LEFT):
            # The two eyes are correlated but not identical.
            offset = rng.normal(0.0, cfg.interocular_sd) * math.sqrt(1.0 - cfg.interocular_correlation**2)
            threshold = float(np.clip(base_thresholds[i] + offset, -0.15, 1.2))
            session_id = f"{participant_id}-{eye.value}"

            trials, app_score = _run_eye(rng, threshold, slope, lapse, engaged, eye, session_id, cfg)
            sessions.append(
                SessionRecord(
                    session_id=session_id,
                    participant_id=participant_id,
                    source=DataSource.SYNTHETIC,
                    test_type=TestType.VISUAL_ACUITY,
                    screened_at=screened_at,
                    age_band=age_band,
                    trials=trials,
                    app_score_logmar=app_score,
                    true_threshold_logmar=threshold,
                    engaged=engaged,
                )
            )

    return sessions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a synthetic screening population.")
    parser.add_argument("-n", "--participants", type=int, default=PopulationConfig.n_participants)
    parser.add_argument("--disengaged", type=float, default=PopulationConfig.disengaged_fraction)
    parser.add_argument("--seed", type=int, default=PopulationConfig.seed)
    parser.add_argument("-o", "--output", default=None, help="Parquet path (default data/synthetic.parquet)")
    args = parser.parse_args(argv)

    cfg = PopulationConfig(
        n_participants=args.participants,
        disengaged_fraction=args.disengaged,
        seed=args.seed,
    )
    sessions = generate(cfg)
    path = args.output or store.default_path("synthetic.parquet")
    store.write_parquet(sessions, path)

    frame = store.read_parquet(path)
    disengaged_n = sum(1 for s in sessions if s.engaged is False)
    print(f"wrote {path}")
    print(f"  {store.describe(frame)}")
    print(f"  {disengaged_n} of {len(sessions)} sessions marked disengaged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
