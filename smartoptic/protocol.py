"""The VisionCheck acuity protocol, stated once.

These constants describe the *real screening instrument*: the chart it shows, how
many letters sit on each line, how many answer choices a child is offered, and
where the staircase stops. They are facts about the world, not about any one
module.

They live here because three very different consumers need them and none should
own them:

* :mod:`smartoptic.ingest.synthetic` reproduces the protocol to simulate children
* :mod:`smartoptic.analysis.scoring` scores real trial streams against it
* :mod:`smartoptic.ingest.visioncheck` maps an app export onto it

Until now the scorer imported these from the simulator, which quietly implied
that scoring only ever happens on simulated data. That is the opposite of the
intent: the scorer must run unchanged the day real per-letter data arrives.
"""

from __future__ import annotations

import math

GUESS_RATE = 0.25
"""Four answer choices per letter, matching the app's ``generateSloanChoices()``.

This is the lower asymptote of the psychometric function. It is fixed, not
fitted — a child who taps at random is right a quarter of the time, and letting
the optimiser discover that wastes a parameter on a known constant.
"""

SLOAN_LETTERS: tuple[str, ...] = ("C", "D", "E", "F", "H", "K", "N", "O", "P", "R", "S", "V", "Z")
"""The Sloan set the app draws optotypes from."""

TEST_DISTANCE_M = 3.0
"""The app instructs the child to stand three metres from the screen."""

DISTANCE_LINES: tuple[tuple[str, float, int], ...] = (
    ("6/60", 0.10, 1),
    ("6/36", 0.17, 2),
    ("6/24", 0.25, 3),
    ("6/18", 0.33, 4),
    ("6/12", 0.50, 5),
    ("6/9", 0.67, 6),
    ("6/7.5", 0.80, 7),
    ("6/6", 1.00, 8),
)
"""(Snellen label, decimal acuity, letters on the line) — from ``DISTANCE_TEST_LINE_DEFS``.

Ordered easiest first. Line *N* carries *N* letters, which matters: an error on a
line's final letter ends the test, so deeper lines are progressively easier to
fail out of.
"""

CONSECUTIVE_ERRORS_TO_STOP = 2
"""The staircase ends after two errors in a row, and reports the previous line."""


def decimal_to_logmar(decimal: float) -> float:
    """6/6 (decimal 1.0) is logMAR 0.0; 6/60 (decimal 0.1) is logMAR 1.0."""
    return -math.log10(decimal)


def logmar_to_decimal(logmar: float) -> float:
    return 10.0 ** (-logmar)


LINE_LOGMAR: tuple[float, ...] = tuple(decimal_to_logmar(d) for _, d, _ in DISTANCE_LINES)
"""Difficulty of each line in logMAR, easiest (1.0) first. Larger means easier."""

LINE_LABELS: tuple[str, ...] = tuple(label for label, _, _ in DISTANCE_LINES)

LETTERS_PER_LINE: tuple[int, ...] = tuple(count for _, _, count in DISTANCE_LINES)


def line_index_for_logmar(logmar: float) -> int:
    """Index of the chart line nearest a logMAR value."""
    return min(range(len(LINE_LOGMAR)), key=lambda i: abs(LINE_LOGMAR[i] - logmar))


def snellen_label(logmar: float) -> str:
    """The Snellen line a logMAR value would be reported as, e.g. '6/12'."""
    return LINE_LABELS[line_index_for_logmar(logmar)]


__all__ = [
    "CONSECUTIVE_ERRORS_TO_STOP",
    "DISTANCE_LINES",
    "GUESS_RATE",
    "LETTERS_PER_LINE",
    "LINE_LABELS",
    "LINE_LOGMAR",
    "SLOAN_LETTERS",
    "TEST_DISTANCE_M",
    "decimal_to_logmar",
    "line_index_for_logmar",
    "logmar_to_decimal",
    "snellen_label",
]
