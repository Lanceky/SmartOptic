"""Step 2 acceptance tests: both ingest paths produce the same canonical dataset."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from smartoptic.ingest import store, visioncheck
from smartoptic.ingest.synthetic import PopulationConfig, generate, psychometric
from smartoptic.protocol import DISTANCE_LINES, GUESS_RATE, LINE_LOGMAR, decimal_to_logmar
from smartoptic.schemas import DataSource, Eye, TestType

FIXTURE = Path(__file__).parent / "fixtures" / "visioncheck_history.json"


# --- synthetic ------------------------------------------------------------


def test_logmar_conversion_matches_snellen():
    assert decimal_to_logmar(1.0) == pytest.approx(0.0)
    assert decimal_to_logmar(0.1) == pytest.approx(1.0)
    assert decimal_to_logmar(0.5) == pytest.approx(0.301, abs=1e-3)


def test_psychometric_is_bounded_by_guess_and_lapse():
    """Chance at the impossible end, 1 - lapse at the easy end."""
    lapse = 0.03
    assert psychometric(-5.0, 0.0, 18.0, lapse) == pytest.approx(GUESS_RATE, abs=1e-3)
    assert psychometric(5.0, 0.0, 18.0, lapse) == pytest.approx(1.0 - lapse, abs=1e-3)
    # Monotonically increasing: larger letters are easier.
    assert psychometric(0.3, 0.0, 18.0, lapse) > psychometric(0.0, 0.0, 18.0, lapse)


def test_protocol_matches_the_app():
    """8 Snellen lines, 1..8 letters, largest first."""
    assert len(DISTANCE_LINES) == 8
    assert [count for _, _, count in DISTANCE_LINES] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert LINE_LOGMAR[0] == pytest.approx(1.0)
    assert LINE_LOGMAR[-1] == pytest.approx(0.0)
    assert list(LINE_LOGMAR) == sorted(LINE_LOGMAR, reverse=True)


def test_generate_is_deterministic():
    cfg = PopulationConfig(n_participants=20, seed=7)
    first, second = generate(cfg), generate(cfg)
    assert [s.session_id for s in first] == [s.session_id for s in second]
    assert [t.correct for t in first[0].trials] == [t.correct for t in second[0].trials]


def test_generate_produces_ground_truth_and_both_eyes():
    sessions = generate(PopulationConfig(n_participants=10, seed=3))
    assert len(sessions) == 20  # one per eye
    assert all(s.source is DataSource.SYNTHETIC for s in sessions)
    assert all(s.true_threshold_logmar is not None for s in sessions)
    assert all(s.app_score_logmar is not None for s in sessions)
    eyes = {t.eye for s in sessions for t in s.trials}
    assert eyes == {Eye.RIGHT, Eye.LEFT}


def test_staircase_terminates_on_two_consecutive_errors():
    """No session may contain trials after the second consecutive error."""
    for session in generate(PopulationConfig(n_participants=40, seed=11)):
        streak = 0
        for i, trial in enumerate(session.trials):
            streak = 0 if trial.correct else streak + 1
            assert streak < 2 or i == len(session.trials) - 1, "trials continued past the stop rule"


def test_disengaged_sessions_are_more_erratic():
    """The signal Step 3 depends on: higher response-time variability."""
    sessions = generate(PopulationConfig(n_participants=300, seed=5))

    def cv(session):
        times = [t.response_time_ms for t in session.trials if t.response_time_ms]
        if len(times) < 3:
            return None
        mean = sum(times) / len(times)
        sd = math.sqrt(sum((t - mean) ** 2 for t in times) / (len(times) - 1))
        return sd / mean

    engaged = [c for s in sessions if s.engaged for c in [cv(s)] if c]
    disengaged = [c for s in sessions if s.engaged is False for c in [cv(s)] if c]
    assert engaged and disengaged
    assert sum(disengaged) / len(disengaged) > sum(engaged) / len(engaged)


# --- VisionCheck ----------------------------------------------------------


def test_parses_real_export_shape():
    sessions = visioncheck.load_from_file(FIXTURE, participant_label="device-1")
    by_type = {}
    for s in sessions:
        by_type.setdefault(s.test_type, []).append(s)

    # 2 eyes from the standalone acuity test + 2 from the full screening
    assert len(by_type[TestType.VISUAL_ACUITY]) == 4
    # standalone colour vision + the one nested in the full screening
    assert len(by_type[TestType.COLOR_VISION]) == 2
    assert all(s.source is DataSource.VISIONCHECK for s in sessions)


def test_acuity_has_a_score_but_no_trials():
    """The app records only a final per-eye acuity — this must not be papered over."""
    sessions = visioncheck.load_from_file(FIXTURE)
    acuity = [s for s in sessions if s.test_type is TestType.VISUAL_ACUITY]
    assert acuity
    assert all(s.trials == [] for s in acuity)
    assert all(s.app_score_logmar is not None for s in acuity)
    right = next(s for s in acuity if s.session_id.endswith("right"))
    assert right.app_score_logmar == pytest.approx(-math.log10(0.67), abs=1e-6)


def test_color_vision_carries_real_trials():
    sessions = visioncheck.load_from_file(FIXTURE)
    colour = next(s for s in sessions if s.test_type is TestType.COLOR_VISION and len(s.trials) == 5)
    assert [t.correct for t in colour.trials] == [True, True, False, True, True]
    assert all(t.response_time_ms is None for t in colour.trials)


def test_real_sessions_never_claim_ground_truth():
    sessions = visioncheck.load_from_file(FIXTURE)
    assert all(s.true_threshold_logmar is None for s in sessions)


def test_identifiers_are_hashed():
    sessions = visioncheck.load_from_file(FIXTURE, participant_label="child-42")
    assert all("test_1755" not in s.session_id for s in sessions)
    assert all(s.participant_id != "child-42" for s in sessions)


def test_astigmatism_is_skipped():
    sessions = visioncheck.load_from_file(FIXTURE)
    assert all(s.test_type in {TestType.VISUAL_ACUITY, TestType.COLOR_VISION} for s in sessions)


def test_missing_export_gives_an_actionable_error():
    with pytest.raises(visioncheck.IngestError, match="AsyncStorage|does not exist"):
        visioncheck.load_from_file("/nonexistent/history.json")


def test_capability_report_states_the_limitation():
    sessions = visioncheck.load_from_file(FIXTURE)
    report = visioncheck.report_capability(sessions)
    assert "NOT testable" in report
    assert "no age or DOB field" in report
    # A limitation is only useful if it names its own fix.
    assert "letterResults" in report and "additive" in report


def test_capability_report_flips_once_a_letter_log_exists():
    """The report must describe the export in hand, not a remembered limitation."""
    record = {
        "id": "rich-1",
        "testDate": "2026-08-16T10:00:00Z",
        "testType": "visual-acuity",
        "results": {
            "distanceVision": {
                "rightEye": {
                    "acuity": "6/12",
                    "decimal": 0.5,
                    "letterResults": [
                        {"lineIndex": 0, "letterIndex": 0, "letter": "C", "isCorrect": True},
                        {"lineIndex": 1, "letterIndex": 0, "letter": "K", "isCorrect": True},
                    ],
                }
            }
        },
    }
    report = visioncheck.report_capability(visioncheck.parse_history([record]))
    assert "IS testable" in report
    assert "NOT testable" not in report


# --- forward compatibility: the letter log VisionCheck does not yet write ---


RICH_ACUITY = {
    "id": "future-1",
    "testDate": "2026-08-16T10:00:00Z",
    "testType": "visual-acuity",
    "results": {
        "distanceVision": {
            "rightEye": {
                "acuity": "6/12",
                "decimal": 0.5,
                "letterResults": [
                    {"lineIndex": 0, "logMAR": 1.0, "letterIndex": 0, "letter": "C",
                     "isCorrect": True, "responseTimeMs": 1200},
                    {"lineIndex": 1, "logMAR": 0.77, "letterIndex": 0, "letter": "K",
                     "isCorrect": True, "responseTimeMs": 1500},
                    {"lineIndex": 1, "logMAR": 0.77, "letterIndex": 1, "letter": "D",
                     "isCorrect": False, "responseTimeMs": 3100},
                ],
            }
        }
    },
}


def test_a_letter_log_is_parsed_into_real_trials():
    """VisionCheck does not write this yet; ingest must not have to change when it does."""
    sessions = visioncheck.parse_history([RICH_ACUITY])
    assert len(sessions) == 1
    session = sessions[0]
    assert session.test_type is TestType.VISUAL_ACUITY
    assert len(session.trials) == 3
    assert session.app_score_logmar is not None
    assert [t.correct for t in session.trials] == [True, True, False]
    assert session.trials[0].response_time_ms == 1200
    assert session.trials[0].optotype == "C"
    assert all(t.eye is Eye.RIGHT for t in session.trials)


def test_letter_trials_are_ordered_easiest_first():
    """Scoring replays the stream in presentation order, so ordering is load-bearing."""
    scrambled = json.loads(json.dumps(RICH_ACUITY))
    letters = scrambled["results"]["distanceVision"]["rightEye"]["letterResults"]
    letters.reverse()
    trials = visioncheck.parse_history([scrambled])[0].trials
    assert [t.trial_index for t in trials] == [0, 1, 2]
    assert trials[0].difficulty > trials[-1].difficulty


def test_difficulty_can_be_recovered_from_decimal_or_line_index():
    """Three plausible encodings, one canonical logMAR axis."""
    variants = {
        "logMAR": {"logMAR": 0.3, "isCorrect": True},
        "decimal": {"decimal": 0.5, "isCorrect": True},
        "lineIndex": {"lineIndex": 4, "isCorrect": True},
    }
    for name, entry in variants.items():
        record = json.loads(json.dumps(RICH_ACUITY))
        record["results"]["distanceVision"]["rightEye"]["letterResults"] = [entry]
        trials = visioncheck.parse_history([record])[0].trials
        assert len(trials) == 1, name
        assert trials[0].difficulty == pytest.approx(0.30, abs=0.01), name


def test_a_letter_of_unknown_difficulty_is_skipped_not_guessed():
    record = json.loads(json.dumps(RICH_ACUITY))
    record["results"]["distanceVision"]["rightEye"]["letterResults"] = [
        {"letter": "C", "isCorrect": True},
        {"logMAR": 0.3, "isCorrect": True},
    ]
    assert len(visioncheck.parse_history([record])[0].trials) == 1


def test_a_letter_log_makes_real_sessions_scoreable():
    """The point of the whole exercise: real data flows into the Step 3 scorer."""
    from smartoptic.analysis.scoring import psychometric_fit, threshold_rule

    record = json.loads(json.dumps(RICH_ACUITY))
    letters = []
    for line_index in range(6):
        for letter_index in range(line_index + 1):
            letters.append(
                {
                    "lineIndex": line_index,
                    "letterIndex": letter_index,
                    "letter": "C",
                    "isCorrect": line_index < 4,
                }
            )
    record["results"]["distanceVision"]["rightEye"]["letterResults"] = letters

    session = visioncheck.parse_history([record])[0]
    assert threshold_rule(session).threshold_logmar is not None
    fit = psychometric_fit(session)
    assert fit.succeeded or fit.reason  # either an estimate, or a stated reason


def test_todays_export_still_yields_no_acuity_trials():
    """Forward compatibility must not invent data that is not there."""
    sessions = visioncheck.load_from_file(FIXTURE)
    acuity = [s for s in sessions if s.test_type is TestType.VISUAL_ACUITY]
    assert acuity
    assert all(not s.trials for s in acuity)


# --- shared store ---------------------------------------------------------


def test_both_sources_round_trip_through_one_schema(tmp_path):
    """The acceptance criterion: identical columns regardless of origin."""
    synthetic_path = tmp_path / "synthetic.parquet"
    real_path = tmp_path / "visioncheck.parquet"

    store.write_parquet(generate(PopulationConfig(n_participants=5, seed=1)), synthetic_path)
    store.write_parquet(visioncheck.load_from_file(FIXTURE), real_path)

    synthetic = store.read_parquet(synthetic_path)
    real = store.read_parquet(real_path)

    assert list(synthetic.columns) == list(real.columns) == store.COLUMNS
    assert synthetic.dtypes.to_dict() == real.dtypes.to_dict()


def test_write_is_idempotent(tmp_path):
    path = tmp_path / "out.parquet"
    sessions = generate(PopulationConfig(n_participants=5, seed=1))
    store.write_parquet(sessions, path)
    first = store.read_parquet(path)
    store.write_parquet(sessions, path)
    second = store.read_parquet(path)
    assert first.equals(second)


def test_duplicate_sessions_collapse(tmp_path):
    path = tmp_path / "out.parquet"
    sessions = generate(PopulationConfig(n_participants=5, seed=1))
    store.write_parquet(sessions + sessions, path)
    frame = store.read_parquet(path)
    assert frame["session_id"].nunique() == len(sessions)


def test_sessions_survive_a_round_trip(tmp_path):
    path = tmp_path / "out.parquet"
    original = generate(PopulationConfig(n_participants=5, seed=1))
    store.write_parquet(original, path)
    restored = store.from_dataframe(store.read_parquet(path))
    assert len(restored) == len(original)
    by_id = {s.session_id: s for s in restored}
    for session in original:
        rebuilt = by_id[session.session_id]
        assert rebuilt.n_trials == session.n_trials
        assert rebuilt.true_threshold_logmar == pytest.approx(session.true_threshold_logmar)


def test_refuses_to_write_nothing(tmp_path):
    with pytest.raises(store.EmptyDatasetError):
        store.write_parquet([], tmp_path / "empty.parquet")
