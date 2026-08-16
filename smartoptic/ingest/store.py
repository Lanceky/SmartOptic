"""Canonical storage: the one place trial data is written and read.

Everything downstream — the Analyst, the Triage Agent, the Streamlit console —
loads data through this module, so nothing else needs to know whether a session
came from VisionCheck or the synthetic generator.

The on-disk format is a single trial-level (long) Parquet table. Session-level
attributes are denormalised onto every trial row: it costs a little space and
saves every consumer a join.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from smartoptic.config import get_settings
from smartoptic.schemas import DataSource, Eye, SessionRecord, TestType, TrialRecord

SESSION_COLUMNS = [
    "session_id",
    "participant_id",
    "source",
    "test_type",
    "screened_at",
    "age_band",
    "app_score_logmar",
    "true_threshold_logmar",
    "engaged",
]

TRIAL_COLUMNS = [
    "trial_index",
    "difficulty",
    "correct",
    "response_time_ms",
    "eye",
    "optotype",
]

COLUMNS = SESSION_COLUMNS + TRIAL_COLUMNS


class EmptyDatasetError(ValueError):
    """Raised when a write would produce a file with no trials in it."""


def to_dataframe(sessions: Iterable[SessionRecord]) -> pd.DataFrame:
    """Flatten sessions into the canonical trial-level frame.

    Sessions with no trials still appear, as a single row with null trial fields.
    That matters for real VisionCheck acuity data, which carries a final score
    but no response stream — dropping those rows would hide the limitation.
    """
    rows: list[dict] = []
    for session in sessions:
        base = {
            "session_id": session.session_id,
            "participant_id": session.participant_id,
            "source": session.source.value,
            "test_type": session.test_type.value,
            "screened_at": session.screened_at,
            "age_band": session.age_band,
            "app_score_logmar": session.app_score_logmar,
            "true_threshold_logmar": session.true_threshold_logmar,
            "engaged": session.engaged,
        }
        if not session.trials:
            rows.append({**base, **{c: None for c in TRIAL_COLUMNS}})
            continue
        for trial in session.trials:
            rows.append(
                {
                    **base,
                    "trial_index": trial.trial_index,
                    "difficulty": trial.difficulty,
                    "correct": trial.correct,
                    "response_time_ms": trial.response_time_ms,
                    "eye": trial.eye.value,
                    "optotype": trial.optotype,
                }
            )

    frame = pd.DataFrame(rows, columns=COLUMNS)
    return _coerce_dtypes(frame)


def _coerce_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    """Stable dtypes so Parquet round-trips identically regardless of source."""
    if frame.empty:
        return frame
    frame = frame.copy()
    frame["screened_at"] = pd.to_datetime(frame["screened_at"], utc=True)
    for col in ("difficulty", "response_time_ms", "app_score_logmar", "true_threshold_logmar"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["trial_index"] = pd.to_numeric(frame["trial_index"], errors="coerce").astype("Int64")
    for col in ("correct", "engaged"):
        frame[col] = frame[col].astype("boolean")
    for col in ("session_id", "participant_id", "source", "test_type", "age_band", "eye", "optotype"):
        frame[col] = frame[col].astype("string")
    return frame


def from_dataframe(frame: pd.DataFrame) -> list[SessionRecord]:
    """Rebuild validated SessionRecords from the canonical frame."""
    sessions: list[SessionRecord] = []
    for session_id, group in frame.groupby("session_id", sort=False):
        head = group.iloc[0]
        trials = [
            TrialRecord(
                session_id=str(session_id),
                trial_index=int(row.trial_index),
                difficulty=float(row.difficulty),
                correct=bool(row.correct),
                response_time_ms=None if pd.isna(row.response_time_ms) else float(row.response_time_ms),
                eye=Eye(row.eye),
                optotype=None if pd.isna(row.optotype) else str(row.optotype),
            )
            for row in group.itertuples()
            if not pd.isna(row.trial_index)
        ]
        sessions.append(
            SessionRecord(
                session_id=str(session_id),
                participant_id=None if pd.isna(head.participant_id) else str(head.participant_id),
                source=DataSource(head.source),
                test_type=TestType(head.test_type),
                screened_at=head.screened_at.to_pydatetime(),
                age_band=None if pd.isna(head.age_band) else str(head.age_band),
                app_score_logmar=None if pd.isna(head.app_score_logmar) else float(head.app_score_logmar),
                true_threshold_logmar=(
                    None if pd.isna(head.true_threshold_logmar) else float(head.true_threshold_logmar)
                ),
                engaged=None if pd.isna(head.engaged) else bool(head.engaged),
                trials=trials,
            )
        )
    return sessions


def write_parquet(sessions: Sequence[SessionRecord], path: str | Path) -> Path:
    """Write sessions to Parquet, replacing any existing file.

    Idempotent by construction: the same input always produces the same file,
    and duplicate session_ids are collapsed (last one wins) so re-running an
    ingest never silently doubles the dataset.
    """
    if not sessions:
        raise EmptyDatasetError("refusing to write an empty dataset — check the ingest source")

    deduped: dict[str, SessionRecord] = {s.session_id: s for s in sessions}
    frame = to_dataframe(deduped.values()).sort_values(["session_id", "trial_index"], kind="stable")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def read_parquet(path: str | Path) -> pd.DataFrame:
    """Load the canonical frame. Downstream code should start here."""
    frame = pd.read_parquet(path)
    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is not a canonical SmartOptic dataset; missing columns: {sorted(missing)}")
    return _coerce_dtypes(frame[COLUMNS])


def default_path(name: str) -> Path:
    settings = get_settings()
    settings.ensure_dirs()
    return settings.data_dir / name


def describe(frame: pd.DataFrame) -> str:
    """One-line summary used by the ingest CLIs and the Streamlit console."""
    if frame.empty:
        return "empty dataset"
    n_sessions = frame["session_id"].nunique()
    n_trials = int(frame["trial_index"].notna().sum())
    sources = ", ".join(sorted(frame["source"].dropna().unique()))
    has_rt = int(frame["response_time_ms"].notna().sum())
    return (
        f"{n_sessions} sessions, {n_trials} trials, source={sources}, "
        f"{has_rt} trials with response times"
    )


__all__ = [
    "COLUMNS",
    "EmptyDatasetError",
    "default_path",
    "describe",
    "from_dataframe",
    "read_parquet",
    "to_dataframe",
    "write_parquet",
]
