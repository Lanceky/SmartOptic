"""Ingest de-identified screening sessions exported from VisionCheck.

**Read this before using it.** ``context.md`` assumed screening results lived in
Supabase with per-trial responses and reaction times. Reading the app shows that
is not the case today, and this module is written against what actually exists:

* Screening history is persisted **on-device in AsyncStorage** under the key
  ``@visioncheck_history`` (``VisionCheck/lib/storageService.ts``), as an array
  of ``TestRecord``. Supabase is used for authentication only — there is no
  screening table to query.
* **Visual acuity stores no per-trial data and no response times.** The
  component tracks letters in React state and persists only a final per-eye
  ``{acuity, linesRead, decimal}`` (``VisualAcuityTest.tsx``). So acuity
  sessions arrive here with a score but an empty trial stream.
* **Colour vision does store per-trial data** — ``plateResults`` carries one
  entry per plate with ``isCorrect`` — so those sessions arrive with real trials.
  Still no response times.
* **No age or date of birth is recorded anywhere**, so ``age_band`` is always None.

The consequence is stated plainly rather than worked around: the seed hypothesis
needs a response stream that the app does not currently record, which is why the
synthetic generator is the measuring instrument for Step 3 and why
``report_capability()`` below exists — it prints exactly what real data can and
cannot support, for quoting directly in the dossier.

**These gaps are treated as temporary, and none of them is baked in.** The
acuity parser already reads a per-letter ``letterResults`` log if one is
present (see :func:`_acuity_trials`), so the day VisionCheck starts recording
letters, this module picks them up with no change here and the seed hypothesis
becomes testable on real children. Ingest is written against the instrument the
app *should* be, and degrades to the one it is.

Two transports are supported because only the parsing matters. The record shape
is identical whether the JSON arrives from a device export today or from a
Supabase table later.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from smartoptic.config import ConfigError, get_settings
from smartoptic.ingest import store
from smartoptic.protocol import LINE_LOGMAR
from smartoptic.schemas import DataSource, Eye, SessionRecord, TestType, TrialRecord

STORAGE_KEY = "@visioncheck_history"
SUPABASE_VIEW = "research_sessions"


class IngestError(RuntimeError):
    """Raised when the export cannot be parsed into canonical records."""


def anonymise(value: str) -> str:
    """Stable, non-reversible identifier. Raw ids never reach the dataset."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        text = value.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(text)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    raise IngestError(f"unparseable testDate: {value!r}")


def snellen_decimal_to_logmar(decimal: float | None) -> float | None:
    """Convert the app's decimal acuity to logMAR. 1.0 -> 0.0, 0.1 -> 1.0."""
    if decimal is None or decimal <= 0:
        return None
    return -math.log10(float(decimal))


def _acuity_trials(eye_result: dict, session_id: str, eye: Eye) -> list[TrialRecord]:
    """Build a trial stream from a per-letter log, if the export carries one.

    VisionCheck does not record this today — acuity stores only a final per-eye
    score. But that is a gap in the *app*, not a fact about the science, and it
    is the single change that would let the seed hypothesis be tested on real
    children rather than simulated ones.

    So this parser is written now, against the shape the app should emit, and it
    stays dormant until the data appears. The alternative — hard-coding
    ``trials=[]`` — would mean the day VisionCheck starts logging letters,
    SmartOptic silently discards exactly the data it needs.

    The expected shape, mirroring the naming the app already uses for colour
    vision's ``plateResults``::

        "letterResults": [
          {"lineIndex": 4, "logMAR": 0.3, "letterIndex": 2,
           "letter": "K", "isCorrect": true, "responseTimeMs": 1840}
        ]

    Difficulty is taken from ``logMAR`` when present, else derived from
    ``decimal``, else from ``lineIndex`` against the known chart. A letter whose
    difficulty cannot be established is skipped rather than guessed at, because
    a trial on an unknown line is not usable by any scorer.
    """
    raw = (
        eye_result.get("letterResults")
        or eye_result.get("letterLog")
        or eye_result.get("trials")
        or []
    )
    if not isinstance(raw, list):
        return []

    trials: list[TrialRecord] = []
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            continue

        difficulty: float | None = None
        if entry.get("logMAR") is not None:
            difficulty = float(entry["logMAR"])
        elif entry.get("logmar") is not None:
            difficulty = float(entry["logmar"])
        elif entry.get("decimal") is not None:
            difficulty = snellen_decimal_to_logmar(entry.get("decimal"))
        elif entry.get("lineIndex") is not None:
            index = int(entry["lineIndex"])
            if 0 <= index < len(LINE_LOGMAR):
                difficulty = LINE_LOGMAR[index]
        if difficulty is None:
            continue

        correct = entry.get("isCorrect")
        if correct is None:
            correct = entry.get("correct")
        if correct is None:
            continue

        response_time = entry.get("responseTimeMs")
        if response_time is None:
            response_time = entry.get("responseTime")

        letter = entry.get("letter") or entry.get("optotype")

        trials.append(
            TrialRecord(
                session_id=session_id,
                trial_index=int(entry.get("letterIndex", i)),
                difficulty=difficulty,
                correct=bool(correct),
                response_time_ms=float(response_time) if response_time is not None else None,
                eye=eye,
                optotype=str(letter) if letter is not None else None,
            )
        )

    trials.sort(key=lambda t: (-t.difficulty, t.trial_index))
    return [t.model_copy(update={"trial_index": i}) for i, t in enumerate(trials)]


def _acuity_sessions(record: dict, results: dict, participant_id: str | None) -> list[SessionRecord]:
    """One session per eye, with a trial stream when the export provides one."""
    distance = (results or {}).get("distanceVision") or {}
    screened_at = _parse_timestamp(record["testDate"])
    base_id = anonymise(str(record["id"]))

    sessions: list[SessionRecord] = []
    for key, eye in (("rightEye", Eye.RIGHT), ("leftEye", Eye.LEFT)):
        eye_result = distance.get(key)
        if not eye_result:
            continue
        logmar = snellen_decimal_to_logmar(eye_result.get("decimal"))
        session_id = f"{base_id}-{eye.value}"
        trials = _acuity_trials(eye_result, session_id, eye)
        if logmar is None and not trials:
            continue
        sessions.append(
            SessionRecord(
                session_id=session_id,
                participant_id=participant_id,
                source=DataSource.VISIONCHECK,
                test_type=TestType.VISUAL_ACUITY,
                screened_at=screened_at,
                age_band=None,
                trials=trials,
                app_score_logmar=logmar,
            )
        )
    return sessions


def _color_vision_session(record: dict, results: dict, participant_id: str | None) -> SessionRecord | None:
    """Colour vision genuinely carries per-trial data, so build a real trial stream."""
    plates = (results or {}).get("plateResults") or []
    if not plates:
        return None

    screened_at = _parse_timestamp(record["testDate"])
    session_id = f"{anonymise(str(record['id']))}-color"

    trials = [
        TrialRecord(
            session_id=session_id,
            trial_index=int(plate.get("plateIndex", i)),
            # Plate number is an identifier, not a difficulty scale. Kept on the
            # difficulty axis so the schema stays uniform; never fit a
            # psychometric curve to it.
            difficulty=float(plate.get("plateNumber", i + 1)),
            correct=bool(plate.get("isCorrect", False)),
            response_time_ms=None,
            eye=Eye.BOTH,
            optotype=str(plate.get("correctAnswer")) if plate.get("correctAnswer") is not None else None,
        )
        for i, plate in enumerate(plates)
    ]

    return SessionRecord(
        session_id=session_id,
        participant_id=participant_id,
        source=DataSource.VISIONCHECK,
        test_type=TestType.COLOR_VISION,
        screened_at=screened_at,
        age_band=None,
        trials=trials,
    )


def parse_history(records: Iterable[dict], participant_label: str | None = None) -> list[SessionRecord]:
    """Convert exported ``TestRecord`` objects into canonical sessions.

    ``full-screening`` records nest their sub-test results, so they are unwrapped
    into the same per-test sessions a standalone run would produce.
    """
    participant_id = anonymise(participant_label) if participant_label else None
    sessions: list[SessionRecord] = []

    for record in records:
        if not isinstance(record, dict) or "id" not in record or "testDate" not in record:
            raise IngestError(f"record is not a VisionCheck TestRecord: {record!r}")

        test_type = record.get("testType")
        results = record.get("results") or {}

        if test_type == "visual-acuity":
            sessions.extend(_acuity_sessions(record, results, participant_id))
        elif test_type == "color-vision":
            if (session := _color_vision_session(record, results, participant_id)) is not None:
                sessions.append(session)
        elif test_type == "full-screening":
            acuity = (results.get("visualAcuity") or {}).get("results")
            colour = (results.get("colorVision") or {}).get("results")
            if acuity:
                sessions.extend(_acuity_sessions(record, acuity, participant_id))
            if colour and (session := _color_vision_session(record, colour, participant_id)) is not None:
                sessions.append(session)
        # 'astigmatism' has no trial-level or acuity output the research
        # pipeline can use, so it is skipped deliberately rather than silently.

    return sessions


def load_from_file(path: str | Path, participant_label: str | None = None) -> list[SessionRecord]:
    """Read a device export.

    Accepts either a bare ``TestRecord[]`` array or the AsyncStorage dump shape
    ``{"@visioncheck_history": [...]}``.
    """
    path = Path(path)
    if not path.exists():
        raise IngestError(
            f"{path} does not exist. Export VisionCheck history to JSON first — the app stores it "
            f"on-device under {STORAGE_KEY!r}, not in Supabase."
        )

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get(STORAGE_KEY, payload.get("history", []))
    if not isinstance(payload, list):
        raise IngestError(f"expected a list of TestRecords in {path}, got {type(payload).__name__}")

    return parse_history(payload, participant_label)


def load_from_supabase(participant_label: str | None = None) -> list[SessionRecord]:
    """Read the ``research_sessions`` view, if one has been created.

    This path does not work against VisionCheck as it stands — the app writes no
    screening data to Supabase. It exists so that adding the view later is a
    configuration change rather than a rewrite.
    """
    settings = get_settings()
    url, key = settings.require_supabase()

    from supabase import create_client

    client = create_client(url, key)
    response = client.table(SUPABASE_VIEW).select("*").execute()
    rows = response.data or []
    if not rows:
        raise IngestError(
            f"the {SUPABASE_VIEW!r} view returned no rows. VisionCheck currently persists screening "
            f"history to on-device AsyncStorage only; use --input with a device export instead."
        )
    return parse_history(rows, participant_label)


def report_capability(sessions: list[SessionRecord]) -> str:
    """State plainly what this real data can and cannot support.

    Written to be quotable in the dossier's limitations section.
    """
    acuity = [s for s in sessions if s.test_type is TestType.VISUAL_ACUITY]
    colour = [s for s in sessions if s.test_type is TestType.COLOR_VISION]
    with_trials = [s for s in sessions if s.trials]
    with_rt = [s for s in sessions if any(t.response_time_ms is not None for t in s.trials)]
    participants = {s.participant_id for s in sessions if s.participant_id}
    repeat_screening = len(sessions) > len(participants) * 2 if participants else False

    acuity_with_trials = [s for s in acuity if s.trials]
    testable = len(acuity_with_trials)

    lines = [
        f"sessions parsed:            {len(sessions)} ({len(acuity)} acuity, {len(colour)} colour vision)",
        f"sessions with trial data:   {len(with_trials)}",
        f"acuity sessions with a per-letter log: {testable} of {len(acuity)}",
        f"sessions with response times: {len(with_rt)}",
        f"age available:              no  (no age or DOB field exists in the app)",
        f"repeat screenings:          {'yes' if repeat_screening else 'not detectable from this export'}",
        "",
    ]

    if testable:
        lines += [
            f"Seed hypothesis IS testable on this export: {testable} acuity sessions carry the",
            "per-letter response stream the psychometric fit needs. Results from real children",
            "carry no ground truth, so agreement between methods is measurable but accuracy is",
            "not — only a trial with clinical refraction can settle that.",
        ]
    else:
        lines += [
            "Seed hypothesis (psychometric fit vs threshold rule) is NOT testable on this",
            "export: acuity records a final score only, with no per-letter log. Step 3",
            "therefore evaluates it on the synthetic population, whose protocol mirrors",
            "VisionCheck's exactly.",
            "",
            "This is a gap in the app, not a limit on the method. VisionCheck needs to persist",
            "one entry per letter shown, alongside the existing score:",
            '    letterResults: [{ lineIndex, logMAR, letterIndex, letter, isCorrect, responseTimeMs }]',
            "That is additive — no existing field changes — and this ingest already reads it.",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest VisionCheck screening history.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("-i", "--input", help="Path to an exported VisionCheck history JSON file")
    source.add_argument(
        "--supabase",
        action="store_true",
        help=f"Read the {SUPABASE_VIEW!r} view (requires that view to exist)",
    )
    parser.add_argument("--participant", default=None, help="Label to hash into participant_id")
    parser.add_argument("-o", "--output", default=None, help="Parquet path (default data/visioncheck.parquet)")
    args = parser.parse_args(argv)

    try:
        if args.supabase:
            sessions = load_from_supabase(args.participant)
        elif args.input:
            sessions = load_from_file(args.input, args.participant)
        else:
            parser.error("provide --input <export.json> or --supabase")
            return 2
    except (IngestError, ConfigError) as exc:
        print(f"ingest failed: {exc}")
        return 1

    if not sessions:
        print("no usable sessions found in the export")
        return 1

    path = args.output or store.default_path("visioncheck.parquet")
    store.write_parquet(sessions, path)

    frame = store.read_parquet(path)
    print(f"wrote {path}")
    print(f"  {store.describe(frame)}")
    print()
    print(report_capability(sessions))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
