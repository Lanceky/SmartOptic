"""Step 1 acceptance tests: the contracts hold and configuration loads safely."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from smartoptic import schemas as s
from smartoptic.config import get_settings


def _session(**overrides):
    base = dict(
        session_id="hashed-abc123",
        source=s.DataSource.SYNTHETIC,
        screened_at=datetime(2026, 8, 16, tzinfo=timezone.utc),
    )
    base.update(overrides)
    return s.SessionRecord(**base)


def test_session_accepts_trials():
    session = _session(
        trials=[s.TrialRecord(session_id="hashed-abc123", trial_index=0, difficulty=0.3, correct=True)]
    )
    assert session.n_trials == 1


def test_ground_truth_rejected_for_real_sessions():
    """Real data has no known true acuity — the schema must refuse to pretend otherwise."""
    with pytest.raises(ValidationError):
        _session(source=s.DataSource.VISIONCHECK, true_threshold_logmar=0.2)


def test_session_id_rejects_email():
    with pytest.raises(ValidationError):
        _session(session_id="child@example.com")


def test_unknown_field_is_rejected():
    """Upstream VisionCheck drift should break loudly, not corrupt an analysis."""
    with pytest.raises(ValidationError):
        _session(unexpected_column=1)


def test_citation_requires_an_identifier():
    with pytest.raises(ValidationError):
        s.Citation(title="A paper with no way to find it")

    assert s.Citation(title="Real paper", pmid="12345678").full_text is None


def test_analysis_flags_simulated_data():
    result = s.AnalysisResult(
        hypothesis_claim="psychometric fit reduces misclassification",
        n_sessions=500,
        data_sources=[s.DataSource.SYNTHETIC],
    )
    assert result.contains_simulated_data is True


def test_triage_reason_cannot_be_a_diagnosis():
    with pytest.raises(ValidationError):
        s.TriageRecommendation(
            session_id="hashed-abc123",
            action=s.TriageAction.EARLY,
            reason="This child has a myopia diagnosis.",
            model_version="v0.1.0",
        )

    ok = s.TriageRecommendation(
        session_id="hashed-abc123",
        action=s.TriageAction.EARLY,
        reason="Responses were inconsistent at similar letter sizes, so an earlier recheck is suggested.",
        model_version="v0.1.0",
    )
    assert ok.action is s.TriageAction.EARLY


def test_settings_load_without_any_keys():
    """Missing credentials must not crash import — only the point of use."""
    settings = get_settings()
    assert isinstance(settings.firecrawl_enabled, bool)
    assert settings.firecrawl_base_url.endswith("/v2")
