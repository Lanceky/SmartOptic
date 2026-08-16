"""Canonical data contracts for SmartOptic.

These Pydantic models are the *only* structures that cross module boundaries.
Ingest writes them, agents consume and produce them, the dossier renders them.

Two design rules worth stating explicitly, because later steps depend on them:

1. **Provenance is carried in the data, not in prose.** Every ``SessionRecord``
   declares its ``source``. This is what lets the dossier honour the guardrail
   that no simulated number is ever presented as an empirical finding.
2. **Enrichment is additive.** Optional fields (``Citation.full_text``,
   ``SessionRecord.true_threshold_logmar``) may be ``None``. Downstream code
   must handle absence rather than branching on a parallel structure.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class _Base(BaseModel):
    """Shared configuration: reject unknown fields so upstream drift fails loudly."""

    model_config = ConfigDict(extra="forbid", frozen=False, use_enum_values=False)


# --------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------


class DataSource(str, Enum):
    """Where a session came from. Drives the simulated-vs-real labelling."""

    VISIONCHECK = "visioncheck"
    SYNTHETIC = "synthetic"


class TestType(str, Enum):
    VISUAL_ACUITY = "visual_acuity"
    COLOR_VISION = "color_vision"


class Eye(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    BOTH = "both"


class ScoringMethod(str, Enum):
    """The two scorers compared in Step 3."""

    THRESHOLD_RULE = "threshold_rule"
    PSYCHOMETRIC_FIT = "psychometric_fit"


class Direction(str, Enum):
    INCREASE = "increase"
    DECREASE = "decrease"
    NO_CHANGE = "no_change"


class VerdictStatus(str, Enum):
    SUPPORTED = "supported"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"


class TriageAction(str, Enum):
    EARLY = "early"
    NORMAL = "normal"
    NONE = "none"


class SourceType(str, Enum):
    """Distinguishes peer-reviewed citations from grey literature."""

    PEER_REVIEWED = "peer_reviewed"
    PREPRINT = "preprint"
    GUIDELINE = "guideline"


# --------------------------------------------------------------------------
# Screening data
# --------------------------------------------------------------------------


class TrialRecord(_Base):
    """A single stimulus presentation and the participant's response.

    ``difficulty`` is expressed in logMAR for acuity tests, where larger values
    mean larger optotypes and therefore an easier trial. Keeping one numeric
    difficulty axis is what makes a psychometric fit possible in Step 3.
    """

    session_id: str
    trial_index: int = Field(ge=0)
    difficulty: float = Field(description="logMAR for acuity; plate index for colour vision")
    correct: bool
    response_time_ms: float | None = Field(default=None, ge=0)
    eye: Eye = Eye.BOTH
    optotype: str | None = None


class SessionRecord(_Base):
    """One screening session, with its trial stream attached."""

    session_id: str = Field(description="Hashed upstream identifier; never a raw user ID")
    participant_id: str | None = Field(
        default=None,
        description="Hashed participant. Links a child's two eyes and any repeat screenings",
    )
    source: DataSource
    test_type: TestType = TestType.VISUAL_ACUITY
    screened_at: datetime
    age_band: str | None = Field(default=None, description="Banded age, e.g. '6-8'; never a birth date")
    trials: list[TrialRecord] = Field(default_factory=list)

    app_score_logmar: float | None = Field(
        default=None,
        description="The score VisionCheck's existing threshold rule produced, when available",
    )
    true_threshold_logmar: float | None = Field(
        default=None,
        description="Ground truth. Populated for synthetic sessions only — this is what Step 3 scores against",
    )
    engaged: bool | None = Field(
        default=None,
        description="Synthetic only: False marks a deliberately disengaged session",
    )

    @field_validator("session_id")
    @classmethod
    def _no_obvious_pii(cls, v: str) -> str:
        if "@" in v:
            raise ValueError("session_id looks like an email address; ingest must hash identifiers")
        return v

    @model_validator(mode="after")
    def _ground_truth_is_synthetic_only(self) -> SessionRecord:
        if self.source is DataSource.VISIONCHECK and self.true_threshold_logmar is not None:
            raise ValueError("true_threshold_logmar cannot exist for real sessions — there is no ground truth")
        return self

    @property
    def n_trials(self) -> int:
        return len(self.trials)


# --------------------------------------------------------------------------
# Literature
# --------------------------------------------------------------------------


class ScrapedDoc(_Base):
    """Clean markdown returned by Firecrawl for a single URL (Step 5a)."""

    url: str
    markdown: str
    title: str | None = None
    fetched_at: datetime = Field(default_factory=_utcnow)


class Citation(_Base):
    """A reference that actually exists.

    Citations originate from PubMed or Semantic Scholar, never from the model.
    ``full_text`` is optional Firecrawl enrichment and may legitimately be None.
    """

    title: str
    year: int | None = None
    authors: list[str] = Field(default_factory=list)
    journal: str | None = None
    pmid: str | None = None
    doi: str | None = None
    url: str | None = None
    abstract: str | None = None
    source_type: SourceType = SourceType.PEER_REVIEWED
    full_text: str | None = Field(default=None, description="Open-access body text, if enriched")
    open_access: bool = False
    pmcid_hint: str | None = Field(
        default=None,
        description="PMCID as reported by efetch; saves an id-converter round trip",
    )
    licence: str | None = Field(default=None, description="Open-access licence, e.g. 'CC BY'")
    retracted: bool = Field(
        default=False, description="Flagged by the PMC OA service; never cite silently"
    )

    @model_validator(mode="after")
    def _identifiable(self) -> Citation:
        if not any((self.pmid, self.doi, self.url)):
            raise ValueError("a citation needs at least one resolvable identifier (pmid, doi, or url)")
        return self


class ConsensusPoint(_Base):
    """One claim about the literature, tied to the papers that support it.

    Grounding is structural rather than textual on purpose. A claim that cannot
    name a retrieved PMID is not a finding, it is the model talking, and
    :mod:`smartoptic.agents.literature` drops it.
    """

    statement: str
    pmids: list[str] = Field(default_factory=list)


class LiteratureSummary(_Base):
    """Structured output of the Literature Agent."""

    question: str
    consensus: list[ConsensusPoint] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    enriched: bool = Field(default=False, description="True if any citation carries full text")
    notes: list[str] = Field(
        default_factory=list,
        description="Retrieval provenance: abstract-only mode, dropped claims, retractions",
    )

    @property
    def cited_pmids(self) -> set[str]:
        return {c.pmid for c in self.citations if c.pmid}


# --------------------------------------------------------------------------
# Research cycle
# --------------------------------------------------------------------------


class Hypothesis(_Base):
    """A specific, testable claim the Analyst can actually execute."""

    claim: str
    variable: str = Field(description="The column or derived quantity under test")
    expected_direction: Direction
    test_method: str = Field(description="How the Analyst should test it, e.g. 'compare misclassification rates'")
    rationale: str | None = None
    grounded_in: list[str] = Field(default_factory=list, description="PMIDs/DOIs supporting this hypothesis")


class MetricResult(_Base):
    """One measured number, with its uncertainty and provenance."""

    name: str
    value: float
    ci_low: float | None = None
    ci_high: float | None = None
    n: int | None = Field(default=None, ge=0)
    method: ScoringMethod | None = None


class AnalysisResult(_Base):
    """Real computed output. Every number here came from code, not a model."""

    hypothesis_claim: str
    metrics: list[MetricResult] = Field(default_factory=list)
    effect_size: float | None = None
    effect_ci_low: float | None = None
    effect_ci_high: float | None = None
    p_value: float | None = Field(default=None, ge=0, le=1)
    n_sessions: int = Field(ge=0)
    data_sources: list[DataSource] = Field(default_factory=list)
    chart_path: str | None = None
    notes: list[str] = Field(default_factory=list)
    failed_fits: int = Field(default=0, ge=0, description="Sessions where the psychometric fit did not converge")

    @property
    def contains_simulated_data(self) -> bool:
        """Drives the mandatory 'simulated' label in the dossier."""
        return DataSource.SYNTHETIC in self.data_sources


class Verdict(_Base):
    """The honest conclusion. ``INCONCLUSIVE`` is a first-class outcome."""

    status: VerdictStatus
    summary: str
    effect_statement: str | None = None
    caveats: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ResearchCycle(_Base):
    """Everything one orchestrator run produced, ready to render."""

    cycle_id: str
    started_at: datetime = Field(default_factory=_utcnow)
    completed_at: datetime | None = None
    literature: LiteratureSummary | None = None
    hypothesis: Hypothesis | None = None
    analysis: AnalysisResult | None = None
    verdict: Verdict | None = None
    errors: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Triage
# --------------------------------------------------------------------------


class TriageRecommendation(_Base):
    """A rescreening recommendation. Never a diagnosis — see guardrails."""

    session_id: str
    action: TriageAction
    reason: str = Field(description="Plain language, readable by a non-clinician")
    model_version: str
    confidence: float | None = Field(default=None, ge=0, le=1)
    created_at: datetime = Field(default_factory=_utcnow)

    @field_validator("reason")
    @classmethod
    def _not_a_diagnosis(cls, v: str) -> str:
        banned = ("diagnos", "you have", "confirmed case", "disease detected")
        lowered = v.lower()
        for term in banned:
            if term in lowered:
                raise ValueError(f"triage reason must not read as a diagnosis (matched {term!r})")
        return v


__all__ = [
    "Citation",
    "ConsensusPoint",
    "DataSource",
    "Direction",
    "Eye",
    "Hypothesis",
    "LiteratureSummary",
    "MetricResult",
    "AnalysisResult",
    "ResearchCycle",
    "ScoringMethod",
    "ScrapedDoc",
    "SessionRecord",
    "SourceType",
    "TestType",
    "TrialRecord",
    "TriageAction",
    "TriageRecommendation",
    "Verdict",
    "VerdictStatus",
]
