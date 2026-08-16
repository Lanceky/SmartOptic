"""Hypothesis Agent: turn literature gaps into one claim the Analyst can execute.

The failure mode this module exists to prevent is the plausible-but-unrunnable
hypothesis. A model reading the myopia literature will happily propose that
reaction time predicts misclassification, or that older children are screened
more accurately — both excellent questions, and both untestable here, because
VisionCheck records neither response times nor age. A pipeline that accepted
them would either crash in the Analyst or, far worse, quietly produce a number
about something it never measured.

So executability is checked against two things known at runtime rather than
assumed:

* :data:`CAPABILITIES` — what the Analyst can actually compute, declared in code
  next to the code that does it;
* :func:`profile_data` — which fields the loaded sessions actually populate.

A proposal that fails :func:`check_executable` goes back to the model once, with
the specific reasons. If it fails again the agent falls back to the seed
hypothesis from ``context.md`` §5 and *says* it fell back. A labelled fallback is
honest; a silently substituted one is not.

The profile is measured from the data rather than hardcoded on purpose. The day
VisionCheck logs per-letter responses, ``trials`` becomes populated and a whole
class of hypotheses becomes testable with no change here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from pydantic import BaseModel, Field

from smartoptic.config import Settings, get_settings
from smartoptic.llm.client import LLMClient, LLMError
from smartoptic.schemas import (
    DataSource,
    Direction,
    Hypothesis,
    LiteratureSummary,
    SessionRecord,
)


class TestMethod(str, Enum):
    """The tests the Analyst can actually run today.

    Adding a member here is a promise that :mod:`smartoptic.agents.analyst` can
    execute it. Keep the two in step.
    """

    MISCLASSIFICATION_COMPARISON = "misclassification_comparison"


@dataclass(frozen=True)
class Capability:
    """One executable test, and what it needs in order to run."""

    method: TestMethod
    description: str
    outcomes: tuple[str, ...]
    strata: tuple[str, ...]
    requires: tuple[str, ...]


CAPABILITIES: dict[TestMethod, Capability] = {
    TestMethod.MISCLASSIFICATION_COMPARISON: Capability(
        method=TestMethod.MISCLASSIFICATION_COMPARISON,
        description=(
            "Score every session with both the app's threshold rule and a "
            "maximum-likelihood psychometric fit, then compare how often each is "
            "wrong about the referral decision. Deferrals are never counted as "
            "correct. Stratified by engagement."
        ),
        outcomes=(
            "confident_error_rate",
            "over_referral_rate",
            "under_referral_rate",
            "deferral_rate",
        ),
        strata=("all", "engaged", "disengaged"),
        requires=("true_threshold_logmar", "trials"),
    ),
}

SEED_CLAIM = (
    "Modelling the full response stream with a psychometric function reduces "
    "referral misclassification versus the app's threshold-based scoring, and the "
    "gap widens on disengaged sessions."
)

SEED_HYPOTHESIS = Hypothesis(
    claim=SEED_CLAIM,
    variable="confident_error_rate",
    expected_direction=Direction.DECREASE,
    test_method=TestMethod.MISCLASSIFICATION_COMPARISON.value,
    rationale=(
        "Seed hypothesis from context.md §5, used when the model could not "
        "produce an executable proposal."
    ),
)

SYSTEM = (
    "You are a vision-science researcher proposing ONE testable hypothesis. You "
    "may only propose something the described analysis pipeline can actually "
    "execute on the described data. Proposing a variable that is not in the "
    "available list is a failure, not a creative choice. Prefer a narrow claim "
    "that can be measured over a broad one that cannot."
)


@dataclass
class DataProfile:
    """What the loaded sessions actually contain. Measured, not assumed."""

    n_sessions: int = 0
    sources: set[DataSource] = field(default_factory=set)
    populated: set[str] = field(default_factory=set)
    strata: dict[str, int] = field(default_factory=dict)
    n_with_trials: int = 0
    median_trials: float = 0.0

    @property
    def available_variables(self) -> set[str]:
        """Outcomes some capability can compute given what the data actually has."""
        out: set[str] = set()
        for cap in CAPABILITIES.values():
            if all(req in self.populated for req in cap.requires):
                out.update(cap.outcomes)
        return out

    def describe(self) -> str:
        """The data description handed to the model. Only true statements."""
        missing = sorted({"response_time_ms", "age_band", "participant_id"} - self.populated)
        lines = [
            f"sessions loaded: {self.n_sessions}",
            f"data sources: {', '.join(sorted(s.value for s in self.sources)) or 'none'}",
            f"sessions carrying a per-trial stream: {self.n_with_trials} "
            f"(median {self.median_trials:g} trials)",
            "strata available: "
            + (", ".join(f"{k} (n={v})" for k, v in sorted(self.strata.items())) or "none"),
            "variables you may use: "
            + (", ".join(sorted(self.available_variables)) or "none"),
        ]
        if missing:
            lines.append(
                "fields NOT recorded by this instrument, so nothing about them is "
                f"testable: {', '.join(missing)}"
            )
        return "\n".join(lines)


def profile_data(sessions: Sequence[SessionRecord]) -> DataProfile:
    """Inspect the sessions and report what is genuinely there."""
    profile = DataProfile(n_sessions=len(sessions))
    if not sessions:
        return profile

    trial_counts: list[int] = []
    for session in sessions:
        profile.sources.add(session.source)
        if session.true_threshold_logmar is not None:
            profile.populated.add("true_threshold_logmar")
        if session.app_score_logmar is not None:
            profile.populated.add("app_score_logmar")
        if session.age_band:
            profile.populated.add("age_band")
        if session.participant_id:
            profile.populated.add("participant_id")
        if session.trials:
            profile.populated.add("trials")
            profile.n_with_trials += 1
            trial_counts.append(len(session.trials))
            if any(t.response_time_ms is not None for t in session.trials):
                profile.populated.add("response_time_ms")
        if session.engaged is not None:
            profile.populated.add("engaged")
            key = "engaged" if session.engaged else "disengaged"
            profile.strata[key] = profile.strata.get(key, 0) + 1

    profile.strata["all"] = len(sessions)
    if trial_counts:
        trial_counts.sort()
        mid = len(trial_counts) // 2
        profile.median_trials = float(
            trial_counts[mid]
            if len(trial_counts) % 2
            else (trial_counts[mid - 1] + trial_counts[mid]) / 2
        )
    return profile


class _Proposal(BaseModel):
    """What the model may return."""

    model_config = {"extra": "forbid"}

    claim: str
    variable: str
    expected_direction: Direction
    test_method: str
    rationale: str = ""
    grounded_in: list[str] = Field(default_factory=list)


def check_executable(proposal: _Proposal, profile: DataProfile) -> list[str]:
    """Return the reasons this proposal cannot be run. Empty means it can be.

    Every reason names the specific thing that is missing, because these strings
    go back to the model as its one chance to correct itself.
    """
    try:
        method = TestMethod(proposal.test_method)
    except ValueError:
        runnable = ", ".join(m.value for m in TestMethod)
        return [
            f"test_method {proposal.test_method!r} is not implemented; choose one of: {runnable}"
        ]

    capability = CAPABILITIES[method]
    problems: list[str] = []

    missing = [req for req in capability.requires if req not in profile.populated]
    if missing:
        problems.append(
            f"{method.value} needs {', '.join(missing)}, which no loaded session populates"
        )

    if proposal.variable not in capability.outcomes:
        problems.append(
            f"variable {proposal.variable!r} is not something {method.value} measures; "
            f"choose one of: {', '.join(capability.outcomes)}"
        )
    elif proposal.variable not in profile.available_variables:
        problems.append(f"variable {proposal.variable!r} cannot be computed from the loaded data")

    if profile.n_sessions == 0:
        problems.append("no sessions are loaded, so nothing can be tested")

    return problems


def _verify_grounding(
    pmids: list[str], literature: LiteratureSummary | None
) -> tuple[list[str], list[str]]:
    """Same rule as Step 5: a PMID that was never retrieved is not a citation."""
    if literature is None:
        return [], (["hypothesis grounding dropped: no literature was retrieved"] if pmids else [])

    known = literature.cited_pmids
    kept = [p for p in pmids if p in known]
    invented = sorted(set(pmids) - known)
    notes: list[str] = []
    if invented:
        notes.append(
            f"dropped {len(invented)} unretrieved PMID(s) from hypothesis grounding: "
            f"{', '.join(invented)}"
        )
    return kept, notes


@dataclass
class HypothesisAgent:
    """Proposes one hypothesis, and refuses to pass on an unrunnable one."""

    settings: Settings = field(default_factory=get_settings)
    llm: LLMClient | None = None

    def _prompt(
        self,
        profile: DataProfile,
        literature: LiteratureSummary | None,
        problems: list[str] | None = None,
    ) -> str:
        caps = "\n".join(
            f"- {c.method.value}: {c.description}\n"
            f"  measurable outcomes: {', '.join(c.outcomes)}\n"
            f"  strata: {', '.join(c.strata)}"
            for c in CAPABILITIES.values()
        )

        parts = [
            "Propose ONE hypothesis this pipeline can execute.\n",
            f"ANALYSES AVAILABLE\n{caps}\n",
            f"DATA ACTUALLY LOADED\n{profile.describe()}\n",
        ]

        if literature and literature.consensus:
            found = "\n".join(
                f"- {p.statement} [PMID {', '.join(p.pmids)}]" for p in literature.consensus
            )
            parts.append(f"WHAT THE LITERATURE ESTABLISHES\n{found}\n")
        if literature and literature.gaps:
            parts.append(
                "GAPS THE LITERATURE LEAVES\n" + "\n".join(f"- {g}" for g in literature.gaps) + "\n"
            )
        if literature:
            valid = ", ".join(sorted(literature.cited_pmids)) or "none"
            parts.append(f"In grounded_in, list only PMIDs from this set, or leave it empty: {valid}\n")

        if problems:
            parts.append(
                "YOUR PREVIOUS PROPOSAL COULD NOT BE RUN. Fix these and try again:\n"
                + "\n".join(f"- {p}" for p in problems)
                + "\n"
            )

        parts.append(
            "Set test_method to one of the analysis names above, and variable to one "
            "of its measurable outcomes."
        )
        return "\n".join(parts)

    def propose(
        self,
        sessions: Sequence[SessionRecord],
        literature: LiteratureSummary | None = None,
        *,
        cycle_id: str | None = None,
    ) -> tuple[Hypothesis, list[str]]:
        """Return one executable hypothesis and notes on how it was reached."""
        notes: list[str] = []
        profile = profile_data(sessions)

        if profile.n_sessions == 0:
            raise ValueError("cannot propose a hypothesis with no sessions loaded")

        llm = self.llm or LLMClient(self.settings, cycle_id=cycle_id)
        problems: list[str] | None = None

        for attempt in (1, 2):
            try:
                proposal = llm.complete(
                    self._prompt(profile, literature, problems),
                    _Proposal,
                    system=SYSTEM,
                    label=f"hypothesis-{attempt}",
                    max_tokens=700,
                )
            except LLMError as exc:
                notes.append(
                    f"model unavailable ({exc.__class__.__name__}: {exc}); using seed hypothesis"
                )
                return SEED_HYPOTHESIS, notes

            problems = check_executable(proposal, profile)
            if not problems:
                grounded, drop_notes = _verify_grounding(proposal.grounded_in, literature)
                notes += drop_notes
                if attempt == 2:
                    notes.append("first proposal was not executable; the model corrected it on retry")
                return (
                    Hypothesis(
                        claim=proposal.claim,
                        variable=proposal.variable,
                        expected_direction=proposal.expected_direction,
                        test_method=proposal.test_method,
                        rationale=proposal.rationale or None,
                        grounded_in=grounded,
                    ),
                    notes,
                )

            notes.append(f"proposal {attempt} rejected as untestable: {'; '.join(problems)}")

        notes.append("model could not produce an executable hypothesis; using the seed hypothesis")
        return SEED_HYPOTHESIS, notes

    def close(self) -> None:
        if self.llm is not None:
            self.llm.close()


def main(argv: list[str] | None = None) -> int:
    """CLI: propose a hypothesis against simulated data and show the check."""
    import argparse

    from smartoptic.ingest.synthetic import PopulationConfig, generate

    parser = argparse.ArgumentParser(description="Propose one testable hypothesis")
    parser.add_argument("-n", "--participants", type=int, default=60)
    parser.add_argument("--profile-only", action="store_true", help="show the data profile and stop")
    args = parser.parse_args(argv)

    sessions = generate(PopulationConfig(n_participants=args.participants))
    profile = profile_data(sessions)
    print("DATA PROFILE")
    print(profile.describe())

    if args.profile_only:
        return 0

    hypothesis, notes = HypothesisAgent().propose(sessions)
    print("\nHYPOTHESIS")
    print(f"  claim    : {hypothesis.claim}")
    print(f"  variable : {hypothesis.variable}")
    print(f"  direction: {hypothesis.expected_direction.value}")
    print(f"  method   : {hypothesis.test_method}")
    print(f"  grounded : {', '.join(hypothesis.grounded_in) or 'none'}")
    for note in notes:
        print(f"  note     : {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CAPABILITIES",
    "Capability",
    "DataProfile",
    "HypothesisAgent",
    "SEED_HYPOTHESIS",
    "TestMethod",
    "check_executable",
    "profile_data",
]
