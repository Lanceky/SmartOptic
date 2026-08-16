"""Tests for dossier rendering.

The dossier is the artifact a reader judges, so the properties tested here are
about what the document is *incapable* of hiding: simulated data, a missing
result, an ungrounded hypothesis, or an error that occurred during the cycle.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from smartoptic.dossier import (
    DEFAULT_TITLE,
    effect_headline,
    render,
    result_rows,
    write,
)
from smartoptic.schemas import (
    AnalysisResult,
    Citation,
    ConsensusPoint,
    DataSource,
    Direction,
    Hypothesis,
    LiteratureSummary,
    MetricResult,
    ResearchCycle,
    Verdict,
    VerdictStatus,
)


def make_metrics(deferral: bool = True) -> list[MetricResult]:
    metrics = [
        MetricResult(name="overall_confident_error_rate_threshold_rule", value=0.342, n=120),
        MetricResult(name="overall_confident_error_rate_psychometric_fit", value=0.017, n=120),
        MetricResult(name="engaged_confident_error_rate_threshold_rule", value=0.181, n=94),
        MetricResult(name="engaged_confident_error_rate_psychometric_fit", value=0.0, n=94),
    ]
    if deferral:
        metrics.append(
            MetricResult(name="overall_deferral_rate_psychometric_fit", value=0.45, n=120)
        )
    return metrics


def make_analysis(**kwargs) -> AnalysisResult:
    defaults = dict(
        hypothesis_claim="Psychometric fitting reduces confident misclassification.",
        metrics=make_metrics(),
        effect_size=32.5,
        effect_ci_low=24.2,
        effect_ci_high=40.8,
        n_sessions=120,
        data_sources=[DataSource.SYNTHETIC],
        failed_fits=31,
        notes=["31 of 120 fits did not converge"],
    )
    defaults.update(kwargs)
    return AnalysisResult(**defaults)


def make_cycle(**kwargs) -> ResearchCycle:
    defaults = dict(
        cycle_id="20260816T000000Z-test01",
        started_at=datetime(2026, 8, 16, tzinfo=timezone.utc),
        completed_at=datetime(2026, 8, 16, 0, 1, tzinfo=timezone.utc),
        hypothesis=Hypothesis(
            claim="Psychometric fitting reduces confident misclassification.",
            variable="confident_error_rate",
            expected_direction=Direction.DECREASE,
            test_method="misclassification_comparison",
            rationale="Seed hypothesis.",
        ),
        analysis=make_analysis(),
        verdict=Verdict(
            status=VerdictStatus.SUPPORTED,
            summary="The fit removed 32.5 pp of confident misclassification.",
            effect_statement="+32.5 pp across 120 eyes",
            caveats=["45% of sessions were deferred"],
            limitations=["These numbers come from simulated children."],
        ),
    )
    defaults.update(kwargs)
    return ResearchCycle(**defaults)


def make_literature() -> LiteratureSummary:
    return LiteratureSummary(
        question="myopia screening misclassification",
        consensus=[ConsensusPoint(statement="Screening accuracy varies by age.", pmids=["12345678"])],
        gaps=["No study reports per-session engagement."],
        citations=[
            Citation(
                title="Visual acuity screening in children",
                year=2021,
                authors=["Smith J", "Doe A"],
                journal="Ophthalmology",
                pmid="12345678",
                open_access=True,
            )
        ],
        notes=["abstract-only mode: FIRECRAWL_API_KEY not set"],
    )


# --------------------------------------------------------------------------
# The simulated-data label
# --------------------------------------------------------------------------


def test_simulated_data_is_labelled_above_the_first_result():
    text = render(make_cycle())
    assert "These results come from simulated data" in text
    assert text.index("simulated data") < text.index("32.5 percentage points")


def test_real_data_carries_no_simulation_banner():
    cycle = make_cycle(analysis=make_analysis(data_sources=[DataSource.VISIONCHECK]))
    assert "These results come from simulated data" not in render(cycle)


def test_mixed_sources_still_trigger_the_banner():
    cycle = make_cycle(
        analysis=make_analysis(data_sources=[DataSource.VISIONCHECK, DataSource.SYNTHETIC])
    )
    assert "These results come from simulated data" in render(cycle)


# --------------------------------------------------------------------------
# A missing result must not render as a complete report
# --------------------------------------------------------------------------


def test_a_cycle_with_no_analysis_says_no_results_were_produced():
    text = render(make_cycle(analysis=None, verdict=None))
    assert "no results" in text.lower()
    assert "32.5" not in text


def test_a_cycle_with_no_hypothesis_renders():
    text = render(make_cycle(hypothesis=None))
    assert "no hypothesis" in text.lower()


def test_a_cycle_with_no_verdict_says_so():
    text = render(make_cycle(verdict=None))
    assert "no verdict" in text.lower()


def test_an_empty_cycle_renders_without_raising():
    text = render(ResearchCycle(cycle_id="empty-01"))
    assert "empty-01" in text


# --------------------------------------------------------------------------
# Results table
# --------------------------------------------------------------------------


def test_result_rows_skip_strata_the_analysis_never_produced():
    rows = result_rows(make_analysis())
    assert [r.label for r in rows] == ["All eyes (n=120)", "Engaged (n=94)"]


def test_result_rows_report_sample_sizes():
    rows = result_rows(make_analysis())
    assert rows[0].rule == "34.2%" and rows[0].fit == "1.7%"


def test_missing_deferral_rate_renders_as_a_dash_not_zero():
    rows = result_rows(make_analysis(metrics=make_metrics(deferral=False)))
    assert rows[0].deferred == "—"


def test_deferral_rate_is_shown_when_measured():
    assert result_rows(make_analysis())[0].deferred == "45%"


def test_result_rows_of_an_analysis_without_metrics_is_empty():
    assert result_rows(make_analysis(metrics=[])) == []


# --------------------------------------------------------------------------
# Effect headline
# --------------------------------------------------------------------------


def test_effect_headline_states_the_interval():
    text = effect_headline(make_analysis())
    assert "+32.5 percentage points" in text
    assert "95% CI [+24.2, +40.8] pp" in text
    assert "120 eyes" in text


def test_effect_headline_without_an_effect_says_none_was_computed():
    text = effect_headline(make_analysis(effect_size=None, effect_ci_low=None, effect_ci_high=None))
    assert "No effect size was computed" in text


def test_effect_headline_omits_a_missing_interval():
    text = effect_headline(make_analysis(effect_ci_low=None, effect_ci_high=None))
    assert "95% CI" not in text
    assert "+32.5" in text


# --------------------------------------------------------------------------
# Literature grounding
# --------------------------------------------------------------------------


def test_literature_section_lists_real_citations_with_links():
    text = render(make_cycle(literature=make_literature()))
    assert "Visual acuity screening in children" in text
    assert "https://pubmed.ncbi.nlm.nih.gov/12345678/" in text
    assert "Screening accuracy varies by age." in text


def test_retrieval_notes_are_reproduced_not_hidden():
    text = render(make_cycle(literature=make_literature()))
    assert "abstract-only mode" in text


def test_reference_continuation_lines_stay_indented_under_their_number():
    """lstrip_blocks silently eats leading whitespace before a block tag."""
    text = render(make_cycle(literature=make_literature()))
    assert "1. Smith J, Doe A\n   **Visual acuity screening in children**\n" in text
    assert "\n   *Ophthalmology* (2021).\n" in text


def test_consecutive_references_do_not_run_together():
    """trim_blocks eats the newline after a trailing block tag, merging list items."""
    lit = make_literature()
    lit.citations.append(
        Citation(title="A second paper", year=2019, authors=["Roe R"], pmid="87654321")
    )
    lit.consensus.append(ConsensusPoint(statement="A second claim.", pmids=["87654321"]))

    text = render(make_cycle(literature=lit))
    assert "\n2. Roe R\n" in text
    assert "\n- A second claim." in text


def test_markdown_blocks_are_separated_by_blank_lines():
    """A table or list touching the next block renders as one run-on paragraph."""
    text = render(make_cycle(literature=make_literature(), errors=["boom"]))
    for heading in ("## 1.", "## 5.", "## 6.", "### References", "**Gaps these papers leave**"):
        assert f"\n\n{heading}" in text, heading


def test_a_retracted_paper_is_marked_in_the_references():
    lit = make_literature()
    lit.citations[0].retracted = True
    assert "**RETRACTED**" in render(make_cycle(literature=lit))


def test_absent_literature_is_stated_plainly():
    text = render(make_cycle(literature=None))
    assert "No literature was retrieved" in text


def test_an_ungrounded_hypothesis_is_marked_as_such():
    text = render(make_cycle(literature=None))
    assert "not literature-grounded" in text


def test_a_grounded_hypothesis_links_its_pmids():
    cycle = make_cycle(literature=make_literature())
    cycle.hypothesis.grounded_in = ["12345678"]
    text = render(cycle)
    assert "[PMID 12345678](https://pubmed.ncbi.nlm.nih.gov/12345678/)" in text


# --------------------------------------------------------------------------
# Errors and provenance
# --------------------------------------------------------------------------


def test_cycle_errors_appear_in_the_dossier():
    text = render(make_cycle(errors=["hypothesis stage failed: ConfigError: no key"]))
    assert "ConfigError: no key" in text


def test_a_clean_cycle_has_no_error_section():
    assert "Errors recorded" not in render(make_cycle())


def test_the_dossier_points_at_its_own_trace():
    assert "20260816T000000Z-test01/trace.jsonl" in render(make_cycle())


def test_verdict_status_and_caveats_are_rendered():
    text = render(make_cycle())
    assert "SUPPORTED" in text
    assert "45% of sessions were deferred" in text


def test_the_dossier_discloses_that_code_chose_the_status():
    assert "No language model chose it." in render(make_cycle())


# --------------------------------------------------------------------------
# Chart paths and file output
# --------------------------------------------------------------------------


def test_chart_path_is_made_relative_to_the_output_directory(tmp_path):
    chart = tmp_path / "chart.png"
    chart.write_bytes(b"")
    text = render(make_cycle(), chart_path=chart, output_dir=tmp_path)
    assert "](chart.png)" in text


def test_no_chart_renders_without_a_broken_image_link():
    text = render(make_cycle(analysis=make_analysis(chart_path=None)))
    assert "![" not in text


def test_write_creates_the_file_and_its_directory(tmp_path):
    out = tmp_path / "runs" / "abc"
    path = write(make_cycle(), out)
    assert path == out / "dossier.md"
    assert path.read_text(encoding="utf-8").startswith("# ")


def test_the_title_is_overridable():
    assert "My Question" in render(make_cycle(), title="My Question")
    assert DEFAULT_TITLE in render(make_cycle())


def test_a_template_variable_typo_would_fail_loudly():
    """StrictUndefined is what keeps a silent blank out of the report."""
    from jinja2 import UndefinedError

    from smartoptic.dossier import _environment

    with pytest.raises(UndefinedError):
        _environment().from_string("{{ nonexistent.value }}").render()
