"""Render a completed cycle as the dossier — the artifact a reader actually judges.

The template does no arithmetic. Everything it prints was computed upstream and
is passed in already formatted, so there is exactly one place where each number
is derived and the report cannot quietly disagree with the analysis.

Two properties are enforced here rather than left to the template author:

* **Simulated data is labelled before anything can be read.** The banner is
  driven by ``AnalysisResult.contains_simulated_data``, so it cannot be
  forgotten, and it sits above the first result.
* **A cycle with no analysis renders a dossier that says so.** The tempting
  failure is a document that looks complete because the prose sections filled
  in around a missing result.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from smartoptic.analysis.scoring import MAX_RELIABLE_CI_WIDTH
from smartoptic.schemas import AnalysisResult, ResearchCycle

TEMPLATE_DIR = Path(__file__).parent / "templates"
TEMPLATE_NAME = "dossier.md.j2"

DEFAULT_TITLE = "Does psychometric fitting reduce referral misclassification?"

STRATA = (
    ("overall", "All eyes"),
    ("engaged", "Engaged"),
    ("disengaged", "Disengaged"),
)


@dataclass(frozen=True)
class ResultRow:
    """One population's row in the results table, pre-formatted."""

    label: str
    rule: str
    fit: str
    deferred: str


def _metric(analysis: AnalysisResult, name: str) -> float | None:
    for metric in analysis.metrics:
        if metric.name == name:
            return metric.value
    return None


def _n(analysis: AnalysisResult, name: str) -> int | None:
    for metric in analysis.metrics:
        if metric.name == name:
            return metric.n
    return None


def result_rows(analysis: AnalysisResult) -> list[ResultRow]:
    """Build the results table, skipping strata the analysis never produced."""
    rows: list[ResultRow] = []
    for key, label in STRATA:
        rule = _metric(analysis, f"{key}_confident_error_rate_threshold_rule")
        fit = _metric(analysis, f"{key}_confident_error_rate_psychometric_fit")
        deferred = _metric(analysis, f"{key}_deferral_rate_psychometric_fit")
        if rule is None or fit is None:
            continue
        n = _n(analysis, f"{key}_confident_error_rate_threshold_rule")
        rows.append(
            ResultRow(
                label=f"{label}{f' (n={n})' if n is not None else ''}",
                rule=f"{rule:.1%}",
                fit=f"{fit:.1%}",
                deferred=f"{deferred:.0%}" if deferred is not None else "—",
            )
        )
    return rows


def effect_headline(analysis: AnalysisResult) -> str:
    """One sentence stating the effect, or stating that there isn't one."""
    if analysis.effect_size is None:
        return "**No effect size was computed for this cycle.**"

    ci = ""
    if analysis.effect_ci_low is not None and analysis.effect_ci_high is not None:
        ci = f" (95% CI [{analysis.effect_ci_low:+.1f}, {analysis.effect_ci_high:+.1f}] pp)"

    return (
        f"Across **{analysis.n_sessions} eyes**, the psychometric fit changed the confident "
        f"misclassification rate by **{analysis.effect_size:+.1f} percentage points**{ci} "
        f"relative to the threshold rule."
    )


def _environment() -> Environment:
    return Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
    )


def render(
    cycle: ResearchCycle,
    *,
    title: str = DEFAULT_TITLE,
    chart_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> str:
    """Render ``cycle`` to Markdown.

    ``chart_path`` is made relative to ``output_dir`` when both are given, so the
    dossier and its figure travel together.
    """
    analysis = cycle.analysis
    chart = chart_path or (analysis.chart_path if analysis else None)

    chart_rel: str | None = None
    if chart:
        chart_rel = str(chart)
        if output_dir is not None:
            try:
                chart_rel = os.path.relpath(Path(chart).resolve(), Path(output_dir).resolve())
            except ValueError:
                chart_rel = str(chart)

    template = _environment().get_template(TEMPLATE_NAME)
    return template.render(
        title=title,
        cycle=cycle,
        hypothesis=cycle.hypothesis,
        analysis=analysis,
        verdict=cycle.verdict,
        literature=cycle.literature,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        max_ci_width=MAX_RELIABLE_CI_WIDTH,
        chart_rel=chart_rel,
        result_rows=result_rows(analysis) if analysis else [],
        effect_headline=effect_headline(analysis) if analysis else "",
    )


def write(cycle: ResearchCycle, output_dir: str | Path, **kwargs) -> Path:
    """Render and save ``dossier.md`` next to the cycle's other artifacts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "dossier.md"
    path.write_text(render(cycle, output_dir=out, **kwargs), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """CLI: render a dossier from a cycle.json produced by the orchestrator."""
    import argparse

    parser = argparse.ArgumentParser(description="Render a SmartOptic dossier")
    parser.add_argument("cycle_json", help="path to runs/<cycle_id>/cycle.json")
    parser.add_argument("-o", "--output-dir", default=None)
    args = parser.parse_args(argv)

    source = Path(args.cycle_json)
    cycle = ResearchCycle.model_validate_json(source.read_text(encoding="utf-8"))
    path = write(cycle, args.output_dir or source.parent)
    print(f"wrote {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["DEFAULT_TITLE", "ResultRow", "effect_headline", "render", "result_rows", "write"]
