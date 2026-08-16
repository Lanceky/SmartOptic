"""The headline figure: what each method actually claims, and how often it is wrong.

The temptation is to draw two bars of error rates and let the new method win. That
would hide the trade-off, because the two methods are not answering the same
question — the psychometric fit is allowed to say "I don't know" and the
threshold rule is not.

So each bar is the *whole caseload*, split three ways:

* **wrong** — a confident referral decision that contradicts ground truth
* **right** — a confident referral decision that matches it
* **rescreen** — declined as unreliable, no decision offered

Stacking it this way makes the honest reading unavoidable: the rule's bar has no
grey, and on disengaged sessions the fit's bar is almost entirely grey. The
figure shows a method that *knows when to stop*, not a method that magically
measures better.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from smartoptic.analysis.misclassification import Comparison, MethodOutcome

WRONG = "#c0392b"
RIGHT = "#2e7d5b"
DEFER = "#b6b6b6"

METHOD_LABELS = {
    "threshold_rule": "VisionCheck\nstaircase rule",
    "psychometric_fit": "Psychometric fit\n+ reliability check",
}


def _segments(outcome: MethodOutcome) -> tuple[float, float, float]:
    n = outcome.n_sessions or 1
    wrong = outcome.n_confident_errors / n
    right = (outcome.n_confident - outcome.n_confident_errors) / n
    defer = outcome.n_deferred / n
    return wrong * 100, right * 100, defer * 100


def render(
    comparisons: dict[str, Comparison],
    output_path: str | Path = "runs/chart.png",
    title: str | None = None,
) -> Path:
    """Draw the comparison and write a PNG. Returns the path written."""
    order = [k for k in ("overall", "engaged", "disengaged") if k in comparisons]
    if not order:
        raise ValueError("no comparisons to plot")

    fig, axes = plt.subplots(
        1, len(order), figsize=(4.6 * len(order), 6.4), sharey=True, dpi=150
    )
    if len(order) == 1:
        axes = [axes]

    for ax, key in zip(axes, order):
        comp = comparisons[key]
        methods = [comp.baseline, comp.proposed]
        x = range(len(methods))

        for i, outcome in enumerate(methods):
            wrong, right, defer = _segments(outcome)
            ax.bar(i, wrong, color=WRONG, width=0.62, edgecolor="white", linewidth=1.2)
            ax.bar(i, right, bottom=wrong, color=RIGHT, width=0.62, edgecolor="white", linewidth=1.2)
            ax.bar(
                i,
                defer,
                bottom=wrong + right,
                color=DEFER,
                width=0.62,
                edgecolor="white",
                linewidth=1.2,
            )

            if wrong >= 3:
                ax.text(
                    i, wrong / 2, f"{wrong:.0f}%", ha="center", va="center",
                    color="white", fontsize=15, fontweight="bold",
                )
            else:
                ax.text(
                    i, wrong + 3.5, f"{wrong:.1f}%", ha="center", va="bottom",
                    color=WRONG, fontsize=13, fontweight="bold",
                )
            if defer >= 8:
                ax.text(
                    i, wrong + right + defer / 2, f"{defer:.0f}%\nrescreen",
                    ha="center", va="center", color="#3d3d3d", fontsize=12,
                )

        ax.set_xticks(list(x))
        ax.set_xticklabels([METHOD_LABELS[m.method] for m in methods], fontsize=12)
        ax.set_ylim(0, 108)
        ax.set_title(
            f"{comp.label}\nn = {comp.baseline.n_sessions}",
            fontsize=14,
            fontweight="bold",
            pad=12,
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)

        sig = "" if comp.is_significant else "  (not significant)"
        ax.text(
            0.5,
            -0.17,
            f"{comp.improvement_pp:+.1f} pp fewer wrong calls\n"
            f"95% CI [{-comp.ci_high * 100:+.1f}, {-comp.ci_low * 100:+.1f}]{sig}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=12,
            color="#222222",
        )

    axes[0].set_ylabel("share of all sessions (%)", fontsize=13)

    fig.legend(
        handles=[
            Patch(facecolor=WRONG, label="confident, but wrong referral decision"),
            Patch(facecolor=RIGHT, label="confident and correct"),
            Patch(facecolor=DEFER, label="declined as unreliable — rescreen"),
        ],
        loc="lower center",
        ncol=3,
        fontsize=12,
        frameon=False,
        bbox_to_anchor=(0.5, -0.005),
    )

    fig.suptitle(
        title or "Most screening errors come from scoring sessions that should not be scored",
        fontsize=16,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.925,
        "Simulated children (ground truth known). Referral = worse than 6/12.",
        ha="center",
        fontsize=11.5,
        color="#555555",
    )

    fig.tight_layout(rect=(0, 0.10, 1, 0.90))

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


__all__ = ["render"]
