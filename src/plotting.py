"""Shared matplotlib style: validated categorical palette, recessive grid and
axes, text in neutral inks, one helper to save figures consistently.

Colour follows the entity (experiment ID), never its rank, so the same model
has the same colour in every figure.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from cycler import cycler

from src import config as C


def apply_style() -> None:
    """Apply the project-wide plotting style."""
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": C.FIG_DPI,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.edgecolor": C.TEXT_SECONDARY,
        "axes.labelcolor": C.TEXT_PRIMARY,
        "axes.titlecolor": C.TEXT_PRIMARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": C.GRID_COLOR,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": C.TEXT_SECONDARY,
        "ytick.color": C.TEXT_SECONDARY,
        "text.color": C.TEXT_PRIMARY,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "axes.prop_cycle": cycler(color=list(C.PALETTE)),
    })


def color_for(exp_id: str, fallback_index: int = 0) -> str:
    """Stable colour for an experiment ID."""
    return C.MODEL_COLORS.get(exp_id, C.PALETTE[fallback_index % len(C.PALETTE)])


def save(fig, name: str, subdir: str | None = None) -> Path:
    """Save a figure as PNG under results/figures[/subdir] and close it."""
    out_dir = C.FIG_DIR / subdir if subdir else C.FIG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def md_table(df, floatfmt: str = "{:.4f}") -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table (no tabulate)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(floatfmt.format(v) if v == v else "")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


apply_style()
