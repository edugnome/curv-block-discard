"""Plot the full and two-norm control corrections at each checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from off_block_hessian.analysis.directions import SEEDS, STEPS, Row

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.transforms import Bbox

_INK = "#191919"
_MUTED = "#666666"
_BLUE = "#257de0"
_ORANGE = "#f47230"

_OFFSETS: tuple[tuple[int, int], ...] = ((14, 9), (-14, 9), (14, -10), (-14, -10), (0, 20))
_OFFSETS += ((0, -20), (26, 20), (-26, -20), (0, 35), (0, -35))


def figure_inputs(states: list[Row]) -> dict[int, list[Row]]:
    """Recover the control's change from full minus base and full minus control."""
    panels: dict[int, list[Row]] = {step: [] for step in STEPS}
    for state in sorted(states, key=lambda x: x["seed"]):
        point = {"seed": state["seed"]}

        for k in ("A", "B"):
            point[k + "_D"] = state[k + "_D"]
            point[k + "_full"] = state[k + "_vs_base"]
            point[k + "_control"] = point[k + "_full"] - point[k + "_D"]
        panels[state["step"]].append(point)

    if any([v["seed"] for v in group] != list(SEEDS) for group in panels.values()):
        raise ValueError("Missing or repeated checkpoints")
    return panels


def _canvas(title: str, subtitle: str, height: float) -> Figure:
    """Make a headless canvas with a shared title and one panel per step."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, height), dpi=140, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.055, 0.94, title, size=17, weight="bold", color=_INK)
    fig.text(0.055, 0.877, subtitle, size=11, color=_MUTED)

    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.15, top=0.75, wspace=0.31)
    return fig


def _style(ax: Axes, step: int) -> None:
    """Mark the zero contrast and distinguish the separate late checkpoint."""
    from matplotlib.ticker import MaxNLocator

    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=_MUTED, labelsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(5))

    title = f"Step {step}" + ("   ·   separate" if step == 200 else "")
    ax.set_title(title, loc="left", pad=11, weight="bold", fontsize=12, color=_INK)
    ax.axvline(0, color="#9c9c9c", lw=1, zorder=1)


def _label(ax: Axes, point: Row, boxes: list[Bbox]) -> None:
    """Place a seed label at the first in-bounds offset clear of neighbouring labels."""
    xy = (point["A_D"], point["B_D"])
    seed = str(point["seed"])

    for dx, dy in _OFFSETS:
        label = ax.annotate(
            seed, xy, xytext=(dx, dy), textcoords="offset points",
            ha="center", va="center", color=_INK, size=9,
        )

        box = label.get_window_extent().expanded(1.12, 1.1)
        inside = ax.bbox.contains(*box.min) and ax.bbox.contains(*box.max)
        if not inside or any(box.overlaps(other) for other in boxes):
            label.remove()
            continue

        boxes.append(box)
        if abs(dy) >= 20:
            arrow = dict(arrowstyle="-", color=_MUTED, lw=0.6, shrinkA=9, shrinkB=5)
            ax.annotate("", xy, xytext=(dx, dy), textcoords="offset points", arrowprops=arrow)
        break


def _transfer(ax: Axes, step: int, points: list[Row]) -> None:
    """Compare construction and transfer losses on equal axes within a panel."""
    from matplotlib.ticker import MaxNLocator
    from matplotlib.transforms import Bbox

    _style(ax, step)
    x = [r["A_D"] for r in points]
    y = [r["B_D"] for r in points]
    lo = min(0.0, *x, *y)
    hi = max(0.0, *x, *y)

    pad = max(0.0001, (hi - lo) * 0.22)
    lim = (lo - pad, hi + pad)
    ax.set(xlim=lim, ylim=lim, aspect="equal")
    ax.yaxis.set_major_locator(MaxNLocator(5))

    ax.axhline(0, color="#9c9c9c", lw=1, zorder=1)
    ax.plot(lim, lim, color="#999999", lw=0.9, ls="--", zorder=0)
    ax.scatter(x, y, s=72, facecolor=_BLUE, edgecolors="white", linewidth=1.3, zorder=3)

    ax.set_xlabel("A   ·   construction", color=_MUTED, labelpad=9)
    if step == STEPS[0]:
        ax.set_ylabel("B   ·   mean of four batches", color=_MUTED, labelpad=7)

    ax.figure.canvas.draw()
    coords = ax.transData.transform(list(zip(x, y, strict=True)))
    boxes = [Bbox.from_bounds(a - 9, b - 9, 18, 18) for a, b in coords]
    for point in points:
        _label(ax, point, boxes)


def _base(ax: Axes, step: int, points: list[Row]) -> None:
    """Show changes against the base proposal for each seed and batch."""
    _style(ax, step)
    labels = []

    variants = [
        ("full", -0.12, "o", _BLUE, "Full"),
        ("control", 0.12, "D", _ORANGE, "Two-norm control"),
    ]

    for i, point in enumerate(points):
        for j, k in enumerate(("A", "B")):
            pos = 2 * i + j
            labels.append(f"{point['seed']}   {k}")
            ax.axhline(pos, color="#efefef", lw=0.8, zorder=0)

            for name, offset, shape, colour, label in variants:
                value = point[k + "_" + name]
                caption = label if pos == 0 else None

                ax.scatter(
                    value, pos + offset, s=49, marker=shape, color=colour,
                    edgecolors="white", linewidth=0.75, label=caption, zorder=3,
                )

    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.4, -0.6)
    ax.margins(x=0.12)
    ax.set_xlabel("Candidate − base", color=_MUTED, labelpad=7)

    if step == STEPS[0]:
        ax.figure.legend(
            *ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.045, 0.866),
            ncol=2, frameon=False, labelcolor=_INK,
        )


def draw(states: list[Row], out: Path) -> None:
    """Write the transfer and base-step comparisons to separate PNG files."""
    panels = figure_inputs(states)

    fig = _canvas(
        "Full correction minus two-norm control",
        "Each dot is one checkpoint. Negative values favour full. The diagonal marks equal contrasts across batches. Panel scales differ.",
        5.65,
    )

    for ax, (step, points) in zip(fig.subplots(1, len(panels)), panels.items(), strict=True):
        _transfer(ax, step, points)
    fig.savefig(out / "transfer.png")
    fig.clear()

    fig = _canvas(
        "Change in cross-entropy relative to the K-FAC step",
        "Raw losses before acceptance. Left of zero improves on K-FAC. A and B use the same fixed candidates; B averages four batches.",
        7.2,
    )

    for ax, (step, points) in zip(fig.subplots(1, len(panels)), panels.items(), strict=True):
        _base(ax, step, points)
    fig.savefig(out / "base.png")
    fig.clear()
