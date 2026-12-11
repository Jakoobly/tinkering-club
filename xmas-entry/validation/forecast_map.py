"""Draw the submission illustration from the final and straight-line forecasts."""

import argparse
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, Rectangle
import numpy as np

from predict import HORIZON, OUTCOMES, load_inputs, read_rows, reconstruct
from src.flow import STEP, velocity_field
from src.zones import first_entry
from validation.straight import DATA


NAMES = ("Candlewick", "Firhaven", "Starfall", "No contact")
COLORS = ("#f9b84e", "#57dbb0", "#eea7e8", "#91a5bd")
PAGE = "#0b1423"
PANEL = "#102138"
WHITE = "#f3f7fd"
MUTED = "#b3c5d9"
GRID = "#2f465c"


def forecasts(path, radar):
    rows = {row["sleigh_id"]: row for row in read_rows(path)}
    return np.array([
        [float(rows[sleigh["sleigh_id"]][f"p_{name}"]) for name in OUTCOMES] for sleigh in radar
    ])


def trace_flow(start, field, centres, radii):
    """Draw a representative path with the standard echo-lag correction."""
    points = [start]
    for _ in range(round(HORIZON / STEP)):
        current = points[-1][None, :]
        midpoint = current + (STEP / 2 + 0.65) * field(current)
        end = current + STEP * field(midpoint)
        points.append(end[0])
        first = first_entry(current, end, centres, radii)[0]
        if first < len(radii):
            return np.array(points), first
    return np.array(points), len(radii)


def examples(position, velocity, visible, probability, straight, centres, radii, field):
    winning = probability.argmax(axis=1)
    maximum = probability.max(axis=1)
    hard = first_entry(position, position + HORIZON * velocity, centres, radii)
    stationary = first_entry(position, position, centres, radii)
    eligible = visible & (stationary == len(radii)) & (np.abs(position[:, 0]) < 18.5)
    eligible &= np.abs(position[:, 1]) < 12.5

    disagreements = np.flatnonzero(
        eligible & (winning < len(radii)) & (maximum >= 0.8)
        & (hard == len(radii)) & (straight.argmax(axis=1) == len(radii))
    )
    rank = np.argsort(-(maximum[disagreements] * straight[disagreements, -1]), kind="stable")
    for disagreement in disagreements[rank]:
        path, first = trace_flow(position[disagreement], field, centres, radii)
        if first == winning[disagreement] and len(path) >= 10:
            break
    else:
        raise ValueError("No visible disagreement with a representative curved route.")

    eligible &= np.linalg.norm(position - position[disagreement], axis=1) >= 6
    offset = centres[np.minimum(winning, len(radii) - 1)] - position
    distance = np.linalg.norm(offset, axis=1)
    alignment = (offset * velocity).sum(axis=1) / (
        np.maximum(distance, 1e-8) * np.maximum(np.linalg.norm(velocity, axis=1), 1e-8)
    )
    clear_candidates = np.flatnonzero(
        eligible & (winning < len(radii)) & (hard == winning) & (alignment >= 0.8) & (distance >= 4)
    )
    clear = clear_candidates[np.argmax(maximum[clear_candidates])]

    eligible &= np.linalg.norm(position - position[clear], axis=1) >= 6
    largest = np.sort(probability, axis=1)[:, -2:]
    close_candidates = np.flatnonzero(eligible & (largest.sum(axis=1) >= 0.82))
    close = close_candidates[np.argmin(np.diff(largest[close_candidates], axis=1).ravel())]
    return (clear, close, disagreement), path


def draw_map(position, velocity, centres, radii, radar, probabilities, indices, route, straight, output):
    fig = plt.figure(figsize=(16, 9), facecolor=PAGE)
    fig.text(0.055, 0.929, "Lost in the Snow", size=37, color=WHITE, weight="bold")
    fig.text(0.057, 0.877, "Predicted first contact in the next 30 minutes", size=18, color=MUTED)

    ax = fig.add_axes((0.057, 0.145, 0.595, 0.685), facecolor=PANEL)
    ax.set(xlim=(-20.6, 20.6), ylim=(-14.5, 14.5), aspect="equal")
    ax.set_xticks(np.arange(-20, 21, 5))
    ax.set_yticks(np.arange(-12, 13, 4))
    ax.grid(color=GRID, linewidth=0.6, alpha=0.62)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=5)
    ax.set_xlabel("x (km)", color=MUTED, size=11, labelpad=5)
    ax.set_ylabel("y (km)", color=MUTED, size=11, labelpad=5)
    for spine in ax.spines.values():
        spine.set_color(GRID)

    winning = probabilities.argmax(axis=1)
    certainty = (probabilities.max(axis=1) - 0.25) / 0.75
    rgba = np.array([to_rgba(color) for color in COLORS])[winning]
    rgba[:, 3] = 0.15 + 0.68 * certainty
    ax.scatter(*position.T, s=8.5, c=rgba, linewidths=0, zorder=2)

    # One representative motion arrow per three-kilometre cell.
    cell = np.floor((position + (21, 15)) / 3).astype(int)
    cell_center = (cell + 0.5) * 3 - (21, 15)
    distance = np.linalg.norm(position - cell_center, axis=1)
    ordered = np.argsort(distance, kind="stable")
    _, first = np.unique(cell[ordered], axis=0, return_index=True)
    sample = ordered[first]
    speed = np.linalg.norm(velocity, axis=1)
    sample = sample[(speed[sample] >= 0.35) & (np.abs(position[sample, 0]) < 19)
                    & (np.abs(position[sample, 1]) < 13)]
    arrows = velocity[sample] * np.minimum(0.85, 1.65 / speed[sample, None])
    ax.quiver(*position[sample].T, *arrows.T, angles="xy", scale_units="xy", scale=1,
              color="#ebf2fa", alpha=0.45, width=0.0025, headwidth=4, zorder=3)

    for centre, radius, label, color, label_x in zip(centres, radii, NAMES, COLORS, (-1.5, 0, 0)):
        ax.add_patch(Circle(centre, radius, fc=to_rgba(color, 0.16), ec=color, lw=2, zorder=4))
        ax.annotate(label, centre + (label_x, radius + 0.28), color=color, size=12, ha="center",
                    va="bottom", weight="bold", zorder=7,
                    bbox={"fc": PANEL, "ec": "none", "alpha": 0.9, "pad": 2})

    disagreement = indices[-1]
    p = position[disagreement]
    arrow = velocity[disagreement] * min(4, 6 / max(speed[disagreement], 1e-8))
    dashed = ax.plot(*np.stack((p, p + arrow)).T, "--", color=WHITE, alpha=0.8, lw=1.45, zorder=6)[0]
    dashed.set_dashes((4, 3))
    ax.plot(*route.T, color=WHITE, lw=1.7, zorder=6)

    highlighted = np.array(indices[:2])
    guidance = velocity[highlighted] * np.minimum(2.2, 2.4 / np.maximum(speed[highlighted, None], 1e-8))
    ax.quiver(*position[highlighted].T, *guidance.T, angles="xy", scale_units="xy", scale=1,
              color=WHITE, width=0.0028, headwidth=4, zorder=8)

    for number, index in enumerate(indices, start=1):
        ax.scatter(*position[index], s=240, color=PAGE, edgecolor=WHITE, linewidth=1.7, zorder=9)
        ax.text(*position[index], str(number), color=WHITE, size=10, weight="bold",
                ha="center", va="center", zorder=10)

    side = fig.add_axes((0.685, 0.12, 0.267, 0.71), facecolor=PAGE)
    side.set_axis_off()
    side.text(0, 0.991, "Three sleighs in the sweep", color=WHITE, size=17, weight="bold", va="top")
    titles = ("Clear arrival", "Close call", "Where straight-line misses")
    for number, (title, index) in enumerate(zip(titles, indices), start=1):
        bottom = 0.695 - (number - 1) * 0.255
        shade = probabilities[index]
        top, second = np.argsort(-shade, kind="stable")[:2]
        if number == 1:
            note = f"The current heading points toward {NAMES[top]}. The model gives it {shade[top]:.0%}."
        elif number == 2:
            if 3 in (top, second):
                zone = second if top == 3 else top
                note = (f"At the edge of {NAMES[zone]}'s flow, arrival ({shade[zone]:.0%}) "
                        f"and no contact ({shade[3]:.0%}) are nearly tied.")
            else:
                note = (f"Near the boundary of two flows, {NAMES[top]} ({shade[top]:.0%}) "
                        f"and {NAMES[second]} ({shade[second]:.0%}) are nearly tied.")
        else:
            note = (f"Straight-line forecasts no contact ({straight[index, -1]:.0%}). "
                    f"The curved flow reaches {NAMES[top]} ({shade[top]:.0%}).")
        side.add_patch(Rectangle((0, bottom), 1, 0.223, color=PANEL, zorder=0))
        side.text(0.045, bottom + 0.180, str(number), color=WHITE, size=11, weight="bold",
                  ha="center", va="center",
                  bbox={"boxstyle": "circle,pad=0.3", "fc": PAGE, "ec": WHITE, "lw": 1})
        side.text(0.109, bottom + 0.180, title, color=WHITE, size=13, weight="bold", va="center")
        side.text(0.039, bottom + 0.125, fill(note, 47), color=MUTED, size=11.2, va="top")
        side.text(0.955, bottom + 0.185, radar[index]["sleigh_id"], color=MUTED, size=9.4,
                  ha="right", va="center")
        for start, width, color in zip(np.cumsum(shade) - shade, shade, COLORS):
            side.add_patch(Rectangle((0.04 + 0.92 * start, bottom + 0.027),
                                     0.92 * width, 0.014, color=color, lw=0))
    side.plot((0.005, 0.09), (0.118, 0.118), "--", color=WHITE, lw=1.4)
    side.text(0.112, 0.118, "Straight heading", va="center", color=MUTED, size=10.4)
    side.plot((0.54, 0.62), (0.118, 0.118), color=WHITE, lw=1.4)
    side.text(0.645, 0.118, "Simulated curve", va="center", color=MUTED, size=10.4)
    side.set(xlim=(0, 1), ylim=(0, 1))

    for x, name, color in zip((0.059, 0.173, 0.266, 0.37), NAMES, COLORS):
        fig.text(x, 0.072, "●", color=color, size=12, va="center")
        fig.text(x + 0.017, 0.072, name, color=WHITE, size=11, va="center")
    fig.text(0.06, 0.034, "Brighter dots indicate greater certainty · Arrows show inferred motion",
             size=10.6, va="center", color=MUTED)
    fig.savefig(output, dpi=145, facecolor=PAGE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--straight", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("forecast.png"))
    parser.add_argument("--flow-field", choices=("kernel", "spline"), default="kernel")
    args = parser.parse_args()
    radar, flights, centres, radii = load_inputs(DATA)
    position, velocity, _ = reconstruct(radar, flights)
    probability, straight = (forecasts(path, radar) for path in (args.predictions, args.straight))
    labelled = {row["sleigh_id"] for row in read_rows(DATA / "calibration.csv")}
    visible = np.array([row["sleigh_id"] not in labelled for row in radar])
    if args.flow_field == "spline":
        from src.airflow import spline_velocity_field

        field = spline_velocity_field(position, velocity)
    else:
        field = velocity_field(position, velocity, 0.95)
    indices, route = examples(position, velocity, visible, probability, straight, centres, radii, field)
    draw_map(position, velocity, centres, radii, radar, probability, indices, route, straight, args.output)
    for index in indices:
        print(radar[index]["sleigh_id"], np.round(probability[index], 4), np.round(straight[index], 4))


if __name__ == "__main__":
    main()
