"""Figures of the manual made by a script: the congested car minutes of DOTNET as a matrix (page Skims) and the
optimal strategy of the example network of Spiess and Florian (1989) (page Transit).

Usage: python figures.py      writes both into `manual/_static/figures/`
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import openmobinet as omn  # noqa: E402

FIGURES = Path(__file__).resolve().parent.parent / "_static" / "figures"


def skims_figure():
    """DOTNET's car minutes between every pair of zones, at the congested times of a run at the defaults."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        dotnet = omn.case("dotnet")
        result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit)
    car_times = result.links[result.links["mode"] == "car"].set_index("link_id")["time_min"]
    skims = omn.skim(dotnet.network, dotnet.classes, mode="car", link_times=car_times)
    ax = omn.plot.od_matrix(skims, value="time_min", class_id="car_and_bike")
    ax.figure.savefig(FIGURES / "skims_car_minutes.png", dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


# The example network of Spiess and Florian (1989): stops O, X, Y, D in a row (the paper's A and B are O and D here); per line its headway (min), its
# stops and the minutes between them. The volumes per traveller of the optimal strategy are the paper's.
LINES = {
    "1": (12.0, ["O", "D"], [25.0]),
    "2": (12.0, ["O", "X", "Y"], [7.0, 6.0]),
    "3": (30.0, ["X", "Y", "D"], [4.0, 4.0]),
    "4": (6.0, ["Y", "D"], [10.0]),
}
VOLUMES = {("1", "O"): 0.5, ("2", "O"): 0.5, ("2", "X"): 0.5, ("3", "X"): 0.0, ("3", "Y"): 1 / 12, ("4", "Y"): 5 / 12}
PLACE = {"O": 0.0, "X": 1.0, "Y": 2.0, "D": 3.0}
#: Each line's height above (or below) the row of stops, and its colour.
HEIGHT = {"1": 1.25, "2": 0.55, "3": -0.55, "4": -1.15}
COLOR = {"1": "#e5484d", "2": "#0e9f8e", "3": "#d1a10f", "4": "#1f8ad8"}


def strategies_figure():
    """The four lines of the example as arcs between the stops, each segment as wide as its volume per traveller
    in the optimal strategy (a segment without volume dashed), with what the strategy does at each stop."""
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for line, (headway, stops, minutes) in LINES.items():
        h = HEIGHT[line]
        for (a, b), t in zip(zip(stops, stops[1:]), minutes):
            volume = VOLUMES[(line, a)]
            x0, x1 = PLACE[a], PLACE[b]
            xs = [x0, x0 + 0.08, x1 - 0.08, x1]
            ys = [0.0, h, h, 0.0]
            style = "-" if volume > 0 else (0, (4, 3))
            ax.plot(xs, ys, color=COLOR[line], linewidth=1.2 + 14 * volume, linestyle=style, solid_capstyle="round", alpha=0.9 if volume > 0 else 0.6)
            share = "none" if volume == 0 else ("1/2" if volume == 0.5 else ("1/12" if abs(volume - 1 / 12) < 1e-12 else "5/12"))
            ax.text((x0 + x1) / 2, h + (0.09 if h > 0 else -0.09), f"{t:g} min; {share}", ha="center", va="bottom" if h > 0 else "top", fontsize=8.5, color="#33415c")
        ax.text(PLACE[stops[0]] - 0.06, h, f"line {line}, every {headway:g} min", fontsize=8.5, color=COLOR[line], ha="right", va="center", fontweight="bold")
    for stop, x in PLACE.items():
        ax.plot([x], [0.0], marker="o", markersize=13, color="white", markeredgecolor="#33415c", markeredgewidth=1.6, zorder=5)
        ax.text(x, 0.0, stop, ha="center", va="center", fontsize=10, fontweight="bold", color="#33415c", zorder=6)
    notes = {
        "O": "board the first of\nlines 1 and 2:\nwait 0.5 x 6 = 3 min",
        "X": "stay on line 2\n(line 3 not attractive)",
        "Y": "leave line 2; board the\nfirst of lines 3 and 4:\nwait 0.5 x 5 = 2.5 min",
        "D": "expected time\nfrom O: 27.75 min",
    }
    for stop, text in notes.items():
        ax.text(PLACE[stop], -1.75, text, ha="center", va="top", fontsize=8.5, color="#33415c")
    ax.set_xlim(-1.05, 3.45)
    ax.set_ylim(-2.55, 1.65)
    ax.axis("off")
    ax.set_title("The optimal strategy from O to D (Spiess and Florian 1989): line widths are the volumes per traveller", fontsize=10)
    fig.savefig(FIGURES / "transit_strategy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def check_strategy():
    """The expected time and the volumes of the example by `omn.assign_transit`, against the paper's (the figure
    draws the paper's numbers; this says they are the package's too)."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from test_transit import network_of, run, transit_of  # the tables of the validation test

    points = {"O": 0, "X": 100_000, "Y": 200_000, "D": 300_000}
    network = network_of(points, [("O", "X", True), ("X", "Y", True), ("Y", "D", True)], {"O": "O", "D": "D"})
    lines = {line: (headway, 0.0, stops, minutes) for line, (headway, stops, minutes) in LINES.items()}
    result = run(network, transit_of(network, points, lines), [("O", "D", "everyone", "transit", 1.0)])
    flow = result.lines.set_index(["line_id", "stop_id"])["flow"]
    found = {key: float(flow[key]) for key in VOLUMES}
    assert abs(float(result.skims["cost"].iloc[0]) - 27.75) < 1e-9, result.skims["cost"]
    assert all(abs(found[key] - VOLUMES[key]) < 1e-12 for key in VOLUMES), found
    return pd.Series(found)


if __name__ == "__main__":
    print(check_strategy())
    strategies_figure()
    skims_figure()
    print(f"written into {FIGURES}")
