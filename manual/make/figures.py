"""Figures of the manual made by a script: the congested car minutes of DOTNET as a matrix (page Skims), the
optimal strategy of the example network of Spiess and Florian (1989), its graph and its two steps (page Transit),
DOTNET's opportunities within 15 minutes by bike with the Lorenz curves of four modes (page Accessibility), and
the benefit per trip of a wider road by zone (page Appraisal), the zones of the two built-in cases (page Zones).

Usage: python figures.py      writes them into `manual/_static/figures/`
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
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
    ax = omn.plot.od_matrix(skims, value="time_min", class_id="car-bike-transit")
    ax.figure.savefig(FIGURES / "skims_car_minutes.png", dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def run_figures():
    """The examples of the page Figures: a run of DOTNET with the route-based SUE for cars (route sets made once, so
    that its convergence falls without the jumps of routes joining): car flows, transit lines coloured by riders,
    the choice of one pair, the convergence. Prints the numbers the page quotes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        dotnet = omn.case("dotnet")
        result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit, route_set="fixed")
    for name, draw in {
        "plot_flows_car.png": lambda: omn.plot.flows(result, dotnet.network, mode="car"),
        "plot_transit_lines.png": lambda: omn.plot.transit_lines(dotnet.transit, result, dotnet.network, color="riders"),
        "plot_choice_tree.png": lambda: omn.plot.choice_tree(result, "z037", "z026"),
        "plot_run_convergence.png": lambda: omn.plot.run_convergence(result),
    }.items():
        _save(np.ravel(draw())[0].figure, name)
    pair = result.modes[(result.modes["origin"] == "z037") & (result.modes["destination"] == "z026")]
    shares = pair.groupby("mode")["trips_per_h"].sum()
    routes = result.routes[(result.routes["origin"] == "z037") & (result.routes["destination"] == "z026")]
    modes = result.iterations[result.iterations["model"] == "modes"]
    print(f"z037 to z026: {shares.sum():.0f} trips/h; " + ", ".join(f"{m} {100 * v / shares.sum():.1f} % over {routes.loc[routes['mode'] == m, 'route'].nunique()} routes" for m, v in shares.items()))
    print(f"mode iterations {len(modes)}, mode gap {modes['gap'].iloc[-1]:.4f}; riders per hour, the most on a stretch {result.lines['flow'].max():.0f}")


def accessibility_figure():
    """DOTNET at the defaults with skims of every pair (class car-bike-transit): the trips arriving that each zone
    reaches within 15 minutes by bike, and the Lorenz curves of that measure for four modes, each zone weighed by
    the trips it sends."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        dotnet = omn.case("dotnet")
        result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit, skim_pairs="all")
    trips = dotnet.demand.table
    arriving = trips.groupby("destination")["trips_per_h"].sum()
    produced = trips.groupby("origin")["trips_per_h"].sum()
    skims = result.skims[result.skims["class_id"] == "car-bike-transit"]
    within = omn.accessibility.contour(skims, arriving, threshold=15)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.25, 1]})
    bike = within[within["mode"] == "bike"].set_index("zone_id")["accessibility"]
    omn.plot.zones(dotnet.network, bike, ax=left, cmap="openmobinet_bike", label="trips arriving within 15 min by bike")
    for mode in ["car", "transit", "bike", "walk"]:
        one = within[within["mode"] == mode].set_index("zone_id")["accessibility"]
        omn.plot.lorenz(one, weights=produced, ax=right, label=mode)
    right.set_xlabel("cumulative share of the trips sent")
    right.set_ylabel("cumulative share of the trips arriving within 15 min")
    _save(fig, "accessibility_dotnet.png")


def cases_figures():
    """The zones of the two built-in cases (page Zones), drawn on large axes so that connectors and both directions
    of a street show: DOTNET's zones on nodes, Delft's centroids with their connectors and its outside zones on nodes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        cases = {"dotnet": omn.case("dotnet"), "delft": omn.case("delft")}
    for name, case in cases.items():
        zones, centroids = case.network.zones, len(case.network.centroids)
        title = (f"DOTNET: {len(zones)} zones, each on a network node" if name == "dotnet" else
                 f"Delft's car links: {centroids} zones with a centroid and connectors, {len(zones) - centroids} outside zones on nodes")  # fmt: skip
        fig, ax = plt.subplots(figsize=(13, 13))
        omn.plot.network(case.network, mode="car", zones=True, ax=ax)
        ax.legend(loc="lower left")  # the markers' labels: centroid, zone on a node
        ax.set_title(title)
        _save(fig, f"case_{name}.png")


def appraisal_figure():
    """DOTNET, cars by DUE to a gap of 1e-6: the benefit per trip of the trips departing each zone when the most
    congested car link (car:32-26, 310 veh/h) gets 50 % more capacity, by the rule of half, in euro cents."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        dotnet = omn.case("dotnet")
        settings = {"routes": {"car": "shortest"}, "gap": 1e-6}
        base = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit, **settings)
        wider = dotnet.network.update(["car:32-26"], capacity_veh_h=465.0)
        road = omn.run(wider, dotnet.demand, dotnet.classes, dotnet.transit, **settings)
    benefit = omn.appraisal.rule_of_half(base, road)
    cents = 100 * benefit.groupby("origin")["benefit_eur_h"].sum() / benefit.groupby("origin")["trips_base_per_h"].sum()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    omn.plot.zones(dotnet.network, cents, ax=ax, cmap="openmobinet_change", center=0, label="euro cents per trip departing")
    _save(fig, "appraisal_dotnet.png")


# The example network of Spiess and Florian (1989): stops O, X, Y, D in a row (the paper's A and B are O and D
# here); per line its headway (min), its stops and the minutes ridden between them. Every number the four figures
# write is worked out by hand below; `check_strategy` checks the volumes and the expected times from O, X and Y
# against `omn.assign_transit` (a validation test checks the 17.5 minutes on line 2 at X).
LINES = {
    "1": (12.0, ["O", "D"], [25.0]),
    "2": (12.0, ["O", "X", "Y"], [7.0, 6.0]),
    "3": (30.0, ["X", "Y", "D"], [4.0, 4.0]),
    "4": (6.0, ["Y", "D"], [10.0]),
}
WAIT_FACTOR = 0.5
COLOR = {"1": "#e5484d", "2": "#0e9f8e", "3": "#d1a10f", "4": "#1f8ad8"}
INK = "#33415c"
#: Each line segment's volume per traveller from O to D in the optimal strategy (step 2): half on each of lines 1
#: and 2 at O; all of line 2's stay on board at X; at Y, lines 3 and 4 by their frequencies, 1/30 and 1/6 a minute.
VOLUMES = {("1", "O"): 0.5, ("2", "O"): 0.5, ("2", "X"): 0.5, ("3", "X"): 0.0, ("3", "Y"): 1 / 12, ("4", "Y"): 5 / 12}
FRACTIONS = {0.5: "1/2", 1 / 12: "1/12", 5 / 12: "5/12", 0.0: "none"}

# The graph of the strategies: the four stops, where a traveller waits, and two nodes on board (line 2 at X, line 3
# at Y), from which a traveller stays on, without a wait, or alights.
NODES = {"O": (0.0, 0.0), "X": (2.2, 0.0), "Y": (4.4, 0.0), "D": (6.6, 0.0), "X2": (2.2, 1.2), "Y3": (4.4, -1.2)}
#: Where a text under a stop goes (its expected time in step 1), clear of the arcs.
BESIDE = {"O": (0.0, -0.32), "X": (0.0, -0.32), "Y": (0.35, 0.3), "D": (0.0, -0.32)}
ON_BOARD = {"X2": ("2", "on line 2 at X"), "Y3": ("3", "on line 3 at Y")}
#: Its arcs: from, to, the line, the minutes ridden, whether the arc boards the line (its headway is waited for),
#: and the arc's bend.
ARCS = [
    ("O", "D", "1", 25.0, True, -0.55),
    ("O", "X2", "2", 7.0, True, 0.0),
    ("X2", "Y", "2", 6.0, False, 0.0),
    ("X", "X2", "2", 0.0, True, 0.45),
    ("X2", "X", "2", 0.0, False, 0.45),
    ("X", "Y3", "3", 4.0, True, 0.0),
    ("Y", "Y3", "3", 0.0, True, 0.45),
    ("Y3", "Y", "3", 0.0, False, 0.45),
    ("Y3", "D", "3", 4.0, False, 0.0),
    ("Y", "D", "4", 10.0, True, 0.0),
]
#: Step 1 by hand, from D back: each node's expected minutes to D. On line 3 at Y: ride on, 4. At Y, lines 3 and 4
#: together (1/30 + 1/6 = 1/5 a minute): wait 0.5 x 5 = 2.5, rides of 4 and 10 by 1/6 and 5/6: 11.5. On line 2 at X:
#: ride on, 6 + 11.5 = 17.5 (alighting to wait at X costs more). At X, lines 3 (4 + 4 = 8) and 2 (0 + 17.5)
#: together (1/30 + 1/12 = 7/60 a minute): (0.5 + 8/30 + 17.5/12) / (7/60) = 133.5/7. At O, lines 1 (25) and 2
#: (7 + 17.5) together (1/6 a minute): 3 + 25/2 + 24.5/2 = 27.75.
EXPECTED = {"D": 0.0, "Y3": 4.0, "Y": 11.5, "X2": 17.5, "X": 133.5 / 7, "O": 27.75}
#: Where each arc's label goes: the point of its curve at t (0 its tail, 1 its head), moved by dx and dy, and aligned
#: there (clear of the other arcs and labels).
LABEL_AT = {
    ("O", "X2"): (0.5, -0.1, -0.25, "center"), ("X2", "X"): (0.5, -0.08, 0.0, "right"),
    ("X", "X2"): (0.5, 0.08, -0.25, "left"), ("Y", "Y3"): (0.5, -0.08, 0.27, "right"),
    ("Y3", "Y"): (0.5, 0.08, 0.0, "left"), ("Y3", "D"): (0.6, 0.0, 0.0, "center"),
}
#: The arcs of the optimal strategy (attractive): all but alighting from a line whose ride on costs less.
ATTRACTIVE = [(a, b) not in (("X2", "X"), ("Y3", "Y")) for a, b, *_ in ARCS]
#: Step 2: each arc's share of the trips from O to D (each stop splits its trips among its attractive lines by their
#: frequencies).
SHARES = [0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 1 / 12, 0.0, 1 / 12, 5 / 12]


def draw_lines(ax, volumes=None):
    """The lines as rows over the stops, each ride with its minutes (and, given `volumes`, as wide as its volume
    per traveller, a segment without volume dashed), each line with its headway."""
    place, row = {"O": 0.0, "X": 1.0, "Y": 2.0, "D": 3.0}, {"1": 3.0, "2": 2.0, "3": 1.0, "4": 0.0}
    for stop, x in place.items():
        ax.plot([x, x], [-0.45, 3.45], color="0.82", linewidth=0.9, zorder=0)
        ax.text(x, -0.75, stop, ha="center", va="center", fontsize=11, fontweight="bold", color=INK)
    for line, (headway, stops, minutes) in LINES.items():
        y = row[line]
        for (a, b), ride in zip(zip(stops, stops[1:]), minutes):
            volume = None if volumes is None else volumes[(line, a)]
            width = 2.4 if volume is None else 1.2 + 14.0 * volume
            style = "-" if volume is None or volume > 0 else (0, (4, 3))
            ax.plot([place[a], place[b]], [y, y], color=COLOR[line], linewidth=width, linestyle=style, solid_capstyle="butt")
            text = f"{ride:g} min" if volume is None else f"{ride:g} min; {FRACTIONS[volume]}"
            ax.text((place[a] + place[b]) / 2, y + 0.2, text, ha="center", va="bottom", fontsize=9, color=INK)
        ax.plot([place[s] for s in stops], [y] * len(stops), linestyle="", marker="o", markersize=8, color="white", markeredgecolor=COLOR[line], markeredgewidth=2.0, zorder=3)
        ax.text(-0.2, y, f"line {line}", ha="right", va="center", fontsize=10, fontweight="bold", color=COLOR[line])
        ax.text(3.2, y, f"every {headway:g} min", ha="left", va="center", fontsize=9, color=INK)
    ax.set_xlim(-0.85, 4.05)
    ax.set_ylim(-1.0, 3.75)
    ax.axis("off")


def draw_graph(ax, labels, nodes=None, widths=None, attractive=None):
    """The graph of the strategies: each arc in its line's colour with its label of `labels` (as wide as its share
    of `widths`, an arc of no share dashed; an arc not in `attractive` grey and dashed), each stop as a circle with
    its name, each node on board as a small circle named beside it; `nodes` a text under each node."""
    from matplotlib.patches import FancyArrowPatch

    radius = {node: (13 if node not in ON_BOARD else 6) for node in NODES}  # points
    for k, ((a, b, line, _, _, bend), label) in enumerate(zip(ARCS, labels)):
        kept = attractive is None or attractive[k]
        share = None if widths is None else widths[k]
        color = COLOR[line] if kept else "0.6"
        width = (1.6 if share is None else 1.0 + 10.0 * share) if kept else 1.0
        style = "-" if kept and (share is None or share > 0) else (0, (4, 3))
        ax.add_patch(
            FancyArrowPatch(
                NODES[a], NODES[b], connectionstyle=f"arc3,rad={bend}", arrowstyle="-|>", mutation_scale=11,
                color=color, linewidth=width, linestyle=style, shrinkA=radius[a] + 2, shrinkB=radius[b] + 2, zorder=2,
            )
        )  # fmt: skip
        (x0, y0), (x1, y1) = NODES[a], NODES[b]
        cx, cy = (x0 + x1) / 2 + bend * (y1 - y0), (y0 + y1) / 2 - bend * (x1 - x0)  # the curve's control point
        at, dx, dy, align = LABEL_AT.get((a, b), (0.5, 0.0, 0.0, "center"))
        x = (1 - at) ** 2 * x0 + 2 * at * (1 - at) * cx + at**2 * x1 + dx
        y = (1 - at) ** 2 * y0 + 2 * at * (1 - at) * cy + at**2 * y1 + dy
        ax.text(x, y, label, ha=align, va="center", fontsize=8.5, color=INK if kept else "0.45", zorder=4, bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none"})
    for node, (x, y) in NODES.items():
        said = "" if nodes is None else nodes[node]
        if node in ON_BOARD:
            line, name = ON_BOARD[node]
            ax.plot([x], [y], marker="o", markersize=12, color="white", markeredgecolor=COLOR[line], markeredgewidth=2.2, zorder=5)
            name = f"{name}: {said}" if said else name
            ax.text(x + (0.14 if y > 0 else -0.14), y + (0.1 if y > 0 else -0.1), name, ha="left" if y > 0 else "right", va="center", fontsize=8.5, color=COLOR[line], fontweight="bold")
        else:
            ax.plot([x], [y], marker="o", markersize=26, color="#dbe7f5", markeredgecolor=INK, markeredgewidth=1.6, zorder=5)
            ax.text(x, y, node, ha="center", va="center", fontsize=11, fontweight="bold", color=INK, zorder=6)
            if said:
                dx, dy = BESIDE[node]
                ax.text(x + dx, y + dy, said, ha="center", va="center", fontsize=8.5, color=INK, fontweight="bold", zorder=6)
    ax.set_xlim(-0.5, 7.1)
    ax.set_ylim(-1.55, 2.1)
    ax.set_aspect("equal")
    ax.axis("off")


def _save(fig, name):
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def strategies_figures():
    """The example of Spiess and Florian (1989) in four figures: the lines; the graph of the strategies (step 0);
    the expected times found backward from D (step 1); the trips loaded forward from O (step 2)."""
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    draw_lines(ax)
    ax.set_title("Four lines between the stops O, X, Y and D, all running from left to right", fontsize=10)
    _save(fig, "transit_strategy_network.png")

    def step_0(minutes, boards, headway):
        if boards:
            return f"{minutes:g} min\nevery {headway:g}" if minutes > 0 else f"board\nevery {headway:g}"
        return f"{minutes:g} min\non board" if minutes > 0 else "alight"

    headway = {line: LINES[line][0] for line in LINES}
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    draw_graph(ax, [step_0(m, boards, headway[line]) for _, _, line, m, boards, _ in ARCS])
    ax.set_title("Step 0: the graph of the strategies; an arc that boards a line carries its headway (min)", fontsize=10)
    _save(fig, "transit_strategy_graph.png")

    def minutes(value):
        return f"{value:.2f}".rstrip("0").rstrip(".")

    # Each arc: its minutes ridden + the expected minutes from where it leads, the sum a stop compares.
    onward = [f"{m:g} + {minutes(EXPECTED[b])}" for _, b, _, m, _, _ in ARCS]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    draw_graph(ax, onward, nodes={node: minutes(value) + " min" for node, value in EXPECTED.items()}, attractive=ATTRACTIVE)
    ax.set_title("Step 1, backward from D: each arc's ride + the expected minutes from its end; each node's expected minutes to D", fontsize=10)
    _save(fig, "transit_strategy_backward.png")

    fig, (left, right) = plt.subplots(1, 2, figsize=(16.0, 4.8), gridspec_kw={"width_ratios": [1.3, 1.0]})
    draw_graph(left, [FRACTIONS[share] if share > 0 else "0" for share in SHARES], widths=SHARES, attractive=ATTRACTIVE)
    left.set_title("Step 2, forward from O: each arc's share of the trips", fontsize=10)
    draw_lines(right, VOLUMES)
    right.set_title("The volume of each line segment per traveller", fontsize=10)
    _save(fig, "transit_strategy_forward.png")


def check_strategy():
    """The volumes and the expected times from O, X and Y of the example by `omn.assign_transit`, against the numbers
    worked out by hand above, which the figures draw (a validation test checks the 17.5 minutes on line 2 at X)."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from test_transit import network_of, run, transit_of  # the tables of the validation test

    points = {"O": 0, "X": 100_000, "Y": 200_000, "D": 300_000}
    network = network_of(points, [("O", "X", True), ("X", "Y", True), ("Y", "D", True)], {stop: stop for stop in points})
    transit = transit_of(network, points, {line: (headway, 0.0, stops, minutes) for line, (headway, stops, minutes) in LINES.items()})
    result = run(network, transit, [("O", "D", "everyone", "transit", 1.0)])
    flow = result.lines.set_index(["line_id", "stop_id"])["flow"]
    found = {key: float(flow[key]) for key in VOLUMES}
    assert all(abs(found[key] - VOLUMES[key]) < 1e-12 for key in VOLUMES), found
    # the strategy's expected cost (`cost` is the cheapest single route since the skims of every pair)
    skims = run(network, transit, [(stop, "D", "everyone", "transit", 1.0) for stop in ("O", "X", "Y")]).skims.set_index("origin")["strategy_cost"]
    assert all(abs(float(skims[stop]) - EXPECTED[stop]) < 1e-9 for stop in ("O", "X", "Y")), skims
    return pd.concat([pd.Series(found), skims])


if __name__ == "__main__":
    print(check_strategy())
    strategies_figures()
    skims_figure()
    accessibility_figure()
    appraisal_figure()
    cases_figures()
    run_figures()
    print(f"written into {FIGURES}")
