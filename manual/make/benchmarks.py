"""The benchmark cases of the manual's page `benchmarks.ipynb`: fetching their files, and the functions the page
calls to run them and to judge the runs.

Usage: python benchmarks.py [--cache FOLDER]      fetches every file the page needs, and says what it fetched

The files come from the Transportation Networks for Research (github.com/bstabler/TransportationNetworks), always
at the one commit `COMMIT`, by `curl` from raw.githubusercontent.com. They are kept in a cache folder outside the
repository and never committed: the folder `--cache`, else the environment variable OPENMOBINET_BENCHMARKS, else
`openmobinet/benchmarks` in the user's cache folder (~/Library/Caches on macOS, %LOCALAPPDATA% on Windows,
$XDG_CACHE_HOME or ~/.cache elsewhere). A file already in the cache is not fetched again, so a change of `COMMIT`
needs an empty cache folder.

Nothing that judges openmobinet here is computed by openmobinet: the judges are the known flows (published, or for
the Braess example derived from its file by `braess_flows`), the published link costs and objectives, and the
relative gap, which `relative_gap` recomputes from the link flows with networkx's shortest paths.
"""

import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import openmobinet as omn

#: The commit of github.com/bstabler/TransportationNetworks the files are read at (the head of `master` on
#: 2026-12-04, last changed 2025-06-19).
COMMIT = "d1639b4ef218c17928ba573e806ddf8ba5e7ae6d"
RAW = "https://raw.githubusercontent.com/bstabler/TransportationNetworks"

#: The five cases: per case its folder in the repository and its files. `flow` is the published flow file.
NETWORKS = {
    "Braess-Example": {"net": "Braess_net.tntp", "trips": "Braess_trips.tntp"},
    "SiouxFalls": {"net": "SiouxFalls_net.tntp", "trips": "SiouxFalls_trips.tntp", "flow": "SiouxFalls_flow.tntp"},
    "Anaheim": {"net": "Anaheim_net.tntp", "trips": "Anaheim_trips.tntp", "flow": "Anaheim_flow.tntp"},
    "Chicago-Sketch": {"net": "ChicagoSketch_net.tntp", "trips": "ChicagoSketch_trips.tntp", "flow": "ChicagoSketch_flow.tntp"},
    "chicago-regional": {"net": "ChicagoRegional_net.tntp", "trips": "ChicagoRegional_trips.tntp", "flow": "ChicagoRegional_flow.tntp"},
}
#: The units of a case's free-flow times and lengths, where its folder's README gives them; else minutes and miles.
#: Only the Chicago networks' costs depend on a length.
UNITS = {
    "Anaheim": {"time_unit": "min", "length_unit": "ft"},
    "Chicago-Sketch": {"time_unit": "min", "length_unit": "mi"},
    "chicago-regional": {"time_unit": "min", "length_unit": "mi"},
}
#: What the table of the cases says of a unit beyond the one read, where the case's README says more: Sioux Falls'
#: times are in 0.01 h in the original network but usually read as minutes, and its lengths equal its times.
UNIT_NOTES = {"SiouxFalls": {"time_unit": "min (0.01 h originally)", "length_unit": "mi as read (equal to the times)"}}
#: The weights of a case's generalised cost, from its folder's README ("Generalized Cost Weights"): minutes per
#: unit of the file's toll column (cents) and minutes per mile. No file at `COMMIT` gives them in its header.
WEIGHTS = {"Chicago-Sketch": (0.02, 0.04), "chicago-regional": (0.1, 0.25)}
#: The optimal objective each README gives (in the file's units; Sioux Falls' in hundred thousands of them).
README_OBJECTIVE = {"SiouxFalls": 42.31335287107440 * 1e5, "Chicago-Sketch": 17313018.7387477, "chicago-regional": 30792611.3864393}
METRES_PER_MILE = 1609.344

#: The three methods of `omn.assign` for the user equilibrium of cars, and their names in the tables.
METHODS = {"msa": "successive averages", "frank_wolfe": "Frank-Wolfe", "biconjugate_frank_wolfe": "biconjugate Frank-Wolfe"}
#: The one setting of every run; every other setting keeps its default. A gap of 0 lets every method run to its
#: end (its 2 000 iterations or its 600 seconds), so that the methods are drawn over the same iterations.
SETTINGS = {"routes": "shortest", "gap": 0.0, "max_iterations": 2000, "max_seconds": 600, "threads": 0}
#: The relative gaps the compact table gives the iterations and the seconds to.
GAPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
#: The relative gaps the figures mark: the default `gap` of `omn.assign`, and the page's own level.
MARKED = (1e-4, 1e-6)
#: Below this relative gap a run is at the rounding of its numbers: the figures shade it where a run gets there.
ROUNDING = 1e-12
#: The machine the stored outputs were run on (change it when running the page elsewhere), and its threads.
MACHINE = "the laptop of Getting started (an Apple M2 Pro)"
THREADS = os.cpu_count()


# Fetching and reading.


def cache_folder(cache=None):
    """The folder the files are kept in: `cache`, else $OPENMOBINET_BENCHMARKS, else the user's cache folder."""
    if cache is not None:
        return Path(cache)
    if os.environ.get("OPENMOBINET_BENCHMARKS"):
        return Path(os.environ["OPENMOBINET_BENCHMARKS"])
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "openmobinet" / "benchmarks"


def fetch(network, cache=None):
    """The files of `network` in the cache, fetched with curl at `COMMIT` when missing: a dict from kind (`net`,
    `trips`, `flow`) to path."""
    folder = cache_folder(cache) / network
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for kind, name in NETWORKS[network].items():
        path = folder / name
        if not path.exists():
            part = path.with_name(name + ".part")
            url = f"{RAW}/{COMMIT}/{network}/{name}"
            subprocess.run(["curl", "--silent", "--show-error", "--fail", "--location", "--output", str(part), url], check=True)
            part.rename(path)
        paths[kind] = path
    return paths


def coefficients(network):
    """The coefficients of the class `everyone` whose cost is the case's published cost, in minutes: 1 on the time,
    the toll weight on the link column `toll` and the distance weight, per metre, on `length_m`."""
    toll, distance = WEIGHTS.get(network, (0.0, 0.0))
    found = {"car_drive_min": 1.0}
    if toll:
        found["car.toll"] = toll
    if distance:
        found["car.length_m"] = distance / METRES_PER_MILE
    return found


def load(network, cache=None):
    """The case of `network` (by `omn.convert.from_tntp`), the classes whose cost is the published one, and the
    known flows: a table in the order of the links with `flow` (vehicles per hour) and, from a published flow file,
    `cost` (the published cost at that flow, minutes). The Braess example's known flows are `braess_flows`."""
    files = fetch(network, cache)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)  # trips inside one zone: never assigned, and said below
        case = omn.convert.from_tntp(files["net"], files["trips"], **UNITS.get(network, {}))
    classes = omn.Classes({"everyone": {"coefficients": coefficients(network)}})
    known = read_flows(files["flow"], case.network.links) if "flow" in files else braess_flows(case)
    return case, classes, known


def _rows(path):
    """The data rows of a TNTP file as lists of fields: lines whose first field is a number."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.replace(";", " ").split()
        if fields and not line.lstrip().startswith(("~", "<")) and re.fullmatch(r"[-+0-9.eE]+", fields[0]):
            rows.append(fields)
    return rows


def read_flows(path, links):
    """The published flow and cost of every link, read from the flow file, whose lines follow the network file's
    links in their order."""
    table = pd.DataFrame([row[:4] for row in _rows(path)], columns=["upstream", "downstream", "flow", "cost"])
    same = (table["upstream"].to_numpy() == links["upstream"].to_numpy()) & (table["downstream"].to_numpy() == links["downstream"].to_numpy())
    if len(table) != len(links) or not same.all():
        raise ValueError(f"{Path(path).name}: its links are not those of the network file, in the same order")
    return table.assign(flow=pd.to_numeric(table["flow"]), cost=pd.to_numeric(table["cost"]))


def braess_flows(case):
    """The equilibrium of the Braess example, derived from its file's numbers. With power 1 each link's time is
    linear in its flow, t = t0 + (t0 * b / c) * x. The six trips from zone 1 to zone 2 have three routes, 1-3-2,
    1-4-2 and 1-3-4-2; if all three are used, their costs are equal, which with the trips' total gives three linear
    equations in the three route flows. Their solution, all three flows above zero, is the equilibrium. Returns the
    link flows (a table in the order of the links) with the route flows and their cost in `attrs`."""
    links = case.network.links
    if len(links) != 5 or not (links["bpr_beta"] == 1.0).all():
        raise ValueError("the Braess example's file is not the one this derivation is for")
    index = {(up, down): i for i, (up, down) in enumerate(zip(links["upstream"], links["downstream"]))}
    t0, b, c = (links[name].to_numpy(dtype=float) for name in ("car_time_min", "bpr_alpha", "capacity_veh_h"))
    fixed, slope = t0, t0 * b / c  # t = fixed + slope * x on every link
    routes = [["1", "3", "2"], ["1", "4", "2"], ["1", "3", "4", "2"]]
    uses = np.zeros((len(routes), len(links)))  # uses[r, a] = 1 when route r takes link a
    for r, nodes in enumerate(routes):
        for up, down in zip(nodes[:-1], nodes[1:]):
            uses[r, index[(up, down)]] = 1.0
    trips = float(case.demand.table["trips_per_h"].sum())
    # Route cost r = sum over its links of fixed + slope * (sum over routes s using the link of f_s).
    cost_matrix = uses @ np.diag(slope) @ uses.T  # d cost_r / d f_s
    cost_fixed = uses @ fixed
    # Equations: cost_0 - cost_1 = 0, cost_0 - cost_2 = 0, f_0 + f_1 + f_2 = trips.
    system = np.vstack([cost_matrix[0] - cost_matrix[1], cost_matrix[0] - cost_matrix[2], np.ones(3)])
    right = np.array([cost_fixed[1] - cost_fixed[0], cost_fixed[2] - cost_fixed[0], trips])
    route_flows = np.linalg.solve(system, right)
    if not (route_flows > 0).all():
        raise ValueError("the derivation assumes all three routes are used, and they are not")
    flow = uses.T @ route_flows
    table = pd.DataFrame({"upstream": links["upstream"], "downstream": links["downstream"], "flow": flow})
    table.attrs = {"routes": ["-".join(nodes) for nodes in routes], "route_flows": route_flows, "route_cost": float(cost_fixed[0] + cost_matrix[0] @ route_flows)}
    return table


def header(path, tag):
    """The value after `<tag>` in a TNTP file's metadata."""
    found = re.search(rf"<{tag}>\s*([^\s<]+)", Path(path).read_text(encoding="utf-8")[:4000])
    return float(found.group(1)) if found else np.nan


def networks_table(cache=None):
    """One row per case: its size from the files' headers, its known flows, its units and its weights."""
    rows = []
    for network, files in NETWORKS.items():
        paths = fetch(network, cache)
        units = UNIT_NOTES.get(network) or UNITS.get(network, {"time_unit": "min (not given)", "length_unit": "mi (not given)"})
        toll, distance = WEIGHTS.get(network, (0.0, 0.0))
        rows.append(
            {
                "case": network,
                "zones": int(header(paths["net"], "NUMBER OF ZONES")),
                "nodes": int(header(paths["net"], "NUMBER OF NODES")),
                "links": int(header(paths["net"], "NUMBER OF LINKS")),
                "first through node": int(header(paths["net"], "FIRST THRU NODE")),
                "trips (vehicles per hour)": _number(int(round(header(paths["trips"], "TOTAL OD FLOW")))),
                "known flows": "published" if "flow" in files else "derived on this page",
                "time unit": units["time_unit"],
                "length unit": units["length_unit"],
                "toll weight (min per cent)": f"{toll:g}",
                "distance weight (min per mile)": f"{distance:g}",
            }
        )
    return pd.DataFrame(rows).set_index("case")


# The judges: the cost, the objective and the relative gap, computed here without openmobinet.


def fixed_cost(links, coefficients):
    """The part of every link's cost that does not depend on its flow, in minutes: each `car.<column>` coefficient
    times its column."""
    cost = np.zeros(len(links))
    for name, value in coefficients.items():
        if name.startswith("car."):
            cost += value * links[name[len("car.") :]].to_numpy(dtype=float)
    return cost


def link_cost(links, coefficients, flow):
    """The cost of every link at the flows `flow`, in minutes: the time by the Bureau of Public Roads function with
    the link's own b and power, t0 * (1 + b * (x / c) ** power), plus `fixed_cost`."""
    t0, b, power, capacity = (links[name].to_numpy(dtype=float) for name in ("car_time_min", "bpr_alpha", "bpr_beta", "capacity_veh_h"))
    x = np.asarray(flow, dtype=float)
    return coefficients["car_drive_min"] * t0 * (1.0 + b * (x / capacity) ** power) + fixed_cost(links, coefficients)


def objective(links, coefficients, flow):
    """The objective the user equilibrium minimises: the sum over the links of the integral of the cost from 0 to
    the link's flow, in vehicle minutes per hour (Beckmann, McGuire and Winsten 1956)."""
    t0, b, power, capacity = (links[name].to_numpy(dtype=float) for name in ("car_time_min", "bpr_alpha", "bpr_beta", "capacity_veh_h"))
    x = np.asarray(flow, dtype=float)
    integral = coefficients["car_drive_min"] * t0 * x * (1.0 + b / (power + 1.0) * (x / capacity) ** power)
    return float(integral.sum() + x @ fixed_cost(links, coefficients))


def least_cost_total(network, demand, cost):
    """The sum over the pairs of zones of their trips times their least cost (a pair inside one zone counts 0), by
    networkx's shortest paths. No route passes through a node with `through = false`: such a node is split into
    a node that links enter, where routes end, and a node that links leave, where routes start. Parallel links
    count by the cheaper. Returns the sum and the trips of pairs without a route."""
    links, nodes = network.links, network.nodes
    through = dict(zip(nodes["node_id"], nodes["through"]))
    cheapest = {}
    for up, down, one in zip(links["upstream"], links["downstream"], cost):
        arc = (up if through[up] else ("leave", up), down if through[down] else ("enter", down))
        cheapest[arc] = min(one, cheapest.get(arc, np.inf))
    graph = nx.DiGraph()
    graph.add_weighted_edges_from((a, b, c) for (a, b), c in cheapest.items())
    table = demand.table
    table = table[(table["origin"] != table["destination"]) & (table["trips_per_h"] > 0)]
    node_of = dict(zip(network.zones["zone_id"], network.zones["node_id"]))
    total, lost = 0.0, 0.0
    for origin, rows in table.groupby("origin", sort=False):
        start = node_of[origin] if through[node_of[origin]] else ("leave", node_of[origin])
        least = nx.single_source_dijkstra_path_length(graph, start) if start in graph else {}
        ends = [node_of[d] if through[node_of[d]] else ("enter", node_of[d]) for d in rows["destination"]]
        costs = np.array([least.get(end, np.nan) for end in ends])
        trips = rows["trips_per_h"].to_numpy()
        total += float(trips[np.isfinite(costs)] @ costs[np.isfinite(costs)])
        lost += float(trips[~np.isfinite(costs)].sum())
    return total, lost


def relative_gap(case, coefficients, flow):
    """The relative gap of the link flows `flow`: (sum x * c - sum of trips * least cost) / sum x * c, the costs c
    at the flows x; the second sum is that of an all-or-nothing loading at those costs."""
    cost = link_cost(case.network.links, coefficients, flow)
    travelled = float(np.asarray(flow, dtype=float) @ cost)
    least, _ = least_cost_total(case.network, case.demand, cost)
    return (travelled - least) / travelled


def cost_table(cache=None):
    """Per case: how well the cost used here reproduces the published link costs and optimal objective, and the
    relative gap of the known flows under that cost and, for the cases with weights, under time alone."""
    rows = {}
    for network in NETWORKS:
        case, classes, known = load(network, cache)
        links, flow = case.network.links, known["flow"].to_numpy()
        cost = classes["everyone"]["coefficients"]
        readme = README_OBJECTIVE.get(network)
        published = "cost" in known.columns
        rows[network] = {
            "largest difference of the published link cost from the cost used here (min)": _number(float(np.abs(known["cost"] - link_cost(links, cost, flow)).max())) if published else "no published costs",
            "objective of the known flows (veh min/h)": f"{objective(links, cost, flow):,.4f}".replace(",", " "),
            "optimal objective in the README (veh min/h)": f"{readme:,.4f}".replace(",", " ") if readme else "not given",
            "relative gap of the known flows (none)": _gap(relative_gap(case, cost, flow)),
            "the same, with the cost time alone (none)": _gap(relative_gap(case, {"car_drive_min": 1.0}, flow)) if network in WEIGHTS else "",
        }
    return pd.DataFrame(rows).T.rename_axis("case")


# The runs and their tables.


def flows_of(result, links):
    """A run's flow on every link, in the order of the links table."""
    return result.links.set_index("link_id")["flow"].reindex(links["link_id"]).to_numpy(dtype=float)


def differences(flow, known):
    """How far a run's link flows are from the known flows: the least, the largest and the mean absolute difference
    over all links (vehicles per hour); the same in per cent of the known flow, and the share of links more than 1 %
    away, over the links whose known flow is above 1 vehicle per hour."""
    gap = np.abs(flow - known)
    above = known > 1.0
    per_cent = 100.0 * gap[above] / known[above]
    return {
        "veh/h": {"least": float(gap.min()), "largest": float(gap.max()), "mean": float(gap.mean())},
        "%": {"least": float(per_cent.min()), "largest": float(per_cent.max()), "mean": float(per_cent.mean())},
        "more than 1 % away": float(100.0 * np.mean(per_cent > 1.0)),
    }


def measure(network, cache=None):
    """Run the three methods on `network` with `SETTINGS` and judge each run at its stop. Returns a dict: `network`,
    `size` (a sentence), `iterations` (each method's iterations table) and `runs` (per method: what stopped it, its
    iterations and seconds, its relative gap by openmobinet and recomputed here, its differences from the known
    flows). Each run is judged and let go before the next starts: a run of a large network holds much."""
    case, classes, known = load(network, cache)
    cost, links, target = classes["everyone"]["coefficients"], case.network.links, known["flow"].to_numpy()
    trips = float(case.demand.table["trips_per_h"].sum())
    found = {
        "network": network,
        "size": f"{len(case.network.zones)} zones, {len(case.network.nodes)} nodes, {len(links)} links, {_number(int(round(trips)))} trips per hour",
        "iterations": {},
        "runs": [],
    }
    for method, name in METHODS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", omn.TableWarning)  # a gap not reached: in the table, as `stopped_by`
            result = omn.assign(case.network, case.demand, classes, mode="car", method=method, **SETTINGS)
        flow, last = flows_of(result, links), result.iterations.iloc[-1]
        found["iterations"][name] = result.iterations
        found["runs"].append(
            {
                "method": name,
                "stopped by": result.record["found"]["stopped_by"],
                "iterations": int(last["iteration"]),
                "seconds": float(last["seconds"]),
                "gap": float(last["gap"]),
                "gap recomputed": relative_gap(case, cost, flow),
                "differences": differences(flow, target),
                "reached": {level: _first(result.iterations, level) for level in GAPS},
            }
        )
        del result
    return found


def _first(iterations, level):
    """The first iteration whose relative gap is `level` or less, and its seconds; (None, None) when none is."""
    first = iterations[iterations["gap"] <= level].head(1)
    if len(first) == 0:
        return None, None
    return int(first["iteration"].iloc[0]), float(first["seconds"].iloc[0])


def _number(value, digits=3):
    """A number for a table: blank when missing; a whole number in full; else `digits` significant digits (all the
    digits before the point, at least), with a power of ten only below 0.001; spaces between thousands."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    if isinstance(value, (int, np.integer)):
        return f"{value:,}".replace(",", " ")
    if value != 0 and abs(value) < 1e-3:
        return f"{value:.{digits - 1}e}"
    if abs(value) >= 1:
        decimals = digits - len(str(int(abs(value))))
    else:
        decimals = digits - 1 - int(np.floor(np.log10(abs(value)))) if value != 0 else 0
    return f"{value:,.{max(decimals, 0)}f}".replace(",", " ")


def _gap(value):
    """A relative gap for a table: blank when missing, else with a power of ten."""
    return "" if value is None or not np.isfinite(value) else f"{value:.2e}"


def _seconds():
    """The unit of every run time: seconds of one run, on which machine, with how many threads."""
    return f"s, one run on {MACHINE} with {THREADS} threads"




def _row(one):
    """The columns of a run's row: what stopped it and the judges, at its stop."""
    found = one["differences"]
    return {
        ("the stop", "stopped by (setting)"): one["stopped by"],
        ("the stop", "first iteration at a relative gap of 1e-6 (iterations)"): _number(one["reached"][1e-6][0]) or "not reached",
        ("the stop", "iterations run (iterations)"): _number(one["iterations"]),
        ("the stop", f"time to the stop ({_seconds()})"): _number(one["seconds"]),
        ("relative gap at the stop (none)", "by openmobinet"): _gap(one["gap"]),
        ("relative gap at the stop (none)", "recomputed here with networkx"): _gap(one["gap recomputed"]),
        ("difference from the known flow over all links (veh/h)", "least"): _number(found["veh/h"]["least"]),
        ("difference from the known flow over all links (veh/h)", "largest"): _number(found["veh/h"]["largest"]),
        ("difference from the known flow over all links (veh/h)", "mean"): _number(found["veh/h"]["mean"]),
        ("difference over links with a known flow above 1 veh/h (% of the known flow)", "least"): _number(found["%"]["least"]),
        ("difference over links with a known flow above 1 veh/h (% of the known flow)", "largest"): _number(found["%"]["largest"]),
        ("difference over links with a known flow above 1 veh/h (% of the known flow)", "mean"): _number(found["%"]["mean"]),
        ("links with a known flow above 1 veh/h", "more than 1 % from the known flow (% of these links)"): _number(found["more than 1 % away"]),
    }


def _table(rows, index):
    table = pd.DataFrame(rows)
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table.set_index(index).rename_axis([name[0] for name in index] if len(index) > 1 else index[0][0])


def run_table(found):
    """The case's table: one row per method, judged at the stop of its run."""
    return _table([{("method", ""): one["method"], **_row(one)} for one in found["runs"]], [("method", "")])


def summary(founds):
    """The table over all cases: one row per case and method, with the columns of `run_table`."""
    rows = [{("case", ""): found["network"], ("method", ""): one["method"], **_row(one)} for found in founds for one in found["runs"]]
    return _table(rows, [("case", ""), ("method", "")])


def levels_table(founds):
    """The iterations and the seconds each run needed to reach each relative gap of `GAPS` (blank: not reached
    before its stop)."""
    rows = []
    for found in founds:
        for one in found["runs"]:
            row = {("case", ""): found["network"], ("method", ""): one["method"]}
            for level in GAPS:
                row[("iterations to the relative gap (iterations)", f"{level:.0e}")] = _number(one["reached"][level][0])
            for level in GAPS:
                row[(f"seconds to the relative gap ({_seconds()})", f"{level:.0e}")] = _number(one["reached"][level][1])
            rows.append(row)
    return _table(rows, [("case", ""), ("method", "")])


def _show(table):
    try:
        from IPython.display import display

        display(table)
    except ImportError:
        print(table.to_string())


def _say(text):
    try:
        from IPython.display import Markdown, display

        display(Markdown(text))
    except ImportError:
        print(text)


def convergence_figure(found, points=False):
    """The relative gap by iteration of the three runs, drawn by `omn.plot.convergence`, one line per method; a
    grey horizontal line at each gap of `MARKED` (dashed 1e-4, dotted 1e-6), and a vertical line of the same kind,
    in the method's colour, at the first iteration each method reached it; the gaps below `ROUNDING` shaded where a
    run gets there. With `points`, each iteration is a point of its own, not joined to the next, over a logarithmic
    axis of iterations: for a run whose gap swings from one iteration to the next."""
    import matplotlib.pyplot as plt

    table = pd.concat([iterations.assign(model=method) for method, iterations in found["iterations"].items()])
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ax = omn.plot.convergence(omn.Result({}, iterations=table))
    methods = list(ax.get_lines())
    for line in methods:  # thousands of iterations: a plain line, without a marker at each; or a point each
        if points:
            line.set_linestyle("")
            line.set_marker("o")
            line.set_markersize(2.4)
            line.set_markeredgewidth(0)
        else:
            line.set_marker("")
            line.set_linewidth(1.4)
    colors = {line.get_label(): line.get_color() for line in methods}
    for level, style in zip(MARKED, ("--", ":")):
        ax.axhline(level, color="0.45", linestyle=style, linewidth=1.0)
        for method, iterations in found["iterations"].items():
            reached = iterations[iterations["gap"] <= level]
            if len(reached):
                ax.axvline(reached["iteration"].iloc[0], color=colors[method], linestyle=style, linewidth=1.0)
    marks = [Line2D([], [], color="0.45", linestyle=style, linewidth=1.0, label=f"gap {level:.6f}".rstrip("0") + ", and where first reached") for level, style in zip(MARKED, ("--", ":"))]
    if (table["gap"] < ROUNDING).any():
        bottom = ax.get_ylim()[0]
        ax.axhspan(bottom, ROUNDING, color="0.9", zorder=0)
        ax.set_ylim(bottom, None)
        marks.append(Patch(color="0.9", label=f"below {ROUNDING:g}: the rounding of the numbers"))
    if points:
        ax.set_xscale("log")
        ax.legend(handles=[*methods, *marks], fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), markerscale=3)
    else:
        ax.legend(handles=[*methods, *marks], fontsize=8, frameon=False, loc="upper right")
    ax.set_ylabel("relative gap (none)")
    ax.set_title(f"{found['network']}: the relative gap by iteration")
    plt.show()


def report(network, cache=None, points=False):
    """Run the three methods on `network`, then show its figure (`points`: as `convergence_figure` says) and its
    table. Returns what `measure` found."""
    found = measure(network, cache)
    _say(f"**{network}**: {found['size']}.")
    convergence_figure(found, points)
    _show(run_table(found))
    return found


def show_braess(cache=None):
    """The Braess example's equilibrium as `braess_flows` derives it: the route flows, their cost, the link flows."""
    case, _, known = load("Braess-Example", cache)
    attrs = known.attrs
    routes = ", ".join(f"{route}: {flow:.10f}" for route, flow in zip(attrs["routes"], attrs["route_flows"]))
    links = ", ".join(f"{up}-{down}: {flow:.10f}" for up, down, flow in zip(known["upstream"], known["downstream"], known["flow"]))
    _say(f"Route flows (veh/h): {routes}; each route costs {attrs['route_cost']:.10f} min. Link flows (veh/h): {links}.")


if __name__ == "__main__":
    given = sys.argv[sys.argv.index("--cache") + 1] if "--cache" in sys.argv else None
    for name in NETWORKS:
        files = fetch(name, given)
        sizes = ", ".join(f"{path.name} ({path.stat().st_size / 1e6:.1f} MB)" for path in files.values())
        print(f"{name}: {sizes}")
