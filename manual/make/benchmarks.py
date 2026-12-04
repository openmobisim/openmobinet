"""The benchmark networks of the manual's page `benchmarks.ipynb`: fetching their files, and the functions the page
calls to run them and to compare the runs with the published flows.

Usage: python benchmarks.py [--cache FOLDER]      fetches every file the page needs, and says what it fetched

The files come from the Transportation Networks for Research (github.com/bstabler/TransportationNetworks), always
at the one commit `COMMIT`, by `curl` from raw.githubusercontent.com. They are kept in a cache folder outside the
repository and never committed: the folder `--cache`, else the environment variable OPENMOBINET_BENCHMARKS, else
`openmobinet/benchmarks` in the user's cache folder (~/Library/Caches on macOS, %LOCALAPPDATA% on Windows,
$XDG_CACHE_HOME or ~/.cache elsewhere). A file already in the cache is not fetched again, so a change of `COMMIT`
needs an empty cache folder.

Nothing that judges openmobinet here is computed by openmobinet: the judges are the published flows, the published
link costs and the definition of the relative gap, which `relative_gap` computes with networkx's shortest paths.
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

#: Per network: its folder in the repository and its files. `flow` is the published flow file, where there is one.
NETWORKS = {
    "SiouxFalls": {"net": "SiouxFalls_net.tntp", "trips": "SiouxFalls_trips.tntp", "flow": "SiouxFalls_flow.tntp"},
    "Anaheim": {"net": "Anaheim_net.tntp", "trips": "Anaheim_trips.tntp", "flow": "Anaheim_flow.tntp"},
    "Barcelona": {"net": "Barcelona_net.tntp", "trips": "Barcelona_trips.tntp", "flow": "Barcelona_flow.tntp"},
    "Winnipeg": {"net": "Winnipeg_net.tntp", "trips": "Winnipeg_trips.tntp", "flow": "Winnipeg_flow.tntp"},
    "Chicago-Sketch": {"net": "ChicagoSketch_net.tntp", "trips": "ChicagoSketch_trips.tntp", "flow": "ChicagoSketch_flow.tntp"},
    "chicago-regional": {"net": "ChicagoRegional_net.tntp", "trips": "ChicagoRegional_trips.tntp", "flow": "ChicagoRegional_flow.tntp"},
    "Braess-Example": {"net": "Braess_net.tntp", "trips": "Braess_trips.tntp"},
    "Eastern-Massachusetts": {"net": "EMA_net.tntp", "trips": "EMA_trips.tntp"},
    "Berlin-Mitte-Center": {"net": "berlin-mitte-center_net.tntp", "trips": "berlin-mitte-center_trips.tntp"},
    "Austin": {"net": "Austin_net.tntp", "trips": "Austin_trips_am.tntp"},
    "Philadelphia": {"net": "Philadelphia_net.tntp", "trips": "Philadelphia_trips.tntp"},
}
#: The units of a network's free-flow times and lengths, where its folder's README gives them; else minutes and
#: miles. Only the Chicago networks' costs depend on a length.
UNITS = {
    "Anaheim": {"time_unit": "min", "length_unit": "ft"},
    "Chicago-Sketch": {"time_unit": "min", "length_unit": "mi"},
    "chicago-regional": {"time_unit": "min", "length_unit": "mi"},
    "Eastern-Massachusetts": {"time_unit": "h", "length_unit": "mi"},
    "Philadelphia": {"time_unit": "min", "length_unit": "mi"},
}
#: The weights of a network's generalised cost, from its folder's README ("Generalized Cost Weights"): minutes per
#: unit of the file's toll column (cents) and minutes per mile. No file at `COMMIT` gives them in its header.
WEIGHTS = {"Chicago-Sketch": (0.02, 0.04), "chicago-regional": (0.1, 0.25), "Philadelphia": (0.055, 0.0)}
#: The optimal objective each README gives (in the file's units; Sioux Falls' in hundred thousands of them).
README_OBJECTIVE = {
    "SiouxFalls": 42.31335287107440 * 1e5,
    "Barcelona": 1265654.92203176,
    "Winnipeg": 827911.494629963,
    "Chicago-Sketch": 17313018.7387477,
    "chicago-regional": 30792611.3864393,
}
METRES_PER_MILE = 1609.344

#: The three methods of `omn.assign` for the user equilibrium of cars, and their names in the tables.
METHODS = {"msa": "successive averages", "frank_wolfe": "Frank-Wolfe", "biconjugate_frank_wolfe": "biconjugate Frank-Wolfe"}
#: The settings of every run, the same on every network.
SETTINGS = {"gap": 1e-6, "max_iterations": 2000, "threads": 0}
#: A gap first reached after this many seconds counts as not reached (openmobinet has no setting for a time limit).
TIME_LIMIT_S = 600.0
#: The relative gaps the tables report the iterations and the seconds to.
GAPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
#: The kind of machine the stored outputs were run on (change it when running the page elsewhere), and its threads.
MACHINE = "an Apple-silicon laptop"
THREADS = os.cpu_count()


# Fetching.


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


# Reading.


def coefficients(network):
    """The coefficients of the class `everyone` whose cost is the network's published cost, in minutes: 1 on the
    time, the toll weight on the link column `toll` and the distance weight, per metre, on `length_m`."""
    toll, distance = WEIGHTS.get(network, (0.0, 0.0))
    found = {"car_drive_min": 1.0}
    if toll:
        found["car.toll"] = toll
    if distance:
        found["car.length_m"] = distance / METRES_PER_MILE
    return found


def load(network, cache=None):
    """The case of `network` (by `omn.convert.from_tntp`), the classes whose cost is the published one, and the
    published flows and link costs (a table in the order of the links; None without a flow file)."""
    files = fetch(network, cache)
    case = omn.convert.from_tntp(files["net"], files["trips"], **UNITS.get(network, {}))
    classes = omn.Classes({"everyone": {"coefficients": coefficients(network)}})
    published = read_flows(files["flow"], case.network.links) if "flow" in files else None
    return case, classes, published


def _rows(path):
    """The data rows of a TNTP file as lists of fields: lines whose first field is a number."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.replace(";", " ").split()
        if fields and not line.lstrip().startswith(("~", "<")) and re.fullmatch(r"[-+0-9.eE]+", fields[0]):
            rows.append(fields)
    return rows


def read_flows(path, links):
    """The published flow (`flow`, in the trips file's unit per hour) and cost (`cost`, in minutes) of every link,
    read from the flow file, whose lines follow the network file's links in their order."""
    table = pd.DataFrame([row[:4] for row in _rows(path)], columns=["upstream", "downstream", "flow", "cost"])
    same = (table["upstream"].to_numpy() == links["upstream"].to_numpy()) & (table["downstream"].to_numpy() == links["downstream"].to_numpy())
    if len(table) != len(links) or not same.all():
        raise ValueError(f"{Path(path).name}: its links are not those of the network file, in the same order")
    return table.assign(flow=pd.to_numeric(table["flow"]), cost=pd.to_numeric(table["cost"]))


def header(path, tag):
    """The value after `<tag>` in a TNTP file's metadata."""
    found = re.search(rf"<{tag}>\s*([^\s<]+)", Path(path).read_text(encoding="utf-8")[:4000])
    return float(found.group(1)) if found else np.nan


def networks_table(cache=None):
    """One row per network: its size from the files' headers, its published flows, its units and its weights."""
    rows = []
    for network, files in NETWORKS.items():
        paths = fetch(network, cache)
        units = UNITS.get(network, {"time_unit": "min (not given)", "length_unit": "mi (not given)"})
        toll, distance = WEIGHTS.get(network, (0.0, 0.0))
        rows.append(
            {
                "network": network,
                "zones": int(header(paths["net"], "NUMBER OF ZONES")),
                "nodes": int(header(paths["net"], "NUMBER OF NODES")),
                "links": int(header(paths["net"], "NUMBER OF LINKS")),
                "first through node": int(header(paths["net"], "FIRST THRU NODE")),
                "trips (vehicles per hour; per day for Philadelphia)": f"{header(paths['trips'], 'TOTAL OD FLOW'):,.0f}".replace(",", " "),
                "published flows": "yes" if "flow" in files else "no",
                "time unit": units["time_unit"],
                "length unit": units["length_unit"],
                "toll weight (min per cent)": f"{toll:g}",
                "distance weight (min per mile)": f"{distance:g}",
            }
        )
    return pd.DataFrame(rows).set_index("network")


# The judges: the published cost, the objective and the relative gap, computed here without openmobinet.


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
    return gap_and_bound(case, coefficients, flow)[0]


def gap_and_bound(case, coefficients, flow):
    """The relative gap of the link flows `flow`, and a lower bound on the least objective of any assignment of the
    case's trips: the objective at `flow` minus (sum x * c - sum of trips * least cost). The objective is convex
    and sum x * c - sum y * c is the most it can fall along a straight line from x (Frank and Wolfe 1956)."""
    cost = link_cost(case.network.links, coefficients, flow)
    travelled = float(np.asarray(flow, dtype=float) @ cost)
    least, _ = least_cost_total(case.network, case.demand, cost)
    return (travelled - least) / travelled, objective(case.network.links, coefficients, flow) - (travelled - least)


# Runs and their tables.


def flows_of(result, links):
    """A run's flow on every link, in the order of the links table."""
    return result.links.set_index("link_id")["flow"].reindex(links["link_id"]).to_numpy(dtype=float)


def reached(iterations, level):
    """The first iteration whose relative gap is `level` or less, and its seconds; (None, None) when there is none,
    or when it came after `TIME_LIMIT_S`."""
    first = iterations[iterations["gap"] <= level].head(1)
    if len(first) == 0 or first["seconds"].iloc[0] > TIME_LIMIT_S:
        return None, None
    return int(first["iteration"].iloc[0]), float(first["seconds"].iloc[0])


def differences(flow, published):
    """How far a run's link flows are from the published ones: the largest and the mean absolute difference over
    all links (vehicles per hour), the same in per cent of the published flow over the links whose published flow
    is above 1 vehicle per hour, and the share of those links within 1 %."""
    gap = np.abs(flow - published)
    above = published > 1.0
    per_cent = 100.0 * gap[above] / published[above]
    return {
        "largest (veh/h)": float(gap.max()),
        "mean (veh/h)": float(gap.mean()),
        "largest (% of the published flow)": float(per_cent.max()),
        "mean (% of the published flow)": float(per_cent.mean()),
        "links within 1 % (% of the links)": float(100.0 * np.mean(per_cent <= 1.0)),
    }


def measure(network, cache=None):
    """Run the three methods on `network` with `SETTINGS`, and measure each run against the judges. Returns a dict:
    `network`, `size` (a sentence), `iterations` (each method's iterations table), `runs` (per method: the first
    iteration and seconds at each of `GAPS`, the end of the run, the differences from the published flows),
    `published` (the published flows' relative gap and objective, or None) and `warnings` (what openmobinet said).
    Each run is measured and let go before the next starts: a run of a large network holds much."""
    said = set()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        case, classes, published = load(network, cache)
    said |= {str(one.message) for one in caught}
    cost, links = classes["everyone"]["coefficients"], case.network.links
    trips = float(case.demand.table["trips_per_h"].sum())
    table = case.demand.table
    between = float(table["trips_per_h"][table["origin"] != table["destination"]].sum())  # trips between two zones
    found = {
        "network": network,
        "size": f"{len(case.network.zones)} zones, {len(case.network.nodes)} nodes, {len(links)} links, {_trips(trips)} trips",
        "iterations": {},
        "runs": [],
        "published": None,
    }
    if published is not None:
        flow = published["flow"].to_numpy()
        found["published"] = {"gap": relative_gap(case, cost, flow), "objective": objective(links, cost, flow), "above_1": int((flow > 1.0).sum())}
    for method, name in METHODS.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = omn.assign(case.network, case.demand, classes, mode="car", method=method, **SETTINGS)
        said |= {str(one.message) for one in caught}
        flow, last = flows_of(result, links), result.iterations.iloc[-1]
        found["iterations"][name] = result.iterations
        one = {
            "method": name,
            "reached": {level: reached(result.iterations, level) for level in GAPS},
            "iterations": int(last["iteration"]),
            "gap": float(last["gap"]),
            "objective": float(last["objective"]),
            "seconds": float(result.record["seconds"]),
        }
        del result
        one["gap recomputed"], one["lower bound"] = gap_and_bound(case, cost, flow)
        one["mean time"] = float(flow @ link_cost(links, {"car_drive_min": 1.0}, flow)) / between
        if published is not None:
            one["differences"] = differences(flow, published["flow"].to_numpy())
        found["runs"].append(one)
    found["warnings"] = sorted(said)
    return found


def _trips(trips):
    """A number of trips: whole when it is, else with one decimal."""
    return _number(int(trips)) if float(trips).is_integer() else f"{trips:,.1f}".replace(",", " ")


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
    """The unit of every run time: seconds, on which machine, with how many threads."""
    return f"s, on {MACHINE} with {THREADS} threads"


def levels_table(found):
    """Per relative gap of `GAPS`: the iterations and the seconds each method needed to reach it."""
    columns = {}
    for one in found["runs"]:
        columns[(one["method"], "iterations")] = [_number(one["reached"][level][0]) for level in GAPS]
        columns[(one["method"], f"seconds ({_seconds()})")] = [_number(one["reached"][level][1]) for level in GAPS]
    return pd.DataFrame(columns, index=pd.Index([f"{level:.0e}" for level in GAPS], name="relative gap reached (none)"))


def end_table(found):
    """Per method: the end of its run."""
    best = found["published"]["objective"] if found["published"] else None
    rows = {}
    for one in found["runs"]:
        rows[one["method"]] = {
            "iterations": _number(one["iterations"]),
            "relative gap, by openmobinet (none)": _gap(one["gap"]),
            "relative gap, recomputed here (none)": _gap(one["gap recomputed"]),
            "objective, by openmobinet (veh min/h)": _number(one["objective"], 7),
            "lower bound on the least objective, computed here (veh min/h)": _number(one["lower bound"], 7),
        }
        if best is not None:
            rows[one["method"]]["objective above that of the published flows (%)"] = _number(100.0 * (one["objective"] - best) / best)
        rows[one["method"]]["mean time of a trip between two zones, computed here (min)"] = _number(one["mean time"])
        rows[one["method"]][f"run time ({_seconds()})"] = _number(one["seconds"])
    return pd.DataFrame(rows).T.rename_axis("method")


def differences_table(found):
    """Per method: how far its link flows are from the published flows at the end of its run."""
    rows = {one["method"]: {f"difference from the published flow: {name}": _number(value) for name, value in one["differences"].items()} for one in found["runs"]}
    return pd.DataFrame(rows).T.rename_axis("method")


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


def convergence_figure(found):
    """The relative gap by iteration of the three runs, drawn by `omn.plot.convergence`, one line per method."""
    import matplotlib.pyplot as plt

    table = pd.concat([iterations.assign(model=method) for method, iterations in found["iterations"].items()])
    ax = omn.plot.convergence(omn.Result({}, iterations=table))
    ax.set_ylabel("relative gap (none)")
    ax.set_title(f"{found['network']}: the relative gap of the user equilibrium by iteration")
    plt.show()


def report(network, cache=None):
    """Run the three methods on `network`, then show the figure and the tables. Returns what `measure` found."""
    found = measure(network, cache)
    _say(f"**{network}**: {found['size']}.")
    convergence_figure(found)
    _say(f"The iterations and the seconds each method needed to reach each relative gap (blank: not reached within "
         f"{_number(SETTINGS['max_iterations'])} iterations and {TIME_LIMIT_S:.0f} s; the seconds count from the start of the "
         f"equilibrium's first iteration).")
    _show(levels_table(found))
    _say("The end of each run: the relative gap as openmobinet gives it and as recomputed here from the run's link "
         "flows by networkx's shortest paths; the objective the equilibrium minimises, and a lower bound on its "
         "least value over every assignment of the trips, computed here; the mean time of a trip; the run's time.")
    _show(end_table(found))
    if found["published"]:
        _say(f"The difference of each run's link flows from the published flows at the end of the run (in veh/h over "
             f"all links; in per cent of the published flow over the {found['published']['above_1']} links whose "
             f"published flow is above 1 veh/h). The published flows themselves have a relative gap of "
             f"{found['published']['gap']:.2e}, recomputed here.")
        _show(differences_table(found))
    if found["warnings"]:
        _say("openmobinet warned: " + " ".join(f"({i}) {message}" for i, message in enumerate(found["warnings"], 1)))
    return found


def summary(founds):
    """The one table over all networks: a row per network and method."""
    rows = []
    for found in founds:
        for one in found["runs"]:
            row = {("network", ""): found["network"], ("method", ""): one["method"]}
            for level in GAPS:
                row[("iterations to the relative gap (iterations)", f"{level:.0e}")] = _number(one["reached"][level][0])
            for level in GAPS:
                row[(f"seconds to the relative gap ({_seconds()})", f"{level:.0e}")] = _number(one["reached"][level][1])
            row[("end of the run", "iterations")] = _number(one["iterations"])
            row[("end of the run", "relative gap, recomputed (none)")] = _gap(one["gap recomputed"])
            for name, value in one.get("differences", {}).items():
                row[("difference from the published flows at the end of the run", name)] = _number(value)
            published = found["published"]
            row[("published flows", "relative gap (none)")] = _gap(published["gap"]) if published else "no published flows"
            rows.append(row)
    table = pd.DataFrame(rows).fillna("")
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table.set_index([("network", ""), ("method", "")]).rename_axis(["network", "method"])


def flows_by_gap(network, gaps=(1e-4, 1e-5, 1e-6, 1e-7, 1e-8), cache=None):
    """How far the link flows of biconjugate Frank-Wolfe are from the published flows as the relative gap falls:
    one run per gap (at most 50 000 iterations), the differences over the links whose cost depends on their flow
    and over those whose cost does not (b or power zero), and the largest difference of a link's cost from its
    cost at the published flows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)  # the network's report shows them
        case, classes, published = load(network, cache)
    links, cost = case.network.links, classes["everyone"]["coefficients"]
    target = published["flow"].to_numpy()
    constant = ((links["bpr_alpha"] == 0) | (links["bpr_beta"] == 0)).to_numpy()
    rows = []
    for gap in gaps:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", omn.TableWarning)
            result = omn.assign(case.network, case.demand, classes, mode="car", method="biconjugate_frank_wolfe", gap=gap, max_iterations=50_000)
        flow, last = flows_of(result, links), result.iterations.iloc[-1]
        row = {
            ("run", "relative gap reached (none)"): _gap(last["gap"]),
            ("run", "iterations"): _number(int(last["iteration"])),
            ("run", f"run time ({_seconds()})"): _number(float(result.record["seconds"])),
        }
        for kind, these in (("links whose cost depends on flow", ~constant), ("links whose cost does not", constant)):
            if these.any():
                found = differences(flow[these], target[these])
                row[(kind, "links")] = _number(int(these.sum()))
                for name in ("largest (veh/h)", "mean (% of the published flow)", "links within 1 % (% of the links)"):
                    row[(kind, name)] = _number(found[name])
        row[("all links", "largest difference of a cost (min)")] = _number(float(np.abs(link_cost(links, cost, flow) - link_cost(links, cost, target)).max()))
        rows.append(row)
    table = pd.DataFrame(rows)
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table.set_index(pd.Index([f"{gap:.0e}" for gap in gaps], name="relative gap asked (none)"))


def scaled_demand(network, shares=(1.0, 0.5, 0.25), max_iterations=500, cache=None):
    """Biconjugate Frank-Wolfe on `network` with its trips times each of `shares`, at most `max_iterations`
    iterations each: the iterations to each relative gap, the gap at the end, the largest flow over capacity, and
    the mean time of a trip between two zones (computed here from the link flows)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)  # the network's report shows them
        case, classes, _ = load(network, cache)
    links = case.network.links
    rows = []
    for share in shares:
        table = case.demand.table
        table["trips_per_h"] *= share
        between = float(table["trips_per_h"][table["origin"] != table["destination"]].sum())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", omn.TableWarning)
            demand = omn.Demand.from_table(table, case.network)
            result = omn.assign(case.network, demand, classes, mode="car", method="biconjugate_frank_wolfe", gap=1e-6, max_iterations=max_iterations)
        flow = flows_of(result, links)
        row = {"share of the trips (none)": f"{share:g}"}
        for level in GAPS[:4]:
            first = result.iterations[result.iterations["gap"] <= level].head(1)
            row[f"iterations to the relative gap {level:.0e} (iterations)"] = _number(int(first["iteration"].iloc[0])) if len(first) else ""
        row["iterations run (iterations)"] = _number(int(result.iterations["iteration"].iloc[-1]))
        row["relative gap at the end (none)"] = _gap(float(result.iterations["gap"].iloc[-1]))
        row["largest flow over capacity (none)"] = _number(float(np.max(flow / links["capacity_veh_h"].to_numpy(dtype=float))))
        row["mean time of a trip between two zones (min)"] = _number(float(flow @ link_cost(links, {"car_drive_min": 1.0}, flow)) / between)
        rows.append(row)
    return pd.DataFrame(rows).set_index("share of the trips (none)")


def cost_table(cache=None):
    """Per network with published flows: how well the cost used here reproduces the published link costs and the
    published optimal objective, and the relative gap of the published flows under that cost and, for the networks
    with weights, under time alone. All computed from the files, without openmobinet's assignment."""
    rows = {}
    for network, files in NETWORKS.items():
        if "flow" not in files:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", omn.TableWarning)  # each network's report shows them
            case, classes, published = load(network, cache)
        links, flow = case.network.links, published["flow"].to_numpy()
        cost = classes["everyone"]["coefficients"]
        readme = README_OBJECTIVE.get(network)
        rows[network] = {
            "largest difference of the published link cost from the cost used here (min)": _number(float(np.abs(published["cost"] - link_cost(links, cost, flow)).max())),
            "objective of the published flows (veh min/h)": f"{objective(links, cost, flow):,.4f}".replace(",", " "),
            "optimal objective in the README (veh min/h)": f"{readme:,.4f}".replace(",", " ") if readme else "not given",
            "relative gap of the published flows (none)": _gap(relative_gap(case, cost, flow)),
            "the same, with the cost time alone (none)": _gap(relative_gap(case, {"car_drive_min": 1.0}, flow)) if network in WEIGHTS else "",
        }
    return pd.DataFrame(rows).T.rename_axis("network")


if __name__ == "__main__":
    given = sys.argv[sys.argv.index("--cache") + 1] if "--cache" in sys.argv else None
    for name in NETWORKS:
        files = fetch(name, given)
        sizes = ", ".join(f"{path.name} ({path.stat().st_size / 1e6:.1f} MB)" for path in files.values())
        print(f"{name}: {sizes}")
