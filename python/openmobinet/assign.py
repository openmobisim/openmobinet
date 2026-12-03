"""Assignment of one mode's demand to the network.

All-or-nothing: every pair's trips, per class, go on the pair's least-cost route at free-flow times. One least-cost
tree per origin zone serves all its destinations.
"""

import time

import numpy as np
import pandas as pd

from openmobinet import _core, costs, tables
from openmobinet.classes import Classes
from openmobinet.graph import mode_graph, thread_count
from openmobinet.result import Result
from openmobinet.skim import pairs_table, zone_costs

#: The settings of an assignment and their defaults; `routes` and `congestion` depend on the mode (below).
DEFAULTS = {"routes": None, "congestion": None, "threads": 0}
#: How each mode chooses its routes by default: all on the least-cost route, or spread by a logit model.
DEFAULT_ROUTES = {"car": "least_cost", "bike": "logit", "walk": "least_cost"}


def settings_of(mode, given):
    """The settings of a run for `mode`: those given, the others at their defaults. `routes` is `least_cost` or
    `logit` (default: car and walk least cost, bike logit); `congestion` is true by default for cars, and bike and
    walk times never depend on flow; `threads` is 0 for one per core, and a run never uses more threads than the
    machine has cores, whatever is asked."""
    if mode not in DEFAULT_ROUTES:
        raise ValueError(f"mode '{mode}' is not one of {', '.join(DEFAULT_ROUTES)}")
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"settings: {sorted(unknown)} are not settings; the settings are {', '.join(DEFAULTS)}")
    run = {**DEFAULTS, **given}
    if run["routes"] is None:
        run["routes"] = DEFAULT_ROUTES[mode]
    if run["routes"] not in ("least_cost", "logit"):
        raise ValueError(f"settings: routes is '{run['routes']}'; it is 'least_cost' or 'logit'")
    run["congestion"] = mode == "car" if run["congestion"] is None else bool(run["congestion"]) and mode == "car"
    run["threads"] = thread_count(run["threads"])
    return run


def demand_rows(demand, classes, mode, graph, counts):
    """The demand rows that `mode` is assigned: every row naming the mode, with trips, of a known class, between
    two different zones that have a node; with the node index of each end. What is left out is counted in
    `counts`: `rows_of_unknown_class`, `intrazonal_trips`, and `trips_without_route` for a zone without a node.
    """
    table = demand._table
    rows = table[tables.has_mode(table["modes"], mode) & (table["trips_per_h"].to_numpy() > 0)]
    unknown = ~rows["class_id"].isin(classes.ids)
    about = "demand row(s) of a class the run does not have, left out"
    tables.warn(counts, "rows_of_unknown_class", [f"class '{one}'" for one in rows["class_id"][unknown]], about)
    rows = rows[~unknown]
    inside = rows["origin"] == rows["destination"]
    if inside.any():  # counted here for this mode; the warning was shown when the demand was read
        counts["intrazonal_trips"] = int(inside.sum())
    intrazonal_trips = float(rows["trips_per_h"][inside].sum())
    rows = rows[~inside]
    zones = list(graph.zone_node)
    placed = rows["origin"].isin(zones) & rows["destination"].isin(zones)
    lost = rows[~placed]
    rows = rows[placed].reset_index(drop=True)
    rows["origin_node"] = rows["origin"].map(graph.zone_node).to_numpy(dtype=np.int64)
    rows["destination_node"] = rows["destination"].map(graph.zone_node).to_numpy(dtype=np.int64)
    return rows, lost, intrazonal_trips


def all_or_nothing(graph, rows, class_costs, threads=0):
    """Every row's trips on its least-cost route, per class.

    `rows` holds `class_id`, `origin_node`, `destination_node`, `trips_per_h`; `class_costs` gives each class's
    cost of every link. Returns the flow of each class on every link (a dict of arrays in the links' table order)
    and each row's least cost (infinite for a row without a route, which loads nothing).
    """
    flows = {}
    least = np.full(len(rows), np.inf)
    for class_id, cost in class_costs.items():
        mine = np.flatnonzero((rows["class_id"] == class_id).to_numpy())
        flows[class_id], least[mine] = graph.load(
            cost,
            rows["origin_node"].to_numpy()[mine],
            rows["destination_node"].to_numpy()[mine],
            rows["trips_per_h"].to_numpy()[mine],
            threads,
        )
    return flows, least


def assign(network, demand, classes=None, mode="car", **settings):
    """Assign the demand of one mode: every demand row naming `mode` travels by it.

    Settings: `routes` (`least_cost`: all of a pair's trips on its least-cost route; `logit`), `congestion`
    (cars only: link times rise with flow), `threads`. Without congestion and with least-cost routes this is the
    all-or-nothing assignment at free-flow times. Returns a `Result` with the tables `links` (per link: flow and
    time), `link_classes` (per link and class: flow and cost), `skims` (per pair with demand and class: the cost,
    time and length of its route), `iterations`, and the record.
    """
    started = time.perf_counter()
    classes = Classes() if classes is None else classes
    run = settings_of(mode, settings)
    if run["congestion"] or run["routes"] != "least_cost":
        raise NotImplementedError("this version assigns least-cost routes without congestion only: give congestion=False, routes='least_cost'")
    counts = {}
    graph = mode_graph(network, mode)
    rows, lost, intrazonal_trips = demand_rows(demand, classes, mode, graph, counts)
    free_flow = costs.free_flow_min(network, mode)
    time_min = free_flow
    class_costs = {class_id: costs.class_cost(network, classes, class_id, mode, time_min) for class_id in classes.ids}
    flows, least = all_or_nothing(graph, rows, class_costs, run["threads"])
    routed = np.isfinite(least)
    without_route = [f"{o} to {d}" for o, d in zip(rows["origin"][~routed], rows["destination"][~routed])]
    without_route += [f"{o} to {d}" for o, d in zip(lost["origin"], lost["destination"])]
    tables.warn(counts, "trips_without_route", without_route, f"{mode} demand row(s) without a route, not assigned")
    links = links_table(network, classes, mode, graph, flows, free_flow, time_min)
    seconds = time.perf_counter() - started
    iterations = pd.DataFrame(
        [{"model": mode, "iteration": 0, "gap": np.nan, "step": 1.0, "objective": np.nan, "seconds": seconds}]
    )
    of_mode = {
        "trips_assigned_per_h": float(rows["trips_per_h"][routed].sum()),
        "trips_inside_one_zone_per_h": intrazonal_trips,
        "trips_without_route_per_h": float(rows["trips_per_h"][~routed].sum() + lost["trips_per_h"].sum()),
        **totals(links, network, rows["trips_per_h"][routed].sum()),
    }
    found = {"iterations": 1, "modes": {mode: of_mode}}
    result = Result(
        record_of(network, demand, classes, mode, run, counts, found),
        links=links,
        link_classes=link_classes_table(network, mode, graph, flows, class_costs),
        skims=skims_of_rows(network, classes, mode, time_min, rows, run["threads"]),
        iterations=iterations,
    )
    result.record["seconds"] = time.perf_counter() - started
    return result


def links_table(network, classes, mode, graph, flows, free_flow, time_min):
    """The result's `links` table: one row per link of the mode, connectors among them."""
    links = network._links.iloc[graph.link_rows]
    flow = sum(flows.values())[graph.link_rows]
    table = pd.DataFrame({"link_id": links["link_id"].to_numpy(), "mode": mode})
    table["road_class"] = links["road_class"].to_numpy() if "road_class" in links.columns else None
    table["flow"] = flow
    table["flow_car_equivalent"] = np.nan
    table["free_flow_min"] = free_flow[graph.link_rows]
    table["time_min"] = time_min[graph.link_rows]
    table["volume_capacity"] = np.nan
    if mode == "car":
        equivalent = sum(classes[class_id]["car_equivalent"] * one for class_id, one in flows.items())[graph.link_rows]
        table["flow_car_equivalent"] = equivalent
        if "capacity_veh_h" in links.columns:
            capacity = links["capacity_veh_h"].to_numpy(dtype=float)
            table["volume_capacity"] = equivalent / np.where(capacity > 0, capacity, np.nan)
    return table


def link_classes_table(network, mode, graph, flows, class_costs):
    """The result's `link_classes` table: one row per link of the mode and class, its flow and the class's cost."""
    link_ids = network._links["link_id"].to_numpy()[graph.link_rows]
    parts = [
        pd.DataFrame(
            {
                "link_id": link_ids,
                "mode": mode,
                "class_id": class_id,
                "flow": flow[graph.link_rows],
                "cost": class_costs[class_id][graph.link_rows],
            }
        )
        for class_id, flow in flows.items()
    ]
    return pd.concat(parts, ignore_index=True)


def skims_of_rows(network, classes, mode, time_min, rows, threads):
    """The result's `skims` table: one row per class and pair of zones with demand."""
    parts = []
    for class_id in classes.ids:
        pairs = rows[rows["class_id"] == class_id][["origin", "destination"]].drop_duplicates()
        origins, destinations = list(pd.unique(pairs["origin"])), list(pd.unique(pairs["destination"]))
        if len(pairs) == 0:
            continue
        matrix, sums = zone_costs(network, classes, class_id, mode, time_min, origins, destinations, threads)
        row = pairs["origin"].map({zone: i for i, zone in enumerate(origins)}).to_numpy()
        column = pairs["destination"].map({zone: i for i, zone in enumerate(destinations)}).to_numpy()
        parts.append(pairs_table(class_id, mode, origins, destinations, matrix, sums, row, column))
    if not parts:
        return pd.DataFrame(columns=["origin", "destination", "class_id", "mode", "cost", "time_min", "length_m"])
    return pd.concat(parts, ignore_index=True)


def totals(links, network, trips):
    """What a run found on the links of its mode: the hours and kilometres travelled per hour on links other than
    connectors, and the mean time of a trip in minutes, its connectors included (left out when no trip is
    assigned)."""
    lengths = network._links.set_index("link_id")["length_m"].reindex(links["link_id"]).to_numpy(dtype=float)
    real = (links["road_class"] != "connector").to_numpy()
    minutes = np.nan_to_num(links["flow"].to_numpy() * links["time_min"].to_numpy())
    metres = np.nan_to_num(links["flow"].to_numpy() * lengths)
    found = {
        "hours_travelled_per_h": float(minutes[real].sum() / 60.0),
        "km_travelled_per_h": float(metres[real].sum() / 1000.0),
    }
    if trips > 0:
        found["mean_trip_time_min"] = float(minutes.sum() / trips)
    return found


def record_of(network, demand, classes, mode, run, counts, found):
    """A run's record: the version, the settings and parameters it ran with, the classes, the counts of the
    network and the demand, every warning with its count, then what it found."""
    warnings = dict(network.warnings)
    for name, count in demand.warnings.items():
        if name != "intrazonal_trips":  # the demand's count is over all modes; the run's own is this mode's
            warnings[name] = warnings.get(name, 0) + count
    for name, count in counts.items():
        warnings[name] = warnings.get(name, 0) + count
    table = demand._table
    return {
        "version": _core.version(),
        "model": "assign",
        "mode": mode,
        "settings": dict(run),
        "parameters": network.parameters,
        "classes": classes.to_dict(),
        "network": {"nodes": len(network._nodes), "links": len(network._links), "zones": len(network._zones)},
        "demand": {"rows": len(table), "trips_per_h": float(table["trips_per_h"].sum())},
        "warnings": warnings,
        "found": found,
    }
