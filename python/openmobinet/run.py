"""The choice of mode and the assignment of every mode: a nested logit around the assignment of each mode.

Each demand row names the modes its travellers may use. Within a mode a traveller chooses among the pair's routes;
among the modes they choose by each mode's logsum over its routes and the mode's alternative-specific constant (a
nested logit: the modes are the nests, the routes the options inside a nest):

    L_m = -nest_scale * ln sum over the pair's routes r of exp(-c_r / nest_scale - b * ln PS_r)
    U_m = -ASC_m - L_m + e_m,   so   P_m = exp(-ASC_m - L_m) / sum over the row's modes k of exp(-ASC_k - L_k)

with b the class's coefficient `<mode>_ln_path_size`, ASC_m the class's coefficient `is_<mode>` (positive is worse) and
e_m the random term (the manual writes the scale mu = 1 / `nest_scale`). The ASC is part of no cost and no logsum: the
choice of mode alone adds it. A road mode's routes are those its
assignment used (a DUE's: the routes of its loads; an SUE's: its route set, made at once or grown; walkers on their
shortest path: that path alone), and of them the pair's `max_routes` routes of lowest cost at the final times
(`loads.picked`), path sizes taken over those; before its first assignment a car is priced by the routes its assignment
starts from at free-flow times (the assignment without congestion). Transit: its `max_routes` cheapest transit routes,
whichever way assigned its travellers. With one route a mode's logsum is the cost of that route.

Car times depend on the car flows, so the shares and the flows are found together, by successive averages on the
trips of each row and mode (the mode demands D):

    D = trips * P at free-flow times
    repeat for n = 1, 2, ...:
        assign each mode its trips D, by its own method (cars to their own gap)
        target = trips * P at the costs found
        mode gap = sum |D - target| / Q                            over the rows and their modes
        stop when the mode gap <= `mode_gap`, n = `mode_iterations`, or `max_seconds` have passed
        D = D + (target - D) / (n + 1)

Q is the trips that have a choice of mode: those of the rows with at least two modes that have a route (a finite
cost when the loop starts); the mode gap is 0 when there are none. The mode gap counts each trip that would change
mode twice, once in the mode it leaves and once in the mode it joins: a mode gap of 0.005 means that about 0.25 %
of the trips that have a choice would change mode.

Bike, walk and transit times do not depend on flow: their costs are found once, and they are assigned once, with
the last D (their loading is in proportion to the trips, so assigning them at every iteration would change
nothing).
"""

import time
import warnings

import numpy as np
import pandas as pd

from openmobinet import _core, costs, tables
from openmobinet.assign import DEFAULTS as ROAD_DEFAULTS, assign, settings_of as road_settings, settings_used as road_settings_used
from openmobinet.classes import Classes
from openmobinet.demand import Demand
from openmobinet.graph import mode_graph, thread_count
from openmobinet.loads import RouteSource, TransitChoice
from openmobinet.result import Result
from openmobinet.skim import WITHOUT_COST, mode_times
from openmobinet.transit import DEFAULTS as TRANSIT_DEFAULTS, assign_transit, settings_of as transit_settings, settings_used as transit_settings_used

#: The modes, in the order of every table.
MODES = ("car", "bike", "walk", "transit")
#: The settings of the mode loop itself and their defaults.
#: The default gap stops the loop where its fall slows (on the two built-in cases after 1 to 5 iterations, the shares
#: then within 0.2 percentage points of those after 100); a smaller `mode_gap` and more `mode_iterations` go further.
LOOP_DEFAULTS = {"mode_iterations": 50, "mode_gap": 5e-3}
#: The settings a run takes: the mode loop's, those of the assignments (`routes` is a dict per mode), the transit's.
DEFAULTS = {**LOOP_DEFAULTS, **ROAD_DEFAULTS, "wait_factor": TRANSIT_DEFAULTS["wait_factor"]}
#: The settings of the assignment of bikes and of walkers (no congestion).
UNCONGESTED = ("routes", "nest_scale", "max_routes", "link_penalty", "path_size_penalty", "skim_pairs", "intrazonal_share", "threads")
#: The settings of a road mode's logsum in the choice of mode: the logit's scale and the routes it takes.
ROUTE_SET = ("nest_scale", "max_routes")


def settings_of(given, counts=None):
    """The settings of each part of a run: of the mode loop, of each road mode's assignment, of transit's; their
    warnings counted in `counts`.

    `routes` is a dict that may name each mode's way of choosing routes (`{"car": "logit"}`; the others at their
    defaults); `mode_iterations` and `mode_gap` end the mode loop, `max_seconds` ends it and each car
    equilibrium; every other setting is an assignment's (`omn.assign`, `omn.assign_transit`)."""
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"settings: {sorted(unknown)} are not settings of a run; they are {', '.join(DEFAULTS)}")
    routes = given.get("routes") or {}
    if not isinstance(routes, dict) or set(routes) - set(MODES):
        raise ValueError(f"settings: routes is {routes!r}; for a run it is a dict from a mode ({', '.join(MODES)}) to its way of choosing routes")
    loop = {**LOOP_DEFAULTS, **{name: given[name] for name in LOOP_DEFAULTS if name in given}}
    whole = isinstance(loop["mode_iterations"], (int, np.integer)) and not isinstance(loop["mode_iterations"], bool)
    if not whole or loop["mode_iterations"] < 1:
        raise ValueError(f"settings: mode_iterations is {loop['mode_iterations']!r}; it is a whole number, 1 or more")
    loop["mode_gap"] = float(loop["mode_gap"])
    if not loop["mode_gap"] >= 0:
        raise ValueError(f"settings: mode_gap is {loop['mode_gap']}; it is zero or more")
    shared = {name: value for name, value in given.items() if name in ROAD_DEFAULTS and name != "routes"}
    by_mode = {"car": road_settings("car", {**shared, "routes": routes.get("car")}, counts)}
    for mode in ("bike", "walk"):
        by_mode[mode] = road_settings(mode, {name: value for name, value in shared.items() if name in UNCONGESTED} | {"routes": routes.get(mode)}, counts)
    taken = {name: given[name] for name in ("wait_factor", "max_routes", "nest_scale", "skim_pairs", "intrazonal_share", "threads") if name in given}
    by_mode["transit"] = transit_settings({**taken, "routes": routes.get("transit", TRANSIT_DEFAULTS["routes"])})
    loop["max_seconds"] = by_mode["car"]["max_seconds"]
    loop["threads"] = thread_count(given.get("threads", 0))
    return loop, by_mode


def road_record(run, result=None):
    """The settings a road mode used in a run, for its record: those of its assignment, and those of its cost in
    the choice of mode (`ROUTE_SET`), whatever way it is assigned. With the `result` of the mode's last
    assignment, those that assignment ran with, as its own record holds them: under congestion its `method` is
    the one it used, successive averages when the classes with car trips count as different numbers of cars
    (`assign.method_used`), whatever `method` asks."""
    used = dict(result.record["settings"]) if result is not None else road_settings_used(run)
    threads = used.pop("threads")
    return used | {name: run[name] for name in ROUTE_SET} | {"threads": threads}


def demand_of_run(demand, network, classes, transit, counts):
    """The demand rows the mode loop works on, with each end's node and the modes each row may use (a boolean per
    mode): rows of a known class, with trips, between two zones with a node. A row's mode that no link or line
    serves is taken out of its choice and counted (`modes_removed`). Also returns the trips inside one zone (kept
    out of every mode) and the rows left out because a zone has no node."""
    table = demand._table
    rows = table[table["trips_per_h"].to_numpy() > 0]
    unknown = ~rows["class_id"].isin(classes.ids)
    tables.warn(counts, "rows_of_unknown_class", [f"class '{one}'" for one in rows["class_id"][unknown]], "demand row(s) of a class the run does not have, left out")
    rows = rows[~unknown]
    inside = rows["origin"] == rows["destination"]
    intrazonal_trips = float(rows["trips_per_h"][inside].sum())
    rows = rows[~inside]
    zone_node = mode_graph(network, "walk").zone_node  # a zone's node is the same for every mode
    placed = rows["origin"].isin(list(zone_node)) & rows["destination"].isin(list(zone_node))
    lost = rows[~placed]
    rows = rows[placed].reset_index(drop=True)
    rows["origin_node"] = rows["origin"].map(zone_node).to_numpy(dtype=np.int64)
    rows["destination_node"] = rows["destination"].map(zone_node).to_numpy(dtype=np.int64)
    served = {mode: (transit is not None) if mode == "transit" else bool(network._serves(mode).any()) for mode in MODES}
    named = np.column_stack([tables.has_mode(rows["modes"], mode) for mode in MODES]) if len(rows) else np.zeros((0, len(MODES)), bool)
    for m, mode in enumerate(MODES):
        removed = named[:, m] & (not served[mode])
        example = [f"{mode} from {o} to {d}" for o, d in zip(rows["origin"][removed], rows["destination"][removed])]
        tables.warn(counts, "modes_removed", example, "demand row(s) naming a mode that no link or line serves: it is left out of their choice")
        named[:, m] &= served[mode]
    return rows, named, intrazonal_trips, lost


def mode_costs(network, classes, mode, rows, result):
    """Each row's logsum of a road mode in the choice of mode, from the mode's assignment `result`: over the routes
    the assignment used for the row's pair and class, its `max_routes` of lowest cost at the final times
    (`RouteSource.of_rows` of its loads, without a search: a row with trips has them), as the skims give it; without
    the ASC; infinite for a row without a route."""
    return RouteSource.of_loads(network, classes, result.loads[mode]).of_rows(rows, search=False)[1]


def transit_costs(network, transit, classes, run, rows):
    """Each row's logsum of transit: over its pair's `max_routes` cheapest transit routes (`RouteSource.of_rows`),
    without the ASC (infinite without a route), whichever way transit is assigned."""
    return RouteSource(network, classes, "transit", run, transit=transit).of_rows(rows)[1]


def shares(cost):
    """The logit shares of the modes of every row, P_m = exp(-V_m) / sum over the row's modes of exp(-V_k), from a
    table of V_m = ASC_m + L_m (rows by modes; infinite for a mode the row cannot use). A row with no usable mode
    has none."""
    best = np.min(cost, axis=1, initial=np.inf)
    usable = np.isfinite(cost)
    weight = np.zeros_like(cost)
    row, _ = np.nonzero(usable)  # each usable cost against its row's best: no infinity is taken from another
    weight[usable] = np.exp(-(cost[usable] - best[row]))
    total = weight.sum(axis=1)
    return np.divide(weight, total[:, None], out=np.zeros_like(weight), where=total[:, None] > 0)


def mode_demand(rows, trips, mode):
    """The demand of one mode: each row's trips `trips` by that mode alone, rows without trips left out."""
    table = rows[["origin", "destination", "class_id"]].assign(modes=mode, trips_per_h=trips)
    return table[trips > 0].reset_index(drop=True)


def quietly(model, *arguments, **settings):
    """Run an assignment inside the loop without showing its warnings: they are counted in its record, and the run
    shows them once."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", tables.TableWarning)
        return model(*arguments, **settings)


def assign_mode(network, transit, classes, rows, trips, mode, run):
    """The assignment of one mode's trips `trips` (one value per row) by its own method."""
    demand = Demand(mode_demand(rows, trips, mode), network)
    if mode == "transit":
        return quietly(assign_transit, network, transit, demand, classes, **run)
    return quietly(assign, network, demand, classes, mode, **run)


def run(network, demand, classes=None, transit=None, **settings):
    """The choice of mode and the assignment of every mode (see the module's description).

    Each demand row's trips are shared among the modes it names by the nested logit of their costs; each mode is
    assigned its share by its own method (`routes` per mode: by default cars at the link-based SUE, bikes by the
    logit on a route set made once, walkers on their shortest path (all-or-nothing), transit by optimal
    strategies); the loop on the shares is successive averages until the mode gap is `mode_gap` or
    `mode_iterations` have passed. Settings: those of `omn.assign`
    and of `omn.assign_transit` (`routes` a dict per mode), and `mode_iterations`, `mode_gap`.

    Returns a `Result` with the tables of every mode (`links`, `link_classes`, `skims`, `routes`, `lines`), `modes`
    (per demand row and mode: its logsum, its ASC, its share and its trips per hour) and `iterations` (the rows of the mode
    loop, `model = "modes"`, with the car's relative gap of each, `car_gap`; then those of the last car
    assignment). Its record holds the car's relative gap (`found.gap`) and the mode gap (`found.mode_gap`).
    """
    started = time.perf_counter()
    classes = Classes() if classes is None else classes
    counts = {}
    loop, by_mode = settings_of(settings, counts)
    rows, named, intrazonal_trips, lost = demand_of_run(demand, network, classes, transit, counts)
    trips = rows["trips_per_h"].to_numpy(dtype=float)
    cost = np.full(named.shape, np.inf)  # each row's logsum L_m per mode, without the ASC
    asc = asc_of(classes, rows)
    for m, mode in enumerate(MODES):
        mine = named[:, m]
        if not mine.any():
            continue
        if mode == "transit":
            cost[mine, m] = transit_costs(network, transit, classes, by_mode[mode], rows[mine])
        else:
            # By the routes its assignment starts from: the assignment without congestion, at free-flow times. Bikes'
            # and walkers' routes do not depend on their trips: their last assignment uses these same routes at these
            # same times, the routes their skims take. Which routes an assignment uses is known by assigning, and
            # their trips come from this choice of mode: so they are assigned here once with a trip per row.
            first = assign_mode(network, transit, classes, rows[mine], np.ones(int(mine.sum())), mode, {**by_mode[mode], "congestion": False})
            cost[mine, m] = mode_costs(network, classes, mode, rows[mine], first)
    for m, mode in enumerate(MODES):
        cut = named[:, m] & ~np.isfinite(cost[:, m])
        example = [f"{o} to {d}" for o, d in zip(rows["origin"][cut], rows["destination"][cut])]
        tables.warn(counts, "trips_without_route", example, f"demand row(s) whose {mode} has no route: it is left out of their choice")
    flows = trips[:, None] * shares(asc + cost)  # D, per row and mode
    choosing = float(trips[(named & np.isfinite(cost)).sum(axis=1) >= 2].sum())  # Q: the trips that have a choice
    car, by_car = MODES.index("car"), named[:, MODES.index("car")]
    iterations, car_result, stop, short = [], None, None, []
    for n in range(1, loop["mode_iterations"] + 1):
        if by_car.any():
            car_result = assign_mode(network, transit, classes, rows[by_car], flows[by_car, car], "car", by_mode["car"])
            # A row the assignment had no car trips of keeps its cost from before.
            assigned = flows[by_car, car] > 0
            cost[by_car, car] = np.where(assigned, mode_costs(network, classes, "car", rows[by_car], car_result), cost[by_car, car])
        target = trips[:, None] * shares(asc + cost)
        mode_gap = float(np.abs(flows - target).sum() / choosing) if choosing > 0 else 0.0
        stop = mode_stop(mode_gap, n, time.perf_counter() - started, loop)
        step = np.nan if stop else 1.0 / (n + 1)  # the iteration that stops takes no step: its gap is the result's
        if not stop:
            flows = flows + step * (target - flows)
        car_gap = car_result.record["found"].get("gap", np.nan) if car_result is not None else np.nan
        if car_result is not None and car_result.record["found"].get("stopped_by") not in (None, "gap"):
            short.append(f"mode iteration {n}, at a car gap of {car_gap:.3g}")
        iterations.append({"model": "modes", "iteration": n, "gap": mode_gap, "step": step, "objective": np.nan, "seconds": time.perf_counter() - started, "car_gap": car_gap})
        if stop:
            break
    tables.warn(counts, "gap_not_reached", short, f"car equilibrium(s) stopped above the gap {by_mode['car']['gap']:g}")
    if stop in ("mode_iterations", "max_seconds"):
        limit = f"{loop['mode_iterations']} iterations" if stop == "mode_iterations" else f"{loop['max_seconds']:g} s"
        tables.warn(counts, "gap_not_reached", [f"modes, at a mode gap of {iterations[-1]['gap']:.3g}"], f"mode loop stopped at {limit} above the mode gap {loop['mode_gap']:g}")
    results = {"car": car_result} if car_result is not None else {}
    for m, mode in enumerate(MODES[1:], start=1):
        if named[:, m].any():
            results[mode] = assign_mode(network, transit, classes, rows[named[:, m]], flows[named[:, m], m], mode, by_mode[mode])
    return result_of(network, demand, classes, transit, loop, by_mode, counts, rows, named, cost, asc, flows, iterations, results, stop, intrazonal_trips, lost, started)


def asc_of(classes, rows):
    """Each row's ASC of every mode, its class's coefficient `is_<mode>` (rows by modes)."""
    return np.column_stack([rows["class_id"].map({c: costs.mode_constant(classes, c, mode) for c in classes.ids}).to_numpy(dtype=float) for mode in MODES]) if len(rows) else np.zeros((0, len(MODES)))


def mode_stop(mode_gap, iteration, seconds, loop):
    """What ends the mode loop, the first of three that holds: `mode_gap`, `mode_iterations`, `max_seconds`."""
    if mode_gap <= loop["mode_gap"]:
        return "mode_gap"
    if iteration >= loop["mode_iterations"]:
        return "mode_iterations"
    if seconds >= loop["max_seconds"]:
        return "max_seconds"
    return None


def modes_table(rows, named, cost, asc, flows):
    """The result's `modes` table: one row per demand row and mode it may use, with the mode's logsum (without the
    ASC), its ASC, its share of the row's trips and its trips per hour, as assigned."""
    row, m = np.nonzero(named)
    trips = rows["trips_per_h"].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "origin": rows["origin"].to_numpy()[row],
            "destination": rows["destination"].to_numpy()[row],
            "class_id": rows["class_id"].to_numpy()[row],
            "modes": rows["modes"].to_numpy()[row],
            "mode": np.asarray(MODES, dtype=object)[m],
            "logsum": cost[row, m],
            "asc": asc[row, m],
            "share": flows[row, m] / trips[row],
            "trips_per_h": flows[row, m],
        }
    )


def mode_logsums_of(network, classes, transit, by_mode, results, rows, named, skims):
    """The result's `mode_logsums`, made when read: per pair and class of its skims, the logsum over the class's
    modes (those its demand rows name and that are served), -ln sum over m of exp(-L_m), L_m each mode's logsum
    (the skims' `logsum`, without the ASCs). A mode the skims do not hold for the pair (no demand of it there) takes
    its logsum from the same route source as its skims (`route_source`: the routes of the search at the times its
    last assignment ended). A mode without a route adds nothing. None when the run has no skims (it assigned
    nothing)."""
    if skims is None:
        return None
    modes_of = {class_id: [m for m, mode in enumerate(MODES) if named[(rows["class_id"] == class_id).to_numpy(), m].any()] for class_id in pd.unique(rows["class_id"])}
    pairs = skims[["origin", "destination", "class_id"]].drop_duplicates()
    pairs = pairs[pairs["class_id"].isin(list(modes_of))].reset_index(drop=True)
    by_key = skims.set_index(["origin", "destination", "class_id", "mode"])["logsum"]
    logsum = np.full((len(pairs), len(MODES)), np.inf)
    for m, mode in enumerate(MODES):
        keys = pd.MultiIndex.from_frame(pairs.assign(mode=mode))
        logsum[:, m] = by_key.reindex(keys).to_numpy(dtype=float)
        unheld = {}
        for class_id, its_modes in modes_of.items():
            of_class = (pairs["class_id"] == class_id).to_numpy()
            if m not in its_modes:  # not a mode of the class
                logsum[of_class, m] = np.inf
                continue
            unheld[class_id] = np.flatnonzero(of_class & np.isnan(logsum[:, m]))
        unheld = {class_id: rows_of for class_id, rows_of in unheld.items() if len(rows_of)}
        if unheld:
            source = route_source(network, classes, transit, mode, by_mode[mode], results.get(mode))
            for class_id, one in source.sets({class_id: pairs.iloc[rows_of] for class_id, rows_of in unheld.items()}, search=True).items():
                logsum[unheld[class_id], m] = one.logsum
    least = np.min(logsum, axis=1, initial=np.inf)
    reached = np.isfinite(least)
    over = np.full(len(pairs), np.inf)
    with np.errstate(invalid="ignore"):
        over[reached] = least[reached] - np.log(np.exp(-(logsum[reached] - least[reached, None])).sum(axis=1))
    return pairs.assign(logsum=over)


def route_source(network, classes, transit, mode, run, result=None):
    """The route source (`loads.RouteSource`) of a mode of a run: that of its last assignment `result` (its loads; for
    transit, its lines at its settings `run`), or for a road mode the run did not assign the free-flow times."""
    if mode == "transit":
        return RouteSource(network, classes, mode, run, transit=transit)
    if result is not None:
        return RouteSource.of_loads(network, classes, result.loads[mode])
    return RouteSource(network, classes, mode, run, time_min=mode_times(network, mode))


def skims_of_run(results, record):
    """The skims of every mode of a run, made when read: each mode's own (their warnings shown once here and counted
    in the run's `record`)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", tables.TableWarning)
        table = joined(results, "skims")
    unmade = [f"a class by {mode}" for mode, one in results.items() for _ in range(one.record["warnings"].get("classes_without_cost", 0))]
    tables.warn(record["warnings"], "classes_without_cost", unmade, WITHOUT_COST)
    return table


def joined(results, name):
    """One table of every mode's results: their tables `name` one after the other (None when none has one)."""
    parts = [getattr(one, name) for one in results.values() if getattr(one, name) is not None and len(getattr(one, name)) > 0]
    return pd.concat(parts, ignore_index=True) if parts else None


def result_of(network, demand, classes, transit, loop, by_mode, counts, rows, named, cost, asc, flows, iterations, results, stop, intrazonal_trips, lost, started):
    """The `Result` of a run: every mode's tables, the `modes` table, the iterations and the record."""
    iterations = pd.DataFrame(iterations, columns=["model", "iteration", "gap", "step", "objective", "seconds", "car_gap"])
    if "car" in results:
        iterations = pd.concat([iterations, results["car"].iterations.assign(car_gap=np.nan)], ignore_index=True)
    trips = rows["trips_per_h"].to_numpy(dtype=float)
    routed = named & np.isfinite(cost)
    without = ~routed.any(axis=1)
    warnings_of = dict(network.warnings)
    for name, count in [*demand.warnings.items(), *counts.items()]:
        warnings_of[name] = warnings_of.get(name, 0) + count
    if transit is not None:
        for name, count in transit.warnings.items():
            warnings_of[name] = warnings_of.get(name, 0) + count
    of_modes = {}
    for m, mode in enumerate(MODES):
        if mode not in results:
            continue
        found = dict(results[mode].record["found"]["modes"][mode])
        for name in ("trips_inside_one_zone_per_h", "trips_without_route_per_h"):
            found.pop(name, None)
        found["share"] = float(flows[:, m].sum() / flows.sum()) if flows.sum() > 0 else 0.0  # of the trips assigned
        if mode == "car" and "stopped_by" in results[mode].record["found"]:
            found["gap"], found["stopped_by"] = results[mode].record["found"]["gap"], results[mode].record["found"]["stopped_by"]
        of_modes[mode] = found
    mode_rows = iterations[iterations["model"] == "modes"]
    found = {
        "iterations": int(len(mode_rows)),
        "mode_gap": float(mode_rows["gap"].iloc[-1]) if len(mode_rows) else 0.0,
        "gap": of_modes.get("car", {}).get("gap", np.nan),
        "stopped_by": stop,
        "trips_per_h": float(trips.sum()),
        "trips_inside_one_zone_per_h": intrazonal_trips,
        "trips_without_route_per_h": float(trips[without].sum() + lost["trips_per_h"].sum()),
        "modes": of_modes,
    }
    table = demand._table
    record = {
        "version": _core.version(),
        "model": "run",
        "settings": {
            **{name: loop[name] for name in ("mode_iterations", "mode_gap", "max_seconds", "threads")},
            **{mode: road_record(by_mode[mode], results.get(mode)) for mode in ("car", "bike", "walk")},
            "transit": transit_settings_used(by_mode["transit"]),
        },
        "parameters": network.parameters,
        "classes": classes.to_dict(),
        "network": {"nodes": len(network._nodes), "links": len(network._links), "zones": len(network._zones)},
        "demand": {"rows": len(table), "trips_per_h": float(table["trips_per_h"].sum())},
        "warnings": warnings_of,
        "found": found,
    }
    if transit is not None:
        record["transit"] = {"lines": len(transit._lines), "stops": len(transit._stops)}
    result = Result(
        record,
        links=joined(results, "links"),
        link_classes=joined(results, "link_classes"),
        skims=lambda: skims_of_run(results, record),
        mode_logsums=lambda: mode_logsums_of(network, classes, transit, by_mode, results, rows, named, result.skims),
        routes=joined(results, "routes"),
        lines=results["transit"].lines if "transit" in results else None,
        modes=modes_table(rows, named, cost, asc, flows),
        iterations=iterations,
    )
    result.network, result.transit = network, transit
    # What each mode's routes are found again from (`openmobinet.loads`): the routes each road mode's last
    # assignment used (a DUE's loads, a logit's route sets, a mode's shortest routes), and the transit routes the
    # choice of mode costs transit by.
    result.loads = {mode: one.loads[mode] for mode, one in results.items() if mode in one.loads}
    by_transit = named[:, MODES.index("transit")]
    if transit is not None and by_transit.any():
        transit_rows = rows[by_transit].assign(trips_per_h=flows[by_transit, MODES.index("transit")])
        result.loads["transit"] = TransitChoice(network, transit, classes, by_mode["transit"], transit_rows)
    result.record["seconds"] = time.perf_counter() - started
    return result
