"""The choice of mode and the assignment of every mode: a nested logit around the assignment of each mode.

Each demand row names the modes its travellers may use. Within a mode a traveller chooses among the pair's routes;
among the modes they choose by each mode's logsum over its routes and the mode's alternative-specific constant (a
nested logit: the modes are the nests, the routes the options inside a nest):

    L_m = -nest_scale * ln sum over the pair's routes r of exp(-c_r / nest_scale - b * ln PS_r)
    U_m = -ASC_m - L_m + e_m,   so   P_m = exp(-ASC_m - L_m) / sum over the row's modes k of exp(-ASC_k - L_k)

with b the class's coefficient `<mode>_ln_path_size`, ASC_m the class's coefficient `asc_<mode>` (positive is worse) and
e_m the random term (the manual writes the scale mu = 1 / `nest_scale`). The ASC is part of no cost and no logsum: the
choice of mode alone adds it. A logsum exists only for a mode whose routes are chosen by a logit (`loads.by_logit`:
cars at the SUE or by the stochastic assignment, bikes by the logit, transit). A mode by shortest routes (cars under
the DUE or all-or-nothing, walking, bikes by `shortest`) takes its cheapest route: L_m is then its least cost, the
cost of the cheapest of its routes, as its skims' `cost` gives it. A road mode's routes are those its
assignment used (a DUE's: the routes of its loads; an SUE's: its route set, made at once or grown; walkers on their
shortest path: that path alone), and of them the pair's `max_routes` routes of lowest cost at the final times
(`loads.picked`, costs within the relative `route_cost_tolerance` of the cheapest counting as equal), path sizes taken
over those; before its first assignment a car is priced by the routes its assignment starts from at free-flow times
(the assignment without congestion). Transit: the `max_routes` cheapest of its `route_set_size` cheapest transit
routes, whichever way assigned its travellers. With one route a mode's logsum is the cost of that route.

Car times depend on the car flows, so the shares and the flows are found together, by a loop on the trips of each
row and mode (the mode demands D), each step moving D a share of the way to the trips the shares at the costs
found would give:

    D = trips * P at free-flow times
    repeat for n = 1, 2, ...:
        assign each mode its trips D, by its own method (cars to their own gap)
        target = trips * P at the costs found
        mode gap = sum |D - target| / Q                            over the rows and their modes
        stop when the mode gap <= `mode_gap`, n = `mode_iterations`, or `mode_seconds` have passed
        D = D + step * (target - D)

with the step `mode_step`: a constant step in (0, 1], the same at every iteration (0.5 by default; 1 takes the target
whole), or `"msa"`, successive averages, step = 1 / (n + 1) (the start keeps its share 1 / (n + 1) of D).

Trips inside one zone (a demand row from a zone to itself) are left out (`intrazonal_trips = "left_out"`, the default:
kept in the demand, never chosen or assigned), unless `intrazonal_trips` is `"chosen"`: then their mode is chosen as
any other row's, each mode's cost of a zone to itself being as its skims give it (`skim.inside_costs`:
`intrazonal_factor` times the cost of the zone nearest by the mode's cost; the car's at the times of each mode
iteration), and they count in the shares, but no mode assigns them: they load no link. Which pairs the skims hold is
`skim_pairs`, a setting of its own.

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

from openmobinet import _core, costs, route_sets, tables
from openmobinet.assign import DEFAULTS as ROAD_DEFAULTS, assign, settings_of as road_settings, settings_used as road_settings_used
from openmobinet.classes import Classes
from openmobinet.demand import Demand
from openmobinet.graph import mode_graph, thread_count
from openmobinet.loads import RouteSource, TransitChoice, by_logit, per_row
from openmobinet.result import Result
from openmobinet.skim import WITHOUT_COST, inside_costs
from openmobinet.transit import DEFAULTS as TRANSIT_DEFAULTS, assign_transit, settings_of as transit_settings, settings_used as transit_settings_used

#: The modes, in the order of every table.
MODES = ("car", "bike", "walk", "transit")
#: The settings of the mode loop itself and their defaults.
#: The default gap stops the loop after 2 to 5 iterations on the two built-in cases (at the default step), the shares
#: then within 0.03 percentage points of those after 100; a smaller `mode_gap` and more `mode_iterations` go further.
#: `mode_seconds` limits the loop from the run's start (each car equilibrium has its own limit, `max_seconds`);
#: `mode_step` is its step, a constant in (0, 1] or successive averages (`"msa"`); `intrazonal_trips` says whether
#: the trips inside one zone enter the choice of mode.
LOOP_DEFAULTS = {"mode_iterations": 50, "mode_gap": 1e-3, "mode_seconds": 3600.0, "mode_step": 0.5, "intrazonal_trips": "left_out"}
#: The words `intrazonal_trips` may take.
INTRAZONAL_TRIPS = ("left_out", "chosen")
#: The settings a run takes: the mode loop's, those of the assignments (`routes` is a dict per mode), the transit's.
DEFAULTS = {**LOOP_DEFAULTS, **ROAD_DEFAULTS, **{name: TRANSIT_DEFAULTS[name] for name in ("wait_factor", "tie_tolerance")}}
#: The settings of the assignment of bikes and of walkers (no congestion).
UNCONGESTED = ("routes", "nest_scale", "route_set_size", "max_routes", "route_cost_tolerance", "link_penalty", "path_size_penalty", "skim_pairs", "intrazonal_factor", "threads", *route_sets.DEFAULTS)
#: The settings of a road mode's cost in the choice of mode: the logit's scale (for a mode with logit routes alone) and
#: the routes it takes.
ROUTE_SET = ("nest_scale", "max_routes", "route_cost_tolerance")


def settings_of(given, counts=None):
    """The settings of each part of a run: of the mode loop, of each road mode's assignment, of transit's; their
    warnings counted in `counts`.

    `routes` is a dict that may name each mode's way of choosing routes (`{"car": "logit"}`; the others at their
    defaults); `mode_iterations`, `mode_gap` and `mode_seconds` end the mode loop, `mode_step` is its step (`"msa"`
    or a number above 0 and at most 1), `intrazonal_trips` says whether the trips inside one zone enter it; every
    other setting is an assignment's (`omn.assign`, `omn.assign_transit`), and `max_seconds` ends each car
    equilibrium."""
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
    for name in ("mode_gap", "mode_seconds"):
        number = isinstance(loop[name], (int, float, np.integer, np.floating)) and not isinstance(loop[name], (bool, np.bool_))
        if not number or not loop[name] >= 0:
            raise ValueError(f"settings: {name} is {loop[name]!r}; it is a number, zero or more")
        loop[name] = float(loop[name])
    step = loop["mode_step"]
    if not isinstance(step, str) or step != "msa":
        number = isinstance(step, (int, float, np.integer, np.floating)) and not isinstance(step, (bool, np.bool_))
        if not number or not 0 < step <= 1:
            raise ValueError(f"settings: mode_step is {step!r}; it is 'msa' (successive averages, 1 / (n + 1)) or a number above 0 and at most 1")
        loop["mode_step"] = float(step)
    if loop["intrazonal_trips"] not in INTRAZONAL_TRIPS:
        raise ValueError(f"settings: intrazonal_trips is {loop['intrazonal_trips']!r}; it is one of {', '.join(INTRAZONAL_TRIPS)}")
    shared = {name: value for name, value in given.items() if name in ROAD_DEFAULTS and name != "routes"}
    by_mode = {"car": road_settings("car", {**shared, "routes": routes.get("car")}, counts)}
    for mode in ("bike", "walk"):
        by_mode[mode] = road_settings(mode, {name: value for name, value in shared.items() if name in UNCONGESTED} | {"routes": routes.get(mode)}, counts)
    taken = {name: given[name] for name in ("wait_factor", "tie_tolerance", "route_set_size", "max_routes", "nest_scale", "skim_pairs", "intrazonal_factor", "threads") if name in given}
    by_mode["transit"] = transit_settings({**taken, "routes": routes.get("transit", TRANSIT_DEFAULTS["routes"])})
    loop["threads"] = thread_count(given.get("threads", 0))
    return loop, by_mode


def road_record(run, result=None, inside_chosen=False):
    """The settings a road mode used in a run, for its record: those of its assignment, and those of its cost in
    the choice of mode (`ROUTE_SET`; a mode by shortest routes, priced by its least cost, reads no `nest_scale`),
    whatever way it is assigned. With the `result` of the mode's last
    assignment, those that assignment ran with, as its own record holds them: under congestion its `method` is
    the one it used, successive averages when the classes with car trips count as different numbers of cars
    (`assign.method_used`), whatever `method` asks. `with_inside_factor` when the trips inside one zone are chosen."""
    used = dict(result.record["settings"]) if result is not None else road_settings_used(run)
    names = ROUTE_SET if run["routes"] == "logit" else ROUTE_SET[1:]
    return with_inside_factor(used | {name: run[name] for name in names}, run, inside_chosen)


def with_inside_factor(used, run, inside_chosen):
    """The settings `used` of a mode's record, with `intrazonal_factor` (from the mode's settings `run`) when the
    trips inside one zone are chosen (`inside_chosen`): their logsum of a zone to itself reads it, whatever pairs
    the skims hold. `threads` stays last."""
    threads = used.pop("threads")
    return used | ({"intrazonal_factor": run["intrazonal_factor"]} if inside_chosen else {}) | {"threads": threads}


def demand_of_run(demand, network, classes, transit, counts, inside_chosen=False):
    """The demand rows the mode loop works on, with each end's node and the modes each row may use (a boolean per
    mode): rows of a known class, with trips, between two zones with a node; those from a zone to itself only when
    `inside_chosen` (`intrazonal_trips = "chosen"`). A row's mode that no link or line serves is taken out of its choice and counted
    (`modes_removed`). Also returns the trips inside one zone and the rows left out because a zone has no node."""
    table = demand._table
    rows = table[table["trips_per_h"].to_numpy() > 0]
    unknown = ~rows["class_id"].isin(classes.ids)
    tables.warn(counts, "rows_of_unknown_class", [f"class '{one}'" for one in rows["class_id"][unknown]], "demand row(s) of a class the run does not have, left out")
    rows = rows[~unknown]
    inside = rows["origin"] == rows["destination"]
    inside_per_h = float(rows["trips_per_h"][inside].sum())
    rows = rows if inside_chosen else rows[~inside]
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
    return rows, named, inside_per_h, lost


def mode_costs(network, classes, mode, rows, result):
    """Each row's logsum of a road mode and its least cost, from the mode's assignment `result`: over the routes
    the assignment used for the row's pair and class, its `max_routes` of lowest cost at the final times
    (`RouteSource.of_rows` of its loads, without a search: a row with trips has them), as the skims give them (the
    least cost the skims' `cost`, of the cheapest of those routes); without the ASC; infinite for a row without a
    route. A mode by shortest routes has no logsum (missing). A row from a zone to itself: `with_inside`."""
    source = RouteSource.of_loads(network, classes, result.loads[mode])
    return with_inside(source, rows, source.of_rows(rows, search=False))


def transit_costs(network, transit, classes, run, rows):
    """Each row's logsum of transit and its least cost: over the `max_routes` cheapest of its pair's
    `route_set_size` cheapest transit routes (`RouteSource.of_rows`),
    without the ASC (infinite without a route), whichever way transit is assigned. A row from a zone to itself:
    `with_inside`."""
    source = RouteSource(network, classes, "transit", run, transit=transit)
    return with_inside(source, rows, source.of_rows(rows))


def with_inside(source, rows, of_rows):
    """Each row's logsum and least cost from the sets and logsums `of_rows` (`RouteSource.of_rows` of the rows
    `rows`), each row from a zone to itself given its cost of a zone to itself by the mode of `source`
    (`skim.inside_costs`), which is also its logsum for a mode that has one."""
    found, logsum = of_rows
    least = per_row(rows, found, "least")
    inside = (rows["origin"] == rows["destination"]).to_numpy()
    if not inside.any():
        return logsum, least
    logsum, least = np.array(logsum, dtype=float), np.array(least, dtype=float)
    least[inside] = inside_costs(source, rows[inside])
    logsum[inside] = least[inside] if source.by_logit else np.nan
    return logsum, least


def choice_value(mode, run, logsum, least):
    """A mode's value L_m in the choice of mode, per row: its logsum for a mode whose routes are chosen by a logit,
    else its least cost (`loads.by_logit`)."""
    return logsum if by_logit(mode, run) else least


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
    """The assignment of one mode's trips `trips` (one value per row) by its own method. Trips inside one zone (when
    the run chooses their mode) are counted by the assignment and not assigned; its skims hold their zone to itself
    when `skim_pairs` asks."""

    def model():
        demand = Demand(mode_demand(rows, trips, mode), network)
        if mode == "transit":
            return assign_transit(network, transit, demand, classes, **run)
        return assign(network, demand, classes, mode, **run)

    return quietly(model)


def run(network, demand, classes=None, transit=None, **settings):
    """The choice of mode and the assignment of every mode (see the module's description).

    Each demand row's trips are shared among the modes it names by the nested logit of their costs; each mode is
    assigned its share by its own method (`routes` per mode: by default cars at the link-based SUE, bikes by the
    logit on a route set made once, walkers on their shortest path (all-or-nothing), transit by optimal
    strategies); the loop on the shares steps by `mode_step` (a constant step, 0.5 by default, or successive
    averages, `"msa"`) until the mode gap is `mode_gap` or `mode_iterations` have passed (or `mode_seconds`). Settings: those of
    `omn.assign` and of `omn.assign_transit` (`routes` a dict per mode), and `mode_iterations`, `mode_gap`,
    `mode_seconds`, `mode_step` and `intrazonal_trips` (`"left_out"` or `"chosen"`: whether the trips inside one
    zone enter the choice of mode).

    Returns a `Result` with the tables of every mode (`links`, `link_classes`, `skims`, `routes`, `lines`), `modes`
    (per demand row and mode: its least cost, its logsum where its routes are chosen by a logit, its ASC, its share
    and its trips per hour) and `iterations` (the rows of the mode
    loop, `loop = "modes"`, with the car's relative gap of each, `car_gap`; then those of the last car
    assignment). Its record holds the car's relative gap (`found.car_gap`) and the mode gap (`found.mode_gap`).
    """
    started = time.perf_counter()
    classes = Classes() if classes is None else classes
    counts = {}
    loop, by_mode = settings_of(settings, counts)
    inside_chosen = loop["intrazonal_trips"] == "chosen"
    rows, named, inside_per_h, lost = demand_of_run(demand, network, classes, transit, counts, inside_chosen)
    if not inside_chosen and inside_per_h > 0 and by_mode["car"]["skim_pairs"] == "demand_and_inside":
        about = "setting(s) without effect: with intrazonal_trips 'left_out' no mode has trips inside one zone, so the skims hold the pairs of skim_pairs 'demand'"
        tables.warn(counts, "settings_ignored", ["skim_pairs 'demand_and_inside'"], about)
    by_car = named[:, MODES.index("car")]
    unpriced = costs.unpriced_tolls(network, classes, [c for c in classes.ids if c in set(rows["class_id"][by_car])])
    tables.warn(counts, "tolls_not_priced", [f"class '{c}'" for c in unpriced], costs.TOLLS_NOT_PRICED)
    trips = rows["trips_per_h"].to_numpy(dtype=float)
    cost = np.full(named.shape, np.inf)  # each row's value L_m per mode in the choice (`choice_value`), without the ASC
    least = np.full(named.shape, np.inf)  # each row's least cost per mode
    asc = asc_of(classes, rows)
    for m, mode in enumerate(MODES):
        mine = named[:, m]
        if not mine.any():
            continue
        if mode == "transit":
            logsum, least[mine, m] = transit_costs(network, transit, classes, by_mode[mode], rows[mine])
        else:
            # By the routes its assignment starts from: the assignment without congestion, at free-flow times. Bikes'
            # and walkers' routes do not depend on their trips: their last assignment uses these same routes at these
            # same times, the routes their skims take. Which routes an assignment uses is known by assigning, and
            # their trips come from this choice of mode: so they are assigned here once with a trip per row.
            route_sets.check_columns(network, mode, by_mode[mode], counts, route_sets.searches(by_mode[mode]))
            first = assign_mode(network, transit, classes, rows[mine], np.ones(int(mine.sum())), mode, {**by_mode[mode], "congestion": False})
            logsum, least[mine, m] = mode_costs(network, classes, mode, rows[mine], first)
        cost[mine, m] = choice_value(mode, by_mode[mode], logsum, least[mine, m])
    for m, mode in enumerate(MODES):
        cut = named[:, m] & ~np.isfinite(cost[:, m])
        example = [f"{o} to {d}" for o, d in zip(rows["origin"][cut], rows["destination"][cut])]
        tables.warn(counts, "modes_without_route", example, f"demand row(s) whose {mode} has no route: it is left out of their choice")
    flows = trips[:, None] * shares(asc + cost)  # D, per row and mode
    choosing = float(trips[(named & np.isfinite(cost)).sum(axis=1) >= 2].sum())  # Q: the trips that have a choice
    car = MODES.index("car")
    iterations, car_result, stop, short = [], None, None, []
    for n in range(1, loop["mode_iterations"] + 1):
        if by_car.any():
            car_result = assign_mode(network, transit, classes, rows[by_car], flows[by_car, car], "car", by_mode["car"])
            # A row the assignment had no car trips of keeps its cost from before; a zone to itself follows the times.
            assigned = (flows[by_car, car] > 0) | (rows["origin"] == rows["destination"]).to_numpy()[by_car]
            logsum, now = mode_costs(network, classes, "car", rows[by_car], car_result)
            cost[by_car, car] = np.where(assigned, choice_value("car", by_mode["car"], logsum, now), cost[by_car, car])
            least[by_car, car] = np.where(assigned, now, least[by_car, car])
        target = trips[:, None] * shares(asc + cost)
        mode_gap = float(np.abs(flows - target).sum() / choosing) if choosing > 0 else 0.0
        stop = mode_stop(mode_gap, n, time.perf_counter() - started, loop)
        step = 1.0 / (n + 1) if loop["mode_step"] == "msa" else loop["mode_step"]  # successive averages, or the constant step
        step = np.nan if stop else step  # the iteration that stops takes no step: its gap is the result's
        if not stop:
            flows = flows + step * (target - flows)
        car_gap = car_result.record["found"].get("gap", np.nan) if car_result is not None else np.nan
        if car_result is not None and car_result.record["found"].get("stopped_by") not in (None, "gap"):
            short.append(f"mode iteration {n}, at a car gap of {car_gap:.3g}")
        iterations.append({"loop": "modes", "iteration": n, "gap": mode_gap, "step": step, "objective": np.nan, "seconds": time.perf_counter() - started, "car_gap": car_gap})
        if stop:
            break
    tables.warn(counts, "gap_not_reached", short, f"car equilibrium(s) stopped above the gap {by_mode['car']['gap']:g}")
    if stop in ("mode_iterations", "mode_seconds"):
        limit = f"{loop['mode_iterations']} iterations" if stop == "mode_iterations" else f"{loop['mode_seconds']:g} s"
        tables.warn(counts, "mode_gap_not_reached", [f"modes, at a mode gap of {iterations[-1]['gap']:.3g}"], f"mode loop stopped at {limit} above the mode gap {loop['mode_gap']:g}")
    results = {"car": car_result} if car_result is not None else {}
    for m, mode in enumerate(MODES[1:], start=1):
        if named[:, m].any():
            results[mode] = assign_mode(network, transit, classes, rows[named[:, m]], flows[named[:, m], m], mode, by_mode[mode])
    for m, mode in enumerate(MODES):
        if mode in results and by_logit(mode, by_mode[mode]):  # the logsum L_m of a pair with trips is the choice of mode's: its skims read it
            results[mode]._logsums = logsums_with_trips(rows, flows[:, m], cost[:, m])
    return result_of(network, demand, classes, transit, loop, by_mode, counts, rows, named, (cost, least), asc, flows, iterations, results, stop, inside_per_h, lost, started)


def logsums_with_trips(rows, trips, logsum):
    """Per class id, the logsum `logsum` (one per row) of each pair (origin, destination) of the rows with `trips`
    above zero: those the mode's last assignment had trips of. A car's logsum of such a row is from that assignment
    (`mode_costs`); a bike's, a walker's and transit's do not depend on the trips."""
    out = {}
    with_trips = trips > 0
    for class_id, origin, destination, value in zip(rows["class_id"][with_trips], rows["origin"][with_trips], rows["destination"][with_trips], logsum[with_trips]):
        out.setdefault(class_id, {})[(str(origin), str(destination))] = float(value)
    return out


def asc_of(classes, rows):
    """Each row's ASC of every mode, its class's coefficient `asc_<mode>` (rows by modes)."""
    return np.column_stack([rows["class_id"].map({c: costs.mode_constant(classes, c, mode) for c in classes.ids}).to_numpy(dtype=float) for mode in MODES]) if len(rows) else np.zeros((0, len(MODES)))


def mode_stop(mode_gap, iteration, seconds, loop):
    """What ends the mode loop, the first of three that holds: `mode_gap`, `mode_iterations`, `mode_seconds`."""
    if mode_gap <= loop["mode_gap"]:
        return "mode_gap"
    if iteration >= loop["mode_iterations"]:
        return "mode_iterations"
    if seconds >= loop["mode_seconds"]:
        return "mode_seconds"
    return None


def modes_table(rows, named, cost, least, logit, asc, flows):
    """The result's `modes` table: one row per demand row and mode it may use, with the mode's least cost and its
    logsum (both without the ASC; the logsum the choice of mode's value `cost` where the mode's routes are chosen by
    a logit, `logit` per mode, else missing: the choice took the least cost), its ASC, its share of the row's trips
    and its trips per hour, as assigned."""
    row, m = np.nonzero(named)
    trips = rows["trips_per_h"].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "origin": rows["origin"].to_numpy()[row],
            "destination": rows["destination"].to_numpy()[row],
            "class_id": rows["class_id"].to_numpy()[row],
            "modes": rows["modes"].to_numpy()[row],
            "mode": np.asarray(MODES, dtype=object)[m],
            "cost": least[row, m],
            "logsum": np.where(logit[m], cost[row, m], np.nan),
            "asc": asc[row, m],
            "share": flows[row, m] / trips[row],
            "trips_per_h": flows[row, m],
        }
    )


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


def result_of(network, demand, classes, transit, loop, by_mode, counts, rows, named, costs_of, asc, flows, iterations, results, stop, inside_per_h, lost, started):
    """The `Result` of a run: every mode's tables, the `modes` table, the iterations and the record. `costs_of` holds
    each row's value per mode in the choice and its least cost."""
    cost, least = costs_of
    iterations = pd.DataFrame(iterations, columns=["loop", "iteration", "gap", "step", "objective", "seconds", "car_gap"])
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
        # Of the trips the choice of mode shares out: those inside one zone among them when their mode is chosen.
        found["share"] = float(flows[:, m].sum() / flows.sum()) if flows.sum() > 0 else 0.0
        if mode == "car" and "stopped_by" in results[mode].record["found"]:
            found["gap"], found["stopped_by"] = results[mode].record["found"]["gap"], results[mode].record["found"]["stopped_by"]
        of_modes[mode] = found
    mode_rows = iterations[iterations["loop"] == "modes"]
    chosen = loop["intrazonal_trips"] == "chosen"  # the logsum of a zone to itself reads `intrazonal_factor`
    found = {
        "iterations": int(len(mode_rows)),
        "mode_gap": float(mode_rows["gap"].iloc[-1]) if len(mode_rows) else 0.0,
        "car_gap": of_modes.get("car", {}).get("gap", np.nan),
        "stopped_by": stop,
        "trips_per_h": float(trips.sum()),
        "trips_inside_one_zone_per_h": inside_per_h,
        "trips_without_route_per_h": float(trips[without].sum() + lost["trips_per_h"].sum()),
        "modes": of_modes,
    }
    table = demand._table
    record = {
        "version": _core.version(),
        "model": "run",
        "settings": {
            **{name: loop[name] for name in ("mode_iterations", "mode_gap", "mode_seconds", "mode_step", "intrazonal_trips", "threads")},
            **{mode: road_record(by_mode[mode], results.get(mode), chosen) for mode in ("car", "bike", "walk")},
            "transit": with_inside_factor(transit_settings_used(by_mode["transit"]), by_mode["transit"], chosen),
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
        routes=joined(results, "routes"),
        lines=results["transit"].lines if "transit" in results else None,
        modes=modes_table(rows, named, cost, least, np.array([by_logit(mode, by_mode[mode]) for mode in MODES]), asc, flows),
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
