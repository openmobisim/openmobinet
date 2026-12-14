"""Assignment of one mode's demand to the network.

All-or-nothing: every pair's trips, per class, go on the pair's shortest route at free-flow times. One tree of
shortest routes per origin zone serves all its destinations.

Deterministic user equilibrium of cars (DUE; Wardrop 1952): link times rise with flow, and at equilibrium every
used route of a pair has the least cost. It is found by repeating all-or-nothing loadings and moving the flows a
step towards each: the step 1 / (n + 1) of the method of successive averages, or the best step on the line, the
method of Frank and Wolfe (1956). The system optimum is the same computation with each traveller paying the time
they add to all. The stochastic user equilibrium (SUE) is the same loop on route flows, each move towards the
logit's shares of the routes (see `equilibrium`).
"""

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from openmobinet import _core, costs, route_sets, tables
from openmobinet.classes import Classes
from openmobinet import logit
from openmobinet.graph import mode_graph, stopped_by, thread_count
from openmobinet.loads import Loads, SetRoutes
from openmobinet.result import Result
from openmobinet.skim import of_assignment as skims_of_assignment

#: The settings of an assignment and their defaults; `routes`, `congestion` and `route_set` depend on the mode
#: (`settings_of`).
DEFAULTS = {
    "routes": None,
    "congestion": None,
    "method": "biconjugate_frank_wolfe",
    "objective": "user",
    "bpr_alpha": 0.15,
    "bpr_beta": 4.0,
    "max_iterations": 2000,
    "gap": 1e-4,
    "max_seconds": 3600.0,
    "nest_scale": 0.5,
    "route_set_size": 6,
    "max_routes": 6,
    "route_cost_tolerance": 1e-4,
    "link_penalty": 0.2,
    "path_size_penalty": 0.0,
    "step_exponent": 0.75,
    "route_set": None,
    "search_gap": 1e-3,
    "search_routes": 1,
    "seed_routes": 3,
    "cap_routes": 6,
    "at_cap": "keep",
    "join_rule": "new",
    "skim_pairs": "demand",
    "intrazonal_factor": 0.5,
    "threads": 0,
    **route_sets.DEFAULTS,  # how a route set is made beyond the penalty search (the manual's page Route sets)
}
#: The words a setting may take.
CHOICES = {
    "routes": ("shortest", "logit"),
    "method": ("frank_wolfe", "biconjugate_frank_wolfe", "msa"),
    "objective": ("user", "system"),
    "route_set": ("fixed", "grown"),
    "at_cap": ("keep", "replace"),
    "join_rule": ("new", "cheaper"),
    "skim_pairs": ("demand", "demand_and_inside", "all"),
}
#: The largest share of the point before in a conjugate direction (Mitradjieva and Lindberg 2013: 1 - delta).
CONJUGATE_LIMIT = 0.99
#: How far the line search of Frank and Wolfe narrows the step.
STEP_PRECISION = 1e-12
#: How each mode chooses its routes by default: spread by a logit model (cars at the SUE), or all on the shortest
#: route (walkers, all-or-nothing).
DEFAULT_ROUTES = {"car": "logit", "bike": "logit", "walk": "shortest"}


def settings_of(mode, given, counts=None):
    """The settings of a run for `mode`: those given, the others at their defaults. Its warnings are counted in
    `counts` (a dict).

    `routes` is `shortest` or `logit` (default: car and bike logit, walk shortest). Walking never has an alternative:
    `logit` for walkers is warned of once and replaced by their shortest path. `congestion` is true by default for cars;
    bike and walk times never depend on flow. Under congestion: `method` is `biconjugate_frank_wolfe` (the default: the
    best step towards a mix of the all-or-nothing flows, or under the logit of its shares, and the two points before,
    which needs fewer iterations), `frank_wolfe` (the best step on the line towards them) or `msa` (successive
    averages); `objective` is `user` (the user equilibrium) or `system` (the system optimum); `bpr_alpha` and `bpr_beta`
    are the delay function's parameters on links without their own; the run stops at the relative gap `gap`, after
    `max_iterations` or after `max_seconds`. Under logit routes: `route_set_size` is the size of a pair's fixed route
    set, the routes generated and loaded (a walker's is 1: its shortest path), `nest_scale` the inverse of the logit's
    scale mu (the shares are proportional to exp(-mu * cost); mu is often written theta), `link_penalty`
    (0.2 by default) and `path_size_penalty` (0 by default) make the routes after a pair's first differ (both 0: its
    `route_set_size` cheapest routes; see `logit.route_set`); with congestion this is the SUE, whose route flows move until
    their residual is `gap`: by the best step on Fisk's objective, or under `msa` by 1 / (n + 1) ** `step_exponent`
    (0.75 by default; 1 is the method of successive averages; a smaller exponent takes larger steps, and above 1 the
    steps die out before the equilibrium is reached). `route_set` is `grown` (the default under congestion: the SUE is
    link-based: each pair's set starts from its `search_routes` cheapest routes at free-flow cost (`seed_routes` 0), or
    from the `seed_routes` routes (3 by default) the route-set search finds for it there, as for a fixed set of that
    size, and takes each pair's `search_routes` cheapest routes at the costs of an iteration when they are new:
    whenever the residual on the present sets is at or under `search_gap` (0.001 by default; infinity: at every
    iteration); every route found keeps its flow;
    `join_rule` `cheaper` lets a route join only when it costs no more than its set's costliest (default `new`: every
    new route); `cap_routes` above 0 is a set's largest size (default 6; 0: none), a new route found for a full set
    being left out (`at_cap` `keep`, the default) or taking the costliest route's place when it costs less (`replace`))
    or `fixed` (the default without congestion: each pair's set is made once, at free-flow cost; under congestion the
    SUE is route-based). A set grows only under congestion: `grown` asked without it is warned of once, and each pair
    keeps the routes its set starts with, loaded by the logit (at the defaults the 3 routes of `seed_routes`). Whatever
    the assignment, of the routes it used for a pair and class the skims and the choice of mode of `run` take, and the
    map draws, its `max_routes` of lowest cost at the final times (`loads.picked`), costs within the relative
    `route_cost_tolerance` (0.0001) of the pair's cheapest counting as equal (a walker's `max_routes` is 1). The skims
    hold the pairs with demand (`skim_pairs = "demand"`), also each zone to itself with trips (`"demand_and_inside"`),
    or every pair of zones (`"all"`), a zone to itself costing `intrazonal_factor` (0.5) times the cost to its nearest
    zone. `threads` is 0 for one per core, and a run never
    uses more threads than the machine has cores, whatever is asked. Where a route set of more than one route is
    searched (`route_sets.searches`: not by a set that grows by each pair's cheapest route alone, `seed_routes` 0), the
    settings of `route_sets.DEFAULTS` (`route_generators`, `max_overlap` and the others of the manual's page Route
    sets) add other generators and filters to the penalty search; at their defaults the sets are the penalty
    search's."""
    if mode not in DEFAULT_ROUTES:
        raise ValueError(f"mode '{mode}' is not one of {', '.join(DEFAULT_ROUTES)}")
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"settings: {sorted(unknown)} are not settings; the settings are {', '.join(DEFAULTS)}")
    run, counts = {**DEFAULTS, **given}, {} if counts is None else counts
    if run["routes"] is None:
        run["routes"] = DEFAULT_ROUTES[mode]
    if mode == "walk" and run["routes"] == "logit":
        tables.warn(counts, "walking_by_logit", ["walk"], "mode asked to choose routes by the logit, which walking never does: walkers take their shortest path")
        run["routes"] = "shortest"
    if mode == "walk":  # walkers take their shortest path: a pair's route set is that one route
        run["route_set_size"] = run["max_routes"] = 1
    run["congestion"] = mode == "car" if run["congestion"] is None else bool(run["congestion"]) and mode == "car"
    if run["route_set"] is None:  # a set grows only under congestion
        run["route_set"] = "grown" if run["congestion"] else "fixed"
    elif run["routes"] == "logit" and run["route_set"] == "grown" and not run["congestion"]:
        about = "mode asked for route sets that grow, without congestion: a set grows only under congestion, so each pair keeps the routes its set starts with (its cheapest route at free-flow times, or its `search_routes` cheapest, or the `seed_routes` routes of the route-set search), loaded by the logit; at the defaults those are the 3 routes of `seed_routes`"
        tables.warn(counts, "grown_without_congestion", [mode], about)
    for name, words in CHOICES.items():
        if run[name] not in words:
            raise ValueError(f"settings: {name} is '{run[name]}'; it is one of {', '.join(words)}")
    for name in ("link_penalty", "path_size_penalty", "route_cost_tolerance", "intrazonal_factor"):
        if isinstance(run[name], (bool, str)):
            raise ValueError(f"settings: {name} is {run[name]!r}; it is a number, zero or more")
    for name in ("bpr_alpha", "bpr_beta", "gap", "max_seconds", "nest_scale", "step_exponent", "link_penalty", "path_size_penalty", "search_gap", "route_cost_tolerance", "intrazonal_factor"):
        run[name] = float(run[name])
        if not run[name] >= 0:
            raise ValueError(f"settings: {name} is {run[name]}; it is zero or more")
    for name in ("link_penalty", "path_size_penalty", "route_cost_tolerance", "intrazonal_factor"):
        if not np.isfinite(run[name]):
            raise ValueError(f"settings: {name} is {run[name]}; it is a number, zero or more")
    if not (run["nest_scale"] > 0 and np.isfinite(run["nest_scale"])):
        raise ValueError(f"settings: nest_scale is {run['nest_scale']}; it is a number above zero")
    if run["routes"] == "logit" and run["congestion"] and run["objective"] == "system":
        raise ValueError("settings: objective 'system' is for shortest routes; logit routes under congestion have no system optimum here")
    for name, least in (("max_iterations", 1), ("route_set_size", 1), ("max_routes", 1), ("search_routes", 1), ("seed_routes", 0), ("cap_routes", 0)):
        whole = isinstance(run[name], (int, np.integer, float)) and float(run[name]).is_integer()
        if isinstance(run[name], bool) or not whole or run[name] < least:
            raise ValueError(f"settings: {name} is {run[name]!r}; it is a whole number, {least} or more")
        run[name] = int(run[name])
    within_cap(mode, run, counts, "seed_routes" in given)
    run["threads"] = thread_count(run["threads"])
    return route_sets.checked(run)


def within_cap(mode, run, counts, seed_asked):
    """What a largest size of the sets that grow (`cap_routes` above 0) asks of two other settings; each change is
    warned of once and counted in `counts`. A set cannot start from more routes than it may hold: `seed_routes` above
    the cap becomes the cap, warned of only when the caller asked for that seed (`seed_asked`; the default seed is
    lowered without a word, and the record holds the seed used). And at a cap of 1 no route takes another's place:
    one route a pair always carries all the pair's trips, so the residual is zero whatever the route, and the loop
    would stop right after its first replacements, at flows that are the equilibrium of nothing. `at_cap` `replace`
    is then taken as `keep`: each pair keeps the route its set starts from, the all-or-nothing loading at free-flow
    costs.

    `replace` is an experiment. The set it ends on can be worse for the travellers than the one `keep` holds: a route
    that carries nothing looks cheap under congestion, so the route that leaves is not always the worse of the two,
    and it may not come back (`logit.RouteSet.add`)."""
    if not (run["routes"] == "logit" and run["route_set"] == "grown" and run["cap_routes"] > 0):
        return
    if run["seed_routes"] > run["cap_routes"]:
        if seed_asked:
            about = f"mode asked for route sets that start from more routes (`seed_routes` {run['seed_routes']}) than a set may hold (`cap_routes` {run['cap_routes']}): the sets start from `cap_routes` routes"
            tables.warn(counts, "seed_above_cap", [mode], about)
        run["seed_routes"] = run["cap_routes"]
    if run["cap_routes"] == 1 and run["at_cap"] == "replace" and run["congestion"]:
        about = "mode asked for sets of one route in which a new route takes the place of the costliest (`cap_routes` 1, `at_cap` replace): one route a pair has no equilibrium to find, so each pair keeps the route its set starts from (`at_cap` keep), an all-or-nothing loading"
        tables.warn(counts, "replace_at_a_cap_of_one", [mode], about)
        run["at_cap"] = "keep"


def settings_used(run):
    """The settings a run used, for its record: those of the congestion only under congestion, those of the logit
    only under logit routes; there `route_set` always (`fixed` or `grown`), the settings of a set that grows only
    when it does (those of its searches only under congestion, `at_cap` only with a largest size), and
    `step_exponent` for successive averages, `method` for another method. On shortest routes (no logsum: a pair's
    skim is its least cost), also those its skims' costs depend on (`max_routes`, `route_cost_tolerance`): under
    congestion (the DUE, the system optimum: the cheapest of the routes it used, of those `loads.picked` takes), and
    with the skims of pairs without demand, with congestion or without, those and the search's (`route_set_size`,
    `link_penalty`, `path_size_penalty`). The settings of a route set's recipe are named only where a search reads
    them (`route_sets.settings_read`). Without congestion a pair with demand has one route, whose cost is its skim."""
    used = ["routes", "congestion"]
    if run["routes"] == "logit":
        grown = ["search_routes", "seed_routes", "cap_routes"] if run["route_set"] == "grown" else []
        used += ["route_set", "nest_scale", "route_set_size", "max_routes", "route_cost_tolerance", "link_penalty", "path_size_penalty", *grown]
        if run["congestion"]:
            used += ["bpr_alpha", "bpr_beta", "max_iterations", "gap", "max_seconds", "step_exponent" if run["method"] == "msa" else "method"]
            used += ["search_gap", "join_rule", *(["at_cap"] if run["cap_routes"] > 0 else [])] if grown else []
    else:
        searched = run["skim_pairs"] != "demand"  # the skims of pairs without demand: a search, its cheapest route
        if run["congestion"]:
            used += ["method", "objective", "bpr_alpha", "bpr_beta", "max_iterations", "gap", "max_seconds"]
        used += ["max_routes", "route_cost_tolerance"] if run["congestion"] or searched else []
        used += ["route_set_size", "link_penalty", "path_size_penalty"] if searched else []
    used += route_sets.settings_read(run)  # none where no route set is searched, and none at the recipe's defaults
    used += ["skim_pairs", "intrazonal_factor"] if run["skim_pairs"] != "demand" else ["skim_pairs"]
    return {name: run[name] for name in [*used, "threads"]}


def demand_rows(demand, classes, mode, graph, counts):
    """The demand rows that `mode` is assigned: every row naming the mode, with trips, of a known class, between
    two different zones that have a node; with the node index of each end. What is left out is counted in
    `counts`: `rows_of_unknown_class`, `rows_inside_one_zone`, and `rows_without_route` for a zone without a node.
    Also returns the rows left out for a zone without a node, and those from a zone to itself (never assigned).
    """
    table = demand._table
    rows = table[tables.has_mode(table["modes"], mode) & (table["trips_per_h"].to_numpy() > 0)]
    unknown = ~rows["class_id"].isin(classes.ids)
    about = "demand row(s) of a class the run does not have, left out"
    tables.warn(counts, "rows_of_unknown_class", [f"class '{one}'" for one in rows["class_id"][unknown]], about)
    rows = rows[~unknown]
    inside = rows["origin"] == rows["destination"]
    if inside.any():  # counted here for this mode; the warning was shown when the demand was read
        counts["rows_inside_one_zone"] = int(inside.sum())
    intrazonal = rows[inside].reset_index(drop=True)
    rows = rows[~inside]
    zones = list(graph.zone_node)
    placed = rows["origin"].isin(zones) & rows["destination"].isin(zones)
    lost = rows[~placed]
    rows = rows[placed].reset_index(drop=True)
    rows["origin_node"] = rows["origin"].map(graph.zone_node).to_numpy(dtype=np.int64)
    rows["destination_node"] = rows["destination"].map(graph.zone_node).to_numpy(dtype=np.int64)
    return rows, lost, intrazonal


def all_or_nothing(graph, rows, class_costs, threads=0):
    """Every row's trips on its shortest route, per class.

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


def line_search(slope):
    """The step s in [0, 1] where `slope(s)` is zero, by bisection: the minimum on the line of an objective whose
    derivative along the step is `slope`, a rising function. A slope still negative at 1 gives 1; a slope already
    positive at 0 gives 0."""
    if slope(1.0) <= 0.0:
        return 1.0
    if slope(0.0) >= 0.0:
        return 0.0
    low, high = 0.0, 1.0
    while high - low > STEP_PRECISION:
        middle = 0.5 * (low + high)
        if slope(middle) > 0.0:
            high = middle
        else:
            low = middle
    return 0.5 * (low + high)


def conjugate_point(x, y, previous, before, last_step, curvature):
    """The point the flows move towards in the conjugate methods of Frank and Wolfe (Mitradjieva and Lindberg 2013).

    Plain Frank and Wolfe moves from the flows x towards the all-or-nothing flows y, and near the equilibrium its
    moves zigzag. Here the point is a mix of y, the point of the iteration before (`previous`) and the one before
    that (`before`), with shares chosen so that the new move is conjugate to the last one, and to the one before
    it: for two moves a and b, sum over the links of a * t' * b = 0, with t' the slope of the links' times
    (`curvature`). All arguments are flows per link, in car equivalents, of all classes together. Returns the
    shares of (y, previous, before), each zero or more, which add up to 1: (1, 0, 0) is plain Frank and Wolfe,
    taken when there is no point before, and after a step of 1 (the flows are then the point before itself) or
    of 0 (the last move led nowhere); (., ., 0) is the conjugate method, taken when there is one point before.
    """
    if previous is None or last_step >= 1.0 or last_step <= 0.0:
        return 1.0, 0.0, 0.0

    def product(a, b):
        return float(np.sum(a * curvature * b))

    to_y, to_previous = y - x, previous - x
    if before is None:
        # Conjugate: the move to (share * previous + (1 - share) * y) is conjugate to the move to `previous`.
        over = product(to_previous, y - previous)
        share = product(to_previous, to_y) / over if over != 0.0 else 0.0
        share = min(max(share, 0.0), CONJUGATE_LIMIT) if np.isfinite(share) else 0.0
        return 1.0 - share, share, 0.0
    # Biconjugate: also conjugate to the move before the last, which went from the flows then to `before`.
    to_before = last_step * previous + (1.0 - last_step) * before - x
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = -np.divide(product(to_before, to_y), product(to_before, before - previous))
        mu = float(mu) if np.isfinite(mu) and mu > 0.0 else 0.0  # cut first: nu below is then right for the mix left
        nu = -np.divide(product(to_previous, to_y), product(to_previous, to_previous)) + mu * last_step / (1.0 - last_step)
    nu = float(nu) if np.isfinite(nu) and nu > 0.0 else 0.0
    of_y = 1.0 / (1.0 + mu + nu)
    return of_y, nu * of_y, mu * of_y


def points_kept(point, plain, previous):
    """The two points the next conjugate move looks back at, after a move towards `point`: that point, and the
    point before it. After a plain move (towards the all-or-nothing flows alone) the point before is forgotten,
    so that the next move is conjugate to this one only: the run starts again from here."""
    return point, (None if plain else previous)


class Mix:
    """The weight of each all-or-nothing load in the flows of an equilibrium, followed move by move.

    The flows start as the first load, x = y_0. Iteration n loads y_n and moves the flows a step s towards a point
    p: x = x + s * (p - x). Under successive averages and Frank and Wolfe p = y_n; under the biconjugate method p
    mixes y_n with the two points the moves before went towards (`conjugate_point`), each itself a mix of loads.
    So the flows, and every point, are a mix of the loads, x = sum over k of w_k * y_k, and making each move on
    the weights w instead of on the flows gives them. Every weight is zero or more and they add up to 1. `felt`
    holds the times (minutes, per link of the mode) each load was made at; `other` each class's other costs in
    minutes, added to them."""

    def __init__(self, other, felt):
        self.other, self.felt = other, [felt]
        self.weights, self.previous, self.before = np.ones(1), None, None

    def move(self, felt, step, shares):
        """One iteration's move: its load made at the times `felt`, its point the mix `shares` of that load, the
        point before and the one before that ((1, 0, 0): the load alone), its step `step`."""
        self.felt.append(felt)
        weights, previous, before = (None if w is None else np.append(w, 0.0) for w in (self.weights, self.previous, self.before))
        load = np.zeros(len(weights))
        load[-1] = 1.0
        of_load, of_previous, of_before = shares
        plain = not (of_previous > 0.0 or of_before > 0.0)
        point = load if plain else of_load * load + of_previous * previous + (of_before * before if before is not None else 0.0)
        self.weights = weights + step * (point - weights)
        self.previous, self.before = points_kept(point, plain, previous)


def method_used(classes, rows, run):
    """The method an equilibrium of cars runs by: the one asked, but successive averages when the classes that
    have car trips count as different numbers of cars. Then a link's cost for one class depends on another class's
    flow through that class's car equivalent (the costs are not symmetric between classes), but weighting each class's
    costs by its car equivalent gives an objective the equilibrium minimises; successive averages need no line search,
    and their loadings are that objective's (the manual's page Assignments). Under logit routes (SUE) also when
    such a class has no coefficient on time above zero: Fisk's objective, which the line search follows there, is
    divided by it."""
    with_trips = set(rows["class_id"]) & set(classes.ids)
    equivalents = {classes[c]["car_equivalent"] for c in with_trips}
    timeless = run["routes"] == "logit" and any(not classes[c]["coefficients"][costs.TIME_COEFFICIENT["car"]] > 0 for c in with_trips)
    return "msa" if len(equivalents) > 1 or timeless else run["method"]


def relative_gap(cost_of_flows, cost_of_least):
    """(sum x * m - sum y * m) / sum x * m: how much of the cost travelled at the flows x would be saved if every
    traveller took a shortest route at those costs. Zero at equilibrium, and zero when nothing travels. A value
    below zero only by rounding (the two sums equal to their last digits) is given as zero; one further below
    zero, which no correct loading gives, is left to be seen."""
    if not cost_of_flows > 0 and not np.isnan(cost_of_flows):
        return 0.0
    gap = (cost_of_flows - cost_of_least) / cost_of_flows
    return 0.0 if -1e-12 < gap < 0.0 else gap


class Problem:
    """What an equilibrium of one mode works on: the links' delay functions, and per class c its demand (under the
    logit the trips of each pair, `pairs`; else the demand rows, `loading`), its weight in car equivalents, its
    coefficient k_c on time, its path-size coefficient b_c and its other costs per link: in cost units
    (`other_cost`) and in minutes (`other`, divided by k_c), infinite on a link the class is barred from, and zero
    there in `payable` and `payable_cost`, for the sums over flows (a barred link carries none of the class).
    `started` is when the equilibrium started."""

    def __init__(self, network, classes, graph, rows, run):
        self.started = time.perf_counter()
        self.network, self.graph, self.run, self.ids = network, graph, run, classes.ids
        self.logit = run["routes"] == "logit"
        self.system = run["objective"] == "system" and not self.logit
        self.method = method_used(classes, rows, run)
        links = network._links.iloc[graph.link_rows]
        self.free_flow = costs.free_flow_min(network, graph.mode)[graph.link_rows]
        self.capacity, self.alpha, self.beta = costs.delay_parameters(links, graph.link_ids, run["bpr_alpha"], run["bpr_beta"])
        self.lengths = np.nan_to_num(links["length_m"].to_numpy(dtype=float))
        self.weight, self.per_minute, self.b, self.other_cost, self.other = {}, {}, {}, {}, {}
        self.pairs, self.ends, self.trips, self.loading = {}, {}, {}, {}
        for c in classes.ids:
            mine = rows[rows["class_id"] == c]
            coefficients = classes[c]["coefficients"]
            per_minute = coefficients[costs.TIME_COEFFICIENT[graph.mode]]
            if len(mine) > 0 and not per_minute > 0 and not self.logit:
                raise ValueError(f"classes: class '{c}' has the coefficient {per_minute:g} on car time; under congestion it must be above zero")
            self.weight[c], self.per_minute[c], self.b[c] = classes[c]["car_equivalent"], per_minute, coefficients[f"{graph.mode}_ln_path_size"]
            self.other_cost[c] = costs.other_cost(network, classes, c, graph.mode, len(mine) > 0)[graph.link_rows]
            self.other[c] = self.other_cost[c] / (per_minute if per_minute > 0 else 1.0)
            if self.logit:
                self.pairs[c] = logit.class_pairs(rows, c)
                self.ends[c] = (self.pairs[c]["origin_node"].to_numpy(), self.pairs[c]["destination_node"].to_numpy())
                self.trips[c] = self.pairs[c]["trips_per_h"].to_numpy(dtype=float)
            else:
                self.loading[c] = graph.pairs(mine["origin_node"], mine["destination_node"], mine["trips_per_h"])
        self.payable = {c: np.where(np.isfinite(other), other, 0.0) for c, other in self.other.items()}
        self.payable_cost = {c: np.where(np.isfinite(other), other, 0.0) for c, other in self.other_cost.items()}
        # The car equivalent of the classes with trips, one value whenever the line search is used (`method_used`).
        self.car_weight = max([self.weight[c] for c in set(rows["class_id"]) & set(classes.ids)], default=1.0)

    def real_time(self, total):
        """The links' times at the flows `total` (in car equivalents); without congestion their free-flow times."""
        if not self.run["congestion"]:
            return self.free_flow
        return costs.link_time(self.free_flow, total, self.capacity, self.alpha, self.beta)

    def felt_time(self, total):
        """The time routes are chosen on at the flows `total`: the links' own, or for the system optimum the time
        a car adds to all."""
        if self.system:
            return costs.marginal_time(self.free_flow, total, self.capacity, self.alpha, self.beta)
        return self.real_time(total)

    def felt_time_slope(self, total):
        """How fast that time rises with the flow."""
        slope = costs.marginal_time_slope if self.system else costs.link_time_slope
        return slope(self.free_flow, total, self.capacity, self.alpha, self.beta)

    def car_equivalents(self, flows):
        return sum(self.weight[c] * flows[c] for c in self.ids)

    def cost_of(self, flows, felt):
        return sum(float(flows[c] @ (felt + self.payable[c])) for c in self.ids)

    def other_costs(self, flows):
        return sum(float(flows[c] @ self.payable[c]) for c in self.ids)

    def objective_of(self, flows):
        """DUE: Beckmann's objective at the link flows (the total time for the system optimum), when every class
        counts as one car."""
        if not all(self.weight[c] == 1.0 for c in self.ids):
            return np.nan
        total = self.car_equivalents(flows)
        if self.system:
            on_links = total * costs.link_time(self.free_flow, total, self.capacity, self.alpha, self.beta)
        else:
            on_links = costs.time_integral(self.free_flow, total, self.capacity, self.alpha, self.beta)
        return float(on_links.sum()) + self.other_costs(flows)

    def choice(self, routes, times, c):
        """Class c's probability of each route of `routes` and each pair's logsum at the link times `times`: in the
        equilibrium's loop and for its routes table (every other logsum and probability is `loads.RouteSource`'s)."""
        return routes.probabilities(routes.sum(self.per_minute[c] * times + self.payable_cost[c]), self.run["nest_scale"], self.b[c])

    def route_set(self, c, k):
        """Class c's `k` routes of each pair at its free-flow cost (`logit.route_set`)."""
        penalty = (self.run["link_penalty"], self.run["path_size_penalty"])
        cost = self.per_minute[c] * self.free_flow + self.other_cost[c]
        return logit.route_set(self.network, self.graph, cost, *self.ends[c], k, self.run["threads"], penalty=penalty, recipe=route_sets.recipe_of(self.run))


def on_links(sets, flows):
    """Each class's flow on the links: `flows` itself without route sets, else the sum of its routes' flows."""
    return flows if sets is None else {c: sets[c].arc_flows(flow) for c, flow in flows.items()}


# The parts of the loop of `equilibrium`, each chosen by the settings: where the routes come from, the point the
# flows move towards, the gap, and the step.


def no_routes(p, sets, felt):
    """DUE: no route sets; the loads go straight to the links."""
    return None, 0


def fixed_routes(p, sets, felt):
    """SUE, route-based: each pair's `route_set_size` routes at the class's free-flow cost, made at the first call."""
    return (sets if sets is not None else {c: p.route_set(c, p.run["route_set_size"]) for c in p.ids}), 0


def grown_routes(p, sets, felt):
    """SUE, link-based: each pair's `search_routes` cheapest loopless routes at the times `felt` join its set
    when they are new (one: its cheapest route; more: `logit.route_set` at those costs, without a penalty). The
    sets start from those routes at free-flow times, or from the `seed_routes` routes the route-set search finds
    for the pair at free-flow cost. `join_rule`, `cap_routes` and `at_cap` may hold a route found back, or give it
    the place and the flow of the set's costliest route (`logit.RouteSet.add`); the joining rule is for the routes of
    a search, not for those a set starts from. Returns the sets and the number of routes that joined."""
    run = p.run
    if sets is None and run["seed_routes"] > 0:
        return {c: p.route_set(c, run["seed_routes"]) for c in p.ids}, 0
    start = sets is None
    if start:
        sets = {c: logit.RouteSet(len(p.free_flow), [[] for _ in p.trips[c]], p.lengths) for c in p.ids}
    rules = {"cap": run["cap_routes"], "replace": run["at_cap"] == "replace", "cheaper": run["join_rule"] == "cheaper" and not start}
    added = 0
    for c in p.ids:
        cost = p.per_minute[c] * felt + p.other_cost[c]
        if run["search_routes"] == 1:
            lengths, arcs = p.graph.paths_arcs(cost, *p.ends[c], run["threads"])
            pair = np.arange(len(lengths))
        else:  # costs met once: the routes are not kept with the network
            found = logit.route_set(p.network, p.graph, cost, *p.ends[c], run["search_routes"], run["threads"], store={}, recipe=route_sets.recipe_of(run))
            pair, lengths, arcs = found.pair, np.diff(found.first_entry), found.arcs
        added += sets[c].add(pair, lengths, arcs, cost, **rules)
    return sets, added


def all_or_nothing_point(p, sets, felt):
    """DUE: every demand row's trips on its pair's cheapest route at the times `felt` (one tree per origin):
    each class's flow on the links."""
    return {c: p.graph.load_arcs(felt + p.other[c], p.loading[c], p.run["threads"])[0] for c in p.ids}


def logit_point(p, sets, felt):
    """SUE: every pair's trips spread over its routes by the logit at the times `felt`: each class's route flows."""
    return {c: p.trips[c][sets[c].pair] * p.choice(sets[c], felt, c)[0] for c in p.ids}


def relative_gap_of(p, sets, flows, point, felt):
    """DUE: the relative gap of the flows against the all-or-nothing flows `point`, and the numbers `watch` gets."""
    cost_of_flows, cost_of_least = p.cost_of(flows, felt), p.cost_of(point, felt)
    gap = relative_gap(cost_of_flows, cost_of_least)
    return gap, {"gap": gap, "objective": p.objective_of(flows), "cost_of_flows": cost_of_flows, "cost_of_least": cost_of_least}


def residual_of(p, sets, flows, point, felt):
    """SUE: the residual, sum |f - point| over the routes of all classes / the trips of the pairs with a route."""
    trips = sum(float(p.trips[c][np.bincount(sets[c].pair, minlength=len(p.trips[c])) > 0].sum()) for c in p.ids)
    gap = sum(float(np.abs(flows[c] - point[c]).sum()) for c in p.ids) / trips if trips > 0 else 0.0
    return gap, {"gap": gap}


def averages_step(n, exponent):
    """Successive averages: the step 1 / (n + 1) ** exponent (DUE: exponent 1; SUE: `step_exponent`)."""
    return 1.0 / (n + 1) ** exponent


def best_step(p, sets, flows, point, total):
    """Frank and Wolfe's step: the least, on the line from the flows towards `point`, of the objective the
    equilibrium minimises, where its slope along the move is zero (`line_search`). `total`: the flows on the
    links in car equivalents."""
    return line_search(objective_slope(p, sets, flows, point, total))


def objective_slope(p, sets, flows, point, total):
    """The slope of the objective along the move from the flows towards `point`, as a function of the step s.
    DUE: Beckmann's objective, whose slope is sum m(x + s * (y - x)) * (y - x) over the links and classes. SUE:
    Fisk's, which adds the logit's own term (`entropy_slope`)."""
    move = {c: point[c] - flows[c] for c in p.ids}
    on = on_links(sets, move)
    move_total, move_vehicles, move_other = p.car_equivalents(on), sum(on.values()), p.other_costs(on)
    entropy = None if sets is None else entropy_slope(p, sets, flows, move)

    def slope(s):
        value = float(p.felt_time(total + s * move_total) @ move_vehicles) + move_other
        return value if entropy is None else value + entropy(s)

    return slope


def entropy_slope(p, sets, flows, move):
    """SUE: the slope along `move`, as a function of the step s, of the logit's own term of Fisk's objective (in
    minutes), sum over the classes c of (nest_scale / k_c) * sum over the routes r of
    f_r * (ln f_r - 1 + b_c * ln PS_r): sum over c of (nest_scale / k_c) * sum over the routes that move of
    move_r * (ln(f_r + s * move_r) + b_c * ln PS_r)."""
    parts = []
    for c in p.ids:
        moving = move[c] != 0.0
        if moving.any():
            scale, step = p.run["nest_scale"] / p.per_minute[c], move[c][moving]
            parts.append((scale, flows[c][moving], step, scale * p.b[c] * float(step @ np.log(sets[c].path_size[moving]))))

    def slope(s):
        with np.errstate(divide="ignore"):  # a route without flow (s = 0) has the slope minus infinity
            return sum(scale * float(step @ np.log(np.maximum(f + s * step, 0.0))) + fixed for scale, f, step, fixed in parts)

    return slope


def whole(p, sets, flows):
    """The vector the conjugate products run over (`conjugate_point`): the links' flows in car equivalents, and
    under route sets (SUE) every class's route flows after them. None stays None."""
    if flows is None:
        return None
    links = p.car_equivalents(on_links(sets, flows))
    return links if sets is None else np.concatenate([links, *(flows[c] for c in p.ids)])


def curvature(p, sets, flows, total):
    """The objective's second derivatives along `whole`: the slope t'(X) of the links' times (DUE), and under
    route sets (SUE, Fisk's objective) t'(X) over the classes' car equivalent and nest_scale / (k_c * f_r) on each
    route r of class c, infinite on a route without flow (a move from it is then plain)."""
    links = p.felt_time_slope(total)
    if sets is None:
        return links
    with np.errstate(divide="ignore", over="ignore"):  # infinite on a route without flow, or of a flow too small
        return np.concatenate([links / p.car_weight, *(p.run["nest_scale"] / (p.per_minute[c] * flows[c]) for c in p.ids)])


def iterate(p, find, watch=None):
    """The loop of every equilibrium (`equilibrium`), with its parts chosen by the settings: `find` the route sets.
    Returns a namespace: the route sets, the flows, the rows of the `iterations` table, the `Mix` (DUE), the
    iteration of the last growth of the sets, and what stopped the loop (`stopped_by`)."""
    run = p.run
    point_of, gap_of = (logit_point, residual_of) if p.logit else (all_or_nothing_point, relative_gap_of)
    felt = p.felt_time(0.0)
    sets, _ = find(p, None, felt)
    flows, iterations = point_of(p, sets, felt), []
    mix = Mix(p.other, p.felt_time(0.0)) if sets is None else None
    exponent = run["step_exponent"] if p.logit else 1.0
    previous, before = None, None  # the points of the two iterations before, for the conjugate moves
    last_step, counted_from, last_growth, stop = 1.0, 0, 0, None
    for n in range(1, (run["max_iterations"] if run["congestion"] else 0) + 1):
        total = p.car_equivalents(on_links(sets, flows))
        felt = p.felt_time(total)
        y = point_of(p, sets, felt)
        gap, numbers = gap_of(p, sets, flows, y, felt)
        # New routes are looked for when the flows are settled on the present sets (with `search_gap` infinite,
        # at every iteration); only grown sets find any.
        if gap <= max(run["search_gap"], run["gap"]):
            sets, added = find(p, sets, felt)
            if added:  # new routes start without flow; the objective has changed, so the next move is plain
                flows = {c: np.concatenate([flows[c], np.zeros(sets[c].n_routes - len(flows[c]))]) for c in p.ids}
                if run["at_cap"] == "replace":  # a route that took another's place has its flow: other links carry it
                    total = p.car_equivalents(on_links(sets, flows))
                    felt = p.felt_time(total)
                previous, before, last_growth = None, None, n
                if np.isfinite(run["search_gap"]):  # successive averages count their steps again from a growth
                    counted_from = n - 1
                y = point_of(p, sets, felt)
                gap, numbers = gap_of(p, sets, flows, y, felt)
        if watch is not None:
            watch(n, flows, numbers)
        stop = stopped_by(gap, n, time.perf_counter() - p.started, run)
        done = stop is not None
        step = np.nan  # the iteration that stops takes no step: its gap belongs to the flows returned
        if not done:
            point, shares = y, (1.0, 0.0, 0.0)
            if p.method == "biconjugate_frank_wolfe":
                with np.errstate(invalid="ignore"):  # a product over a route without flow: the move is plain
                    mixed = conjugate_point(*(whole(p, sets, v) for v in (flows, y, previous, before)), last_step, curvature(p, sets, flows, total))
                if mixed[1] > 0.0 or mixed[2] > 0.0:
                    of_y, of_previous, of_before = shares = mixed
                    point = {c: of_y * y[c] + of_previous * previous[c] + (of_before * before[c] if before is not None else 0.0) for c in p.ids}
            step = averages_step(n - counted_from, exponent) if p.method == "msa" else best_step(p, sets, flows, point, total)
            flows = {c: flows[c] + step * (point[c] - flows[c]) for c in p.ids}
            if mix is not None:
                mix.move(felt, step, shares)
            previous, before = points_kept(point, point is y, previous)
            last_step = step
        iterations.append(
            {"loop": p.graph.mode, "iteration": n, "gap": gap, "step": step, "objective": numbers.get("objective", np.nan), "seconds": time.perf_counter() - p.started}
        )
        if done:
            break
    return SimpleNamespace(sets=sets, flows=flows, iterations=iterations, mix=mix, last_growth=last_growth, stopped_by=stop)


def equilibrium(network, classes, graph, rows, run, watch=None):
    """The equilibrium of cars: DUE (`routes = "shortest"`: the user equilibrium, `objective = "user"`, or the
    system optimum, `"system"`) or SUE (`routes = "logit"`), in one loop whose parts the settings choose.

    Each class c has its own flow on every link, x_c, or under the logit on every route of its pairs' route
    sets, f_c. The links' times depend on the flow of all classes in car equivalents, X = sum of
    car_equivalent_c * x_c. A class chooses its routes on its cost in minutes, m_c = t(X) + (its other costs on
    the link) / (its coefficient on time); under the logit on the cost c_r = k_c * m_r of each route r.

        x = the point at free-flow times
        repeat for n = 1, 2, ...:
            (SUE, link-based: each pair's cheapest route at the times of x joins its set when it is new)
            y = the point at the times of x: DUE all-or-nothing, SUE the logit's shares of each pair's trips
            gap = DUE (sum x * m - sum y * m) / sum x * m           sums over classes and links
                  SUE sum |f - y| / sum of the trips                 the residual, over classes and routes
            stop when gap <= `gap` or n = `max_iterations`
            step = 1 / (n + 1) ** exponent                           successive averages (`msa`); DUE exponent 1
                 = the best s in [0, 1] on the line from x to y      Frank and Wolfe
            x = x + step * (y - x)

    The biconjugate method of Frank and Wolfe is the same loop with y replaced, in the last two lines, by a mix
    of y and the points the two iterations before moved towards (`conjugate_point`).

    Frank and Wolfe's step is the least, on the line from x to y, of the objective the equilibrium minimises when the
    links' costs are symmetric. DUE: the sum over the links of the integral of t from 0 to X, plus the classes' other
    costs (Beckmann, McGuire and Winsten 1956); sum m * (y - x) is its slope. SUE: Fisk's (1980), which adds sum over
    the classes of (nest_scale / k_c) * sum over the routes of f_r * (ln f_r - 1 + b_c * ln PS_r) and is least at the
    logit's shares. When classes count as different numbers of cars the costs are not symmetric and sum m * (y - x) is the
    slope of nothing; the objective with each class weighted by its car equivalent, whose slope is the sum over the
    classes of e_c * m_c * (y_c - x_c), is the one the equilibrium minimises. Such a run is made by successive
    averages, whatever `method` asks (see `method_used`).

    For the system optimum, t is replaced in the costs, in the gap and in the objective by the time a vehicle
    adds to all, t(X) + X * t'(X); the objective is then the total time sum X * t(X) in car-equivalent minutes plus the
    other costs, each class weighted by its car equivalent. The times returned are the real ones.

    The SUE's route sets (`route_set`): route-based, each pair's `route_set_size` routes made once at free-flow cost;
    link-based, sets that grow by each pair's cheapest routes (`grown_routes`), every route found keeping its
    flow, up to `cap_routes` routes a pair when that is set. Without congestion the loop returns the point at free-flow times.

    Returns a namespace: `flows` (each class's flow on the mode's links, in the order of `graph.link_rows`),
    `times` (the links' real times at those flows), `iterations` (the rows of the `iterations` table, whose
    `objective` is Beckmann's under DUE when every class counts as one car), `mix` (DUE: the weight of each load in
    the flows and the times it was made at, from which a pair's routes are found again, `openmobinet.loads`),
    `routes` (SUE: per class its route set, its pairs, its route flows and their probabilities at the final times),
    `grown` (link-based SUE: the routes in the sets, the iteration of the last growth and, with `cap_routes`, the sets
    that are full, the routes left out and the routes that took another's place) and `stopped_by` (what stopped the loop:
    `stopped_by` in `openmobinet.graph`; None without congestion). `watch(n, x, numbers)` is called at every
    iteration with the flows and a dict of `gap` and, under DUE, `objective`, `cost_of_flows` (sum x * m) and
    `cost_of_least` (sum y * m).
    """
    p = Problem(network, classes, graph, rows, run)
    find = (grown_routes if run["route_set"] == "grown" else fixed_routes) if p.logit else no_routes
    state, grown = iterate(p, find, watch), None
    if find is grown_routes:
        grown = {"routes_found": int(sum(state.sets[c].n_routes for c in p.ids)), "last_growth": state.last_growth}
        if run["cap_routes"] > 0:  # how often the largest size was met
            full = sum(int((np.bincount(state.sets[c].pair, minlength=state.sets[c].n_pairs) >= run["cap_routes"]).sum()) for c in p.ids)
            grown |= {"sets_at_cap": full, "routes_left_out": sum(len(state.sets[c].left_out) for c in p.ids), "routes_replaced": sum(state.sets[c].replaced for c in p.ids)}
    sets, flows = state.sets, state.flows
    on = on_links(sets, flows)
    times = p.real_time(p.car_equivalents(on))
    routes = None
    if sets is not None:
        routes = {c: {"set": sets[c], "pairs": p.pairs[c], "flow": flows[c], "probability": p.choice(sets[c], times, c)[0]} for c in p.ids}
    return SimpleNamespace(flows=on, times=times, iterations=state.iterations, mix=state.mix, routes=routes, grown=grown, stopped_by=state.stopped_by)


def assign(network, demand, classes=None, mode="car", **settings):
    """Assign the demand of one mode: every demand row naming `mode` travels by it.

    Settings (see `settings_of`): `routes`, `congestion`, `method`, `objective`, `bpr_alpha`, `bpr_beta`,
    `max_iterations`, `max_seconds`, `gap`, `nest_scale`, `route_set_size`, `max_routes`, `route_cost_tolerance`,
    `link_penalty`, `path_size_penalty`, `step_exponent`, `route_set`, `search_gap`, `search_routes`, `seed_routes`,
    `cap_routes`, `at_cap`, `join_rule`, `skim_pairs`, `intrazonal_factor`, `threads`, and those that make a route
    set by other generators and filters (`route_generators`, `route_candidates`, `route_labels`, `route_draws`,
    `draw_spread`, `draw_congestion`, `draw_congestion_column`, `route_seed`, `route_eliminations`,
    `max_detour_cost`, `max_detour_length`, `max_overlap`, `parallel_routes`, `route_selection`). With shortest
    routes and without congestion this is the all-or-nothing assignment
    at free-flow times; with congestion (cars) the deterministic user equilibrium (DUE), or the system optimum.
    With logit routes the trips of a pair spread over its route set: one loading without congestion, the
    stochastic user equilibrium (SUE) with it, route-based or link-based (`route_set`; the record of a
    link-based SUE says, under `route_sets`, how its sets grew). Returns a `Result` with the tables
    `links` (per link: flow and time), `link_classes` (per link and class: flow and cost), `skims` (per pair with
    demand and class, also each zone to itself with trips with `skim_pairs = "demand_and_inside"`, or every pair with
    `skim_pairs = "all"`, made when first read: the cost, time and length of its
    cheapest route at the final times, and under logit routes its `logsum` over the routes the assignment used (its
    `max_routes` of lowest cost), or for a pair without demand over those of the routes of the search of `route_set =
    "fixed"` at the final costs, after a route-based SUE at free-flow cost; on shortest routes no logsum: a traveller
    takes the cheapest route), `routes` (under logit routes: every route with
    its probability and flow), `iterations` (per iteration: the relative gap, or under logit routes the residual
    of the route flows; the step; the objective), and the record.

    A system optimum is not meant for skims: its `skims` give, for consistency, each pair's cheapest route among those
    it used, at the real times. Its travellers' mean time is in the record.
    """
    started = time.perf_counter()
    classes = Classes() if classes is None else classes
    counts = {}
    run = settings_of(mode, settings, counts)
    graph = mode_graph(network, mode)
    rows, lost, inside = demand_rows(demand, classes, mode, graph, counts)
    route_sets.check_columns(network, mode, run, counts, route_sets.searches(run))
    if mode == "car":
        unpriced = costs.unpriced_tolls(network, classes, [c for c in classes.ids if c in set(rows["class_id"])])
        tables.warn(counts, "tolls_not_priced", [f"class '{c}'" for c in unpriced], costs.TOLLS_NOT_PRICED)
    free_flow = costs.free_flow_min(network, mode)
    time_min, iterations, routes, mix, grown, stop = free_flow, None, None, None, None, None
    if run["routes"] == "logit" or run["congestion"]:
        if run["congestion"]:
            run["method"] = method_used(classes, rows, run)  # the record holds the method the run used
        solved = equilibrium(network, classes, graph, rows, run)
        flows = {class_id: graph.per_link(flow) for class_id, flow in solved.flows.items()}
        time_min = graph.per_link(solved.times, fill=np.nan)
        iterations, mix, grown, stop = solved.iterations, solved.mix, solved.grown, solved.stopped_by
        if solved.routes is not None:
            routes = logit.routes_table(network, classes, graph, solved.routes, solved.times)
    if stop not in (None, "gap"):
        limit = f"{run['max_iterations']} iterations" if stop == "max_iterations" else f"{run['max_seconds']:g} s"
        about = f"model(s) stopped at {limit} above the gap {run['gap']:g}"
        tables.warn(counts, "gap_not_reached", [f"{mode}, at a gap of {iterations[-1]['gap']:.3g}"], about)
    class_costs = link_costs(network, classes, mode, time_min, set(rows["class_id"]))
    # Which rows have a route does not depend on the times: one loading at the final costs tells.
    final_flows, least = all_or_nothing(graph, rows, class_costs, run["threads"])
    if run["routes"] == "shortest" and not run["congestion"]:
        flows = final_flows
    routed = np.isfinite(least)
    without_route = [f"{o} to {d}" for o, d in zip(rows["origin"][~routed], rows["destination"][~routed])]
    without_route += [f"{o} to {d}" for o, d in zip(lost["origin"], lost["destination"])]
    tables.warn(counts, "rows_without_route", without_route, f"{mode} demand row(s) without a route, not assigned")
    links = links_table(network, classes, mode, graph, flows, free_flow, time_min)
    if not iterations:  # one loading, no gap
        seconds = time.perf_counter() - started
        iterations = [{"loop": mode, "iteration": 0, "gap": np.nan, "step": 1.0, "objective": np.nan, "seconds": seconds}]
    iterations = pd.DataFrame(iterations)
    of_mode = {
        "trips_assigned_per_h": float(rows["trips_per_h"][routed].sum()),
        "trips_inside_one_zone_per_h": float(inside["trips_per_h"].sum()),
        "trips_without_route_per_h": float(rows["trips_per_h"][~routed].sum() + lost["trips_per_h"].sum()),
        **totals(links, network, rows["trips_per_h"][routed].sum()),
    }
    found = {"iterations": len(iterations), "modes": {mode: of_mode}}
    if run["congestion"]:
        found["gap"] = float(iterations["gap"].iloc[-1])
        found["stopped_by"] = stop
    if grown is not None:
        found["route_sets"] = grown
    result = Result(
        record_of(network, demand, classes, mode, run, counts, found),
        links=links,
        link_classes=link_classes_table(network, mode, graph, flows, class_costs),
        iterations=iterations,
        routes=routes,
    )
    result.network = network
    result._assigned = rows.loc[routed, ["origin", "destination", "class_id", "modes", "trips_per_h"]].assign(mode=mode).reset_index(drop=True)
    result.loads = loads_of(network, classes, mode, graph, rows, run, mix, class_costs, time_min, None if routes is None else solved.routes)
    # The skims are made when read (`skim.of_assignment`), their warnings counted in the record then.
    result.skims = lambda: skims_of_assignment(network, classes, mode, rows, run, result.loads[mode], result.record["warnings"], result._logsums, inside)
    result.record["seconds"] = time.perf_counter() - started
    return result


def loads_of(network, classes, mode, graph, rows, run, mix, class_costs, time_min, chosen):
    """What the routes behind an assignment are found again from (`openmobinet.loads`; for `Result.routes_between`,
    the choice of mode and the map): under the logit its route sets (`chosen`); else the loads of its equilibrium
    (`mix`), or its one loading at the classes' final costs."""
    if run["routes"] == "logit":
        return {mode: SetRoutes(network, graph, chosen, class_costs, time_min, run)}
    if not run["congestion"]:
        return {mode: Loads.one(network, graph, rows, class_costs, time_min, run)}
    kind = "system optimum" if run["objective"] == "system" else "user equilibrium"
    return {mode: Loads(network, graph, rows, mix, class_costs, time_min, kind, run)}


def link_costs(network, classes, mode, time_min, with_trips):
    """Each class's cost of every link at the times `time_min`. A class without a trip by the mode whose cost
    cannot be made (its coefficients or its barred links name a column the links lack) gets missing costs: it
    loads nothing, so the run goes on."""
    found = {}
    for class_id in classes.ids:
        try:
            found[class_id] = costs.class_cost(network, classes, class_id, mode, time_min)
        except ValueError:
            if class_id in with_trips:
                raise
            found[class_id] = np.full(len(network._links), np.nan)
    return found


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
            table["volume_capacity"] = equivalent / links["capacity_veh_h"].to_numpy(dtype=float)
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
        if name != "rows_inside_one_zone":  # the demand's count is over all modes; the run's own is this mode's
            warnings[name] = warnings.get(name, 0) + count
    for name, count in counts.items():
        warnings[name] = warnings.get(name, 0) + count
    table = demand._table
    return {
        "version": _core.version(),
        "model": "assign",
        "mode": mode,
        "settings": settings_used(run),
        "parameters": network.parameters,
        "classes": classes.to_dict(),
        "network": {"nodes": len(network._nodes), "links": len(network._links), "zones": len(network._zones)},
        "demand": {"rows": len(table), "trips_per_h": float(table["trips_per_h"].sum())},
        "warnings": warnings,
        "found": found,
    }
