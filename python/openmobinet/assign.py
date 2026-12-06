"""Assignment of one mode's demand to the network.

All-or-nothing: every pair's trips, per class, go on the pair's least-cost route at free-flow times. One least-cost
tree per origin zone serves all its destinations.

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

from openmobinet import _core, costs, tables
from openmobinet.classes import Classes
from openmobinet import logit
from openmobinet.graph import mode_graph, stopped_by, thread_count
from openmobinet.loads import Loads
from openmobinet.result import Result
from openmobinet.skim import pairs_table, zone_costs

#: The settings of an assignment and their defaults; `routes` and `congestion` depend on the mode (below).
DEFAULTS = {
    "routes": None,
    "congestion": None,
    "method": None,
    "objective": "user",
    "bpr_alpha": 0.15,
    "bpr_beta": 4.0,
    "max_iterations": 500,
    "gap": 1e-4,
    "max_seconds": 3600.0,
    "nest_scale": 0.5,
    "max_routes": 6,
    "link_penalty": 0.2,
    "path_size_penalty": 0.0,
    "step_exponent": 0.75,
    "route_set": "fixed",
    "search_gap": np.inf,
    "seed_routes": 0,
    "threads": 0,
}
#: The words a setting may take.
CHOICES = {
    "routes": ("least_cost", "logit"),
    "method": ("frank_wolfe", "biconjugate_frank_wolfe", "msa"),
    "objective": ("user", "system"),
    "route_set": ("fixed", "grown"),
}
#: The largest share of the point before in a conjugate direction (Mitradjieva and Lindberg 2013: 1 - delta).
CONJUGATE_LIMIT = 0.99
#: How far the line search of Frank and Wolfe narrows the step.
STEP_PRECISION = 1e-12
#: How each mode chooses its routes by default: all on the least-cost route, or spread by a logit model.
DEFAULT_ROUTES = {"car": "least_cost", "bike": "logit", "walk": "least_cost"}
#: The method of an equilibrium by default, by `routes`: DUE by the biconjugate method, SUE by successive averages.
DEFAULT_METHOD = {"least_cost": "biconjugate_frank_wolfe", "logit": "msa"}


def settings_of(mode, given):
    """The settings of a run for `mode`: those given, the others at their defaults.

    `routes` is `least_cost` or `logit` (default: car and walk least cost, bike logit). `congestion` is true by
    default for cars; bike and walk times never depend on flow. Under congestion: `method` is
    `biconjugate_frank_wolfe` (the default for DUE: the best step towards a mix of the all-or-nothing flows and the
    two points before, which needs fewer iterations), `frank_wolfe` (the best step on the line towards the
    all-or-nothing flows) or `msa` (successive averages; the default for SUE); `objective` is `user` (the user
    equilibrium) or `system` (the system optimum); `bpr_alpha` and `bpr_beta` are the delay function's parameters
    on links without their own; the run stops at the relative gap `gap` or after `max_iterations`. Under logit
    routes: `max_routes` is the size of a pair's route set, `nest_scale` the logit's scale (mu; 1 / mu is often
    written theta), `link_penalty` (0.2 by default) and `path_size_penalty` (0 by default) make the routes after a
    pair's first differ (both 0: its `max_routes` cheapest routes; see `logit.route_set`); with congestion this is
    the SUE, whose route flows move until their residual is `gap`: by 1 / (n + 1) ** `step_exponent` under `msa`
    (0.75 by default; 1 is the method of successive averages; a smaller exponent takes larger steps, and above 1
    the steps die out before the equilibrium is reached), or by the best step on Fisk's objective. `route_set` is
    `fixed` (the default: each pair's set is made once, at free-flow cost; the SUE is route-based) or `grown`
    (the SUE is link-based: each pair's set starts from its cheapest route, or from the `seed_routes` routes the
    route-set search finds for it at free-flow cost, as for a fixed set of that size, and takes each pair's
    cheapest route at the costs of an iteration when it is new; a route is looked for at every iteration, or with
    a finite `search_gap` only when the residual on the present sets is at or under it; at the end each pair
    keeps its `max_routes` routes of most flow). `threads` is 0 for one per core, and a run never uses more
    threads than the machine has cores, whatever is asked."""
    if mode not in DEFAULT_ROUTES:
        raise ValueError(f"mode '{mode}' is not one of {', '.join(DEFAULT_ROUTES)}")
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"settings: {sorted(unknown)} are not settings; the settings are {', '.join(DEFAULTS)}")
    run = {**DEFAULTS, **given}
    if run["routes"] is None:
        run["routes"] = DEFAULT_ROUTES[mode]
    if run["method"] is None and run["routes"] in DEFAULT_METHOD:
        run["method"] = DEFAULT_METHOD[run["routes"]]
    for name, words in CHOICES.items():
        if run[name] not in words:
            raise ValueError(f"settings: {name} is '{run[name]}'; it is one of {', '.join(words)}")
    run["congestion"] = mode == "car" if run["congestion"] is None else bool(run["congestion"]) and mode == "car"
    for name in ("link_penalty", "path_size_penalty"):
        if isinstance(run[name], (bool, str)):
            raise ValueError(f"settings: {name} is {run[name]!r}; it is a number, zero or more")
    for name in ("bpr_alpha", "bpr_beta", "gap", "max_seconds", "nest_scale", "step_exponent", "link_penalty", "path_size_penalty", "search_gap"):
        run[name] = float(run[name])
        if not run[name] >= 0:
            raise ValueError(f"settings: {name} is {run[name]}; it is zero or more")
    for name in ("link_penalty", "path_size_penalty"):
        if not np.isfinite(run[name]):
            raise ValueError(f"settings: {name} is {run[name]}; it is a number, zero or more")
    if not (run["nest_scale"] > 0 and np.isfinite(run["nest_scale"])):
        raise ValueError(f"settings: nest_scale is {run['nest_scale']}; it is a number above zero")
    if run["routes"] == "logit" and run["congestion"] and run["objective"] == "system":
        raise ValueError("settings: objective 'system' is for least-cost routes; logit routes under congestion have no system optimum here")
    for name, least in (("max_iterations", 1), ("max_routes", 1), ("seed_routes", 0)):
        whole = isinstance(run[name], (int, np.integer, float)) and float(run[name]).is_integer()
        if isinstance(run[name], bool) or not whole or run[name] < least:
            raise ValueError(f"settings: {name} is {run[name]!r}; it is a whole number, {least} or more")
        run[name] = int(run[name])
    run["threads"] = thread_count(run["threads"])
    return run


def settings_used(run):
    """The settings a run used, for its record: those of the congestion only under congestion, those of the logit
    only under logit routes; there, the settings of a set that grows only when it does (`route_set` is then
    `grown`), and `step_exponent` for successive averages, `method` for another method."""
    used = ["routes", "congestion"]
    if run["routes"] == "logit":
        grown = ["route_set", "seed_routes"] if run["route_set"] == "grown" else []
        used += ["nest_scale", "max_routes", "link_penalty", "path_size_penalty", *grown]
        if run["congestion"]:
            used += ["bpr_alpha", "bpr_beta", "max_iterations", "gap", "max_seconds", "step_exponent" if run["method"] == "msa" else "method"]
            used += ["search_gap"] if grown else []
    elif run["congestion"]:
        used += ["method", "objective", "bpr_alpha", "bpr_beta", "max_iterations", "gap", "max_seconds"]
    return {name: run[name] for name in [*used, "threads"]}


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
    have car trips count as different numbers of cars. Then a link's cost for one class depends on the other
    classes' flows otherwise than theirs on its own, and Frank and Wolfe's line search has no objective to
    search; successive averages are the usual method for such asymmetric costs. Under logit routes (SUE) also when
    such a class has no coefficient on time above zero: Fisk's objective, which the line search follows there, is
    divided by it."""
    with_trips = set(rows["class_id"]) & set(classes.ids)
    equivalents = {classes[c]["car_equivalent"] for c in with_trips}
    timeless = run["routes"] == "logit" and any(not classes[c]["coefficients"][costs.TIME_COEFFICIENT["car"]] > 0 for c in with_trips)
    return "msa" if len(equivalents) > 1 or timeless else run["method"]


def relative_gap(cost_of_flows, cost_of_least):
    """(sum x * m - sum y * m) / sum x * m: how much of the cost travelled at the flows x would be saved if every
    traveller took a least-cost route at those costs. Zero at equilibrium, and zero when nothing travels. A value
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
        """Class c's probability of each route of `routes` and each pair's logsum at the link times `times`."""
        return routes.probabilities(routes.sum(self.per_minute[c] * times + self.payable_cost[c]), self.run["nest_scale"], self.b[c])

    def route_set(self, c, k):
        """Class c's `k` routes of each pair at its free-flow cost (`logit.route_set`)."""
        penalty = (self.run["link_penalty"], self.run["path_size_penalty"])
        return logit.route_set(self.network, self.graph, self.per_minute[c] * self.free_flow + self.other_cost[c], *self.ends[c], k, self.run["threads"], penalty=penalty)


def on_links(sets, flows):
    """Each class's flow on the links: `flows` itself without route sets, else the sum of its routes' flows."""
    return flows if sets is None else {c: sets[c].arc_flows(flow) for c, flow in flows.items()}


# The parts of the loop of `equilibrium`, each chosen by the settings: where the routes come from, the point the
# flows move towards, the gap, and the step.


def no_routes(p, sets, felt):
    """DUE: no route sets; the loads go straight to the links."""
    return None, 0


def fixed_routes(p, sets, felt):
    """SUE, route-based: each pair's `max_routes` routes at the class's free-flow cost, made at the first call."""
    return (sets if sets is not None else {c: p.route_set(c, p.run["max_routes"]) for c in p.ids}), 0


def grown_routes(p, sets, felt):
    """SUE, link-based: each pair's cheapest route at the times `felt` joins its set when it is new. The sets
    start from that route alone, or from the `seed_routes` routes the route-set search finds for the pair at
    free-flow cost. Returns the sets and the number of routes added."""
    if sets is None and p.run["seed_routes"] > 0:
        return {c: p.route_set(c, p.run["seed_routes"]) for c in p.ids}, 0
    if sets is None:
        sets = {c: logit.RouteSet(len(p.free_flow), [[] for _ in p.trips[c]], p.lengths) for c in p.ids}
    cheapest = {c: p.graph.paths_arcs(p.per_minute[c] * felt + p.other_cost[c], *p.ends[c], p.run["threads"]) for c in p.ids}
    return sets, sum(sets[c].add(*cheapest[c]) for c in p.ids)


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
    minutes), sum over the classes c of (mu / k_c) * sum over the routes r of f_r * (ln f_r - 1 + b_c * ln PS_r):
    sum over c of (mu / k_c) * sum over the routes that move of move_r * (ln(f_r + s * move_r) + b_c * ln PS_r)."""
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
    route sets (SUE, Fisk's objective) t'(X) over the classes' car equivalent and mu / (k_c * f_r) on each route r
    of class c, infinite on a route without flow (a move from it is then plain)."""
    links = p.felt_time_slope(total)
    if sets is None:
        return links
    with np.errstate(divide="ignore"):
        return np.concatenate([links / p.car_weight, *(p.run["nest_scale"] / (p.per_minute[c] * flows[c]) for c in p.ids)])


def iterate(p, find, watch=None, before_now=None):
    """The loop of every equilibrium (`equilibrium`), with its parts chosen by the settings: `find` the route sets.
    It starts at free-flow times, or goes on from `before_now`, what a loop before returned (after a trim), with
    `max_iterations` iterations of its own and the rows of the `iterations` table numbered on. Returns a
    namespace: the route sets, the flows, the rows of the `iterations` table, the `Mix` (DUE), the iteration of
    the last growth of the sets, and what stopped the loop (`stopped_by`)."""
    run = p.run
    point_of, gap_of = (logit_point, residual_of) if p.logit else (all_or_nothing_point, relative_gap_of)
    if before_now is None:
        felt = p.felt_time(0.0)
        sets, _ = find(p, None, felt)
        flows, iterations = point_of(p, sets, felt), []
    else:
        sets, flows, iterations = before_now.sets, before_now.flows, list(before_now.iterations)
    mix = Mix(p.other, p.felt_time(0.0)) if sets is None else None
    exponent = run["step_exponent"] if p.logit else 1.0
    previous, before = None, None  # the points of the two iterations before, for the conjugate moves
    done_before = len(iterations)
    last_step, counted_from, last_growth, stop = 1.0, done_before, 0, None
    rounds = run["max_iterations"] if run["congestion"] else 0
    for n in range(done_before + 1, done_before + rounds + 1):
        total = p.car_equivalents(on_links(sets, flows))
        felt = p.felt_time(total)
        y = point_of(p, sets, felt)
        gap, numbers = gap_of(p, sets, flows, y, felt)
        # New routes are looked for when the flows are settled on the present sets (always, at the default
        # `search_gap` of infinity); only grown sets find any.
        if gap <= max(run["search_gap"], run["gap"]):
            sets, added = find(p, sets, felt)
            if added:  # new routes start without flow; the objective has changed, so the next move is plain
                flows = {c: np.concatenate([flows[c], np.zeros(sets[c].n_routes - len(flows[c]))]) for c in p.ids}
                previous, before, last_growth = None, None, n
                if np.isfinite(run["search_gap"]):  # successive averages count their steps again from a growth
                    counted_from = n - 1
                y = point_of(p, sets, felt)
                gap, numbers = gap_of(p, sets, flows, y, felt)
        if watch is not None:
            watch(n, flows, numbers)
        stop = stopped_by(gap, n - done_before, time.perf_counter() - p.started, run)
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
            {"model": p.graph.mode, "iteration": n, "gap": gap, "step": step, "objective": numbers.get("objective", np.nan), "seconds": time.perf_counter() - p.started}
        )
        if done:
            break
    return SimpleNamespace(sets=sets, flows=flows, iterations=iterations, mix=mix, last_growth=last_growth, stopped_by=stop)


def trimmed(p, state, watch):
    """Link-based SUE: each pair keeps its `max_routes` routes of most flow (`logit.trim`), and the loop goes on
    on the sets kept, which no longer grow, until the residual is at or under `gap` again (without congestion the
    flows are the logit's shares of the sets kept): the flows are the SUE on the routes kept, the routes loaded,
    priced and drawn. `state` is what the loop returned; returns it after the trim, and what the record says of
    the sets: the routes found, the iteration of the last growth, the pairs trimmed, the trips on the routes
    dropped, the iterations after the trim, and the pairs whose cheapest route at the final costs costs less
    than every route of their set (beyond rounding)."""
    sets, flows, max_routes = state.sets, state.flows, p.run["max_routes"]
    found = {
        "routes_found": int(sum(sets[c].n_routes for c in p.ids)),
        "last_growth": state.last_growth,
        "pairs_trimmed": int(sum((np.bincount(sets[c].pair) > max_routes).sum() for c in p.ids)),
        "trips_on_dropped_routes_per_h": 0.0,
        "iterations_after_trim": 0,
    }
    if found["pairs_trimmed"] > 0:
        felt = p.felt_time(p.car_equivalents(on_links(sets, flows)))
        for c in p.ids:
            cost = sets[c].sum(p.per_minute[c] * felt + p.payable_cost[c])
            flows[c], dropped = logit.trim(sets[c], flows[c], cost, p.trips[c], max_routes)
            found["trips_on_dropped_routes_per_h"] += dropped
        if p.run["congestion"]:
            before = len(state.iterations)
            state = iterate(p, fixed_routes, watch, state)
            found["iterations_after_trim"] = len(state.iterations) - before
        else:
            state.flows = logit_point(p, sets, p.felt_time(0.0))
    sets, flows = state.sets, state.flows
    times = p.real_time(p.car_equivalents(on_links(sets, flows)))
    outside = 0
    for c in p.ids:
        cost = p.per_minute[c] * times + p.payable_cost[c]
        lengths, arcs = p.graph.paths_arcs(p.per_minute[c] * times + p.other_cost[c], *p.ends[c], p.run["threads"])
        least = np.bincount(np.repeat(np.arange(len(lengths)), lengths), weights=cost[arcs], minlength=len(lengths))
        in_set = np.full(len(lengths), np.inf)
        np.minimum.at(in_set, sets[c].pair, sets[c].sum(cost))
        outside += int(((lengths > 0) & (in_set - least > 1e-9 * least)).sum())
    found["pairs_cheapest_route_outside_set"] = outside
    return state, found


def equilibrium(network, classes, graph, rows, run, watch=None):
    """The equilibrium of cars: DUE (`routes = "least_cost"`: the user equilibrium, `objective = "user"`, or the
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

    Frank and Wolfe's step is the least, on the line from x to y, of the objective the equilibrium minimises when
    the links' costs are symmetric. DUE: the sum over the links of the integral of t from 0 to X, plus the
    classes' other costs (Beckmann, McGuire and Winsten 1956); sum m * (y - x) is its slope. SUE: Fisk's (1980),
    which adds sum over the classes of (mu / k_c) * sum over the routes of f_r * (ln f_r - 1 + b_c * ln PS_r) and
    is least at the logit's shares. When classes count as different numbers of cars the costs are not symmetric
    and that slope is the slope of nothing: such a run is made by successive averages, whatever `method` asks
    (see `method_used`).

    For the system optimum, t is replaced in the costs, in the gap and in the objective by the time a vehicle
    adds to all, t(X) + X * t'(X); the objective is then the total time sum X * t(X) plus the other costs, each
    class weighted by its car equivalent. The times returned are the real ones.

    The SUE's route sets (`route_set`): route-based, each pair's `max_routes` routes made once at free-flow cost;
    link-based, sets that grow by each pair's cheapest route (`grown_routes`) and are trimmed to `max_routes`
    routes at the end (`trimmed`). Without congestion the loop returns the point at free-flow times.

    Returns a namespace: `flows` (each class's flow on the mode's links, in the order of `graph.link_rows`),
    `times` (the links' real times at those flows), `iterations` (the rows of the `iterations` table, whose
    `objective` is Beckmann's under DUE when every class counts as one car), `mix` (DUE: the weight of each load in
    the flows and the times it was made at, from which a pair's routes are found again, `openmobinet.loads`),
    `routes` (SUE: per class its route set, its pairs, its route flows and probabilities and each pair's logsum)
    `grown` (link-based SUE: what the record says of its sets) and `stopped_by` (what stopped the loop:
    `stopped_by` in `openmobinet.graph`; None without congestion). `watch(n, x, numbers)` is called at every
    iteration with the flows and a dict of `gap` and, under DUE, `objective`, `cost_of_flows` (sum x * m) and
    `cost_of_least` (sum y * m).
    """
    p = Problem(network, classes, graph, rows, run)
    find = (grown_routes if run["route_set"] == "grown" else fixed_routes) if p.logit else no_routes
    state, grown = iterate(p, find, watch), None
    if find is grown_routes:
        state, grown = trimmed(p, state, watch)
    sets, flows = state.sets, state.flows
    on = on_links(sets, flows)
    times = p.real_time(p.car_equivalents(on))
    routes = None
    if sets is not None:
        routes = {c: dict(zip(("set", "pairs", "flow", "probability", "logsum"), (sets[c], p.pairs[c], flows[c], *p.choice(sets[c], times, c)))) for c in p.ids}
    return SimpleNamespace(flows=on, times=times, iterations=state.iterations, mix=state.mix, routes=routes, grown=grown, stopped_by=state.stopped_by)


def assign(network, demand, classes=None, mode="car", **settings):
    """Assign the demand of one mode: every demand row naming `mode` travels by it.

    Settings (see `settings_of`): `routes`, `congestion`, `method`, `objective`, `bpr_alpha`, `bpr_beta`,
    `max_iterations`, `gap`, `nest_scale`, `max_routes`, `step_exponent`, `route_set`, `search_gap`,
    `seed_routes`, `threads`. With least-cost routes and without congestion this is the all-or-nothing assignment
    at free-flow times; with congestion (cars) the deterministic user equilibrium (DUE), or the system optimum.
    With logit routes the trips of a pair spread over its route set: one loading without congestion, the
    stochastic user equilibrium (SUE) with it, route-based or link-based (`route_set`; the record of a
    link-based SUE says, under `route_sets`, how its sets grew and were trimmed). Returns a `Result` with the tables
    `links` (per link: flow and time), `link_classes` (per link and class: flow and cost), `skims` (per pair with
    demand and class: the cost, time and length of its least-cost route at the final times; under logit routes
    the logsum and the expected time and length over its routes), `routes` (under logit routes: every route with
    its probability and flow), `iterations` (per iteration: the relative gap, or under logit routes the residual
    of the route flows; the step; the objective), and the record.

    After a system optimum the `skims` still hold each pair's least cost at the real times, which is not what its
    travellers pay: they are spread so that the total is least. Their mean time is in the record.
    """
    started = time.perf_counter()
    classes = Classes() if classes is None else classes
    run = settings_of(mode, settings)
    counts = {}
    graph = mode_graph(network, mode)
    rows, lost, intrazonal_trips = demand_rows(demand, classes, mode, graph, counts)
    free_flow = costs.free_flow_min(network, mode)
    time_min, iterations, routes, skims, mix, grown, stop = free_flow, None, None, None, None, None, None
    if run["routes"] == "logit" or run["congestion"]:
        if run["congestion"]:
            run["method"] = method_used(classes, rows, run)  # the record holds the method the run used
        solved = equilibrium(network, classes, graph, rows, run)
        flows = {class_id: graph.per_link(flow) for class_id, flow in solved.flows.items()}
        time_min = graph.per_link(solved.times, fill=np.nan)
        iterations, mix, grown, stop = solved.iterations, solved.mix, solved.grown, solved.stopped_by
        if solved.routes is not None:
            routes = logit.routes_table(network, classes, graph, solved.routes, solved.times)
            skims = logit.skims_table(network, classes, graph, solved.routes, solved.times)
    if stop not in (None, "gap"):
        limit = f"{run['max_iterations']} iterations" if stop == "max_iterations" else f"{run['max_seconds']:g} s"
        about = f"model(s) stopped at {limit} above the gap {run['gap']:g}"
        tables.warn(counts, "gap_not_reached", [f"{mode}, at a gap of {iterations[-1]['gap']:.3g}"], about)
    class_costs = link_costs(network, classes, mode, time_min, set(rows["class_id"]))
    # Which rows have a route does not depend on the times: one loading at the final costs tells.
    final_flows, least = all_or_nothing(graph, rows, class_costs, run["threads"])
    if run["routes"] == "least_cost" and not run["congestion"]:
        flows = final_flows
    routed = np.isfinite(least)
    without_route = [f"{o} to {d}" for o, d in zip(rows["origin"][~routed], rows["destination"][~routed])]
    without_route += [f"{o} to {d}" for o, d in zip(lost["origin"], lost["destination"])]
    tables.warn(counts, "trips_without_route", without_route, f"{mode} demand row(s) without a route, not assigned")
    links = links_table(network, classes, mode, graph, flows, free_flow, time_min)
    if not iterations:  # one loading, no gap
        seconds = time.perf_counter() - started
        iterations = [{"model": mode, "iteration": 0, "gap": np.nan, "step": 1.0, "objective": np.nan, "seconds": seconds}]
    iterations = pd.DataFrame(iterations)
    of_mode = {
        "trips_assigned_per_h": float(rows["trips_per_h"][routed].sum()),
        "trips_inside_one_zone_per_h": intrazonal_trips,
        "trips_without_route_per_h": float(rows["trips_per_h"][~routed].sum() + lost["trips_per_h"].sum()),
        **totals(links, network, rows["trips_per_h"][routed].sum()),
    }
    found = {"iterations": len(iterations), "modes": {mode: of_mode}}
    if run["congestion"]:
        found["gap"] = float(iterations["gap"].iloc[-1])
        found["stopped_by"] = stop
    if grown is not None:
        found["route_sets"] = grown
    if skims is None:
        skims = skims_of_rows(network, classes, mode, time_min, rows, run["threads"])
    result = Result(
        record_of(network, demand, classes, mode, run, counts, found),
        links=links,
        link_classes=link_classes_table(network, mode, graph, flows, class_costs),
        skims=skims,
        iterations=iterations,
        routes=routes,
    )
    result.network, result.loads = network, loads_of(network, mode, graph, rows, run, mix, class_costs, time_min)
    result.record["seconds"] = time.perf_counter() - started
    return result


def loads_of(network, mode, graph, rows, run, mix, class_costs, time_min):
    """What the routes behind an assignment to least-cost routes are found again from (`Result.routes_between`):
    the loads of its equilibrium (`mix`), or its one loading at the classes' final costs; none under the logit."""
    if run["routes"] != "least_cost":
        return {}
    if not run["congestion"]:
        return {mode: Loads.one(network, graph, rows, class_costs, time_min)}
    kind = "system optimum" if run["objective"] == "system" else "user equilibrium"
    return {mode: Loads(network, graph, rows, mix, class_costs, time_min, kind)}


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
        "settings": settings_used(run),
        "parameters": network.parameters,
        "classes": classes.to_dict(),
        "network": {"nodes": len(network._nodes), "links": len(network._links), "zones": len(network._zones)},
        "demand": {"rows": len(table), "trips_per_h": float(table["trips_per_h"].sum())},
        "warnings": warnings,
        "found": found,
    }
