"""Route sets, path sizes, logit loading and the stochastic user equilibrium.

The route set of a pair of zones, for a class and a mode, is its `max_routes` cheapest loopless routes at the
class's free-flow cost; with a penalty (`link_penalty`, `path_size_penalty`) the routes after the first differ more
(see `route_set`). Among them the travellers of the pair spread by a logit model:

    P_r is proportional to exp(-c_r / mu - b * ln PS_r)

c_r the route's cost at the current link times, mu the `nest_scale` (1 / mu is often written theta), PS_r the
route's path size by length (Ben-Akiva and Bierlaire 1999) and b the class's coefficient `<mode>_ln_path_size`:
-1 gives the path-size logit, in which routes that share links count for less; 0 the plain logit.

Without congestion that is one loading. With congestion (cars) the route flows move step by step towards their
target, by 1 / (n + 1) to the power `step_exponent` (0.75 by default; 1 is successive averages), to the
stochastic user equilibrium, in which no traveller can lower the cost they perceive.
"""

import time

import numpy as np
import pandas as pd

from openmobinet import _core, costs
from openmobinet.classes import Classes
from openmobinet.graph import _indices, _values, mode_graph, stopped_by, thread_count


class RouteSet:
    """The routes of a list of pairs, on the links of one mode (numbered as the mode's graph numbers them).

    `first[i]` to `first[i + 1]` are the routes of pair i, cheapest first at free-flow cost; `pair` gives each
    route's pair and `number` its rank in the pair (0 the cheapest). `length_m` and `path_size` are per route.
    """

    def __init__(self, n_arcs, routes_of_pairs, arc_length):
        counts = np.array([len(routes) for routes in routes_of_pairs], dtype=int)
        flat = [arcs for routes in routes_of_pairs for arcs in routes]
        self.n_arcs = n_arcs
        self.n_pairs = len(routes_of_pairs)
        self.n_routes = len(flat)
        self.first = np.concatenate([[0], np.cumsum(counts)])
        self.pair = np.repeat(np.arange(self.n_pairs), counts)
        self.number = np.arange(self.n_routes) - self.first[self.pair]
        # One entry per link of a route: the link, and the route it belongs to.
        self.arcs = np.concatenate(flat).astype(int) if flat else np.empty(0, dtype=int)
        self.route = np.repeat(np.arange(self.n_routes), [len(arcs) for arcs in flat])
        self.first_entry = np.concatenate([[0], np.cumsum([len(arcs) for arcs in flat])]).astype(int)
        self.length_m = self.sum(arc_length)
        self.path_size = self._path_sizes(arc_length)

    def sum(self, arc_values):
        """The sum of a link value along each route."""
        return np.bincount(self.route, weights=np.asarray(arc_values, dtype=float)[self.arcs], minlength=self.n_routes)

    def arc_flows(self, route_flow):
        """The flow on every link of the mode when each route carries `route_flow`."""
        return np.bincount(self.arcs, weights=route_flow[self.route], minlength=self.n_arcs)

    def expected(self, probability, route_values):
        """The expected value of a route's value over the routes of each pair, each route weighted by its
        probability; missing for a pair without a route."""
        summed = np.bincount(self.pair, weights=probability * route_values, minlength=self.n_pairs)
        return np.where(np.diff(self.first) > 0, summed, np.nan)

    def links_of(self, route):
        """The links of one route, in order."""
        return self.arcs[self.first_entry[route] : self.first_entry[route + 1]]

    def _path_sizes(self, arc_length):
        """PS_r = sum over the route's links of (link length / route length) / (the number of the pair's routes
        that use the link); 1 for a route of length 0. A route that shares no link has path size 1; n copies of
        one route have 1 / n each."""
        # How many routes of the same pair use each entry's link.
        key = self.pair[self.route] * self.n_arcs + self.arcs
        _, where, users = np.unique(key, return_inverse=True, return_counts=True)
        share = np.asarray(arc_length, dtype=float)[self.arcs] / users[where]
        summed = np.bincount(self.route, weights=share, minlength=self.n_routes)
        return np.where(self.length_m > 0, summed / np.where(self.length_m > 0, self.length_m, 1.0), 1.0)

    def probabilities(self, route_cost, nest_scale, path_size_coefficient):
        """Each route's probability within its pair, P_r proportional to exp(-c_r / mu - b * ln PS_r), and each
        pair's logsum, -mu * ln of the sum of those exponentials: the cost of the whole set as travellers
        perceive it (infinite for a pair without a route)."""
        value = -np.asarray(route_cost, dtype=float) / nest_scale - path_size_coefficient * np.log(self.path_size)
        best = np.full(self.n_pairs, -np.inf)
        np.maximum.at(best, self.pair, value)  # the exponentials are taken against each pair's best value
        # A pair whose routes all cost infinity (times beyond what a number holds) has no best value to compare
        # with: its routes then share equally.
        with np.errstate(invalid="ignore"):
            weight = np.exp(np.where(np.isfinite(best[self.pair]), value - best[self.pair], 0.0))
        total = np.bincount(self.pair, weights=weight, minlength=self.n_pairs)
        with np.errstate(divide="ignore"):
            logsum = -nest_scale * (best + np.log(total))
        return weight / total[self.pair], logsum


def route_set(network, graph, arc_cost, origins, destinations, k, threads=0, store=None, penalty=(0.0, 0.0)):
    """The `k` cheapest loopless routes of each pair of nodes at the link costs `arc_cost` (one per link of the
    mode), as a `RouteSet`. The routes found are kept with the network, by mode, `k`, penalty and cost: a loop
    does not make them again, classes with the same costs share them, and a changed network (a new network) has
    its own. `store` is a dict to keep them in instead, for costs that are not met again (those of one iteration).

    `penalty` is (`link_penalty`, `path_size_penalty`). With either above 0 the routes after the first differ:
    each next route is the cheapest at raised link costs that is not yet in the set. A link that n routes of the
    set already take costs more by `link_penalty` x n x its cost, and by `path_size_penalty` x (its length / the
    first route's length) x n / (n + 1). For a route as long as the first, the second raise adds up to
    `path_size_penalty` x (1 - the route's path size among the set and itself): a route the set covers entirely
    costs about `path_size_penalty` more, one it does not touch nothing more. The routes are then costed at their
    own costs, cheapest first. With both 0 the set is the `k` cheapest routes. (A first route of length 0 gives
    no raise by path size.) A penalty below about 0.05 can make the search slower than none: the routes already
    in the set then cost little more and have to be stepped past (on Delft, `link_penalty` 0.001 takes about three
    times as long as 0, and 0.2 less than 0).
    """
    arc_cost = np.where(np.isnan(arc_cost), np.inf, np.asarray(arc_cost, dtype=float))
    if (arc_cost < 0).any():
        link = graph.link_ids[np.flatnonzero(arc_cost < 0)[0]]
        raise ValueError(f"costs: the {graph.mode} cost of link '{link}' is negative; a cost is zero or more")
    store = network.__dict__.setdefault("_route_sets", {}) if store is None else store
    link_penalty, path_size_penalty = (float(value) for value in penalty)
    kept = store.setdefault((graph.mode, int(k), link_penalty, path_size_penalty, arc_cost.tobytes()), {})
    lengths = np.nan_to_num(network._links["length_m"].to_numpy(dtype=float)[graph.link_rows])
    pairs = list(zip((int(o) for o in origins), (int(d) for d in destinations)))
    missing = sorted({pair for pair in pairs if pair not in kept})
    if missing:
        per_pair, _, per_route, arcs = _core.shortest_routes(
            graph._core,
            _values(arc_cost),
            _indices([o for o, _ in missing]),
            _indices([d for _, d in missing]),
            int(k),
            thread_count(threads),
            link_penalty,
            path_size_penalty,
            _values(lengths) if path_size_penalty > 0 else None,
        )
        per_pair, per_route = np.frombuffer(per_pair, "<u4").astype(int), np.frombuffer(per_route, "<u4").astype(int)
        routes = np.split(np.frombuffer(arcs, "<u4").astype(int), np.cumsum(per_route)[:-1]) if len(per_route) else []
        ends = np.cumsum(per_pair)
        for pair, start, end in zip(missing, ends - per_pair, ends):
            kept[pair] = routes[start:end]
    return RouteSet(len(graph.link_rows), [kept[pair] for pair in pairs], lengths)


def class_pairs(rows, class_id):
    """The pairs of zones with trips of one class: a table with one row per pair, its zones (`origin`,
    `destination`), their nodes, and its trips per hour (its demand rows added). Two zones on one node are two
    pairs, with the same routes."""
    mine = rows[rows["class_id"] == class_id]
    grouped = mine.groupby(["origin", "destination"], sort=True)
    pairs = grouped.agg(origin_node=("origin_node", "first"), destination_node=("destination_node", "first"), trips_per_h=("trips_per_h", "sum"))
    return pairs.reset_index()


def logit_assignment(network, classes, graph, rows, run, watch=None):
    """The logit loading of one mode on route sets, and with `congestion` the stochastic user equilibrium.

    Per class c: its route sets at its free-flow costs, and the flow f_r on each route.

        f = demand * P at free-flow times                           one logit loading; without congestion: done
        repeat for n = 1, 2, ...:
            times = the delay function at the links' flows          all classes, in car equivalents
            target = demand * P at the routes' costs at those times
            residual = sum |f - target| / sum demand                 over the routes of all classes
            stop when residual <= `gap` or n = `max_iterations`
            f = f + (target - f) / (n + 1) ** `step_exponent`       successive averages at an exponent of 1

    Returns per class its route set, its pairs (a table: zones, nodes, trips), its route flows, probabilities
    and each pair's logsum; the links' times; the rows of the `iterations` table. `watch(n, flows, numbers)` is called at every iteration with the route flows per class
    and a dict holding the `gap` (the residual).
    """
    started = time.perf_counter()
    mode = graph.mode
    links = network._links.iloc[graph.link_rows]
    free_flow = costs.free_flow_min(network, mode)[graph.link_rows]
    capacity, alpha, beta = costs.delay_parameters(links, graph.link_ids, run["bpr_alpha"], run["bpr_beta"])

    sets, pairs, demand, per_minute, other, weight, path_size_coefficient = {}, {}, {}, {}, {}, {}, {}
    for c in classes.ids:
        coefficients = classes[c]["coefficients"]
        per_minute[c] = coefficients[costs.TIME_COEFFICIENT[mode]]
        pairs[c] = class_pairs(rows, c)
        other[c] = costs.other_cost(network, classes, c, mode, len(pairs[c]) > 0)[graph.link_rows]  # infinite on a barred link
        weight[c] = classes[c]["car_equivalent"]
        path_size_coefficient[c] = coefficients[f"{mode}_ln_path_size"]
        sets[c] = route_set(
            network, graph, per_minute[c] * free_flow + other[c], pairs[c]["origin_node"], pairs[c]["destination_node"], run["max_routes"], run["threads"],
            penalty=(run["link_penalty"], run["path_size_penalty"]),
        )
        demand[c] = pairs[c]["trips_per_h"].to_numpy(dtype=float)[sets[c].pair]  # each route's pair's trips

    def choose(times):
        """Each class's route probabilities and logsums at the link times."""
        chosen = {}
        for c in classes.ids:
            route_cost = sets[c].sum(per_minute[c] * times + np.where(np.isfinite(other[c]), other[c], 0.0))
            chosen[c] = sets[c].probabilities(route_cost, run["nest_scale"], path_size_coefficient[c])
        return chosen

    def link_times(flows):
        if not run["congestion"]:
            return free_flow
        car_equivalents = sum(weight[c] * sets[c].arc_flows(flows[c]) for c in classes.ids)
        return costs.link_time(free_flow, car_equivalents, capacity, alpha, beta)

    chosen = choose(free_flow)
    flows = {c: demand[c] * chosen[c][0] for c in classes.ids}
    iterations = []
    if run["congestion"]:
        all_trips = sum(float(demand[c][sets[c].number == 0].sum()) for c in classes.ids)
        for n in range(1, run["max_iterations"] + 1):
            chosen = choose(link_times(flows))
            target = {c: demand[c] * chosen[c][0] for c in classes.ids}
            residual = sum(float(np.abs(flows[c] - target[c]).sum()) for c in classes.ids) / all_trips if all_trips > 0 else 0.0
            if watch is not None:
                watch(n, flows, {"gap": residual})
            done = stopped_by(residual, n, time.perf_counter() - started, run) is not None
            step = np.nan
            if not done:
                step = 1.0 / (n + 1) ** run["step_exponent"]
                flows = {c: flows[c] + step * (target[c] - flows[c]) for c in classes.ids}
            iterations.append({"model": mode, "iteration": n, "gap": residual, "step": step, "objective": np.nan, "seconds": time.perf_counter() - started})
            if done:
                break
    times = link_times(flows)
    chosen = choose(times)
    found = {
        c: {"set": sets[c], "pairs": pairs[c], "flow": flows[c], "probability": chosen[c][0], "logsum": chosen[c][1]}
        for c in classes.ids
    }
    return found, times, iterations


def routes_table(network, classes, graph, found, times):
    """The result's `routes` table: one row per route of a pair, class and mode, with its links (ids joined by
    `;`), its length, its time and cost at the final link times, its path size, its probability and its flow."""
    link_ids = network._links["link_id"].to_numpy()[graph.link_rows]
    parts = []
    for class_id, one in found.items():
        routes, pairs = one["set"], one["pairs"]
        per_minute = classes[class_id]["coefficients"][costs.TIME_COEFFICIENT[graph.mode]]
        other = costs.other_cost(network, classes, class_id, graph.mode, routes.n_routes > 0)[graph.link_rows]
        route_time = routes.sum(times)
        parts.append(
            pd.DataFrame(
                {
                    "origin": pairs["origin"].to_numpy()[routes.pair],
                    "destination": pairs["destination"].to_numpy()[routes.pair],
                    "class_id": class_id,
                    "mode": graph.mode,
                    "route": routes.number,
                    "links": [";".join(link_ids[routes.links_of(route)]) for route in range(routes.n_routes)],
                    "length_m": routes.length_m,
                    "time_min": route_time,
                    "cost": per_minute * route_time + routes.sum(np.where(np.isfinite(other), other, 0.0)) + costs.mode_constant(classes, class_id, graph.mode),
                    "path_size": routes.path_size,
                    "probability": one["probability"],
                    "flow": one["flow"],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def skims_table(network, classes, graph, found, times):
    """The result's `skims` table under logit routes: per pair with demand and class, the `cost` of the route set
    as travellers perceive it (the logsum, plus the mode's constant), and the expected values over its routes,
    each route weighted by its probability, of `time_min`, `length_m` and the class's other cost attributes. A
    pair without a route has an infinite cost and missing expectations."""
    links = network._links.iloc[graph.link_rows]
    parts = []
    for class_id, one in found.items():
        routes, pairs = one["set"], one["pairs"]
        table = pd.DataFrame(
            {
                "origin": pairs["origin"].to_numpy(),
                "destination": pairs["destination"].to_numpy(),
                "class_id": class_id,
                "mode": graph.mode,
                "cost": one["logsum"] + costs.mode_constant(classes, class_id, graph.mode),
                "time_min": routes.expected(one["probability"], routes.sum(times)),
                "length_m": routes.expected(one["probability"], routes.length_m),
            }
        )
        for column in costs.attribute_columns(network, classes, class_id, graph.mode):
            if column not in links.columns:  # only a class without a trip can name a column the links lack
                continue
            of_routes = routes.sum(np.nan_to_num(links[column].to_numpy(dtype=float), nan=0.0))
            table[costs.skim_column(column, table.columns)] = routes.expected(one["probability"], of_routes)
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


def routes(network, origin, destination, mode="car", k=6, classes=None, class_id=None, nest_scale=0.5, threads=0, link_penalty=None, path_size_penalty=None):
    """The route set of `k` routes from zone `origin` to zone `destination` by `mode` at free-flow times (the
    cheapest loopless route, then routes that differ by the penalties; see `route_set`), as a routes table: per route its `links`, `length_m`, `time_min`, `cost`, `path_size` and the `probability` the
    logit model gives it within this set at the scale `nest_scale`. The costs are those of `class_id` in `classes`
    (default: the first class; without classes, time-only). No row when there is no route, or from a zone to
    itself.

    The routes come cheapest first, routes of equal cost in the order of their links in the links table. Without
    a penalty, when several routes of equal cost compete for the last place, which of them is taken is fixed (the same on every
    run) but follows no rule a user can rely on; the routes for `k` are always among the routes for `k + 1`.
    `link_penalty` and `path_size_penalty` (default: those of an assignment, 0.2 and 0) make the routes after the
    first differ (see `route_set`); with both 0 the routes are the `k` cheapest.
    """
    from openmobinet.assign import DEFAULTS  # here: the assignment imports this module

    link_penalty = DEFAULTS["link_penalty"] if link_penalty is None else link_penalty
    path_size_penalty = DEFAULTS["path_size_penalty"] if path_size_penalty is None else path_size_penalty
    classes = Classes() if classes is None else classes
    class_id = classes.ids[0] if class_id is None else str(class_id)
    if class_id not in classes:
        raise ValueError(f"classes: '{class_id}' is not one of the classes {', '.join(classes.ids)}")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"routes: k is {k!r}; it is a whole number, 1 or more")
    if isinstance(nest_scale, bool) or not isinstance(nest_scale, (int, float, np.integer, np.floating)) or not 0 < nest_scale < np.inf:
        raise ValueError(f"routes: nest_scale is {nest_scale!r}; it is a number above zero")
    for name, value in (("link_penalty", link_penalty), ("path_size_penalty", path_size_penalty)):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not 0 <= value < np.inf:
            raise ValueError(f"routes: {name} is {value!r}; it is a number, zero or more")
    graph = mode_graph(network, mode)
    for zone in (origin, destination):
        if str(zone) not in graph.zone_node:
            raise ValueError(f"zones: '{zone}' is not a zone with a node")
    pairs = pd.DataFrame(
        {
            "origin": [str(origin)],
            "destination": [str(destination)],
            "origin_node": [graph.zone_node[str(origin)]],
            "destination_node": [graph.zone_node[str(destination)]],
            "trips_per_h": [np.nan],
        }
    )
    times = costs.free_flow_min(network, mode)[graph.link_rows]
    coefficients = classes[class_id]["coefficients"]
    other = costs.fixed_cost(network, classes, class_id, mode)[graph.link_rows]
    arc_cost = coefficients[costs.TIME_COEFFICIENT[mode]] * times + other
    found = route_set(network, graph, arc_cost, pairs["origin_node"], pairs["destination_node"], k, threads, penalty=(link_penalty, path_size_penalty))
    route_cost = found.sum(np.where(np.isfinite(arc_cost), arc_cost, 0.0))
    probability, logsum = found.probabilities(route_cost, float(nest_scale), coefficients[f"{mode}_ln_path_size"])
    one = {"set": found, "pairs": pairs, "flow": np.full(found.n_routes, np.nan), "probability": probability, "logsum": logsum}
    return routes_table(network, Classes({class_id: classes[class_id]}), graph, {class_id: one}, times)
