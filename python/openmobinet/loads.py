"""The routes behind an assignment, found again after the run: for `Result.routes_between`, the choice of mode
and the map.

Under shortest routes (all-or-nothing, DUE, system optimum) every trip of a pair and class takes the shortest
route at some costs of the links. Without congestion that is one loading, at the final costs. At a user
equilibrium of cars (DUE), or at their system optimum, the flows are a weighted sum of the all-or-nothing loads
of the iterations,

    x = sum over the loads k of w_k * y_k,        each w_k zero or more, the w_k adding up to 1

(`assign.Mix` follows the weights as the equilibrium moves). A pair's route in load k is its shortest route at
that load's costs, found again with one tree of shortest routes per origin; a route's weight is the sum of the
weights of the loads that took it, and its flow is the pair's trips times its weight. The loads' costs are kept with the
result in memory only, as its network is: a result opened from a folder has none. An assignment by the logit
keeps its route sets (`SetRoutes`), made at once or grown.

Every route an assignment used stays, with its flow. Of a pair's routes (per class) the choice of mode prices, and
the map draws, its `max_routes` routes of lowest cost at the final times (`picked`).

Transit has no routes under optimal strategies. The choice of mode costs it by the logsum of each pair's
`max_routes` cheapest transit routes (`run.transit_costs`); `TransitChoice` finds those routes again, each with
its logit probability.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from openmobinet import costs, logit, transit_routes
from openmobinet.graph import mode_graph
from openmobinet.logit import link_marks, summed

#: The columns of the routes `Loads.routes` returns.
COLUMNS = ("origin", "destination", "class_id", "mode", "route", "links", "length_m", "time_min", "cost", "weight", "flow")


def pairs_of(rows):
    """Each pair of zones and class of demand rows, with its two nodes and its trips."""
    return rows.groupby(["origin", "destination", "class_id"], sort=False).agg(
        origin_node=("origin_node", "first"), destination_node=("destination_node", "first"), trips_per_h=("trips_per_h", "sum")
    ).reset_index()  # fmt: skip


def wanted(pairs, origins, destinations, class_id=None):
    """The rows of `pairs` of the pairs (origins[i], destinations[i]), and of the class `class_id` when given."""
    asked = pd.MultiIndex.from_arrays([[str(o) for o in origins], [str(d) for d in destinations]])
    keep = pd.MultiIndex.from_arrays([pairs["origin"].astype(str), pairs["destination"].astype(str)]).isin(asked)
    if class_id is not None:
        keep &= (pairs["class_id"] == str(class_id)).to_numpy()
    return pairs[keep].reset_index(drop=True)


class Loads:
    """The loads a mode's assignment to shortest routes is made of, kept with its result in memory only.

    `felt[k]` holds the times (minutes, per link of the mode in the order of `graph.link_rows`) load k was made
    at and `weights[k]` its weight in the flows; class c's cost of a link in load k is felt[k] + other[c]. Without
    congestion there is one load, of weight 1, at times zero with the class's final cost as its other cost.
    `kind` says what the loads make: `user equilibrium`, `system optimum` or `all-or-nothing` (one loading).
    """

    def __init__(self, network, graph, rows, mix, final_costs, final_times, kind, max_routes=1, gap=0.0):
        self.graph, self.kind, self.max_routes, self.gap = graph, kind, max_routes, gap
        self.felt, self.other, self.weights = mix.felt, mix.other, np.asarray(mix.weights, dtype=float)
        self.final_costs = {c: np.asarray(cost, dtype=float)[graph.link_rows] for c, cost in final_costs.items()}
        self.times = np.asarray(final_times, dtype=float)[graph.link_rows]
        self.lengths = network._links["length_m"].to_numpy(dtype=float)[graph.link_rows]
        self.pairs = pairs_of(rows)

    @classmethod
    def one(cls, network, graph, rows, class_costs, final_times, max_routes=1, gap=0.0):
        """The single load of an assignment without congestion, made at the classes' costs `class_costs` (per
        link of the table; a missing cost is no link, as for the loading)."""
        other = {c: np.where(np.isnan(cost[graph.link_rows]), np.inf, cost[graph.link_rows]) for c, cost in class_costs.items()}
        single = SimpleNamespace(felt=[np.zeros(len(graph.link_rows))], other=other, weights=np.ones(1))
        return cls(network, graph, rows, single, class_costs, final_times, "all-or-nothing", max_routes, gap)

    @property
    def mode(self):
        return self.graph.mode

    def routes(self, origins, destinations, class_id=None):
        """The distinct routes of the pairs (origins[i], destinations[i]) for each class with trips between them
        (or the class `class_id` alone): `origin`, `destination`, `class_id`, `mode`, `route` (0 the route of
        most weight), `links` (ids joined by `;`, in order), `length_m`, `time_min` and `cost` (the class's cost at
        the final times, without the ASC, as `skim.shortest_route`, the skims and a logit's routes give it),
        `weight` (the summed weights of the loads that took it; a pair's weights add up to 1) and `flow` (the
        pair's trips times its weight)."""
        found = self.found(origins, destinations, class_id)
        found["links"] = [";".join(self.graph.link_ids[arcs]) for arcs in found["arcs"]]
        return found[list(COLUMNS)]

    def found(self, origins, destinations, class_id=None):
        """As `routes`, with each route's links as their places in `graph.link_rows` (`arcs`) instead of ids, and
        its `number`: the order the loads found the routes in."""
        pairs = wanted(self.pairs, origins, destinations, class_id)
        parts = [self._of_group(pairs[pairs["class_id"].isin(group)]) for group in self._groups(pd.unique(pairs["class_id"]))]
        if not parts:
            names = (*COLUMNS[:5], "arcs", *COLUMNS[6:], "number")
            return pd.DataFrame({name: pd.Series(dtype=object if name in ("origin", "destination", "class_id", "mode", "arcs") else float) for name in names})
        found = pd.concat(parts, ignore_index=True)
        order = {key: i for i, key in enumerate(zip(pairs["origin"], pairs["destination"], pairs["class_id"]))}
        found["asked"] = [order[key] for key in zip(found["origin"], found["destination"], found["class_id"])]
        found = found.sort_values(["asked", "weight", "number"], ascending=[True, False, True], kind="stable").reset_index(drop=True)
        found["route"] = found.groupby("asked").cumcount()
        found["mode"] = self.mode
        return found.drop(columns="asked")

    def _groups(self, class_ids):
        """The classes in groups that pay the same costs of the links in every load, and so take the same routes."""
        groups = {}
        for class_id in class_ids:
            groups.setdefault(np.asarray(self.other[class_id], dtype=float).tobytes(), []).append(class_id)
        return list(groups.values())

    def _of_group(self, pairs):
        """The routes of `pairs`, whose classes pay the same costs: one search per load for the group."""
        ends = pairs[["origin_node", "destination_node"]].drop_duplicates().reset_index(drop=True)
        end_of = pd.MultiIndex.from_frame(ends).get_indexer(pd.MultiIndex.from_frame(pairs[["origin_node", "destination_node"]]))
        end, arcs, weight = self._distinct(self.other[pairs["class_id"].iloc[0]], ends["origin_node"].to_numpy(), ends["destination_node"].to_numpy())
        routes = pd.DataFrame({"end": end, "number": np.arange(len(end)), "weight": weight})
        found = pairs.assign(end=end_of).merge(routes, on="end").drop(columns=["end", "origin_node", "destination_node"])
        entry = np.repeat(np.arange(len(arcs)), [len(a) for a in arcs])
        flat = np.concatenate(arcs) if arcs else np.empty(0, dtype=np.int64)

        def along(values):
            return np.bincount(entry, weights=np.asarray(values, dtype=float)[flat], minlength=len(arcs))

        cost = {c: along(self.final_costs[c]) for c in pd.unique(found["class_id"])}
        number = found["number"].to_numpy()
        found["arcs"] = [arcs[n] for n in number]
        found["length_m"], found["time_min"] = along(self.lengths)[number], along(self.times)[number]
        found["cost"] = [cost[c][n] for c, n in zip(found["class_id"], number)]
        found["flow"] = found["trips_per_h"] * found["weight"]
        return found.drop(columns="trips_per_h")

    def _distinct(self, other, origins, destinations):
        """Each node pair's distinct routes over the loads, at the loads' costs `felt[k]` + `other`: the pair of
        each route (its place in `origins`), its links and its weight. A load of weight zero takes nothing."""
        marks = link_marks(len(self.lengths))  # tell whether a pair's route has changed from one load to the next
        seen, found_pair, found_arcs, taken, last = {}, [], [], [], None
        current = np.full(len(origins), -1)
        for felt, weight in zip(self.felt, self.weights):
            if not weight > 0.0:
                continue
            lengths, arcs = self.graph.paths_arcs(felt + other, origins, destinations)
            ends = np.cumsum(lengths)
            starts = ends - lengths
            key = (summed(marks[0], arcs, starts, ends), summed(marks[1], arcs, starts, ends))
            changed = np.ones(len(origins), dtype=bool) if last is None else (key[0] != last[0]) | (key[1] != last[1])
            for p in np.flatnonzero(changed):  # a pair whose route is the one of the load before keeps its number
                route = arcs[starts[p] : ends[p]]
                if len(route) == 0:  # no route: the pair is not joined
                    current[p] = -1
                    continue
                current[p] = seen.setdefault((p, route.tobytes()), len(found_pair))
                if current[p] == len(found_pair):
                    found_pair.append(p)
                    found_arcs.append(route)
            last = key
            routed = current[current >= 0]
            taken.append((routed, np.full(len(routed), weight)))
        numbers = np.concatenate([t[0] for t in taken]) if taken else np.empty(0, dtype=int)
        weights = np.concatenate([t[1] for t in taken]) if taken else np.empty(0)
        return np.array(found_pair, dtype=int), found_arcs, np.bincount(numbers, weights=weights, minlength=len(found_pair))


class SetRoutes:
    """The routes of a mode's assignment by the logit, its route sets (made at once or grown), kept with its result
    in memory only, as `Loads` keeps those of the other assignments. `chosen` holds per class its route set, its
    pairs and its route flows; `final_costs` each class's cost of every link at the final times `final_times`;
    `max_routes` and `gap` the assignment's, for `picked`."""

    kind = "logit"

    def __init__(self, network, graph, chosen, final_costs, final_times, max_routes, gap):
        self.graph, self.chosen, self.max_routes, self.gap = graph, chosen, max_routes, gap
        self.final_costs = {c: np.asarray(cost, dtype=float)[graph.link_rows] for c, cost in final_costs.items()}
        self.times = np.asarray(final_times, dtype=float)[graph.link_rows]

    @property
    def mode(self):
        return self.graph.mode

    def found(self, origins, destinations, class_id=None):
        """Every route of the pairs (origins[i], destinations[i]) for each class with trips between them (or the
        class `class_id` alone), as `Loads.found` gives them: `origin`, `destination`, `class_id`, `mode`, `number`
        (its place in the set: a set made at once is cheapest first at free-flow cost, a set grown in the order it
        was found), `arcs`, `length_m`, `time_min` and `cost` (the class's cost at the final times) and `flow`."""
        asked = pd.MultiIndex.from_arrays([[str(o) for o in origins], [str(d) for d in destinations]])
        parts = []
        for c, one in self.chosen.items():
            routes, pairs = one["set"], one["pairs"]
            if (class_id is not None and c != str(class_id)) or routes.n_routes == 0:
                continue
            taken = np.flatnonzero(pd.MultiIndex.from_arrays([pairs["origin"].astype(str), pairs["destination"].astype(str)]).isin(asked)[routes.pair])
            of_pair = routes.pair[taken]
            parts.append(pd.DataFrame({
                "origin": pairs["origin"].to_numpy()[of_pair], "destination": pairs["destination"].to_numpy()[of_pair], "class_id": c, "mode": self.mode,
                "number": routes.number[taken], "arcs": [routes.links_of(r) for r in taken], "length_m": routes.length_m[taken],
                "time_min": routes.sum(self.times)[taken], "cost": routes.sum(self.final_costs[c])[taken], "flow": one["flow"][taken],
            }))  # fmt: skip
        columns = ["origin", "destination", "class_id", "mode", "number", "arcs", "length_m", "time_min", "cost", "flow"]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def used_routes(loads, mode, origins, destinations, run):
    """The routes the assignment `loads` of `mode` used for the pairs (origins[i], destinations[i]), every class with
    trips between them at once, that `picked` takes: each pair's `max_routes` of lowest cost at the final times
    (walkers: their one shortest path). Found once per call, for `route_sets` to share among the classes."""
    if loads is None or len(origins) == 0:
        return None
    found = picked(loads.found([str(z) for z in origins], [str(z) for z in destinations]), 1 if mode == "walk" else run["max_routes"], run["gap"])
    return found.sort_values(["origin", "destination", "class_id", "number"], kind="stable")  # each set in its own order


def route_sets(network, classes, class_id, mode, time_min, origins, destinations, run, used=None, store=None):
    """The route set of each pair (origins[i], destinations[i]) of one class: the one place every logsum and skim of
    a road mode takes its routes from. Where the mode's assignment used routes of the pair and class (`used`, from
    `used_routes`), those; else the routes of the
    search of `route_set = "fixed"` at the class's costs at those times (`logit.searched_routes`: `max_routes` routes
    that differ by `link_penalty` and `path_size_penalty`); a zone to itself has none. Walkers take their shortest
    path alone: one route. Returns a `RouteSet` over the pairs and each route's cost at those times (without the
    ASC). Routes searched at times other than the free-flow times are kept in `store` (a dict classes share)."""
    graph = mode_graph(network, mode)
    k = 1 if mode == "walk" else run["max_routes"]
    cost = costs.class_cost(network, classes, class_id, mode, time_min)[graph.link_rows]
    origins, destinations = [str(zone) for zone in origins], [str(zone) for zone in destinations]
    of_pair = {}
    if used is not None:
        mine = used[used["class_id"] == class_id]
        for origin, destination, arcs in zip(mine["origin"], mine["destination"], mine["arcs"]):
            of_pair.setdefault((origin, destination), []).append(arcs)
    missing = list(dict.fromkeys(pair for pair in zip(origins, destinations) if pair not in of_pair and pair[0] != pair[1]))
    if missing:
        at_free_flow = np.array_equal(time_min, costs.free_flow_min(network, mode), equal_nan=True)
        searched = logit.searched_routes(
            network, graph, cost, [graph.zone_node[o] for o, _ in missing], [graph.zone_node[d] for _, d in missing], k, run["threads"],
            store=None if at_free_flow else ({} if store is None else store), penalty=(run["link_penalty"], run["path_size_penalty"]),
        )  # fmt: skip
        of_pair.update(zip(missing, searched))
    lengths = np.nan_to_num(network._links["length_m"].to_numpy(dtype=float)[graph.link_rows])
    routes = logit.RouteSet(len(graph.link_rows), [of_pair.get(pair, []) for pair in zip(origins, destinations)], lengths)
    return routes, routes.sum(np.where(np.isfinite(cost), cost, 0.0))


def logsums(classes, class_id, mode, routes, route_cost, run):
    """Each pair's logsum over its routes (`route_sets`), -nest_scale ln sum exp(-c_r / nest_scale - b ln PS_r), b the
    class's `<mode>_ln_path_size` (`RouteSet.probabilities`); infinite for a pair without a route. The logsum the
    choice of mode takes and the skims give, without the ASC."""
    return routes.probabilities(route_cost, run["nest_scale"], classes[class_id]["coefficients"][f"{mode}_ln_path_size"])[1]


def picked(found, max_routes, gap=0.0):
    """The routes of each pair and class, of those its assignment used (`found`: `origin`, `destination`,
    `class_id`, `cost` at the final times, `flow`, `number` the order found), that the choice of mode prices and
    the map draws: its `max_routes` routes of lowest cost, or all of them when the assignment used fewer. Costs
    within the relative `gap` of the pair's cheapest count as equal (a DUE's used routes cost the same to its
    gap); of equal cost the route of more flow comes first, then the one found first. The assignment itself keeps
    every route, with its flow. Returns those rows of `found`, cheapest first."""
    pair = ["origin", "destination", "class_id"]
    least = found.groupby(pair)["cost"].transform("min")
    ranked = found.assign(ranked=found["cost"].where(found["cost"] - least > gap * least, least))
    order = ranked.sort_values([*pair, "ranked", "flow", "number"], ascending=[True, True, True, True, False, True], kind="stable")
    return order[order.groupby(pair, sort=False).cumcount().to_numpy() < max_routes].drop(columns="ranked")


class TransitChoice:
    """The transit routes the choice of mode costs transit by, found again (kept with a run's result in memory
    only): each pair's `max_routes` cheapest transit routes (`transit_routes`) at the run's settings `run`, each
    with its logit probability and its share of the trips `rows` the run gave transit. Under `routes = "logit"`
    they are the routes transit was assigned to; under optimal strategies the lines' flows are the strategies'."""

    def __init__(self, network, transit, classes, run, rows):
        self.network, self.transit, self.classes, self.run = network, transit, classes, run
        self.rows = rows[rows["trips_per_h"] > 0][["origin", "destination", "class_id", "origin_node", "destination_node", "trips_per_h"]]
        self.kind = run["routes"]

    def found(self, origins, destinations):
        """Each route of the pairs (origins[i], destinations[i]) and their classes with transit trips: `origin`,
        `destination`, `class_id`, `rides` (a tuple of (line, sequence boarded, sequence left) per ride),
        `time_min` (walks, waits of `wait_factor` times the headway, and rides), `cost`, `probability`, `flow`."""
        rows = wanted(self.rows, origins, destinations)
        _, _, found = transit_routes.load(self.network, self.transit, rows, self.classes, {**self.run, "routes": "logit"})
        parts = []
        for class_id, one in found.items():
            graph, routes, pairs = one["graph"], one["set"], one["pairs"]  # its walks avoid the class's barred links
            minutes = graph.minutes_of(self.run["wait_factor"])
            parts.append(pd.DataFrame({
                "origin": pairs["origin"].to_numpy()[routes.pair], "destination": pairs["destination"].to_numpy()[routes.pair],
                "class_id": class_id, "rides": self._rides(graph, routes), "time_min": routes.sum(minutes),
                "cost": one["cost"], "probability": one["probability"], "flow": one["flow"],
            }))  # fmt: skip
        columns = ["origin", "destination", "class_id", "rides", "time_min", "cost", "probability", "flow"]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)

    @staticmethod
    def _rides(graph, routes):
        """Each route's rides: (line, sequence boarded, sequence left), from its arcs that board and alight (a
        change at one stop does both)."""
        boarded, left = np.full(len(graph.kind), -1), np.full(len(graph.kind), -1)
        boarded[graph.board_arcs[:, 0]], left[graph.alight_arcs[:, 0]] = graph.board_arcs[:, 1], graph.alight_arcs[:, 1]
        rides = [[] for _ in range(routes.n_routes)]
        for entry in np.flatnonzero((boarded[routes.arcs] >= 0) | (left[routes.arcs] >= 0)):
            arc, route = routes.arcs[entry], routes.route[entry]
            if left[arc] >= 0:
                rides[route][-1][1] = left[arc]
            if boarded[arc] >= 0:
                rides[route].append([boarded[arc], -1])
        line, sequence = graph.calls["line_id"].to_numpy(), graph.calls["sequence"].to_numpy()
        return [tuple((str(line[a]), int(sequence[a]), int(sequence[b])) for a, b in route) for route in rides]
