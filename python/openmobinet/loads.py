"""The routes behind an assignment, found again after the run: for `Result.routes_between` and for the map.

Under least-cost routes every trip of a pair and class takes the least-cost route at some costs of the links.
Without congestion that is one loading, at the final costs. At a user equilibrium of cars, or at their system
optimum, the flows are a weighted sum of the all-or-nothing loads of the iterations,

    x = sum over the loads k of w_k * y_k,        each w_k zero or more, the w_k adding up to 1

(`assign.Mix` follows the weights as the equilibrium moves). A pair's route in load k is its least-cost route at
that load's costs, found again with one least-cost tree per origin; a route's weight is the sum of the weights of
the loads that took it, and its flow is the pair's trips times its weight. The loads' costs are kept with the
result in memory only, as its network is: a result opened from a folder has none.

Transit has no routes under optimal strategies. The choice of mode costs it by the logsum of each pair's
`max_routes` cheapest transit routes (`run.transit_costs`); `TransitChoice` finds those routes again, each with
its logit probability.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from openmobinet import transit_routes
from openmobinet.transit_routes import ACCESS, BOARD_AGAIN, BOARD_FIRST, CHANGE, EGRESS, RIDE, TRANSFER

#: The seed of the marks that tell whether a pair's route has changed from one load to the next: two random 64-bit
#: numbers per link, summed along the route. Fixed, so that every run finds the routes in the same order.
SEED = 20261205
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


def _summed(marks, arcs, starts, ends):
    """Each route's sum of its links' marks, in 64-bit arithmetic that wraps round."""
    running = np.concatenate([np.zeros(1, dtype=np.uint64), np.cumsum(marks[arcs], dtype=np.uint64)])
    return running[ends] - running[starts]


class Loads:
    """The loads a mode's assignment to least-cost routes is made of, kept with its result in memory only.

    `felt[k]` holds the times (minutes, per link of the mode in the order of `graph.link_rows`) load k was made
    at and `weights[k]` its weight in the flows; class c's cost of a link in load k is felt[k] + other[c]. Without
    congestion there is one load, of weight 1, at times zero with the class's final cost as its other cost.
    `kind` says what the loads make: `user equilibrium`, `system optimum` or `least cost` (one loading).
    """

    def __init__(self, network, graph, rows, mix, final_costs, final_times, kind):
        self.graph, self.kind = graph, kind
        self.felt, self.other, self.weights = mix.felt, mix.other, np.asarray(mix.weights, dtype=float)
        self.final_costs = {c: np.asarray(cost, dtype=float)[graph.link_rows] for c, cost in final_costs.items()}
        self.times = np.asarray(final_times, dtype=float)[graph.link_rows]
        self.lengths = network._links["length_m"].to_numpy(dtype=float)[graph.link_rows]
        self.pairs = pairs_of(rows)

    @classmethod
    def one(cls, network, graph, rows, class_costs, final_times):
        """The single load of an assignment without congestion, made at the classes' costs `class_costs` (per
        link of the table; a missing cost is no link, as for the loading)."""
        other = {c: np.where(np.isnan(cost[graph.link_rows]), np.inf, cost[graph.link_rows]) for c, cost in class_costs.items()}
        single = SimpleNamespace(felt=[np.zeros(len(graph.link_rows))], other=other, weights=np.ones(1))
        return cls(network, graph, rows, single, class_costs, final_times, "least cost")

    @property
    def mode(self):
        return self.graph.mode

    def routes(self, origins, destinations, class_id=None):
        """The distinct routes of the pairs (origins[i], destinations[i]) for each class with trips between them
        (or the class `class_id` alone): `origin`, `destination`, `class_id`, `mode`, `route` (0 the route of
        most weight), `links` (ids joined by `;`, in order), `length_m`, `time_min` and `cost` (the class's cost at
        the final times), `weight` (the summed weights of the loads that took it; a pair's weights add up to 1)
        and `flow` (the pair's trips times its weight)."""
        found = self.found(origins, destinations, class_id)
        found["links"] = [";".join(self.graph.link_ids[arcs]) for arcs in found["arcs"]]
        return found[list(COLUMNS)]

    def found(self, origins, destinations, class_id=None):
        """As `routes`, with each route's links as their places in `graph.link_rows` (`arcs`) instead of ids."""
        pairs = wanted(self.pairs, origins, destinations, class_id)
        parts = [self._of_group(pairs[pairs["class_id"].isin(group)]) for group in self._groups(pd.unique(pairs["class_id"]))]
        if not parts:
            names = (*COLUMNS[:5], "arcs", *COLUMNS[6:])
            return pd.DataFrame({name: pd.Series(dtype=object if name in ("origin", "destination", "class_id", "mode", "arcs") else float) for name in names})
        found = pd.concat(parts, ignore_index=True)
        order = {key: i for i, key in enumerate(zip(pairs["origin"], pairs["destination"], pairs["class_id"]))}
        found["asked"] = [order[key] for key in zip(found["origin"], found["destination"], found["class_id"])]
        found = found.sort_values(["asked", "weight", "number"], ascending=[True, False, True], kind="stable").reset_index(drop=True)
        found["route"] = found.groupby("asked").cumcount()
        found["mode"] = self.mode
        return found.drop(columns=["asked", "number"])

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
        marks = np.random.default_rng(SEED).integers(0, np.iinfo(np.uint64).max, size=(2, len(self.lengths)), dtype=np.uint64, endpoint=True)
        seen, found_pair, found_arcs, taken, last = {}, [], [], [], None
        current = np.full(len(origins), -1)
        for felt, weight in zip(self.felt, self.weights):
            if not weight > 0.0:
                continue
            lengths, arcs = self.graph.paths_arcs(felt + other, origins, destinations)
            ends = np.cumsum(lengths)
            starts = ends - lengths
            key = (_summed(marks[0], arcs, starts, ends), _summed(marks[1], arcs, starts, ends))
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
        graph, _, _, found = transit_routes.load(self.network, self.transit, rows, self.classes, {**self.run, "routes": "logit"})
        walk_or_ride = np.isin(graph.kind, (ACCESS, EGRESS, TRANSFER, RIDE))
        boarding = np.isin(graph.kind, (BOARD_FIRST, BOARD_AGAIN, CHANGE))
        minutes = np.where(walk_or_ride, graph.amount, 0.0) + np.where(boarding, self.run["wait_factor"] * graph.headway, 0.0)
        parts = []
        for class_id, one in found.items():
            routes, pairs = one["set"], one["pairs"]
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
