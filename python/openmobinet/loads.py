"""The routes behind an assignment, found again after the run, and the one place every route set of a mode is taken
from (`RouteSource`): for the choice of mode, the logit loading of transit, the skims,
`Result.routes_between` and the map.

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

Every route an assignment used stays, with its flow. Of a pair's routes (per class) the choice of mode prices, the
skims take and the map draws its `max_routes` routes of lowest cost at the final times (`picked`), costs within the
relative `route_cost_tolerance` of the pair's cheapest counting as equal. A logsum over them exists only for a mode
whose routes are chosen by a logit (`by_logit`); a mode by shortest routes is priced by its least cost, the cost of
the cheapest of them.

Transit has no routes under optimal strategies. Its route set is each pair's `route_set_size` cheapest transit routes
(`transit_routes.route_sets`), whichever way it is assigned: the logit (`routes = "logit"`) loads them, and the choice
of mode prices, the skims take and the map draws the `max_routes` cheapest of them; `TransitChoice` finds those of a
run's choice of mode again, each with its logit probability and its flow.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from openmobinet import costs, logit, route_sets, transit_routes
from openmobinet.graph import mode_graph
from openmobinet.logit import link_marks, summed

#: The columns of the routes `Loads.routes` returns.
COLUMNS = ("origin", "destination", "class_id", "mode", "route", "links", "length_m", "time_min", "cost", "weight", "flow")


def pairs_of(rows):
    """Each pair of zones and class of demand rows, with its two nodes and its trips."""
    return rows.groupby(["origin", "destination", "class_id"], sort=False).agg(
        origin_node=("origin_node", "first"), destination_node=("destination_node", "first"), trips_per_h=("trips_per_h", "sum")
    ).reset_index()  # fmt: skip


def demand_pairs(rows, class_ids):
    """Each class's pairs of zones with demand rows `rows` (`pairs_of`: each pair once, in the order of its first
    row, with its nodes and its trips), per class of `class_ids` that has a row, in that order."""
    pairs = pairs_of(rows)
    of_class = {class_id: (pairs["class_id"] == class_id).to_numpy() for class_id in class_ids}
    return {class_id: pairs[mine].reset_index(drop=True) for class_id, mine in of_class.items() if mine.any()}


def asked(pairs, origins, destinations):
    """Whether each row of `pairs` (`origin`, `destination`) is one of the pairs (origins[i], destinations[i])."""
    of_pairs = pd.MultiIndex.from_arrays([[str(o) for o in origins], [str(d) for d in destinations]])
    return pd.MultiIndex.from_arrays([pairs["origin"].astype(str), pairs["destination"].astype(str)]).isin(of_pairs)


def wanted(pairs, origins, destinations, class_id=None):
    """The rows of `pairs` of the pairs (origins[i], destinations[i]), and of the class `class_id` when given."""
    keep = asked(pairs, origins, destinations)
    if class_id is not None:
        keep &= (pairs["class_id"] == str(class_id)).to_numpy()
    return pairs[keep].reset_index(drop=True)


class Assigned:
    """What the routes of a road mode's assignment are found again from, as `Loads` and `SetRoutes` share it: the
    mode's graph, each class's cost of every link of the mode at the final times (`final_costs`, in the order of
    `graph.link_rows`; infinite on a link the class is barred from), those times (`times`) and the assignment's
    settings `run`."""

    def __init__(self, graph, final_costs, final_times, run):
        self.graph, self.run = graph, run
        self.final_costs = {c: np.asarray(cost, dtype=float)[graph.link_rows] for c, cost in final_costs.items()}
        self.times = np.asarray(final_times, dtype=float)[graph.link_rows]

    @property
    def mode(self):
        return self.graph.mode

    @property
    def max_routes(self):
        return self.run["max_routes"]

    def picked(self, found):
        """Of the routes `found` (as `found` gives them), those the choice of mode prices, the skims take and the map
        draws: `picked` at the assignment's `max_routes` and `route_cost_tolerance`."""
        return picked(found, self.run["max_routes"], self.run["route_cost_tolerance"])


class Loads(Assigned):
    """The loads a mode's assignment to shortest routes is made of, kept with its result in memory only.

    `felt[k]` holds the times (minutes, per link of the mode in the order of `graph.link_rows`) load k was made
    at and `weights[k]` its weight in the flows; class c's cost of a link in load k is felt[k] + other[c]. Without
    congestion there is one load, of weight 1, at times zero with the class's final cost as its other cost.
    `kind` says what the loads make: `user equilibrium`, `system optimum` or `all-or-nothing` (one loading).
    """

    def __init__(self, network, graph, rows, mix, final_costs, final_times, kind, run):
        super().__init__(graph, final_costs, final_times, run)
        self.kind = kind
        self.felt, self.other, self.weights = mix.felt, mix.other, np.asarray(mix.weights, dtype=float)
        self.lengths = network._links["length_m"].to_numpy(dtype=float)[graph.link_rows]
        self.pairs = pairs_of(rows)

    def demand_of(self, class_id):
        """The pairs (origin, destination) the class had trips of in this assignment."""
        pairs = self.pairs.reset_index()
        mine = pairs[pairs["class_id"] == class_id]
        return set(zip(mine["origin"].astype(str), mine["destination"].astype(str)))

    @classmethod
    def one(cls, network, graph, rows, class_costs, final_times, run):
        """The single load of an assignment without congestion, made at the classes' costs `class_costs` (per
        link of the table; a missing cost is no link, as for the loading)."""
        other = {c: np.where(np.isnan(cost[graph.link_rows]), np.inf, cost[graph.link_rows]) for c, cost in class_costs.items()}
        single = SimpleNamespace(felt=[np.zeros(len(graph.link_rows))], other=other, weights=np.ones(1))
        return cls(network, graph, rows, single, class_costs, final_times, "all-or-nothing", run)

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


class SetRoutes(Assigned):
    """The routes of a mode's assignment by the logit, its route sets (made at once or grown), kept with its result
    in memory only, as `Loads` keeps those of the other assignments. `chosen` holds per class its route set, its
    pairs and its route flows."""

    kind = "logit"

    def __init__(self, network, graph, chosen, final_costs, final_times, run):
        super().__init__(graph, final_costs, final_times, run)
        self.chosen = chosen

    def demand_of(self, class_id):
        """The pairs (origin, destination) the class had trips of in this assignment."""
        if class_id not in self.chosen:
            return set()
        pairs = self.chosen[class_id]["pairs"]
        return set(zip(pairs["origin"].astype(str), pairs["destination"].astype(str)))

    def found(self, origins, destinations, class_id=None):
        """Every route of the pairs (origins[i], destinations[i]) for each class with trips between them (or the
        class `class_id` alone), as `Loads.found` gives them: `origin`, `destination`, `class_id`, `mode`, `number`
        (its place in the set: a set made at once is cheapest first at free-flow cost, a set grown in the order it
        was found), `arcs`, `length_m`, `time_min` and `cost` (the class's cost at the final times) and `flow`."""
        parts = []
        for c, one in self.chosen.items():
            routes, pairs = one["set"], one["pairs"]
            if (class_id is not None and c != str(class_id)) or routes.n_routes == 0:
                continue
            taken = np.flatnonzero(asked(pairs, origins, destinations)[routes.pair])
            of_pair = routes.pair[taken]
            parts.append(pd.DataFrame({
                "origin": pairs["origin"].to_numpy()[of_pair], "destination": pairs["destination"].to_numpy()[of_pair], "class_id": c, "mode": self.mode,
                "number": routes.number[taken], "arcs": [routes.links_of(r) for r in taken], "length_m": routes.length_m[taken],
                "time_min": routes.sum(self.times)[taken], "cost": routes.sum(self.final_costs[c])[taken], "flow": one["flow"][taken],
            }))  # fmt: skip
        columns = ["origin", "destination", "class_id", "mode", "number", "arcs", "length_m", "time_min", "cost", "flow"]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def by_logit(mode, run):
    """Whether `mode`, at its settings `run`, chooses its routes by a logit, so that a pair has a logsum over them:
    transit always (its `max_routes` cheapest transit routes, whichever way it is assigned), a road mode under
    `routes = "logit"` (cars at the SUE or by the stochastic assignment). A mode by shortest routes (cars under the DUE
    or all-or-nothing, walking, bikes by `shortest`) takes its cheapest route: it has no logsum, and the choice of
    mode takes its least cost, the cost of its cheapest route."""
    return mode == "transit" or run.get("routes") == "logit"


def picked(found, max_routes, tolerance=0.0):
    """The routes of each pair and class, of those its assignment used (`found`: `origin`, `destination`,
    `class_id`, `cost` at the final times, `flow`, `number` the order found), that the choice of mode prices and
    the map draws: its `max_routes` routes of lowest cost, or all of them when the assignment used fewer. Costs
    within the relative `tolerance` (`route_cost_tolerance`) of the pair's cheapest count as equal (a DUE's used
    routes cost the same to its gap); of equal cost the route of more flow comes first, then the one found first.
    The assignment itself keeps every route, with its flow. Returns those rows of `found`, cheapest first."""
    pair = ["origin", "destination", "class_id"]
    least = found.groupby(pair)["cost"].transform("min")
    ranked = found.assign(ranked=found["cost"].where(found["cost"] - least > tolerance * least, least))
    order = ranked.sort_values([*pair, "ranked", "flow", "number"], ascending=[True, True, True, True, False, True], kind="stable")
    return order[order.groupby(pair, sort=False).cumcount().to_numpy() < max_routes].drop(columns="ranked")


class RouteSource:
    """The one place every route set of a mode is taken from: by the choice of mode, the logit loading of transit,
    and the skims. Each method below is the one piece that makes its quantity.

    A road mode's source is made from its assignment's loads (`of_loads`: each class's link costs at the final
    times, `Assigned.final_costs`, and the assignment's settings), or without an assignment from the link times
    `time_min` (minutes, in the links table's order; `omn.skim`). Transit's from its
    lines `transit`. The settings `run` give `route_set_size`, `max_routes`, `nest_scale` and `threads`; a road mode's
    also `route_cost_tolerance`, `link_penalty` and `path_size_penalty`, transit's `wait_factor`.

    A pair's route set (`sets`), per class: of a road mode, the routes its assignment used (`Assigned.picked`: its
    `max_routes` of lowest cost at the final times, in the order found); for a pair without them, when a search is
    asked, the routes of the search of a fixed route set at the class's costs at those times, or under the route-based
    SUE at free-flow costs as its sets were made (`_search_costs`; `logit.searched_routes`: `route_set_size` routes that
    differ by `link_penalty` and `path_size_penalty`), costed at the final times, of which `picked` takes the
    `max_routes` of lowest cost. A walker's `route_set_size` and `max_routes` are 1 (`assign.settings_of`): its
    shortest path. Of transit, the pair's `route_set_size` cheapest transit routes (`transit_routes.route_sets`), of
    which the `max_routes` cheapest, unless `loaded` (the whole set, as the logit loads it). A zone to itself has
    none.

    `logsums` holds the logsum of the pairs whose logsum is known already, per class id a dict from (origin,
    destination) to it: within a run, the logsum L_m the choice of mode found for each pair with trips of the mode
    (`run.logsums_with_trips`), which the mode's skims read instead of computing it again. A mode by shortest routes
    has no logsum (`by_logit`).
    """

    def __init__(self, network, classes, mode, run, loads=None, time_min=None, transit=None, logsums=None, loaded=False):
        self.network, self.classes, self.mode, self.run, self.loads, self.transit = network, classes, mode, run, loads, transit
        self.logsums, self.loaded = ({} if logsums is None else logsums), loaded
        if mode == "transit":
            return
        self.graph = mode_graph(network, mode)
        free_flow = costs.free_flow_min(network, mode)
        self._time_min = free_flow if time_min is None else np.asarray(time_min, dtype=float)
        self.times = self._time_min[self.graph.link_rows] if loads is None else loads.times
        self._link_costs = {} if loads is None else dict(loads.final_costs)
        self._lengths = np.nan_to_num(network._links["length_m"].to_numpy(dtype=float)[self.graph.link_rows])
        # Routes searched at the free-flow times are kept with the network (`logit.searched_routes`); at other times
        # with this source, for its classes and calls to share.
        self._store = None if np.array_equal(self.times, free_flow[self.graph.link_rows], equal_nan=True) else {}

    @classmethod
    def of_loads(cls, network, classes, loads, logsums=None):
        """The source of the road mode an assignment's `loads` (`Loads`, `SetRoutes`) are of, with the `logsums`
        known already."""
        return cls(network, classes, loads.mode, loads.run, loads=loads, logsums=logsums)

    @property
    def by_logit(self):
        """Whether the source's mode chooses its routes by a logit, and so has a logsum (`by_logit`)."""
        return by_logit(self.mode, self.run)

    @property
    def value_names(self):
        """The names of the values every class's skims sum along a route (`values`), whatever its classes."""
        return ("time_min", "length_m", *(transit_routes.ROUTE_PARTS if self.mode == "transit" else ()))

    def link_costs(self, class_id):
        """A road mode's cost of every link for the class at the source's times, in the order of `graph.link_rows`
        (infinite on a link the class is barred from): the assignment's `final_costs`, or `costs.class_cost`."""
        if class_id not in self._link_costs:
            self._link_costs[class_id] = costs.class_cost(self.network, self.classes, class_id, self.mode, self._time_min)[self.graph.link_rows]
        return self._link_costs[class_id]

    def used(self, origins, destinations):
        """The routes the source's assignment used for the pairs (origins[i], destinations[i]), every class with
        trips between them at once: of each pair and class those `Assigned.picked` takes, each set in the order its
        routes were found (`number`). None without an assignment."""
        if self.loads is None or len(origins) == 0:
            return None
        found = self.loads.picked(self.loads.found([str(z) for z in origins], [str(z) for z in destinations]))
        return found.sort_values(["origin", "destination", "class_id", "number"], kind="stable")

    def sets(self, pairs_by_class, search=True):
        """Each class's route sets of its pairs (`pairs_by_class`: per class id a table of `origin` and
        `destination`), with their costs, probabilities and logsums. A road mode's used routes are found once for
        all the classes; a pair without them is searched when `search` is true, else has no route.

        Returns per class id with pairs, in the order given, a namespace: `pairs` (the table given), `routes` (a
        `RouteSet` over those pairs, in their order), `cost` (each route's cost at the source's times, without the
        ASC), `cheapest` (each pair's cheapest route, `RouteSet.cheapest`: its place among the routes, -1 without a
        route), `least` (each pair's least cost: the cost of that route, the skims' `cost`; infinite without a
        route), `probability` (each route's within its pair) and `logsum` (each pair's, infinite without a route), by
        `RouteSet.probabilities`: P_r proportional to exp(-c_r / nest_scale - b ln PS_r), the logsum
        -nest_scale ln sum exp(-c_r / nest_scale - b ln PS_r), b the class's `<mode>_ln_path_size`; and `graph`
        (transit: the class's graph of stops, `transit_routes.stop_graph_of`; None for a road mode). A pair whose
        logsum is known already (`logsums`) takes that one, without computing it again: its routes have no
        probability (missing). A mode by shortest routes (`by_logit` false) has neither: both missing."""
        pairs_by_class = {class_id: pairs for class_id, pairs in pairs_by_class.items() if len(pairs) > 0}
        found = self._transit_sets(pairs_by_class) if self.mode == "transit" else self._road_sets(pairs_by_class, search)
        out = {}
        for class_id, (graph, routes, cost) in found.items():
            pairs = pairs_by_class[class_id]
            cheapest = routes.cheapest(cost)
            least = np.full(len(cheapest), np.inf)
            least[cheapest >= 0] = np.asarray(cost, dtype=float)[cheapest[cheapest >= 0]]
            if self.by_logit:
                probability, logsum = self._logit(class_id, pairs, routes, cost)
            else:
                probability, logsum = np.full(routes.n_routes, np.nan), np.full(len(pairs), np.nan)
            out[class_id] = SimpleNamespace(pairs=pairs, routes=routes, cost=cost, cheapest=cheapest, least=least, probability=probability, logsum=logsum, graph=graph)
        return out

    def _logit(self, class_id, pairs, routes, cost):
        """The probability of each route of the class's `routes` (at their costs `cost`) and the logsum of each of its
        `pairs` (`sets`), a logsum known already taken as it is."""
        b = self.classes[class_id]["coefficients"][f"{self.mode}_ln_path_size"]
        known = self.logsums.get(class_id, {})
        logsum = np.array([known.get(pair, np.nan) for pair in zip(pairs["origin"].astype(str), pairs["destination"].astype(str))]) if known else np.full(len(pairs), np.nan)
        unknown = np.isnan(logsum)
        if unknown.all():
            return routes.probabilities(cost, self.run["nest_scale"], b)
        probability = np.full(routes.n_routes, np.nan)
        if unknown.any():
            part, taken = routes.of_pairs(unknown)
            probability[taken], logsum[unknown] = part.probabilities(cost[taken], self.run["nest_scale"], b)
        return probability, logsum

    def of_rows(self, rows, search=False):
        """The route sets of the pairs of the demand rows `rows` (`sets` of their `demand_pairs`; without a search by
        default: a pair with trips has the routes its assignment used) and each row's logsum over its pair's set,
        without the ASC (infinite for a row without a route; missing for a mode by shortest routes, which has none)."""
        found = self.sets(demand_pairs(rows, self.classes.ids), search)
        return found, per_row(rows, found, "logsum")

    def values(self, class_id, one):
        """The values a skim sums along a pair's cheapest route, per route of `one` (the class's sets, `sets`), by
        name in the skims' order. A road mode's: `time_min` (at the source's times), `length_m`, and each link
        column of the class's cost beside time (`costs.attribute_columns`; `link_<column>` where the name is
        taken). Transit's: `time_min` (the minutes walked, waited and ridden), `length_m` (none) and the parts of
        a journey (`transit_routes.ROUTE_PARTS`, by `StopGraph.route_parts_of`)."""
        routes = one.routes
        if self.mode == "transit":
            parts = np.column_stack([routes.sum(part) for part in one.graph.route_parts_of(self.run["wait_factor"])])
            minutes = [i for i, name in enumerate(transit_routes.ROUTE_PARTS) if name.endswith("_min")]
            return {"time_min": parts[:, minutes].sum(axis=1), "length_m": np.full(routes.n_routes, np.nan), **dict(zip(transit_routes.ROUTE_PARTS, parts.T))}
        values = {"time_min": routes.sum(np.nan_to_num(self.times, nan=0.0)), "length_m": routes.length_m}
        links, taken = self.network._links.iloc[self.graph.link_rows], ("origin", "destination", "class_id", "mode", "cost", "logsum", *values)
        for column in costs.attribute_columns(self.network, self.classes, class_id, self.mode):
            values[costs.skim_column(column, taken)] = routes.sum(np.nan_to_num(links[column].to_numpy(dtype=float), nan=0.0))
        return values

    def _road_sets(self, pairs_by_class, search):
        """`sets` of a road mode: per class its graph (None), its `RouteSet` and each route's cost."""
        every = pd.concat([pairs[["origin", "destination"]] for pairs in pairs_by_class.values()]).drop_duplicates() if pairs_by_class else None
        used = None if every is None else self.used(every["origin"].tolist(), every["destination"].tolist())
        zone_node, out = self.graph.zone_node, {}
        for class_id, pairs in pairs_by_class.items():
            origins, destinations = ([str(zone) for zone in pairs[end].to_numpy(dtype=object)] for end in ("origin", "destination"))
            ends = list(zip(origins, destinations))
            of_pair = {}
            if used is not None:
                mine = used[(used["class_id"] == class_id).to_numpy()]
                for origin, destination, arcs in zip(mine["origin"].tolist(), mine["destination"].tolist(), mine["arcs"].tolist()):
                    of_pair.setdefault((origin, destination), []).append(arcs)
            # A pair the assignment had trips of keeps what it found (no route: none); only pairs without demand are searched.
            with_demand = self.loads.demand_of(class_id) if self.loads is not None else set()
            missing = list(dict.fromkeys(pair for pair in ends if pair not in of_pair and pair not in with_demand and pair[0] != pair[1])) if search else []
            cost = self.link_costs(class_id)
            if missing:
                penalty = (self.run["link_penalty"], self.run["path_size_penalty"])
                nodes = ([zone_node[o] for o, _ in missing], [zone_node[d] for _, d in missing])
                at, kept = self._search_costs(class_id)
                searched = logit.searched_routes(self.network, self.graph, at, *nodes, self.run["route_set_size"], self.run["threads"], store=kept, penalty=penalty, recipe=route_sets.recipe_of(self.run))
                of_pair.update(zip(missing, searched))
            routes = logit.RouteSet(len(self.graph.link_rows), [of_pair.get(pair, []) for pair in ends], self._lengths)
            route_cost = routes.sum(np.where(np.isfinite(cost), cost, 0.0))
            if (np.bincount(routes.pair, minlength=routes.n_pairs) > self.run["max_routes"]).any():
                # A searched pair has more routes than the choice of mode prices: `picked` takes its `max_routes` of
                # lowest cost (a used pair's routes were picked already, so they are all kept).
                ranked = pd.DataFrame({"origin": routes.pair, "destination": 0, "class_id": 0, "cost": route_cost, "flow": 0.0, "number": routes.number})
                keep = np.zeros(routes.n_routes, dtype=bool)
                keep[picked(ranked, self.run["max_routes"], self.run["route_cost_tolerance"]).index.to_numpy()] = True
                routes, taken = routes.of_routes(keep)
                route_cost = route_cost[taken]
            out[class_id] = (None, routes, route_cost)
        return out

    def _search_costs(self, class_id):
        """The link costs a pair without routes is searched at, and where its routes are kept: under the route-based
        SUE (an assignment with congestion whose sets were made once, `route_set` "fixed") the class's free-flow costs,
        at which the sets of the pairs with demand were made, kept with the network; else, and for a class whose cost
        cannot be made at free flow (a column it names that the links lack), the source's own costs (`link_costs`)."""
        run = self.run
        if self.loads is not None and run.get("routes") == "logit" and run.get("congestion") and run.get("route_set") == "fixed":
            try:
                free_flow = costs.free_flow_min(self.network, self.mode)
                return costs.class_cost(self.network, self.classes, class_id, self.mode, free_flow)[self.graph.link_rows], None
            except ValueError:
                pass
        return self.link_costs(class_id), self._store

    def _transit_sets(self, pairs_by_class):
        """`sets` of transit: per class its graph of stops, its `RouteSet` and each route's cost."""
        zone_node, out = mode_graph(self.network, "walk").zone_node, {}
        for class_id, pairs in pairs_by_class.items():
            origin, destination = pairs["origin"].to_numpy(dtype=object), pairs["destination"].to_numpy(dtype=object)
            graph, routes, cost = transit_routes.route_sets(
                self.network, self.transit, self.classes, class_id, [zone_node[z] for z in origin], [zone_node[z] for z in destination], self.run, joined=origin != destination
            )  # fmt: skip
            if not self.loaded and (routes.number >= self.run["max_routes"]).any():
                # The routes are found cheapest first: the `max_routes` cheapest are each pair's first.
                routes, taken = routes.of_routes(routes.number < self.run["max_routes"])
                cost = cost[taken]
            out[class_id] = (graph, routes, cost)
        return out


def per_row(rows, found, name):
    """Each demand row's value `name` (`logsum`, `least`) of its pair's set in `found` (`RouteSource.sets` of the rows'
    pairs), infinite for a row of a class without sets."""
    out = np.full(len(rows), np.inf)
    for class_id, one in found.items():
        mine = (rows["class_id"] == class_id).to_numpy()
        at = pd.MultiIndex.from_frame(one.pairs[["origin", "destination"]]).get_indexer(pd.MultiIndex.from_frame(rows.loc[mine, ["origin", "destination"]]))
        out[mine] = getattr(one, name)[at]
    return out


class TransitChoice:
    """The transit routes of a run's choice of mode, found again (kept with a run's result in memory only), at the
    run's settings `run`, each with its logit probability and its share of the trips `rows` the run gave transit:
    under `routes = "logit"` each pair's `route_set_size` cheapest transit routes (`transit_routes`), those transit
    was assigned to; under optimal strategies the `max_routes` cheapest, those the choice of mode costs transit by
    (the lines' flows are the strategies')."""

    def __init__(self, network, transit, classes, run, rows):
        self.network, self.transit, self.classes, self.run = network, transit, classes, run
        self.rows = rows[rows["trips_per_h"] > 0][["origin", "destination", "class_id", "origin_node", "destination_node", "trips_per_h"]]
        self.kind = run["routes"]

    def found(self, origins, destinations):
        """Each route of the pairs (origins[i], destinations[i]) and their classes with transit trips: `origin`,
        `destination`, `class_id`, `number` (its place in the pair's set, cheapest first), `rides` (a tuple of (line,
        sequence boarded, sequence left) per ride), `time_min` (walks, waits of `wait_factor` times the headway, and
        rides), `cost`, `probability`, `flow`."""
        rows = wanted(self.rows, origins, destinations)
        _, _, found = transit_routes.load(self.network, self.transit, rows, self.classes, self.run, loaded=self.kind == "logit")
        parts = []
        for class_id, one in found.items():
            graph, routes, pairs = one["graph"], one["set"], one["pairs"]  # its walks avoid the class's barred links
            minutes = graph.minutes_of(self.run["wait_factor"])
            parts.append(pd.DataFrame({
                "origin": pairs["origin"].to_numpy()[routes.pair], "destination": pairs["destination"].to_numpy()[routes.pair],
                "class_id": class_id, "number": routes.number, "rides": self._rides(graph, routes), "time_min": routes.sum(minutes),
                "cost": one["cost"], "probability": one["probability"], "flow": one["flow"],
            }))  # fmt: skip
        columns = ["origin", "destination", "class_id", "number", "rides", "time_min", "cost", "probability", "flow"]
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
