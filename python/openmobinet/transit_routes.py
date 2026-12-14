"""Transit routes and the logit among them: the second way to assign transit (`routes = "logit"`).

A route is a sequence of boardings and alightings: which line is boarded at which stop and left at which. It is
never at one stop twice: riding past a stop and coming back to it by another ride is no route. Staying on board
while a line runs a loop of its own is one ride, and the stops inside the loop are then not counted. Every walk of a route is taken at
its least time: from the zone to the first stop, from a stop to the next line's stop,
from the last stop to the zone. Each line is waited for on its own, for `wait_factor` times its headway. The cost of
a route is the sum of its parts, each at the class's coefficient for it, as under optimal strategies.

The routes are found on a graph of stops in which every walk is one arc (`StopGraph`): the `route_set_size` cheapest
routes of a pair (its route set, which the logit loads) then differ in their boardings or alightings, never in the
streets walked. The choice among them is the logit of the other modes,

    P_r proportional to exp(-c_r / nest_scale - b * ln PS_r)

(the manual's scale mu is 1 / `nest_scale`), with b the class's coefficient `transit_ln_path_size` and PS_r the route's
path size by riding minutes. With b = 0, the default, it is the plain logit. With b = -1 routes that share most of their
ride (the same line boarded one stop earlier) count as nearly one route; the cost of transit can then lie above the cost
of its cheapest route, and rise with `max_routes`, because a poor route that shares a good route's ride lowers the good
route's path size. The cost of transit for a pair is the logsum, -nest_scale * ln of the sum of the exponentials, over
its `max_routes` cheapest routes (those of its route set the choice of mode prices and the skims take); the mode's ASC
is no part of it (the choice of mode adds it)."""

import hashlib
import weakref
from collections import OrderedDict

import numpy as np
import pandas as pd

from openmobinet import _core, costs
from openmobinet.graph import _indices, _values, mode_graph, thread_count
from openmobinet.logit import RouteSet

#: The kinds of arc of the graph of stops.
ACCESS, EGRESS, TRANSFER, BOARD_FIRST, BOARD_AGAIN, CHANGE, RIDE, ALIGHT, ON_BOARD = range(9)
#: For how many different costs of the arcs the routes found are kept (a class has its own costs).
KEPT_COSTS = 16
#: The mark of an arc that reaches no stop, as the routes kernel takes it.
NO_STOP = 2**32 - 1
#: The parts of a journey along a transit route, in the order of its cost (`StopGraph.route_parts_of`), as the skims
#: give them along a pair's cheapest route: the minutes walked to the first stop, waited for the first line, ridden,
#: walked between rides, waited for later lines; the boardings after the first; the minutes walked from the last stop;
#: the fares paid (euros).
ROUTE_PARTS = ("access_walk_min", "first_wait_min", "in_vehicle_min", "transfer_walk_min", "transfer_wait_min", "transfers", "egress_walk_min", "fare_eur")
#: The coefficients a transit journey is paid by; `transit_fare_eur` only where a line has a fare.
PARTS = (
    "transit_access_min",
    "transit_egress_min",
    "transit_first_wait_min",
    "transit_transfer_wait_min",
    "transit_transfer_walk_min",
    "transit_in_vehicle_min",
    "transit_transfers",
)


def refuse_negative(classes, class_id, with_fare):
    """A part of a transit journey costs zero or more: a class with a coefficient below zero is refused."""
    c = classes[class_id]["coefficients"]
    for name in (*PARTS, *(("transit_fare_eur",) if with_fare else ())):
        if c[name] < 0:
            raise ValueError(f"classes: class '{class_id}' has the coefficient '{name}' of {c[name]:g}; a part of a transit journey costs zero or more")


class StopGraph:
    """The graph of stops of a network and its transit lines, made once and kept with the `Transit`.

    Its nodes: for each node that a zone stands on, a start and an end; for each stop a platform for a first
    boarding, a platform for a later one and a point of alighting; for each call of a line a node the vehicle
    arrives at and a node it leaves from. Its arcs, each with the minutes (or the fare) it is paid on:

        start of a zone -> first platform of a stop      the least walk between them, and the stop's gap
        point of alighting -> end of a zone              the same, the other way
        point of alighting -> later platform, other stop the least walk between the stops, and both gaps
        platform -> the line's node of departure         the fare, and the wait for this line alone
        node of departure -> next node of arrival        the riding minutes
        node of arrival -> point of alighting            nothing
        node of arrival -> node of departure             nothing (staying on board)
        node of arrival -> node of departure of a        staying on board round a loop: where the line is back
            later call of the line at the same stop      at the stop, the riding minutes of the loop
        node of arrival -> node of departure of another  a change at the stop: the fare and the wait of the
            call at the same stop                        call boarded, and the transfer

    A walk never leads into or out of a centroid that is not the zone's own, as on the layered graph of the
    strategies, and never along a link of `barred` (true or false per link of the links table, or None: a class's
    barred links, `stop_graph_of`). A route holds at least one ride, and it is never at one stop twice (`routes`).
    """

    def __init__(self, network, transit, barred=None):
        stops = transit._stops
        self.walk_speed = network.walk_speed
        node_index = pd.Series(np.arange(len(network._nodes)), index=network._nodes["node_id"].to_numpy())
        stop_node = node_index.reindex(stops["node_id"].to_numpy()).to_numpy()
        if np.isnan(stop_node).any():
            stop = stops["stop_id"].to_numpy()[np.isnan(stop_node)][0]
            node = stops["node_id"].to_numpy()[np.isnan(stop_node)][0]
            raise ValueError(f"transit: stop '{stop}' is joined to node '{node}', which this network does not have; assign the lines on the network they were made for, or on a changed copy of it")
        self.stop_node = stop_node.astype(int)
        zone_node = mode_graph(network, "walk").zone_node
        #: The nodes zones stand on, in rising order: zone node i has the start i and the end `n_zone_nodes` + i.
        self.zone_nodes = np.unique(np.fromiter(zone_node.values(), dtype=int, count=len(zone_node)))
        self.n_zone_nodes, self.n_stops = len(self.zone_nodes), len(stops)
        # The three nodes of stop s, then the two nodes of every call (`_line_arcs`).
        self.first = 2 * self.n_zone_nodes + 3 * np.arange(self.n_stops)
        self.again, self.alighted = self.first + 1, self.first + 2
        walks = self._walk_arcs(network, stops, barred)
        rides = self._line_arcs(transit, first_arc=len(walks[0]))
        self.arc_from, self.arc_to, self.kind = (np.concatenate([w, r]).astype(int) for w, r in zip(walks[:3], rides[:3]))
        self.amount = np.concatenate([walks[3], rides[3]])
        self.headway = np.concatenate([np.zeros(len(walks[0])), rides[4]])  # of the line boarded, on boarding arcs
        if np.isnan(self.amount[self.kind == RIDE]).any():
            raise ValueError("line_stops: a time_to_next_min is missing before a line's last stop")
        self.riding_minutes = np.where(self.kind == RIDE, self.amount, 0.0)
        self.graph = _core.Graph(self.n_nodes, _indices(self.arc_from), _indices(self.arc_to), bytes([1]) * self.n_nodes)
        self._kept = OrderedDict()  # (the arcs' costs, k) -> {pair of zone nodes: its routes}, the last few

    def _walk_arcs(self, network, stops, barred):
        """The arcs that are walks, as arrays (from, to, kind, minutes): from each zone's start to each stop's
        first platform, from each stop's point of alighting to each zone's end and to each other stop's later
        platform, wherever the walk network joins them without the links of `barred`."""
        walk = mode_graph(network, "walk")
        minutes = costs.free_flow_min(network, "walk")
        if barred is not None:  # an infinite time: no link for the walks of this graph
            minutes = np.where(barred, np.inf, minutes)
        gap = stops["gap_m"].to_numpy(dtype=float) / 1000.0 / network.walk_speed * 60.0
        n_zones, n_stops, stop_node = self.n_zone_nodes, self.n_stops, self.stop_node
        to_stop, from_stop = np.full((n_zones, n_stops), np.inf), np.full((n_stops, n_zones), np.inf)
        between = np.full((n_stops, n_stops), np.inf)
        if n_stops > 0:
            at_nodes = np.unique(stop_node)
            column = np.searchsorted(at_nodes, stop_node)
            between = walk.costs(minutes, at_nodes, at_nodes)[0][np.ix_(column, column)] + gap[:, None] + gap
            np.fill_diagonal(between, np.inf)  # a stop to itself is no walk
            if n_zones > 0:
                to_stop = walk.costs(minutes, self.zone_nodes, at_nodes)[0][:, column] + gap
                from_stop = walk.costs(minutes, at_nodes, self.zone_nodes)[0][column, :] + gap[:, None]
        # A stop that stands on a centroid is walked to and from only at that node itself.
        on_centroid = ~network._nodes["through"].to_numpy()[stop_node]
        elsewhere = self.zone_nodes[:, None] != stop_node[None, :]
        to_stop[elsewhere & on_centroid[None, :]] = np.inf
        from_stop[elsewhere.T & on_centroid[:, None]] = np.inf
        between[(stop_node[:, None] != stop_node[None, :]) & (on_centroid[:, None] | on_centroid[None, :])] = np.inf
        zone, stop = np.nonzero(np.isfinite(to_stop))
        parts = [(zone, self.first[stop], np.full(len(zone), ACCESS), to_stop[zone, stop])]
        stop, zone = np.nonzero(np.isfinite(from_stop))
        parts.append((self.alighted[stop], n_zones + zone, np.full(len(zone), EGRESS), from_stop[stop, zone]))
        stop, other = np.nonzero(np.isfinite(between))
        parts.append((self.alighted[stop], self.again[other], np.full(len(stop), TRANSFER), between[stop, other]))
        return tuple(np.concatenate([part[i] for part in parts]) for i in range(4))

    def _line_arcs(self, transit, first_arc):
        """The arcs of the lines, as arrays (from, to, kind, minutes or fare, headway), numbered from
        `first_arc`. Also set here: the nodes' number, and for the lines table and the routes' text which arcs
        board, leave and ride which call (`board_arcs`, `alight_arcs`, `ride_arcs`: rows of arc and call) and
        which stop a route is at after each arc (`stop_reached`, -1 where the arc reaches no new stop)."""
        stops, lines, calls = transit._stops, transit._lines, transit._line_stops
        arc_from, arc_to, kind, amount, headway_of, reached = [], [], [], [], [], []

        def add(a, b, arc_kind, quantity=0.0, headway=0.0, stop=-1):
            arc_from.append(int(a))
            arc_to.append(int(b))
            kind.append(arc_kind)
            amount.append(float(quantity))
            headway_of.append(float(headway))
            reached.append(int(stop))
            return first_arc + len(kind) - 1

        stop_index = pd.Series(np.arange(self.n_stops), index=stops["stop_id"].to_numpy())
        headway = lines.set_index("line_id")["headway_min"]
        fare = lines.set_index("line_id")["fare_eur"]
        node = 2 * self.n_zone_nodes + 3 * self.n_stops
        boards, alights, rides, row = [], [], [], 0
        arriving = [[] for _ in range(self.n_stops)]  # per stop: (node of arrival, row) of the calls one can leave
        leaving = [[] for _ in range(self.n_stops)]  # per stop: (node of departure, line, row) of those one can board
        for line_id, its in calls.groupby("line_id", sort=False):
            count = len(its)
            arrives = node + 2 * np.arange(count)
            leaves = arrives + 1
            node += 2 * count
            at = stop_index.reindex(its["stop_id"]).to_numpy()
            ride_minutes = its["time_to_next_min"].to_numpy(dtype=float)
            for position in range(count):
                stop, call = at[position], row + position
                if position < count - 1:
                    boards.append((add(self.first[stop], leaves[position], BOARD_FIRST, fare[line_id], headway[line_id], stop), call))
                    boards.append((add(self.again[stop], leaves[position], BOARD_AGAIN, fare[line_id], headway[line_id], stop), call))
                    rides.append((add(leaves[position], arrives[position + 1], RIDE, ride_minutes[position], stop=at[position + 1]), call))
                    leaving[stop].append((leaves[position], line_id, call))
                if position > 0:
                    alights.append((add(arrives[position], self.alighted[stop], ALIGHT), call))
                    arriving[stop].append((arrives[position], call))
                    if position < count - 1:
                        add(arrives[position], leaves[position], ON_BOARD)
                        # Where the line is back at this stop at a later call that goes on: staying on board
                        # round the loop, one arc that reaches no stop anew (the rider never left the vehicle).
                        # It starts where the vehicle arrives: who boards here boards the later call instead.
                        for back in range(position + 1, count - 1):
                            if at[back] == stop:
                                loop = add(arrives[position], leaves[back], RIDE, ride_minutes[position:back].sum())
                                rides.extend((loop, row + segment) for segment in range(position, back))
            row += count
        # A change at one stop, from one call to another call (of another line, or of the same line where it is
        # at the stop twice): one arc, counted as an alighting and as a boarding. The stop is not reached anew.
        for stop in range(self.n_stops):
            for from_node, from_call in arriving[stop]:
                for to_node, to_line, to_call in leaving[stop]:
                    if to_call != from_call:  # staying on board is no change
                        arc = add(from_node, to_node, CHANGE, fare[to_line], headway[to_line])
                        alights.append((arc, from_call))
                        boards.append((arc, to_call))
        self.n_nodes = int(node)
        self.calls = calls[["line_id", "sequence", "stop_id"]].reset_index(drop=True)
        self.board_arcs, self.alight_arcs = np.array(boards, dtype=int).reshape(-1, 2), np.array(alights, dtype=int).reshape(-1, 2)
        self.ride_arcs = np.array(rides, dtype=int).reshape(-1, 2)
        self.stop_reached = np.concatenate([np.full(first_arc, -1), np.array(reached, dtype=int)]).astype(int)
        return np.array(arc_from, dtype=int), np.array(arc_to, dtype=int), np.array(kind, dtype=int), np.array(amount), np.array(headway_of)

    def parts_of(self, wait_factor):
        """The parts of a journey of `transit.TRIP_PARTS`, as a value per arc (for the expected minutes of the record
        under the logit, `expected_parts`): the minutes ridden, the minutes waited (`wait_factor` times the headway
        of the line boarded), the minutes walked (the stops' gaps among them), and one transfer on each boarding
        after the first."""
        boarding, later = np.isin(self.kind, (BOARD_FIRST, BOARD_AGAIN, CHANGE)), np.isin(self.kind, (BOARD_AGAIN, CHANGE))
        walking = np.where(np.isin(self.kind, (ACCESS, EGRESS, TRANSFER)), self.amount, 0.0)
        return [self.riding_minutes, np.where(boarding, wait_factor * self.headway, 0.0), walking, later.astype(float)]

    def route_parts_of(self, wait_factor):
        """The parts of a journey as its cost counts them, in the order of `ROUTE_PARTS`, each as a value per
        arc: the minutes walked to the first stop, waited for the first line (`wait_factor` times its headway),
        ridden, walked between rides, waited for later lines, the boardings after the first, the minutes walked from
        the last stop, and the fares paid. A route's cost is the sum of each part times the class's coefficient."""
        later, boarding = np.isin(self.kind, (BOARD_AGAIN, CHANGE)), np.isin(self.kind, (BOARD_FIRST, BOARD_AGAIN, CHANGE))
        walked = [np.where(self.kind == kind, self.amount, 0.0) for kind in (ACCESS, TRANSFER, EGRESS)]
        first_wait = np.where(self.kind == BOARD_FIRST, wait_factor * self.headway, 0.0)
        later_wait = np.where(later, wait_factor * self.headway, 0.0)
        fares = np.where(boarding, self.amount, 0.0)
        return [walked[0], first_wait, self.riding_minutes, walked[1], later_wait, later.astype(float), walked[2], fares]

    def minutes_of(self, wait_factor):
        """The minutes of every arc: ridden, waited for the line boarded, or walked."""
        riding, waiting, walking, _ = self.parts_of(wait_factor)
        return riding + waiting + walking

    def costs_of(self, classes, class_id, wait_factor):
        """A class's cost of every arc: each part of a journey times the class's coefficient for it. A boarding
        holds the fare and the wait for its own line, `wait_factor` times the headway."""
        c = classes[class_id]["coefficients"]
        boarding = np.isin(self.kind, (BOARD_FIRST, BOARD_AGAIN, CHANGE))
        refuse_negative(classes, class_id, bool((self.amount[boarding] > 0).any()))
        per_unit = np.zeros(9)
        per_unit[[ACCESS, EGRESS, TRANSFER, RIDE]] = c["transit_access_min"], c["transit_egress_min"], c["transit_transfer_walk_min"], c["transit_in_vehicle_min"]
        per_unit[[BOARD_FIRST, BOARD_AGAIN, CHANGE]] = c["transit_fare_eur"]  # paid on the fare
        cost = per_unit[self.kind] * self.amount
        at_first, later = self.kind == BOARD_FIRST, np.isin(self.kind, (BOARD_AGAIN, CHANGE))
        cost[at_first] += wait_factor * c["transit_first_wait_min"] * self.headway[at_first]
        cost[later] += c["transit_transfers"] + wait_factor * c["transit_transfer_wait_min"] * self.headway[later]
        return cost

    def routes(self, cost, origin_nodes, destination_nodes, k, threads=0, joined=None):
        """The `k` cheapest routes of each pair of zone nodes at the arcs' costs `cost`, as a `RouteSet` whose
        lengths are riding minutes; a pair with fewer routes has those it has, and a pair not `joined` (true or
        false per pair, default true: false for a zone to itself) none.

        A route is never at one stop twice: riding past a stop and coming back to it by another ride is no
        route. The routes kernel grows the ways from the origin cheapest first and never takes an arc that
        reaches a stop the way has been at (`stop_reached`). The routes found are kept, for the last few costs
        and `k`.
        """
        key = (hashlib.blake2b(cost.tobytes(), digest_size=16).digest(), int(k))
        kept = self._kept.setdefault(key, {})
        self._kept.move_to_end(key)
        while len(self._kept) > KEPT_COSTS:
            self._kept.popitem(last=False)
        pairs = list(zip(np.asarray(origin_nodes, dtype=int).tolist(), np.asarray(destination_nodes, dtype=int).tolist()))
        joined = [True] * len(pairs) if joined is None else np.asarray(joined, dtype=bool).tolist()
        missing = sorted({pair for pair, one in zip(pairs, joined) if one and pair not in kept})
        if missing:
            starts = np.searchsorted(self.zone_nodes, [o for o, _ in missing])
            ends = self.n_zone_nodes + np.searchsorted(self.zone_nodes, [d for _, d in missing])
            reached = np.where(self.stop_reached >= 0, self.stop_reached, NO_STOP)
            per_pair, _, per_route, arcs = _core.distinct_routes(
                self.graph, _values(cost), _indices(reached), _indices(starts), _indices(ends), int(k), thread_count(threads)
            )
            per_pair, per_route = np.frombuffer(per_pair, "<u4").astype(int), np.frombuffer(per_route, "<u4").astype(int)
            found = np.split(np.frombuffer(arcs, "<u4").astype(int), np.cumsum(per_route)[:-1]) if len(per_route) else []
            last = np.cumsum(per_pair)
            for pair, start, end in zip(missing, last - per_pair, last):
                kept[pair] = found[start:end]
        return RouteSet(len(self.kind), [kept[pair] if one else [] for pair, one in zip(pairs, joined)], self.riding_minutes)

    def per_call(self, volume):
        """From the volume of every arc: the boardings, the alightings and the riders on to the next call, per
        call in the order of `calls`."""
        return tuple(
            np.bincount(arcs[:, 1], weights=volume[arcs[:, 0]], minlength=len(self.calls))
            for arcs in (self.board_arcs, self.alight_arcs, self.ride_arcs)
        )

    def legs_of(self, routes):
        """Each route of a `RouteSet` as text: each ride as `line:stop boarded>stop left`, the rides joined by
        `;` (the ids as they are written in the tables)."""
        boarded, left = np.full(len(self.kind), -1), np.full(len(self.kind), -1)
        boarded[self.board_arcs[:, 0]], left[self.alight_arcs[:, 0]] = self.board_arcs[:, 1], self.alight_arcs[:, 1]
        line, stop = self.calls["line_id"].to_numpy(), self.calls["stop_id"].to_numpy()
        texts = []
        for route in range(routes.n_routes):
            legs = []
            for arc in routes.links_of(route):
                if left[arc] >= 0:
                    legs[-1] += f">{stop[left[arc]]}"
                if boarded[arc] >= 0:
                    legs.append(f"{line[boarded[arc]]}:{stop[boarded[arc]]}")
            texts.append(";".join(legs))
        return texts


def stop_graph_of(network, transit, classes=None, class_id=None):
    """The graph of stops of `transit` on `network` for the class `class_id` of `classes` (default: one that is
    barred from no link): its walks avoid the links the class is barred from, so classes with the same `barred`
    column, or none, share one graph. Made at the first call and kept with the transit lines for as long as that
    network lives; made again when the network's walking speed has changed."""
    column = None if class_id is None else classes[class_id]["barred"]
    kept = transit.__dict__.setdefault("_stop_graphs", weakref.WeakKeyDictionary())
    graphs = kept.setdefault(network, {})  # per barred column
    graph = graphs.get(column)
    if graph is None or graph.walk_speed != network.walk_speed:
        barred = None if column is None else costs.barred_links(network._links, classes, class_id)
        graph = graphs[column] = StopGraph(network, transit, barred)
    return graph


def route_sets(network, transit, classes, class_id, origin_nodes, destination_nodes, run, joined=None):
    """The transit routes of each pair of zone nodes (origin_nodes[i], destination_nodes[i]) of one class, as
    `loads.RouteSource` takes them for the loading, the choice of mode and the skims: its `route_set_size` cheapest
    routes (`StopGraph.routes`; none for a pair not `joined`, a zone to itself) at the class's costs
    (`StopGraph.costs_of`, each line with its own wait). Returns the class's graph of stops (its walks avoid the
    links it is barred from), the `RouteSet` and each route's cost."""
    graph = stop_graph_of(network, transit, classes, class_id)
    cost = graph.costs_of(classes, class_id, run["wait_factor"])
    routes = graph.routes(cost, origin_nodes, destination_nodes, run["route_set_size"], run["threads"], joined)
    return graph, routes, routes.sum(cost)


def load(network, transit, rows, classes, run, loaded=True):
    """The logit loading of the demand `rows` (as `assign.demand_rows` gives them) on their routes: each pair's
    route set (`route_set_size` routes), or with `loaded` false its `max_routes` cheapest (those the choice of mode
    prices).

    Returns the boardings, the alightings and the riders on to the next call of the lines, per call in the order
    of the lines' calls (`StopGraph.per_call`, three rows); the cost of transit for every row (the logsum of its
    pair's routes, without the ASC; infinite without a route); and, per class with a row, what was found:
    its graph of stops (`graph`: its walks avoid the links the class is barred from, `stop_graph_of`), its pairs of
    zones, their `RouteSet`, and each route's cost, probability and flow. The routes, their probabilities and the
    logsums are those of `loads.RouteSource`.
    """
    from openmobinet.loads import RouteSource  # here: the module of the route sources reads this one

    sets, logsum = RouteSource(network, classes, "transit", run, transit=transit, loaded=loaded).of_rows(rows)
    volumes = {}  # per graph of stops: the graph and the volume of each of its arcs
    found = {}
    for class_id, one in sets.items():
        flow = one.probability * one.pairs["trips_per_h"].to_numpy()[one.routes.pair]
        _, volume = volumes.setdefault(id(one.graph), (one.graph, np.zeros(len(one.graph.kind))))
        volume += one.routes.arc_flows(flow)
        found[class_id] = {"graph": one.graph, "pairs": one.pairs, "set": one.routes, "cost": one.cost, "probability": one.probability, "flow": flow}
    per_call = np.zeros((3, len(transit._line_stops)))
    for graph, volume in volumes.values():
        per_call += graph.per_call(volume)
    return per_call, logsum, found


def expected_parts(rows, found, wait_factor):
    """Each demand row's expected parts of a journey (`transit.TRIP_PARTS`, one column each): the mean over its
    pair's routes, each route's parts weighted by its probability; missing for a row without a route. `found` is
    what `load` found for those rows. (The record's mean time of a trip under the logit, `mean_trip_time_min`, is
    over these expected minutes; the skims give the parts along the cheapest route.)"""
    from openmobinet.transit import TRIP_PARTS  # here, not above: the module of the strategies reads this one

    out = np.full((len(rows), len(TRIP_PARTS)), np.nan)
    for class_id, one in found.items():
        values = one["graph"].parts_of(wait_factor)
        routes, pairs = one["set"], one["pairs"]
        mine = (rows["class_id"] == class_id).to_numpy()
        at = pd.MultiIndex.from_frame(pairs[["origin", "destination"]]).get_indexer(pd.MultiIndex.from_frame(rows.loc[mine, ["origin", "destination"]]))
        of_pair = np.column_stack([routes.expected(one["probability"], routes.sum(part)) for part in values])
        out[mine] = of_pair[at]
    return out


def routes_table(found, wait_factor):
    """The result's `routes` table: one row per route of a pair and class, with its rides (`legs`), its minutes
    ridden and its minutes in all (`time_min`: ridden, waited and walked), its cost (without the ASC), its path size, its probability and its flow."""
    parts = []
    for class_id, one in found.items():
        graph, routes, pairs = one["graph"], one["set"], one["pairs"]
        minutes = graph.minutes_of(wait_factor)
        parts.append(
            pd.DataFrame(
                {
                    "origin": pairs["origin"].to_numpy()[routes.pair],
                    "destination": pairs["destination"].to_numpy()[routes.pair],
                    "class_id": class_id,
                    "mode": "transit",
                    "route": routes.number,
                    "legs": graph.legs_of(routes),
                    "in_vehicle_min": routes.length_m,  # the route set's lengths are riding minutes here
                    "time_min": routes.sum(minutes),
                    "cost": one["cost"],
                    "path_size": routes.path_size,
                    "probability": one["probability"],
                    "flow": one["flow"],
                }
            )
        )
    kinds = {"origin": "str", "destination": "str", "class_id": "str", "mode": "str", "route": "int64", "legs": "str"}
    kinds.update(dict.fromkeys(["in_vehicle_min", "time_min", "cost", "path_size", "probability", "flow"], "float64"))
    empty = pd.DataFrame({name: pd.Series(dtype=kind) for name, kind in kinds.items()})
    return pd.concat(parts, ignore_index=True).astype(kinds) if parts else empty
