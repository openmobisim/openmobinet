"""Transit routes and the logit among them: the second way to assign transit (`routes = "logit"`).

A route is a sequence of boardings and alightings: which line is boarded at which stop and left at which. Every
walk of a route is taken at its least time: from the zone to the first stop, from a stop to the next line's stop,
from the last stop to the zone. Each line is waited for on its own, for `wait_factor` times its headway. The cost of
a route is the sum of its parts, each at the class's coefficient for it, as under optimal strategies.

The routes are found on a graph of stops in which every walk is one arc (`StopGraph`): the `max_routes` cheapest
loopless routes of a pair then differ in their boardings or alightings, never in the streets walked. The choice
among them is the logit of the other modes,

    P_r proportional to exp(-c_r / mu - b * ln PS_r)

with mu the `nest_scale`, b the class's coefficient `transit_ln_path_size` (-1 unless the class gives it) and PS_r
the route's path size by riding minutes: routes that share most of their ride (the same line boarded one stop
earlier) count as nearly one route. The cost of transit for a pair is the logsum, -mu * ln of the sum of the
exponentials, plus the mode's constant.
"""

import weakref

import numpy as np
import pandas as pd

from openmobinet import _core, costs
from openmobinet.graph import _indices, _values, mode_graph, thread_count
from openmobinet.logit import RouteSet

#: The kinds of arc of the graph of stops.
ACCESS, EGRESS, TRANSFER, BOARD_FIRST, BOARD_AGAIN, CHANGE, RIDE, ALIGHT, ON_BOARD = range(9)
#: The coefficients a transit journey is paid by; `money_eur` only where a line has a fare.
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
    for name in (*PARTS, *(("money_eur",) if with_fare else ())):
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
        node of arrival -> another line's node of        a change at the stop: the other line's fare and the
            departure at the same stop                   wait for it, and the transfer

    A walk never passes through a centroid, as on the walk network. A route holds at least one ride. Nobody
    leaves a line and boards the same line again at the same stop: staying on board is that journey, cheaper.
    """

    def __init__(self, network, transit):
        walk = mode_graph(network, "walk")
        minutes = costs.free_flow_min(network, "walk")
        stops, lines, calls = transit._stops, transit._lines, transit._line_stops
        self.walk_speed = network.walk_speed
        node_index = pd.Series(np.arange(len(network._nodes)), index=network._nodes["node_id"].to_numpy())
        stop_node = node_index.reindex(stops["node_id"].to_numpy()).to_numpy()
        if np.isnan(stop_node).any():
            stop = stops["stop_id"].to_numpy()[np.isnan(stop_node)][0]
            node = stops["node_id"].to_numpy()[np.isnan(stop_node)][0]
            raise ValueError(f"transit: stop '{stop}' is joined to node '{node}', which this network does not have; assign the lines on the network they were made for, or on a changed copy of it")
        stop_node = stop_node.astype(int)
        gap = stops["gap_m"].to_numpy(dtype=float) / 1000.0 / network.walk_speed * 60.0
        #: The nodes zones stand on, in rising order: zone node i has the start i and the end `n_zone_nodes` + i.
        self.zone_nodes = np.unique(np.fromiter(walk.zone_node.values(), dtype=int, count=len(walk.zone_node)))
        n_zones, n_stops = len(self.zone_nodes), len(stops)
        self.n_zone_nodes = n_zones
        first = 2 * n_zones + 3 * np.arange(n_stops)
        again, alighted = first + 1, first + 2

        # The least walks, in minutes, between the zones' nodes and the stops' nodes and among the stops' nodes.
        at_nodes = np.unique(stop_node)
        column = np.searchsorted(at_nodes, stop_node)
        if n_stops > 0 and n_zones > 0:
            to_stop = walk.costs(minutes, self.zone_nodes, at_nodes)[0][:, column] + gap
            from_stop = walk.costs(minutes, at_nodes, self.zone_nodes)[0][column, :] + gap[:, None]
            between = walk.costs(minutes, at_nodes, at_nodes)[0][np.ix_(column, column)] + gap[:, None] + gap
            np.fill_diagonal(between, np.inf)  # at the same stop nothing is walked: the arc of staying
        else:
            to_stop, from_stop, between = np.empty((n_zones, n_stops)), np.empty((n_stops, n_zones)), np.empty((n_stops, n_stops))
        zone, stop = np.nonzero(np.isfinite(to_stop))
        parts = [(zone, first[stop], np.full(len(zone), ACCESS), to_stop[zone, stop])]
        stop, zone = np.nonzero(np.isfinite(from_stop))
        parts.append((alighted[stop], n_zones + zone, np.full(len(zone), EGRESS), from_stop[stop, zone]))
        stop, other = np.nonzero(np.isfinite(between))
        parts.append((alighted[stop], again[other], np.full(len(stop), TRANSFER), between[stop, other]))

        # The lines: per call a node of arrival and a node of departure, as in the layered graph of the strategies.
        arc_from, arc_to, kind, amount, headway_of = [], [], [], [], []
        n_walks = sum(len(part[0]) for part in parts)

        def add(a, b, arc_kind, quantity=0.0, headway=0.0):
            arc_from.append(int(a))
            arc_to.append(int(b))
            kind.append(arc_kind)
            amount.append(float(quantity))
            headway_of.append(float(headway))
            return n_walks + len(kind) - 1

        stop_index = pd.Series(np.arange(n_stops), index=stops["stop_id"].to_numpy())
        headway = lines.set_index("line_id")["headway_min"]
        fare = lines.set_index("line_id")["fare_eur"]
        line_node = 2 * n_zones + 3 * n_stops
        boards, alights, rides, row = [], [], [], 0  # each (arc, the row of its call)
        arriving = [[] for _ in range(n_stops)]  # per stop: (node of arrival, line, row) of the calls one can leave
        leaving = [[] for _ in range(n_stops)]  # per stop: (node of departure, line, row) of the calls one can board
        for line_id, its in calls.groupby("line_id", sort=False):
            count = len(its)
            arrives = line_node + 2 * np.arange(count)
            leaves = arrives + 1
            line_node += 2 * count
            at = stop_index.reindex(its["stop_id"]).to_numpy()
            ride_minutes = its["time_to_next_min"].to_numpy(dtype=float)
            for position in range(count):
                if position < count - 1:
                    boards.append((add(first[at[position]], leaves[position], BOARD_FIRST, fare[line_id], headway[line_id]), row + position))
                    boards.append((add(again[at[position]], leaves[position], BOARD_AGAIN, fare[line_id], headway[line_id]), row + position))
                    rides.append((add(leaves[position], arrives[position + 1], RIDE, ride_minutes[position]), row + position))
                    leaving[at[position]].append((leaves[position], line_id, row + position))
                if position > 0:
                    alights.append((add(arrives[position], alighted[at[position]], ALIGHT), row + position))
                    arriving[at[position]].append((arrives[position], line_id, row + position))
                    if position < count - 1:
                        add(arrives[position], leaves[position], ON_BOARD)
            row += count
        # A change at one stop, from a line to another line: one arc, counted as an alighting and as a boarding.
        for stop in range(n_stops):
            for from_node, from_line, from_row in arriving[stop]:
                for to_node, to_line, to_row in leaving[stop]:
                    if to_line != from_line:
                        arc = add(from_node, to_node, CHANGE, fare[to_line], headway[to_line])
                        alights.append((arc, from_row))
                        boards.append((arc, to_row))
        self.calls = calls[["line_id", "sequence", "stop_id"]].reset_index(drop=True)
        self.board_arcs, self.alight_arcs = np.array(boards, dtype=int).reshape(-1, 2), np.array(alights, dtype=int).reshape(-1, 2)
        self.ride_arcs = np.array(rides, dtype=int).reshape(-1, 2)
        self.n_nodes = int(line_node)
        self.arc_from = np.concatenate([*(part[0] for part in parts), np.array(arc_from, dtype=int)]).astype(int)
        self.arc_to = np.concatenate([*(part[1] for part in parts), np.array(arc_to, dtype=int)]).astype(int)
        self.kind = np.concatenate([*(part[2] for part in parts), np.array(kind, dtype=int)]).astype(int)
        self.amount = np.concatenate([*(part[3] for part in parts), np.array(amount, dtype=float)])
        self.headway = np.concatenate([np.zeros(n_walks), np.array(headway_of, dtype=float)])
        if np.isnan(self.amount[self.kind == RIDE]).any():
            raise ValueError("line_stops: a time_to_next_min is missing before a line's last stop")
        self.riding_minutes = np.where(self.kind == RIDE, self.amount, 0.0)
        self.graph = _core.Graph(self.n_nodes, _indices(self.arc_from), _indices(self.arc_to), bytes([1]) * self.n_nodes)
        self._kept = {}  # (the arcs' costs, k) -> {pair of zone nodes: its routes}

    def costs_of(self, classes, class_id, wait_factor):
        """A class's cost of every arc: each part of a journey times the class's coefficient for it. A boarding
        holds the fare and the wait for its own line, `wait_factor` times the headway."""
        c = classes[class_id]["coefficients"]
        boarding = np.isin(self.kind, (BOARD_FIRST, BOARD_AGAIN, CHANGE))
        refuse_negative(classes, class_id, bool((self.amount[boarding] > 0).any()))
        per_unit = np.zeros(9)
        per_unit[[ACCESS, EGRESS, TRANSFER, RIDE]] = c["transit_access_min"], c["transit_egress_min"], c["transit_transfer_walk_min"], c["transit_in_vehicle_min"]
        per_unit[[BOARD_FIRST, BOARD_AGAIN, CHANGE]] = c["money_eur"]  # paid on the fare
        cost = per_unit[self.kind] * self.amount
        at_first, later = self.kind == BOARD_FIRST, np.isin(self.kind, (BOARD_AGAIN, CHANGE))
        cost[at_first] += wait_factor * c["transit_first_wait_min"] * self.headway[at_first]
        cost[later] += c["transit_transfers"] + wait_factor * c["transit_transfer_wait_min"] * self.headway[later]
        return cost

    def routes(self, cost, origin_nodes, destination_nodes, k, threads=0):
        """The `k` cheapest loopless routes of each pair of zone nodes at the arcs' costs `cost`, as a `RouteSet`
        whose lengths are riding minutes. Found once per cost and `k`, and kept."""
        kept = self._kept.setdefault((cost.tobytes(), int(k)), {})
        pairs = list(zip(np.asarray(origin_nodes, dtype=int).tolist(), np.asarray(destination_nodes, dtype=int).tolist()))
        missing = sorted({pair for pair in pairs if pair not in kept})
        if missing:
            starts = np.searchsorted(self.zone_nodes, [o for o, _ in missing])
            ends = self.n_zone_nodes + np.searchsorted(self.zone_nodes, [d for _, d in missing])
            per_pair, _, per_route, arcs = _core.shortest_routes(self.graph, _values(cost), _indices(starts), _indices(ends), int(k), thread_count(threads))
            per_pair, per_route = np.frombuffer(per_pair, "<u4").astype(int), np.frombuffer(per_route, "<u4").astype(int)
            found = np.split(np.frombuffer(arcs, "<u4").astype(int), np.cumsum(per_route)[:-1]) if len(per_route) else []
            last = np.cumsum(per_pair)
            for pair, start, end in zip(missing, last - per_pair, last):
                kept[pair] = found[start:end]
        return RouteSet(len(self.kind), [kept[pair] for pair in pairs], self.riding_minutes)

    def per_call(self, volume):
        """From the volume of every arc: the boardings, the alightings and the riders on to the next call, per
        call in the order of `calls`."""
        return tuple(
            np.bincount(arcs[:, 1], weights=volume[arcs[:, 0]], minlength=len(self.calls))
            for arcs in (self.board_arcs, self.alight_arcs, self.ride_arcs)
        )

    def legs_of(self, routes):
        """Each route of a `RouteSet` as text: each ride as `line:stop boarded>stop left`, the rides joined by
        `;`."""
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


def stop_graph_of(network, transit):
    """The graph of stops of `transit` on `network`, made at the first call and kept with the transit lines for as
    long as that network lives; made again when the network's walking speed has changed."""
    kept = transit.__dict__.setdefault("_stop_graphs", weakref.WeakKeyDictionary())
    graph = kept.get(network)
    if graph is None or graph.walk_speed != network.walk_speed:
        graph = kept[network] = StopGraph(network, transit)
    return graph


def load(network, transit, rows, classes, run):
    """The logit loading of the demand `rows` (as `assign.demand_rows` gives them) on their routes.

    Returns the volume of every arc of the graph of stops, the cost of transit for every row (the logsum of its
    pair's routes, with the mode's constant; infinite without a route) and, per class with a row, what was found:
    its pairs of zones, their `RouteSet`, and each route's cost, probability and flow.
    """
    graph = stop_graph_of(network, transit)
    volume = np.zeros(len(graph.kind))
    expected = np.full(len(rows), np.inf)
    found = {}
    for class_id in classes.ids:
        mine = rows[(rows["class_id"] == class_id).to_numpy()]
        if len(mine) == 0:
            continue
        coefficients = classes[class_id]["coefficients"]
        pairs = mine.groupby(["origin", "destination"], sort=False).agg(
            origin_node=("origin_node", "first"), destination_node=("destination_node", "first"), trips_per_h=("trips_per_h", "sum")
        )
        cost = graph.costs_of(classes, class_id, run["wait_factor"])
        routes = graph.routes(cost, pairs["origin_node"], pairs["destination_node"], run["max_routes"], run["threads"])
        route_cost = routes.sum(cost)
        probability, logsum = routes.probabilities(route_cost, run["nest_scale"], coefficients["transit_ln_path_size"])
        flow = probability * pairs["trips_per_h"].to_numpy()[routes.pair]
        volume += routes.arc_flows(flow)
        of_pair = pd.Series(logsum + coefficients["is_transit"], index=pairs.index)
        expected[(rows["class_id"] == class_id).to_numpy()] = of_pair.reindex(pd.MultiIndex.from_frame(mine[["origin", "destination"]])).to_numpy()
        found[class_id] = {"pairs": pairs.reset_index(), "set": routes, "cost": route_cost + coefficients["is_transit"], "probability": probability, "flow": flow}
    return graph, volume, expected, found


def routes_table(graph, found):
    """The result's `routes` table: one row per route of a pair and class, with its rides (`legs`), its riding
    minutes, its cost (the mode's constant included), its path size, its probability and its flow."""
    parts = []
    for class_id, one in found.items():
        routes, pairs = one["set"], one["pairs"]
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
                    "cost": one["cost"],
                    "path_size": routes.path_size,
                    "probability": one["probability"],
                    "flow": one["flow"],
                }
            )
        )
    columns = ["origin", "destination", "class_id", "mode", "route", "legs", "in_vehicle_min", "cost", "path_size", "probability", "flow"]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
