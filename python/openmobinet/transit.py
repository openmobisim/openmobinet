"""Transit by frequency: lines, stops, and the assignment of travellers by optimal strategies.

A line is one direction of one stop pattern, with a headway. A traveller does not choose one itinerary but a
strategy (Spiess and Florian 1989): at a stop, board the first vehicle to come among the lines worth boarding. The
cost of a journey is the sum of its parts, each with its own coefficient: the access walk, the first wait, the time
in vehicles, the transfer walks, the transfer waits, the transfers, the egress walk, and the fares.

To give each part its own coefficient the walking network is laid out three times: before the first ride (the
access layer), between rides (the transfer layer) and after the last ride (the egress layer). A journey starts at
its origin zone's node in the access layer and ends at its destination zone's node in the egress layer; no walk
leads from the first to the last, so a journey holds at least one ride.
"""

import time
import weakref

import numpy as np
import pandas as pd

from openmobinet import _core, costs, tables, transit_routes
from openmobinet.assign import demand_rows
from openmobinet.classes import Classes
from openmobinet.graph import _indices, _values, mode_graph, thread_count
from openmobinet.network import DEGREES, EARTH_RADIUS_M, distance_m
from openmobinet.result import Result
from openmobinet.loads import logsums
from openmobinet.skim import every_pair, inside_zones

#: The settings of a transit assignment and their defaults.
DEFAULTS = {"routes": "strategies", "wait_factor": 0.5, "max_routes": 6, "nest_scale": 0.5, "skim_pairs": "demand", "intrazonal_share": 0.5, "threads": 0}
#: The ways to assign transit.
ROUTES = ("strategies", "logit")
#: A stop farther than this from every node of a walk link is not joined to the network, metres.
STOP_GAP_MAX = 1500.0
#: The kinds of arc of the layered graph, in the order they are made.
WALK_ACCESS, WALK_TRANSFER, WALK_EGRESS, TO_FIRST_PLATFORM, TO_PLATFORM = 0, 1, 2, 3, 4
BOARD_FIRST, BOARD_AGAIN, RIDE, ALIGHT, TO_TRANSFER, TO_EGRESS, STAY, ON_BOARD = 5, 6, 7, 8, 9, 10, 11, 12
NO_FREQUENCY = np.inf
#: The arcs walked: the walks of the three layers and the gaps between a stop and its node.
WALKS = (WALK_ACCESS, WALK_TRANSFER, WALK_EGRESS, TO_FIRST_PLATFORM, TO_PLATFORM, TO_TRANSFER, TO_EGRESS)
#: The expected parts of a journey in the skims: minutes in vehicles, minutes waited (first and later waits),
#: minutes walked (access, transfer and egress walks, the stops' gaps among them), boardings after the first.
SKIM_PARTS = ("in_vehicle_min", "wait_min", "walk_min", "transfers")
#: The optimal strategy's expected parts in the skims: `SKIM_PARTS`, named apart from the cheapest route's, and its
#: expected minutes ridden, waited and walked.
STRATEGY_PARTS = tuple(f"strategy_{name}" for name in SKIM_PARTS)
STRATEGY_COLUMNS = ("strategy_cost", *STRATEGY_PARTS, "strategy_time_min")
#: The parts of a journey in the skims, along a pair's cheapest transit route, in the order of its cost: the minutes
#: walked to the first stop, waited for the first line, ridden, walked between rides, waited for later lines; the
#: boardings after the first; the minutes walked from the last stop; the fares paid (euros).
ROUTE_PARTS = ("access_walk_min", "first_wait_min", "in_vehicle_min", "transfer_walk_min", "transfer_wait_min", "transfers", "egress_walk_min", "fare_eur")


class Transit:
    """The transit lines of a network, by frequency. Build one with `Transit.from_tables`. Its three tables:

    - `stops`: `stop_id`, the stop's place in the network's own coordinates (`x_m`, `y_m` or `lon_deg`, `lat_deg`).
    - `lines`: `line_id` (one direction of one sequence of stops), `headway_min` (the minutes between two
      vehicles), and optionally `fare_eur` (paid at each boarding of the line).
    - `line_stops`: `line_id`, `sequence` (whole numbers, the calls in rising order), `stop_id`, and
      `time_to_next_min` (the riding minutes to the next call, the dwell there included; none on the last call).

    Each stop is joined to the nearest node of a walk link that routes may pass through; the gap between them is
    walked. A stop farther than `stop_gap_max` metres from every such node is not joined: the lines' vehicles
    still pass it, in the time the table gives, and nobody boards or alights there. `warnings` counts the stops
    not joined (`stops_far_from_network`, and `stops_without_walk_node` where the network has no walk link or the
    stop no place); `stops` holds the others.

    A line may be back at a stop at a later call. A model by frequency takes the vehicles of every call as coming
    on their own, and here they are the same vehicles; so who boards at the earlier call rides at most until the
    vehicle is back at that stop (riding on is what boarding at the later call stands for). The wait for one
    vehicle is then counted once, in minutes. The cost is still not exact in three cases: where waiting is priced
    above riding (too high, by at most the difference times the minutes round the loop); where a transfer costs
    less than its wait is worth, or two stops both come again (too low: the vehicle can be left and boarded
    again). Such lines are counted in `warnings` (`lines_back_at_a_stop`).

    The lines can be assigned on the network they were made for or on a changed copy of it (other times, closed
    links) that still has the nodes the stops are joined to.
    """

    def __init__(self, lines, line_stops, stops, network, stop_gap_max=STOP_GAP_MAX):
        number = isinstance(stop_gap_max, (int, float, np.integer, np.floating)) and not isinstance(stop_gap_max, bool)
        if not number or not stop_gap_max >= 0:
            raise ValueError(f"stop_gap_max must be a number of metres, zero or more, and is {stop_gap_max!r}")
        self.warnings = {}
        self.network = network
        self.stop_gap_max = float(stop_gap_max)
        self._stops = _read_stops(stops, network, self.stop_gap_max, self.warnings)
        self._lines = _read_lines(lines)
        self._line_stops = _read_line_stops(line_stops, self._lines, self._stops, self.warnings)

    @classmethod
    def from_tables(cls, lines, line_stops, stops, network, stop_gap_max=STOP_GAP_MAX):
        """The transit lines of `network` from the three tables: DataFrames or paths of Parquet or CSV files."""
        return cls(lines, line_stops, stops, network, stop_gap_max)

    def __repr__(self):
        return f"Transit({len(self._lines)} lines, {len(self._stops)} stops)"

    @property
    def stops(self):
        """The stops (a copy), each with its `node_id` and the `gap_m` walked between the two."""
        return self._stops.copy()

    @property
    def lines(self):
        """The lines (a copy)."""
        return self._lines.copy()

    @property
    def line_stops(self):
        """Each line's stops in order (a copy)."""
        return self._line_stops.copy()


def _read_stops(source, network, stop_gap_max, counts):
    frame = tables.read_table(source, "stops", ["stop_id"])
    tables.require(frame, "stops", ["stop_id", *network._points])
    frame["stop_id"] = tables.as_text(frame["stop_id"])
    tables.unique(frame, "stops", "stop_id")
    for column in network._points:
        frame[column] = tables.as_number(frame, "stops", column)
    # The nodes a stop can be joined to: the ends of walk links, but for nodes no route passes through.
    walk = network._links.iloc[mode_graph(network, "walk").link_rows]
    nodes = network._nodes
    usable = nodes["node_id"].isin(set(walk["upstream"]) | set(walk["downstream"])) & nodes["through"]
    candidates = nodes[usable.to_numpy()]
    degrees = network._points == DEGREES
    xs, ys = (candidates[column].to_numpy(dtype=float) for column in network._points)
    # Only the nodes whose y is within the limit of the stop's can be within the limit of the stop: they are
    # found in the nodes sorted by y. (In degrees y is the latitude, and no two points are nearer than their
    # difference in latitude.)
    by_y = np.argsort(ys, kind="stable")
    sorted_ys = ys[by_y]
    reach = (np.degrees(stop_gap_max / EARTH_RADIUS_M) if degrees else stop_gap_max) * (1 + 1e-9)
    node_id, gap, far, lost = [], [], [], []
    for stop, x, y in zip(frame["stop_id"], frame[network._points[0]], frame[network._points[1]]):
        nearest = None
        if len(candidates) == 0 or np.isnan(x) or np.isnan(y):
            lost.append(stop)
        else:
            low, high = np.searchsorted(sorted_ys, y - reach, "left"), np.searchsorted(sorted_ys, y + reach, "right")
            near = np.sort(by_y[low:high])  # in the nodes' order: of several nearest nodes the first is taken
            distances = distance_m(x, y, xs[near], ys[near], degrees)
            if len(near) > 0 and distances.min() <= stop_gap_max:
                nearest = int(np.argmin(distances))
            else:
                far.append(stop)
        node_id.append(None if nearest is None else candidates["node_id"].iloc[near[nearest]])
        gap.append(np.nan if nearest is None else float(distances[nearest]))
    frame["node_id"], frame["gap_m"] = node_id, gap
    about = "stop(s) that no node of a walk link can be joined to, left out"
    tables.warn(counts, "stops_without_walk_node", [f"stop '{stop}'" for stop in lost], about)
    about = f"stop(s) farther than stop_gap_max ({stop_gap_max:g} m) from every node of a walk link: nobody boards or alights there"
    tables.warn(counts, "stops_far_from_network", [f"stop '{stop}'" for stop in far], about)
    return frame[frame["node_id"].notna()].reset_index(drop=True)


def _read_lines(source):
    frame = tables.read_table(source, "lines", ["line_id"])
    tables.require(frame, "lines", ["line_id", "headway_min"])
    frame["line_id"] = tables.as_text(frame["line_id"])
    tables.unique(frame, "lines", "line_id")
    frame["headway_min"] = tables.as_number(frame, "lines", "headway_min")
    usable = (frame["headway_min"] > 0) & np.isfinite(frame["headway_min"])
    if not usable.all():
        line = frame["line_id"][~usable].iloc[0]
        raise ValueError(f"lines: the headway_min of line '{line}' is not a number of minutes above zero")
    frame["fare_eur"] = tables.as_number(frame, "lines", "fare_eur").fillna(0.0) if "fare_eur" in frame.columns else 0.0
    if not ((frame["fare_eur"] >= 0) & np.isfinite(frame["fare_eur"])).all():
        line = frame["line_id"][~((frame["fare_eur"] >= 0) & np.isfinite(frame["fare_eur"]))].iloc[0]
        raise ValueError(f"lines: the fare_eur of line '{line}' is not a number of euros, zero or more")
    return frame.reset_index(drop=True)


def _read_line_stops(source, lines, stops, counts):
    frame = tables.read_table(source, "line_stops", ["line_id", "stop_id"])
    tables.require(frame, "line_stops", ["line_id", "sequence", "stop_id"])
    for column in ("line_id", "stop_id"):
        frame[column] = tables.as_text(frame[column])
    frame["sequence"] = tables.as_number(frame, "line_stops", "sequence")
    frame["time_to_next_min"] = (
        tables.as_number(frame, "line_stops", "time_to_next_min") if "time_to_next_min" in frame.columns else np.nan
    )
    unknown = frame["line_id"][~frame["line_id"].isin(lines["line_id"])]
    if len(unknown) > 0:
        raise ValueError(f"line_stops: '{unknown.iloc[0]}' is not a line_id of the lines table")
    whole = frame["sequence"].notna() & (frame["sequence"] % 1 == 0)
    if not whole.all():
        raise ValueError(f"line_stops: a sequence of line '{frame['line_id'][~whole].iloc[0]}' is not a whole number")
    frame["sequence"] = frame["sequence"].astype("int64")
    twice = frame.duplicated(["line_id", "sequence"])
    if twice.any():
        row = frame[twice].iloc[0]
        raise ValueError(f"line_stops: line '{row['line_id']}' has the sequence {row['sequence']} more than once")
    wrong = (frame["time_to_next_min"] < 0) | np.isinf(frame["time_to_next_min"])
    if wrong.any():
        row = frame[wrong].iloc[0]
        raise ValueError(f"line_stops: the time_to_next_min of line '{row['line_id']}' at stop '{row['stop_id']}' is not a number of minutes, zero or more")
    frame = frame.sort_values(["line_id", "sequence"], kind="stable").reset_index(drop=True)
    # A call at a stop that is not joined to the network (or not in the stops table) is passed over: nobody boards
    # or alights there, and its riding time is added to that of the line's last call before it, so that the ride
    # past it takes the time the table gives. Calls before a line's first joined stop and after its last are left.
    joined = frame["stop_id"].isin(stops["stop_id"])
    last_joined = joined.groupby(frame["line_id"], sort=False).cumsum()  # the line's joined calls so far
    whole = frame["time_to_next_min"].groupby([frame["line_id"], last_joined], sort=False).transform(lambda t: t.sum(skipna=False))
    frame["time_to_next_min"] = whole
    frame = frame[joined].reset_index(drop=True)
    # The lines that are back at a stop at a later call that can be boarded (a line's last call cannot).
    boarded = frame[frame.groupby("line_id", sort=False).cumcount(ascending=False) > 0]
    back = boarded.loc[boarded.duplicated(["line_id", "stop_id"]), "line_id"].drop_duplicates()
    about = "line(s) back at a stop where they can be boarded again: the cost of a journey from there is not exact"
    tables.warn(counts, "lines_back_at_a_stop", [f"line '{line}'" for line in back], about)
    return frame


class Layers:
    """The layered graph of a network and its transit lines, made once and kept with the `Transit`: its arcs, the
    kind of each and the quantity each kind is paid on (minutes walked or ridden, a fare), the row in the links
    table of the link each walking arc walks (`link_row`, -1 for an arc that walks no link), and where each line's
    calls are among them. A class's costs are put on it by `costs_of`."""

    def __init__(self, network, transit):
        n = len(network._nodes)
        self.walk_speed = network.walk_speed
        self.links = network._links  # for each class's barred links
        node_index = pd.Series(np.arange(n), index=network._nodes["node_id"].to_numpy())
        closed = ~network._nodes["through"].to_numpy()
        stops, lines, calls = transit._stops, transit._lines, transit._line_stops
        self.n_network_nodes = n
        arc_from, arc_to, kind, amount, frequency, link_row = [], [], [], [], [], []

        def add(a, b, arc_kind, quantity=0.0, per_minute=NO_FREQUENCY, link=-1):
            arc_from.append(int(a))
            arc_to.append(int(b))
            kind.append(arc_kind)
            amount.append(float(quantity))
            frequency.append(float(per_minute))
            link_row.append(int(link))
            return len(kind) - 1

        # The walking links, once per layer. A node no route passes through (a centroid) is left from in the
        # access layer only and arrived at in the egress layer only.
        walk_rows = mode_graph(network, "walk").link_rows
        walk_minutes = costs.free_flow_min(network, "walk")[walk_rows]
        up = node_index.reindex(network._links["upstream"].to_numpy()[walk_rows]).to_numpy()
        down = node_index.reindex(network._links["downstream"].to_numpy()[walk_rows]).to_numpy()
        for row, a, b, minutes in zip(walk_rows, up, down, walk_minutes):
            if np.isnan(minutes):
                continue
            if not closed[b]:
                add(a, b, WALK_ACCESS, minutes, link=row)
            if not closed[a] and not closed[b]:
                add(n + a, n + b, WALK_TRANSFER, minutes, link=row)
            if not closed[a]:
                add(2 * n + a, 2 * n + b, WALK_EGRESS, minutes, link=row)

        # Per stop: a platform for a first boarding, a platform for a later one, and a point of alighting.
        stop_index = pd.Series(np.arange(len(stops)), index=stops["stop_id"].to_numpy())
        stop_node = node_index.reindex(stops["node_id"].to_numpy()).to_numpy()
        if np.isnan(stop_node).any():
            stop = stops["stop_id"].to_numpy()[np.isnan(stop_node)][0]
            node = stops["node_id"].to_numpy()[np.isnan(stop_node)][0]
            raise ValueError(f"transit: stop '{stop}' is joined to node '{node}', which this network does not have; assign the lines on the network they were made for, or on a changed copy of it")
        stop_node = stop_node.astype(int)
        gap_minutes = stops["gap_m"].to_numpy(dtype=float) / 1000.0 / network.walk_speed * 60.0
        first = 3 * n + 3 * np.arange(len(stops))
        again, alighted = first + 1, first + 2
        self.first_platforms, self.later_platforms = first, again
        for s in range(len(stops)):
            add(stop_node[s], first[s], TO_FIRST_PLATFORM, gap_minutes[s])
            add(n + stop_node[s], again[s], TO_PLATFORM, gap_minutes[s])
            add(alighted[s], n + stop_node[s], TO_TRANSFER, gap_minutes[s])
            add(alighted[s], 2 * n + stop_node[s], TO_EGRESS, gap_minutes[s])
            add(alighted[s], again[s], STAY)

        # Per line, at each call: a node the vehicle arrives at and a node it leaves from. Alighting leaves the
        # first and boarding enters the second, so that nobody boards and alights at one call (a journey without
        # a ride); who stays on board passes from the first to the second.
        #
        # Where the line is back at the same stop at a later call that can be boarded too, who boards at the
        # earlier call rides a chain of nodes of their own that ends at that later call: riding on from there is
        # what boarding at the later call stands for, and one vehicle must not be waited for as if it were two.
        line_node = 3 * n + 3 * len(stops)
        headway = lines.set_index("line_id")["headway_min"]
        fare = lines.set_index("line_id")["fare_eur"]
        boards, alights, rides, row = [], [], [], 0  # alights and rides: (arc, the row of its call)
        for line_id, its in calls.groupby("line_id", sort=False):
            its = its.reset_index(drop=True)
            count = len(its)
            arrives = line_node + 2 * np.arange(count)
            leaves = arrives + 1
            line_node += 2 * count
            at = stop_index.reindex(its["stop_id"]).to_numpy()
            minutes = its["time_to_next_min"].to_numpy(dtype=float)
            for position in range(count):
                board_first = board_again = -1
                if position < count - 1:
                    back = next((later for later in range(position + 1, count - 1) if at[later] == at[position]), None)
                    onto = leaves[position]
                    if back is not None:  # a chain of their own, from this call to the call back at the stop
                        onto = previous = line_node
                        line_node += 1
                        for call in range(position + 1, back + 1):
                            rides.append((add(previous, line_node, RIDE, minutes[call - 1]), row + call - 1))
                            alights.append((add(line_node, alighted[at[call]], ALIGHT), row + call))
                            if call < back:
                                add(line_node, line_node + 1, ON_BOARD)
                            previous = line_node + 1
                            line_node += 2
                    board_first = add(first[at[position]], onto, BOARD_FIRST, fare[line_id], 1.0 / headway[line_id])
                    board_again = add(again[at[position]], onto, BOARD_AGAIN, fare[line_id], 1.0 / headway[line_id])
                    rides.append((add(leaves[position], arrives[position + 1], RIDE, minutes[position]), row + position))
                if position > 0:
                    alights.append((add(arrives[position], alighted[at[position]], ALIGHT), row + position))
                    if position < count - 1:
                        add(arrives[position], leaves[position], ON_BOARD)
                boards.append((board_first, board_again))
            row += count
        self.calls = calls[["line_id", "sequence", "stop_id"]].reset_index(drop=True)
        self.board_arcs = np.array(boards, dtype=int).reshape(-1, 2)
        self.alight_arcs, self.ride_arcs = np.array(alights, dtype=int).reshape(-1, 2), np.array(rides, dtype=int).reshape(-1, 2)
        self.n_nodes = int(line_node)
        self.kind, self.amount, self.frequency = np.array(kind, dtype=int), np.array(amount), np.array(frequency)
        self.link_row = np.array(link_row, dtype=int)
        if np.isnan(self.amount[self.kind == RIDE]).any():
            raise ValueError("line_stops: a time_to_next_min is missing before a line's last stop")
        self.arc_from, self.arc_to = np.array(arc_from, dtype=int), np.array(arc_to, dtype=int)
        self.graph = _core.Graph(self.n_nodes, _indices(self.arc_from), _indices(self.arc_to), bytes([1]) * self.n_nodes)

    def per_call(self, volume):
        """From the volume of every arc: the boardings, the alightings and the riders on to the next call, per
        call in the order of `calls`."""
        boarded = np.where(self.board_arcs >= 0, volume[np.maximum(self.board_arcs, 0)], 0.0).sum(axis=1)
        alighted = np.bincount(self.alight_arcs[:, 1], weights=volume[self.alight_arcs[:, 0]], minlength=len(self.calls))
        riding = np.bincount(self.ride_arcs[:, 1], weights=volume[self.ride_arcs[:, 0]], minlength=len(self.calls))
        return boarded, alighted, riding

    def parts_of(self, wait_factor):
        """The parts of a journey the skims give (`SKIM_PARTS`), each as a value per arc and a value per node (a
        node's taken as its waiting constant is: over the combined frequency of the lines boarded there): the
        minutes ridden, the minutes waited (`wait_factor` at each platform), the minutes walked, and one transfer
        on each boarding after the first (from a stop's platform for later boardings)."""
        riding = np.where(self.kind == RIDE, self.amount, 0.0)
        walking = np.where(np.isin(self.kind, WALKS), self.amount, 0.0)
        transfers = (self.kind == BOARD_AGAIN).astype(float)
        wait, none = np.zeros(self.n_nodes), np.zeros(self.n_nodes)
        wait[self.first_platforms] = wait_factor
        wait[self.later_platforms] = wait_factor
        return [riding, np.zeros(len(self.kind)), walking, transfers], [none, wait, none, none]

    def costs_of(self, classes, class_id, wait_factor):
        """A class's cost of every arc and the waiting constant of every node: each part of a journey times the
        class's coefficient for it; infinite on the walking arcs of a link the class is barred from (its `barred`
        column), which the strategies kernel then takes as no arc (an arc of infinite cost does not exist for its
        call: `crates/core/src/strategies.rs`), in the access, transfer and egress walks alike."""
        c = classes[class_id]["coefficients"]
        transit_routes.refuse_negative(classes, class_id, bool((self.amount[np.isin(self.kind, (BOARD_FIRST, BOARD_AGAIN))] > 0).any()))
        per_minute = {
            WALK_ACCESS: c["transit_access_min"],
            TO_FIRST_PLATFORM: c["transit_access_min"],
            WALK_TRANSFER: c["transit_transfer_walk_min"],
            TO_PLATFORM: c["transit_transfer_walk_min"],
            TO_TRANSFER: c["transit_transfer_walk_min"],
            WALK_EGRESS: c["transit_egress_min"],
            TO_EGRESS: c["transit_egress_min"],
            RIDE: c["transit_in_vehicle_min"],
            BOARD_FIRST: c["money_eur"],  # paid on the fare
            BOARD_AGAIN: c["money_eur"],
            ALIGHT: 0.0,
            STAY: 0.0,
            ON_BOARD: 0.0,
        }
        cost = np.array([per_minute[k] for k in range(13)])[self.kind] * self.amount
        cost[self.kind == BOARD_AGAIN] += c["transit_transfers"]
        walked = self.link_row >= 0
        cost[walked] = np.where(costs.barred_links(self.links, classes, class_id)[self.link_row[walked]], np.inf, cost[walked])
        wait = np.zeros(self.n_nodes)
        wait[self.first_platforms] = wait_factor * c["transit_first_wait_min"]
        wait[self.later_platforms] = wait_factor * c["transit_transfer_wait_min"]
        return cost, wait


def layers_of(network, transit):
    """The layered graph of `transit` on `network`, made at the first call and kept with the transit lines for as
    long as that network lives; made again when the network's walking speed has changed."""
    kept = transit.__dict__.setdefault("_layers", weakref.WeakKeyDictionary())
    layers = kept.get(network)
    if layers is None or layers.walk_speed != network.walk_speed:
        layers = kept[network] = Layers(network, transit)
    return layers


def settings_of(given):
    """The settings of a transit assignment: `routes` (`"strategies"`: optimal strategies; `"logit"`: the logit among
    each pair's `max_routes` cheapest routes, with `nest_scale` the inverse of their scale), `wait_factor` (the wait for
    vehicles that come every h minutes is this times h: 0.5 for regular intervals), `skim_pairs` (`"demand"`: the
    skims of the pairs with demand; `"all"`: of every pair of zones), `intrazonal_share` (a zone to itself in the
    skims takes this share of its nearest zone's values) and `threads` (0: one per core). The record keeps the
    settings the run read."""
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"settings: {sorted(unknown)} are not settings of a transit assignment; they are {', '.join(DEFAULTS)}")
    run = {**DEFAULTS, **given}
    if run["routes"] not in ROUTES:
        raise ValueError(f"settings: routes is {run['routes']!r}; for transit it is one of {', '.join(ROUTES)}")
    for name in ("wait_factor", "nest_scale", "max_routes"):
        number = isinstance(run[name], (int, float, np.integer, np.floating)) and not isinstance(run[name], (bool, np.bool_))
        if not number or not np.isfinite(run[name]):
            raise ValueError(f"settings: {name} is {run[name]!r}; it is a number")
    run["wait_factor"], run["nest_scale"] = float(run["wait_factor"]), float(run["nest_scale"])
    if run["wait_factor"] < 0:
        raise ValueError(f"settings: wait_factor is {run['wait_factor']}; it is zero or more")
    if not run["nest_scale"] > 0:
        raise ValueError(f"settings: nest_scale is {run['nest_scale']}; it is above zero")
    if run["max_routes"] != int(run["max_routes"]) or run["max_routes"] < 1:
        raise ValueError(f"settings: max_routes is {run['max_routes']!r}; it is a whole number of 1 or more")
    run["max_routes"] = int(run["max_routes"])
    if run["skim_pairs"] not in ("demand", "all"):
        raise ValueError(f"settings: skim_pairs is {run['skim_pairs']!r}; it is one of demand, all")
    share = run["intrazonal_share"]
    if isinstance(share, (bool, str)) or not (float(share) >= 0 and np.isfinite(float(share))):
        raise ValueError(f"settings: intrazonal_share is {share!r}; it is a number, zero or more")
    run["intrazonal_share"] = float(share)
    run["threads"] = thread_count(run["threads"])
    return run


def settings_used(run):
    """The settings the run read: the skims read `max_routes` and `nest_scale` (their logsum), and `intrazonal_share`
    when they hold every pair."""
    names = ["routes", "wait_factor", "max_routes", "nest_scale", "skim_pairs"] + (["intrazonal_share"] if run["skim_pairs"] == "all" else [])
    return {name: run[name] for name in [*names, "threads"]}


def by_strategies(network, transit, rows, classes, run):
    """The optimal strategies of the demand `rows` (as `assign.demand_rows` gives them), class by class. Returns
    the layered graph, the volume of every arc, each row's expected cost (without the ASC; infinite without a
    journey) and each row's expected parts (`SKIM_PARTS`, one column each; missing without a journey)."""
    layers = layers_of(network, transit)
    volume = np.zeros(len(layers.kind))
    expected, parts = np.full(len(rows), np.inf), np.full((len(rows), len(SKIM_PARTS)), np.nan)
    arc_parts, node_parts = layers.parts_of(run["wait_factor"])
    arc_parts, node_parts = [_values(values) for values in arc_parts], [_values(values) for values in node_parts]
    for class_id in classes.ids:
        mine = np.flatnonzero((rows["class_id"] == class_id).to_numpy())
        if len(mine) == 0:
            continue
        cost, wait = layers.costs_of(classes, class_id, run["wait_factor"])
        origins = rows["origin_node"].to_numpy()[mine]
        destinations = 2 * layers.n_network_nodes + rows["destination_node"].to_numpy()[mine]
        class_volume, class_expected, class_parts = _core.strategies(
            layers.graph, _values(cost), _values(layers.frequency), _values(wait),
            _indices(origins), _indices(destinations), _values(rows["trips_per_h"].to_numpy()[mine]), run["threads"],
            extras=arc_parts, extra_waits=node_parts,
        )  # fmt: skip
        volume += np.frombuffer(class_volume, "<f8")
        expected[mine] = np.frombuffer(class_expected, "<f8")
        parts[mine] = np.column_stack([np.frombuffer(part, "<f8") for part in class_parts])
    return layers, volume, expected, parts


def transit_skims(network, transit, classes, pairs_by_class, run, strategy=None):
    """The skims of transit for the pairs of each class (`pairs_by_class`: a table of `origin` and `destination` per
    class id), from each pair's transit routes (`transit_routes.route_sets`, as the loading and the choice of mode
    take them): `cost` and the parts of a journey (`ROUTE_PARTS`) along its cheapest route (`RouteSet.cheapest`),
    `time_min` (the minutes walked, waited and ridden along it), `logsum` over its routes (`loads.logsums`), and the
    optimal strategy's expected cost, parts and minutes (`STRATEGY_COLUMNS`; `strategy`: those known already,
    by origin, destination and class, as `by_strategies` gives them). Without the ASC. A pair that no journey with a
    ride joins has infinite costs and missing parts; a zone to itself: `inside_zones`."""
    strategy = {} if strategy is None else strategy
    zone_node = mode_graph(network, "walk").zone_node
    made = []
    for class_id, pairs in pairs_by_class.items():
        if len(pairs) == 0:
            continue
        origin, destination = pairs["origin"].to_numpy(dtype=object), pairs["destination"].to_numpy(dtype=object)
        at = np.flatnonzero(origin != destination)  # a zone to itself has no route
        cost, logsum = np.full(len(origin), np.inf), np.full(len(origin), np.inf)
        part = np.full((len(origin), len(ROUTE_PARTS)), np.nan)
        if len(at):
            graph, routes, route_cost = transit_routes.route_sets(
                network, transit, classes, class_id, [zone_node[z] for z in origin[at]], [zone_node[z] for z in destination[at]], run
            )
            logsum[at] = logsums(classes, class_id, "transit", routes, route_cost, run)
            cheapest = routes.cheapest(route_cost)
            reached = cheapest >= 0
            cost[at[reached]] = route_cost[cheapest[reached]]
            of_route = np.column_stack([routes.sum(values) for values in graph.route_parts_of(run["wait_factor"])])
            part[at[reached]] = of_route[cheapest[reached]]
        expected = np.array([strategy.get((o, d, class_id), [np.nan] * (1 + len(STRATEGY_PARTS))) for o, d in zip(origin, destination)], dtype=float)
        missing = np.isnan(expected[:, 0]) & (origin != destination)
        if missing.any():
            rows = pd.DataFrame({"class_id": class_id, "origin_node": [zone_node[z] for z in origin[missing]], "destination_node": [zone_node[z] for z in destination[missing]], "trips_per_h": 1.0})
            _, _, strategy_cost, strategy_parts = by_strategies(network, transit, rows, classes, run)
            expected[missing] = np.column_stack([strategy_cost, strategy_parts])
        table = pd.DataFrame({"origin": origin, "destination": destination, "class_id": class_id, "mode": "transit", "cost": cost, "logsum": logsum})
        table["time_min"] = part[:, [0, 1, 2, 3, 4, 6]].sum(axis=1)
        table["length_m"] = np.nan
        for name, values in zip(ROUTE_PARTS, part.T):
            table[name] = values
        for name, values in zip(("strategy_cost", *STRATEGY_PARTS), expected.T):
            table[name] = values
        table["strategy_time_min"] = expected[:, 1:4].sum(axis=1)
        made.append(inside_zones(table, run["intrazonal_share"]))
    if not made:
        return pd.DataFrame(columns=["origin", "destination", "class_id", "mode", "cost", "logsum", "time_min", "length_m", *ROUTE_PARTS, *STRATEGY_COLUMNS])
    return pd.concat(made, ignore_index=True)

def assign_transit(network, transit, demand, classes=None, **settings):
    """Assign the demand rows naming `transit` to the lines: by optimal strategies (`routes = "strategies"`, the
    default) or by the logit among each pair's cheapest routes (`routes = "logit"`).

    Returns a `Result` with the tables `lines` (per line and stop: `boardings`, `alightings` and the `flow` of
    riders per hour on to the next stop), `skims` (per pair with demand and class: the `cost` of transit, without
    the ASC: the expected cost of the strategy, or the logsum of the routes; and the expected
    parts of a journey: `in_vehicle_min`, `wait_min`, `walk_min`, `transfers` (the boardings after the first), and
    `time_min`, the minutes ridden, waited and walked: along the strategy, or over the routes by their
    probabilities), `routes` (under the logit: each route's rides, minutes ridden and in all, cost, path size,
    probability and flow), `iterations` (one row) and the record. A pair that no journey with at least one ride
    joins has an infinite cost and no parts, is not assigned, and is counted (`trips_without_route`).
    """
    started = time.perf_counter()
    classes = Classes() if classes is None else classes
    run = settings_of(settings)
    counts = dict(transit.warnings)
    rows, lost, intrazonal_trips = demand_rows(demand, classes, "transit", mode_graph(network, "walk"), counts)
    routes = None
    if run["routes"] == "logit":
        per_call, expected, found = transit_routes.load(network, transit, rows, classes, run)
        routes = transit_routes.routes_table(found, run["wait_factor"])
        parts = transit_routes.expected_parts(rows, found, run["wait_factor"])
    else:
        layers, volume, expected, parts = by_strategies(network, transit, rows, classes, run)
        per_call = layers.per_call(volume)
    routed = np.isfinite(expected)
    without_route = [f"{o} to {d}" for o, d in zip(rows["origin"][~routed], rows["destination"][~routed])]
    without_route += [f"{o} to {d}" for o, d in zip(lost["origin"], lost["destination"])]
    tables.warn(counts, "trips_without_route", without_route, "transit demand row(s) without a journey, not assigned")

    lines = transit._line_stops[["line_id", "sequence", "stop_id"]].reset_index(drop=True)
    lines["boardings"], lines["alightings"], lines["flow"] = per_call
    if run["skim_pairs"] == "all":
        every = every_pair(mode_graph(network, "walk").zone_node)
        by_class = {class_id: every for class_id in classes.ids}
    else:
        by_class = {class_id: rows[rows["class_id"] == class_id][["origin", "destination"]].drop_duplicates() for class_id in classes.ids}
    # Under optimal strategies the strategies' expected costs and parts of the rows are known already.
    known = {} if run["routes"] == "logit" else dict(zip(zip(rows["origin"], rows["destination"], rows["class_id"]), np.column_stack([expected, parts]).tolist()))
    seconds = time.perf_counter() - started
    iterations = pd.DataFrame([{"model": "transit", "iteration": 0, "gap": np.nan, "step": 1.0, "objective": np.nan, "seconds": seconds}])
    warnings = dict(network.warnings)
    for name, count in demand.warnings.items():
        if name != "intrazonal_trips":
            warnings[name] = warnings.get(name, 0) + count
    for name, count in counts.items():
        warnings[name] = warnings.get(name, 0) + count
    of_mode = {
        "trips_assigned_per_h": float(rows["trips_per_h"][routed].sum()),
        "trips_inside_one_zone_per_h": intrazonal_trips,
        "trips_without_route_per_h": float(rows["trips_per_h"][~routed].sum() + lost["trips_per_h"].sum()),
        "boardings_per_h": float(lines["boardings"].sum()),
    }
    trips, minutes = rows["trips_per_h"].to_numpy(dtype=float)[routed], np.asarray(parts, dtype=float)[routed, :3].sum(axis=1)
    if trips.sum() > 0:  # the minutes ridden, waited and walked, over the trips assigned
        of_mode["mean_trip_time_min"] = float((trips * minutes).sum() / trips.sum())
    table = demand._table
    record = {
        "version": _core.version(),
        "model": "assign_transit",
        "mode": "transit",
        "settings": settings_used(run),
        "parameters": network.parameters,
        "classes": classes.to_dict(),
        "network": {"nodes": len(network._nodes), "links": len(network._links), "zones": len(network._zones)},
        "transit": {"lines": len(transit._lines), "stops": len(transit._stops)},
        "demand": {"rows": len(table), "trips_per_h": float(table["trips_per_h"].sum())},
        "warnings": warnings,
        "found": {"iterations": 1, "modes": {"transit": of_mode}},
        "seconds": time.perf_counter() - started,
    }
    result = Result(record, lines=lines, skims=lambda: transit_skims(network, transit, classes, by_class, run, known), iterations=iterations, routes=routes)
    result.network, result.transit = network, transit
    return result
