"""Arrays for the kernels: for one mode, the network's nodes as indices, the mode's links as arcs, and each zone's
node.

Nodes take the indices 0, 1, ... in the order of the nodes table (a centroid is a row of it). An arc is a row of
the links table that serves the mode, in table order. A zone is the index of its node. A connector is a link like
any other. Arrays cross to the compiled kernels as bytes: 32-bit indices and 64-bit values.
"""

import numpy as np
import pandas as pd

from openmobinet import _core
from openmobinet.network import MODES


def _indices(values):
    return np.ascontiguousarray(values, dtype="<u4").tobytes()


def _values(values):
    return np.ascontiguousarray(values, dtype="<f8").tobytes()


def thread_count(threads):
    """`threads` as the kernels take it: a whole number, 0 for one thread per core. Anything else is refused."""
    if isinstance(threads, bool) or not isinstance(threads, (int, np.integer)) or threads < 0:
        raise ValueError(f"settings: threads is {threads!r}; it is a whole number, 0 for one per core")
    return int(threads)


class ModeGraph:
    """One mode's graph, built once per network and mode and searched many times.

    `link_rows` gives for each arc its row in the links table; `zone_node` gives for each zone id the index of its
    node (only zones whose node exists). Every method takes values per link in table order (a cost of infinity or a
    missing cost: the link does not exist for that call) and node indices, and returns values per link.
    """

    def __init__(self, network, mode):
        nodes, links, zones = network._nodes, network._links, network._zones
        self.mode = mode
        self.n_links = len(links)
        self.n_nodes = len(nodes)
        self.link_rows = np.flatnonzero(network._serves(mode))
        self.link_ids = links["link_id"].to_numpy()[self.link_rows]
        index = pd.Series(np.arange(len(nodes)), index=nodes["node_id"].to_numpy())
        arcs = links.iloc[self.link_rows]
        self._core = _core.Graph(
            self.n_nodes,
            _indices(index.reindex(arcs["upstream"]).to_numpy()),
            _indices(index.reindex(arcs["downstream"]).to_numpy()),
            nodes["through"].to_numpy(dtype="u1").tobytes(),
        )
        placed = zones[zones["node_id"].isin(index.index)]
        self.zone_node = dict(zip(placed["zone_id"], index.reindex(placed["node_id"]).to_numpy().astype(int)))

    def _cost(self, link_cost):
        cost = np.asarray(link_cost, dtype=float)[self.link_rows]
        negative = np.flatnonzero(cost < 0)
        if len(negative) > 0:
            link = self.link_ids[negative[0]]
            raise ValueError(f"costs: the {self.mode} cost of link '{link}' is {cost[negative[0]]:g}; a cost is zero or more")
        return _values(np.where(np.isnan(cost), np.inf, cost))

    def _per_link(self, arc_values, fill=0.0):
        values = np.full(self.n_links, fill)
        values[self.link_rows] = arc_values
        return values

    def pairs(self, origins, destinations, flows):
        """A list of pairs made ready for `load_arcs`, so that a loop that loads them many times converts them
        once: the node index of each pair's origin and destination, and its flow."""
        return _indices(origins), _indices(destinations), _values(flows)

    def load_arcs(self, arc_cost, pairs, threads=0):
        """As `load`, on the mode's own links only: `arc_cost` holds one cost per link of the mode, in the order
        of `link_rows`, and the flows come back in that order. For loops that load many times."""
        cost = np.asarray(arc_cost, dtype=float)
        if (cost < 0).any():
            link = self.link_ids[np.flatnonzero(cost < 0)[0]]
            raise ValueError(f"costs: the {self.mode} cost of link '{link}' is negative; a cost is zero or more")
        flow, least = _core.load(self._core, _values(cost), *pairs, thread_count(threads))
        return np.frombuffer(flow, "<f8"), np.frombuffer(least, "<f8")

    def paths_arcs(self, arc_cost, origins, destinations, threads=0):
        """As `paths`, on the mode's own links only, as `load_arcs` takes them: each pair's least-cost route (the
        route `load_arcs` loads at the same costs: one tree per origin), as the number of its links and all the
        routes' links laid end to end, each the place of its link in `link_rows`."""
        lengths, arcs = _core.paths(self._core, _values(np.asarray(arc_cost, dtype=float)), _indices(origins), _indices(destinations), thread_count(threads))
        return np.frombuffer(lengths, "<u4").astype(np.int64), np.frombuffer(arcs, "<u4").astype(np.int64)

    def per_link(self, arc_values, fill=0.0):
        """Values per link of the mode as values per link of the links table, `fill` on the other links."""
        return self._per_link(arc_values, fill)

    def load(self, link_cost, origins, destinations, flows, threads=0):
        """Each pair's flow on its least-cost route: the flow on every link, and each pair's least cost (infinite
        when it has no route; then nothing is loaded)."""
        flow, least = _core.load(
            self._core, self._cost(link_cost), _indices(origins), _indices(destinations), _values(flows), thread_count(threads)
        )
        return self._per_link(np.frombuffer(flow, "<f8")), np.frombuffer(least, "<f8")

    def costs(self, link_cost, origins, destinations, extras=(), threads=0):
        """The least cost from each origin to each destination as a matrix, and for each array of `extras` (one
        value per link) the matrix of its sums along those least-cost routes (NaN where there is no route)."""
        extras = [_values(np.asarray(extra, dtype=float)[self.link_rows]) for extra in extras]
        matrix, sums = _core.costs(
            self._core, self._cost(link_cost), _indices(origins), _indices(destinations), extras, thread_count(threads)
        )
        shape = (len(origins), len(destinations))
        return np.frombuffer(matrix, "<f8").reshape(shape), [np.frombuffer(one, "<f8").reshape(shape) for one in sums]

    def paths(self, link_cost, origins, destinations, threads=0):
        """Each pair's least-cost route as the rows of its links in the links table, from origin to destination
        (empty when the pair has no route, or is a node to itself)."""
        lengths, arcs = _core.paths(
            self._core, self._cost(link_cost), _indices(origins), _indices(destinations), thread_count(threads)
        )
        lengths = np.frombuffer(lengths, "<u4").astype(int)
        rows = self.link_rows[np.frombuffer(arcs, "<u4")]
        return np.split(rows, np.cumsum(lengths)[:-1]) if len(lengths) else []

    def to_destination(self, link_cost, destinations, threads=0):
        """The least cost from every node to each destination, as a matrix destinations by nodes."""
        matrix = _core.to_destination(self._core, self._cost(link_cost), _indices(destinations), thread_count(threads))
        return np.frombuffer(matrix, "<f8").reshape(len(destinations), self.n_nodes)


def mode_graph(network, mode):
    """The graph of `mode` on `network`, made at the first call and kept with the network (a changed network is a
    new network, with its own graphs)."""
    if mode not in MODES:
        raise ValueError(f"mode '{mode}' is not one of {', '.join(MODES)}")
    kept = network.__dict__.setdefault("_graphs", {})
    if mode not in kept:
        kept[mode] = ModeGraph(network, mode)
    return kept[mode]


def stopped_by(gap, iteration, seconds, run):
    """What ends the loop of an equilibrium, the first of three that holds: its gap is reached (`"gap"`), its
    iterations are used up (`"max_iterations"`), or its time is (`"max_seconds"`). None while the loop goes on.
    A run ended by its time depends on the machine it ran on."""
    if gap <= run["gap"]:
        return "gap"
    if iteration >= run["max_iterations"]:
        return "max_iterations"
    if seconds >= run["max_seconds"]:
        return "max_seconds"
    return None
