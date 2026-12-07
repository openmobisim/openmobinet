"""The tree kernel against networkx on random graphs: least costs, backward costs, loaded flows, routes, sums along
routes. Every expected value is networkx's, on a graph that the test itself prunes for the two rules of the kernel:
an arc of infinite cost does not exist, and no route passes through a node whose `through` is false.
"""

import multiprocessing

import networkx as nx
import numpy as np
import pytest

from openmobinet import _core

SEEDS = range(20)
INF = float("inf")


def indices(values):
    return np.asarray(values).astype("<u4").tobytes()


def floats(values):
    return np.asarray(values).astype("<f8").tobytes()


class Random:
    """A seeded random directed graph of 30 to 200 nodes with zones, closed nodes, barred arcs and demand.

    No two arcs join the same pair of nodes in the same direction, so that a networkx `DiGraph` holds the same graph.
    Costs are drawn from a continuous range: each test that needs a unique cheapest route checks with networkx
    that it is unique (`unique_routes`), it does not assume it.
    """

    def __init__(self, seed, n=None, n_zones=12, share_of_pairs=0.6):
        rng = np.random.default_rng(seed)
        self.n = int(rng.integers(30, 201)) if n is None else n
        n_arcs = 4 * self.n
        pairs = set()
        while len(pairs) < n_arcs:
            a, b = (int(v) for v in rng.integers(0, self.n, 2))
            if a != b:
                pairs.add((a, b))
        pairs = sorted(pairs)
        order = rng.permutation(n_arcs)
        self.arc_from = np.array([pairs[i][0] for i in order])
        self.arc_to = np.array([pairs[i][1] for i in order])
        self.cost = rng.uniform(1.0, 10.0, n_arcs)
        self.cost[rng.random(n_arcs) < 0.05] = INF  # barred arcs
        self.extra = rng.uniform(0.0, 100.0, n_arcs)
        self.through = rng.random(self.n) >= 0.15
        # Zones: `n_zones` nodes, half of them closed to through routes when the graph has enough closed nodes.
        closed = np.flatnonzero(~self.through)
        open_ = np.flatnonzero(self.through)
        some_closed = rng.choice(closed, min(n_zones // 2, len(closed)), replace=False)
        some_open = rng.choice(open_, n_zones - len(some_closed), replace=False)
        self.zones = np.sort(np.concatenate([some_closed, some_open]))
        od = [(int(o), int(d)) for o in self.zones for d in self.zones if o != d and rng.random() < share_of_pairs]
        self.od_origin = np.array([o for o, _ in od])
        self.od_destination = np.array([d for _, d in od])
        self.od_flow = rng.uniform(1.0, 500.0, len(od))
        shuffled = rng.permutation(len(od))  # rows in no order: a result per row is then not one per origin in turn
        self.od_origin, self.od_destination, self.od_flow = self.od_origin[shuffled], self.od_destination[shuffled], self.od_flow[shuffled]
        self.graph = _core.Graph(self.n, indices(self.arc_from), indices(self.arc_to), self.through.astype("u1").tobytes())
        self.arc_of = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(self.arc_from, self.arc_to))}

    def pruned(self, root, backward=False):
        """The networkx graph in which every route from `root` (or, backward, to `root`) obeys the kernel's rules:
        without the arcs of infinite cost, and without the arcs that leave a closed node other than `root` (backward:
        that enter one), so that a closed node can end a route (backward: start one) and never continue it.
        """
        g = nx.DiGraph()
        g.add_nodes_from(range(self.n))
        for a, b, c in zip(self.arc_from, self.arc_to, self.cost):
            a, b = int(a), int(b)
            if c == INF:
                continue
            blocked = b if backward else a
            if blocked != root and not self.through[blocked]:
                continue
            g.add_edge(a, b, weight=float(c))
        return g

    def networkx_routes(self):
        """For each demand row the networkx least cost and its route as a list of nodes (None without a route)."""
        out = []
        for origin in np.unique(self.od_origin):
            cost, route = nx.single_source_dijkstra(self.pruned(int(origin)), int(origin))
            for row in np.flatnonzero(self.od_origin == origin):
                d = int(self.od_destination[row])
                out.append((int(row), cost.get(d, INF), route.get(d)))
        return sorted(out)

    def unique_routes(self):
        """True when networkx finds exactly one cheapest route for every demand row that has a route."""
        for origin in np.unique(self.od_origin):
            g = self.pruned(int(origin))
            for row in np.flatnonzero(self.od_origin == origin):
                d = int(self.od_destination[row])
                if nx.has_path(g, int(origin), d) and len(list(nx.all_shortest_paths(g, int(origin), d, "weight"))) != 1:
                    return False
        return True

    def load(self, threads=1):
        flow, least = _core.load(
            self.graph, floats(self.cost), indices(self.od_origin), indices(self.od_destination), floats(self.od_flow), threads
        )
        return np.frombuffer(flow, "<f8"), np.frombuffer(least, "<f8")


@pytest.mark.parametrize("seed", SEEDS)
def test_least_costs_from_each_zone_equal_networkx(seed):
    r = Random(seed)
    matrix, _ = _core.costs(r.graph, floats(r.cost), indices(r.zones), indices(r.zones), [], 1)
    matrix = np.frombuffer(matrix, "<f8").reshape(len(r.zones), len(r.zones))
    for i, origin in enumerate(r.zones):
        expected = nx.single_source_dijkstra_path_length(r.pruned(int(origin)), int(origin))
        for j, destination in enumerate(r.zones):
            assert matrix[i, j] == pytest.approx(expected.get(int(destination), INF), rel=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_least_costs_to_each_zone_equal_networkx_on_the_reversed_graph(seed):
    r = Random(seed)
    matrix = np.frombuffer(_core.to_destination(r.graph, floats(r.cost), indices(r.zones), 1), "<f8")
    matrix = matrix.reshape(len(r.zones), r.n)
    for i, destination in enumerate(r.zones):
        reversed_graph = r.pruned(int(destination), backward=True).reverse()
        expected = nx.single_source_dijkstra_path_length(reversed_graph, int(destination))
        for node in range(r.n):
            assert matrix[i, node] == pytest.approx(expected.get(node, INF), rel=1e-9)


def networkx_flows(r):
    """The flow on every arc when each demand row travels on networkx's route."""
    expected = np.zeros(len(r.cost))
    for row, _, route in r.networkx_routes():
        if route is not None:
            for a, b in zip(route[:-1], route[1:]):
                expected[r.arc_of[(a, b)]] += r.od_flow[row]
    return expected


@pytest.mark.parametrize("seed", SEEDS)
def test_loaded_flows_equal_the_flows_on_networkx_routes(seed):
    r = Random(seed)
    assert r.unique_routes()  # so that networkx's route is the only cheapest route
    flow, _ = r.load()
    assert flow == pytest.approx(networkx_flows(r), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_least_cost_of_each_row_equals_networkx(seed):
    r = Random(seed)
    _, least = r.load()
    expected = np.array([cost for _, cost, _ in r.networkx_routes()])
    assert least == pytest.approx(expected, rel=1e-9)


def test_loaded_flows_equal_networkx_with_more_origins_than_are_held_at_once():
    """300 origins: more than the 256 whose flows are held at once, so the loading runs in two rounds."""
    r = Random(100, n=400, n_zones=300, share_of_pairs=0.01)
    assert len(np.unique(r.od_origin)) > 256 and r.unique_routes()
    flow, _ = r.load()
    assert flow == pytest.approx(networkx_flows(r), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_flow_is_conserved_at_every_node(seed):
    """At every node: flow in + demand produced = flow out + demand attracted, over the rows that have a route
    (which rows have one is networkx's answer, not the kernel's)."""
    r = Random(seed)
    flow, _ = r.load()
    balance = np.zeros(r.n)
    np.add.at(balance, r.arc_to, flow)
    np.subtract.at(balance, r.arc_from, flow)
    for row, _, route in r.networkx_routes():
        if route is not None:
            balance[r.od_origin[row]] += r.od_flow[row]
            balance[r.od_destination[row]] -= r.od_flow[row]
    assert balance == pytest.approx(np.zeros(r.n), abs=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_no_flow_passes_through_a_closed_node(seed):
    """At a node closed to through routes, the flow in is the demand attracted and the flow out the demand produced:
    nothing continues through it. Which rows have a route is networkx's answer."""
    r = Random(seed)
    flow, _ = r.load()
    flow_in, flow_out, produced, attracted = (np.zeros(r.n) for _ in range(4))
    np.add.at(flow_in, r.arc_to, flow)
    np.add.at(flow_out, r.arc_from, flow)
    for row, _, route in r.networkx_routes():
        if route is not None:
            produced[r.od_origin[row]] += r.od_flow[row]
            attracted[r.od_destination[row]] += r.od_flow[row]
    closed = ~r.through
    assert closed.any()
    assert flow_in[closed] == pytest.approx(attracted[closed], abs=1e-6)
    assert flow_out[closed] == pytest.approx(produced[closed], abs=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_route_of_each_pair_is_the_networkx_route(seed):
    r = Random(seed)
    assert r.unique_routes()
    lengths, arcs = _core.paths(r.graph, floats(r.cost), indices(r.od_origin), indices(r.od_destination), 1)
    lengths, arcs = np.frombuffer(lengths, "<u4"), np.frombuffer(arcs, "<u4")
    ends = np.cumsum(lengths)
    for row, _, route in r.networkx_routes():
        expected = [] if route is None else [r.arc_of[(a, b)] for a, b in zip(route[:-1], route[1:])]
        assert list(arcs[ends[row] - lengths[row] : ends[row]]) == expected


@pytest.mark.parametrize("seed", SEEDS)
def test_an_extra_is_summed_along_the_networkx_route(seed):
    r = Random(seed)
    assert r.unique_routes()
    _, extras = _core.costs(r.graph, floats(r.cost), indices(r.zones), indices(r.zones), [floats(r.extra)], 1)
    matrix = np.frombuffer(extras[0], "<f8").reshape(len(r.zones), len(r.zones))
    zone = {int(node): i for i, node in enumerate(r.zones)}
    for row, _, route in r.networkx_routes():
        got = matrix[zone[int(r.od_origin[row])], zone[int(r.od_destination[row])]]
        if route is None:
            assert np.isnan(got)
        else:
            expected = sum(r.extra[r.arc_of[(a, b)]] for a, b in zip(route[:-1], route[1:]))
            assert got == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_row_costs_infinity_exactly_when_networkx_finds_no_route(seed):
    """That such a row loads nothing is part of the flow test above, whose expected flows leave it out."""
    r = Random(seed)
    _, least = r.load()
    routed = np.array([route is not None for _, _, route in r.networkx_routes()])
    assert (np.isfinite(least) == routed).all()


def test_some_random_graph_has_a_row_without_a_route():
    """The random graphs do hold unreachable pairs, so the tests above meet that case."""
    assert any(any(route is None for _, _, route in Random(seed).networkx_routes()) for seed in SEEDS)


MANY = Random(200, n=150, n_zones=40)  # 40 origins: five blocks of 8, so the order of the block sums matters
KERNELS = {
    "load": lambda r, t: _core.load(r.graph, floats(r.cost), indices(r.od_origin), indices(r.od_destination), floats(r.od_flow), t),
    "costs": lambda r, t: _core.costs(r.graph, floats(r.cost), indices(r.zones), indices(r.zones), [floats(r.extra)], t),
    "paths": lambda r, t: _core.paths(r.graph, floats(r.cost), indices(r.od_origin), indices(r.od_destination), t),
    "to_destination": lambda r, t: _core.to_destination(r.graph, floats(r.cost), indices(r.zones), t),
}


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("threads", [2, 8])
def test_a_kernels_bytes_are_identical_at_any_number_of_threads(kernel, threads):
    assert KERNELS[kernel](MANY, threads) == KERNELS[kernel](MANY, 1)


def test_more_threads_than_can_be_started_give_the_same_bytes():
    """A number of threads far above the machine's cores is brought down to one per core."""
    assert KERNELS["load"](MANY, 1_000_000) == KERNELS["load"](MANY, 1)


def child_costs(queue):
    queue.put(len(KERNELS["costs"](MANY, 2)[0]))


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="this system cannot fork a process")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_process_forked_after_a_parallel_call_can_call_a_kernel():
    """A forked child has the parent's memory but not its threads: its call must start its own."""
    KERNELS["costs"](MANY, 2)  # the parent starts its threads
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    child = context.Process(target=child_costs, args=(queue,))
    child.start()
    child.join(60)
    alive = child.is_alive()
    if alive:
        child.kill()
    assert not alive
    assert queue.get(timeout=5) == 40 * 40 * 8  # the bytes of a 40 by 40 matrix of 64-bit values


LINE = dict(n=3, arc_from=[0, 1], arc_to=[1, 2], cost=[1.0, 1.0])  # 0 -> 1 -> 2


def line():
    return _core.Graph(3, indices(LINE["arc_from"]), indices(LINE["arc_to"]), bytes([1, 1, 1]))


COST = floats(LINE["cost"])
REFUSED = {
    "three bytes are not an index": (lambda: _core.Graph(3, b"\x00\x00\x00", indices([1]), bytes([1, 1, 1])), "32-bit"),
    "an arc to node 3 of 3": (lambda: _core.Graph(3, indices([0]), indices([3]), bytes([1, 1, 1])), "arc_to"),
    "two marks for three nodes": (lambda: _core.Graph(3, indices([0]), indices([1]), bytes([1, 1])), "through"),
    "one cost for two arcs": (lambda: _core.load(line(), floats([1.0]), indices([0]), indices([2]), floats([1.0]), 1), "cost"),
    "a cut value": (lambda: _core.load(line(), COST[:-1], indices([0]), indices([2]), floats([1.0]), 1), "64-bit"),
    "a negative cost": (lambda: _core.load(line(), floats([1.0, -1.0]), indices([0]), indices([2]), floats([1.0]), 1), "cost"),
    "a cost that is not a number": (lambda: _core.paths(line(), floats([1.0, np.nan]), indices([0]), indices([2]), 1), "cost"),
    "load from node 9": (lambda: _core.load(line(), COST, indices([9]), indices([2]), floats([1.0]), 1), "od_origin"),
    "load to node 9": (lambda: _core.load(line(), COST, indices([0]), indices([9]), floats([1.0]), 1), "od_destination"),
    "two flows for one pair": (lambda: _core.load(line(), COST, indices([0]), indices([2]), floats([1.0, 2.0]), 1), "od_flow"),
    "a negative flow": (lambda: _core.load(line(), COST, indices([0]), indices([2]), floats([-1.0]), 1), "od_flow"),
    "a flow that is not a number": (lambda: _core.load(line(), COST, indices([0]), indices([2]), floats([np.nan]), 1), "od_flow"),
    "costs from node 9": (lambda: _core.costs(line(), COST, indices([9]), indices([2]), [], 1), "origins"),
    "costs to node 9": (lambda: _core.costs(line(), COST, indices([0]), indices([9]), [], 1), "destinations"),
    "one extra value for two arcs": (lambda: _core.costs(line(), COST, indices([0]), indices([2]), [floats([1.0])], 1), "extra"),
    "a route from node 9": (lambda: _core.paths(line(), COST, indices([9]), indices([2]), 1), "od_origin"),
    "a route to node 9": (lambda: _core.paths(line(), COST, indices([0]), indices([9]), 1), "od_destination"),
    "two origins for one destination": (lambda: _core.paths(line(), COST, indices([0, 1]), indices([2]), 1), "od_origin"),
    "backward costs to node 9": (lambda: _core.to_destination(line(), COST, indices([9]), 1), "destinations"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_wrong_input_raises_a_value_error_that_names_it(case):
    call, named = REFUSED[case]
    with pytest.raises(ValueError, match=named):
        call()
