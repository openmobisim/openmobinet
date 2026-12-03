"""The k cheapest loopless routes against networkx's `shortest_simple_paths` on random graphs.

The graphs are those of the tree kernel's tests: 30 to 200 nodes, some closed to through routes, some arcs barred.
networkx knows neither rule, so the test asks it for the simple paths of a pruned graph: without the barred arcs,
and with every closed node other than the pair's origin and destination taken out.
"""

from itertools import islice

import networkx as nx
import numpy as np
import pytest

from openmobinet import _core
from test_trees import INF, SEEDS, Random, floats, indices


def kernel_routes(r, pairs, k, threads=1):
    """For each pair (origin, destination) the kernel's routes as (cost, list of arcs), cheapest first."""
    origins, destinations = [o for o, _ in pairs], [d for _, d in pairs]
    per_pair, cost, per_route, arcs = _core.shortest_routes(r.graph, floats(r.cost), indices(origins), indices(destinations), k, threads)
    per_pair, per_route = np.frombuffer(per_pair, "<u4"), np.frombuffer(per_route, "<u4")
    cost, arcs = np.frombuffer(cost, "<f8"), np.frombuffer(arcs, "<u4")
    routes, route, at = [], 0, 0
    for count in per_pair:
        routes.append([])
        for _ in range(count):
            routes[-1].append((float(cost[route]), [int(a) for a in arcs[at : at + per_route[route]]]))
            at += per_route[route]
            route += 1
    return routes


def networkx_costs(r, origin, destination, k):
    """The costs of networkx's k cheapest simple paths between two nodes of the pruned graph."""
    g = nx.DiGraph()
    g.add_nodes_from(range(r.n))
    for a, b, c in zip(r.arc_from, r.arc_to, r.cost):
        a, b = int(a), int(b)
        ends_open = all(r.through[node] or node in (origin, destination) for node in (a, b))
        if c != INF and ends_open:
            g.add_edge(a, b, weight=float(c))
    try:
        paths = list(islice(nx.shortest_simple_paths(g, origin, destination, weight="weight"), k))
    except nx.NetworkXNoPath:
        return []
    return [nx.path_weight(g, path, "weight") for path in paths]


def some_pairs(r, count=12):
    return [(int(o), int(d)) for o, d in zip(r.od_origin[:count], r.od_destination[:count])]


@pytest.mark.parametrize("k", [1, 3, 6])
@pytest.mark.parametrize("seed", SEEDS)
def test_the_k_cheapest_routes_cost_what_networkx_simple_paths_cost(seed, k):
    r = Random(seed)
    pairs = some_pairs(r)
    for (origin, destination), routes in zip(pairs, kernel_routes(r, pairs, k)):
        assert [cost for cost, _ in routes] == pytest.approx(networkx_costs(r, origin, destination, k), rel=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_route_is_a_chain_of_arcs_from_its_origin_to_its_destination(seed):
    r = Random(seed)
    pairs = some_pairs(r)
    for (origin, destination), routes in zip(pairs, kernel_routes(r, pairs, 6)):
        for _, arcs in routes:
            nodes = [int(r.arc_from[arcs[0]])] + [int(r.arc_to[arc]) for arc in arcs]
            assert nodes[0] == origin and nodes[-1] == destination
            assert all(r.arc_to[a] == r.arc_from[b] for a, b in zip(arcs[:-1], arcs[1:]))


@pytest.mark.parametrize("seed", SEEDS)
def test_no_route_repeats_a_node(seed):
    r = Random(seed)
    pairs = some_pairs(r)
    for routes in kernel_routes(r, pairs, 6):
        for _, arcs in routes:
            nodes = [int(r.arc_from[arcs[0]])] + [int(r.arc_to[arc]) for arc in arcs]
            assert len(set(nodes)) == len(nodes)


@pytest.mark.parametrize("seed", SEEDS)
def test_no_route_passes_through_a_closed_node_or_uses_a_barred_arc(seed):
    r = Random(seed)
    pairs = some_pairs(r)
    for routes in kernel_routes(r, pairs, 6):
        for _, arcs in routes:
            assert all(r.cost[arc] != INF for arc in arcs)
            assert all(r.through[r.arc_to[arc]] for arc in arcs[:-1])  # every node between the two ends is open


@pytest.mark.parametrize("seed", SEEDS)
def test_a_routes_cost_is_the_sum_of_its_arcs_costs(seed):
    r = Random(seed)
    pairs = some_pairs(r)
    for routes in kernel_routes(r, pairs, 6):
        for cost, arcs in routes:
            assert cost == pytest.approx(sum(r.cost[arc] for arc in arcs), rel=1e-12)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_routes_of_a_pair_are_all_different(seed):
    r = Random(seed)
    pairs = some_pairs(r)
    for routes in kernel_routes(r, pairs, 6):
        assert len({tuple(arcs) for _, arcs in routes}) == len(routes)


@pytest.mark.parametrize("threads", [2, 8])
def test_the_routes_bytes_are_identical_at_any_number_of_threads(threads):
    r = Random(200, n=150, n_zones=40)  # 40 destinations: five blocks of 8
    call = lambda t: _core.shortest_routes(r.graph, floats(r.cost), indices(r.od_origin), indices(r.od_destination), 4, t)
    assert call(threads) == call(1)


REFUSED = {
    "a cost that is negative": lambda g: _core.shortest_routes(g, floats([1.0, -1.0]), indices([0]), indices([2]), 3, 1),
    "a route from node 9": lambda g: _core.shortest_routes(g, floats([1.0, 1.0]), indices([9]), indices([2]), 3, 1),
    "a route to node 9": lambda g: _core.shortest_routes(g, floats([1.0, 1.0]), indices([0]), indices([9]), 3, 1),
    "two origins for one destination": lambda g: _core.shortest_routes(g, floats([1.0, 1.0]), indices([0, 1]), indices([2]), 3, 1),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_wrong_input_to_the_routes_kernel_raises_a_value_error(case):
    graph = _core.Graph(3, indices([0, 1]), indices([1, 2]), bytes([1, 1, 1]))  # 0 -> 1 -> 2
    with pytest.raises(ValueError):
        REFUSED[case](graph)
