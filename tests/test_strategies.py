"""The strategies kernel: tests against closed forms and against a brute force written here that shares no code
with the kernel. (The validation test on the network of Spiess and Florian's paper is in
test_strategies_validation.py.)
"""

from itertools import combinations

import numpy as np
import pytest

from openmobinet import _core

NONE = float("inf")


def indices(values):
    return np.asarray(values).astype("<u4").tobytes()


def floats(values):
    return np.asarray(values).astype("<f8").tobytes()


class Lines:
    """A transit network as the kernel takes it. Stops are the nodes 0, 1, ...; each line has its own node at each
    of its stops. A stop is a waiting node: from it a boarding arc leads to each line's node there, with the line's
    frequency (1 / headway) and no cost. A riding arc leads from a line's node to its next, with the riding time. An
    alighting arc leads from a line's node back to its stop, free. The waiting constant of a stop is `wait`."""

    def __init__(self, n_stops, lines, wait=0.5):
        """`lines`: a list of (headway in minutes, the stops in order, the riding times between them)."""
        self.n_stops = n_stops
        self.arc_from, self.arc_to, self.cost, self.frequency, self.kind = [], [], [], [], []
        node = n_stops
        self.riding = {}  # (line, segment) -> arc
        for line, (headway, stops, times) in enumerate(lines):
            nodes = list(range(node, node + len(stops)))
            node += len(stops)
            for position, (stop, line_node) in enumerate(zip(stops, nodes)):
                if position < len(stops) - 1:
                    self._arc(stop, line_node, 0.0, 1.0 / headway, "board")
                    self.riding[(line, position)] = self._arc(line_node, nodes[position + 1], times[position], NONE, "ride")
                if position > 0:
                    self._arc(line_node, stop, 0.0, NONE, "alight")
        self.n_nodes = node
        self.wait = np.zeros(node)
        self.wait[:n_stops] = wait
        self.graph = _core.Graph(node, indices(self.arc_from), indices(self.arc_to), bytes([1] * node))

    def _arc(self, a, b, cost, frequency, kind):
        self.arc_from.append(a)
        self.arc_to.append(b)
        self.cost.append(cost)
        self.frequency.append(frequency)
        self.kind.append(kind)
        return len(self.cost) - 1

    def strategies(self, origins, destinations, flows, threads=1):
        volume, expected = _core.strategies(
            self.graph, floats(self.cost), floats(self.frequency), floats(self.wait),
            indices(origins), indices(destinations), floats(flows), threads,
        )  # fmt: skip
        return np.frombuffer(volume, "<f8"), np.frombuffer(expected, "<f8")

    def brute_force(self, destination):
        """The least expected cost from every node to `destination`, by trying at every waiting node every set of
        its boarding arcs, again and again until no cost changes (Bellman's equation, solved without any ordering
        of the arcs)."""
        out = {node: [] for node in range(self.n_nodes)}
        for arc, a in enumerate(self.arc_from):
            out[a].append(arc)
        u = np.full(self.n_nodes, NONE)
        u[destination] = 0.0
        for _ in range(10 * self.n_nodes):
            new = u.copy()
            for node in range(self.n_nodes):
                if node == destination or not out[node]:
                    continue
                onward = {arc: self.cost[arc] + u[self.arc_to[arc]] for arc in out[node]}
                if self.frequency[out[node][0]] == NONE:  # a plain node: the best arc
                    new[node] = min(onward.values())
                else:  # a waiting node: the best set of arcs
                    usable = [arc for arc in out[node] if onward[arc] < NONE]
                    sets = [chosen for size in range(1, len(usable) + 1) for chosen in combinations(usable, size)]
                    costs = [
                        (self.wait[node] + sum(self.frequency[arc] * onward[arc] for arc in chosen))
                        / sum(self.frequency[arc] for arc in chosen)
                        for chosen in sets
                    ]
                    new[node] = min(costs, default=NONE)
            if np.array_equal(new, u):
                break
            u = new
        return u


def random_lines(seed):
    """Four to six stops and three to five lines of two to four stops each, with headways of 4 to 30 min and riding
    times of 2 to 15 min."""
    rng = np.random.default_rng(seed)
    n_stops = int(rng.integers(4, 7))
    lines = []
    for _ in range(int(rng.integers(3, 6))):
        stops = [int(stop) for stop in rng.choice(n_stops, int(rng.integers(2, min(4, n_stops) + 1)), replace=False)]
        lines.append((float(rng.uniform(4.0, 30.0)), stops, [float(t) for t in rng.uniform(2.0, 15.0, len(stops) - 1)]))
    return Lines(n_stops, lines)


@pytest.mark.parametrize("seed", range(30))
def test_expected_costs_equal_a_brute_force_over_every_set_of_boarding_arcs(seed):
    net = random_lines(seed)
    for destination in range(net.n_stops):
        origins = [stop for stop in range(net.n_stops) if stop != destination]
        _, expected = net.strategies(origins, [destination] * len(origins), [1.0] * len(origins))
        assert expected == pytest.approx(net.brute_force(destination)[origins], rel=1e-9)


@pytest.mark.parametrize("seed", range(30))
def test_all_pairs_asked_in_one_call_cost_the_brute_force_of_each_destination(seed):
    net = random_lines(seed)
    pairs = [(o, d) for d in range(net.n_stops) for o in range(net.n_stops) if o != d]
    _, expected = net.strategies([o for o, _ in pairs], [d for _, d in pairs], [1.0] * len(pairs))
    by_hand = {d: net.brute_force(d) for d in range(net.n_stops)}
    assert expected == pytest.approx([by_hand[d][o] for o, d in pairs], rel=1e-9)


@pytest.mark.parametrize("seed", range(30))
def test_the_volumes_of_all_pairs_in_one_call_are_the_sum_of_each_destinations_own_call(seed):
    """Travellers to different destinations do not meet: the volumes add up."""
    net = random_lines(seed)
    pairs = [(o, d, 10.0 * (o + 1) + d) for d in range(net.n_stops) for o in range(net.n_stops) if o != d]
    together, _ = net.strategies([o for o, _, _ in pairs], [d for _, d, _ in pairs], [f for _, _, f in pairs])
    apart = np.zeros(len(net.cost))
    for destination in range(net.n_stops):
        mine = [(o, f) for o, d, f in pairs if d == destination]
        apart += net.strategies([o for o, _ in mine], [destination] * len(mine), [f for _, f in mine])[0]
    assert together == pytest.approx(apart, rel=1e-9, abs=1e-9)


def test_some_random_network_has_a_pair_without_a_way_and_some_a_stop_with_three_lines():
    """The brute force above meets both cases: a stop that cannot reach another, and a choice among three lines."""
    nets = [random_lines(seed) for seed in range(30)]
    assert any(np.isinf(net.brute_force(d)[: net.n_stops]).any() for net in nets for d in range(net.n_stops))
    assert any(sum(1 for a, kind in zip(net.arc_from, net.kind) if a == stop and kind == "board") >= 3 for net in nets for stop in range(net.n_stops))


@pytest.mark.parametrize("seed", range(30))
def test_volume_is_conserved_at_every_node(seed):
    """Every traveller with a way arrives: at each node other than the destination, what comes in plus what starts
    there goes out."""
    net = random_lines(seed)
    destination = 0
    origins = [stop for stop in range(1, net.n_stops)]
    flows = np.arange(1, len(origins) + 1) * 10.0
    volume, expected = net.strategies(origins, [destination] * len(origins), flows)
    balance = np.zeros(net.n_nodes)
    np.add.at(balance, net.arc_to, volume)
    np.subtract.at(balance, net.arc_from, volume)
    started = np.zeros(net.n_nodes)
    for origin, flow, cost in zip(origins, flows, expected):
        if np.isfinite(cost):
            started[origin] += flow
    arrived = started.sum()
    for node in range(net.n_nodes):
        assert balance[node] + started[node] == pytest.approx(arrived if node == destination else 0.0, abs=1e-9)


# Two lines between the same two stops: a fast one (10 min, every 20 min) and a slow one (every 10 min).
# Waiting for the fast one alone costs 0.5 * 20 + 10 = 20 min. A slow line of 16 min is worth taking in:
# (0.5 + 10 / 20 + 16 / 10) / (1 / 20 + 1 / 10) = 2.6 / 0.15 = 17.33 min, and the travellers split by frequency,
# one third and two thirds. A slow line of 25 min is not: 20 min, all on the fast line.
def common_lines(slow):
    return Lines(2, [(20.0, [0, 1], [10.0]), (10.0, [0, 1], [slow])])


def test_two_common_lines_cost_the_closed_form_when_both_are_attractive():
    _, expected = common_lines(16.0).strategies([0], [1], [60.0])
    assert expected[0] == pytest.approx(2.6 / 0.15, rel=1e-12)


def test_two_common_lines_share_the_travellers_by_their_frequencies():
    net = common_lines(16.0)
    volume, _ = net.strategies([0], [1], [60.0])
    assert [volume[net.riding[(0, 0)]], volume[net.riding[(1, 0)]]] == pytest.approx([20.0, 40.0], rel=1e-12)


def test_a_line_slower_than_waiting_for_the_other_is_not_attractive():
    _, expected = common_lines(25.0).strategies([0], [1], [60.0])
    assert expected[0] == pytest.approx(20.0, rel=1e-12)


def test_a_line_that_is_not_attractive_carries_nobody():
    net = common_lines(25.0)
    volume, _ = net.strategies([0], [1], [60.0])
    assert [volume[net.riding[(0, 0)]], volume[net.riding[(1, 0)]]] == [60.0, 0.0]


def test_a_line_that_costs_exactly_what_waiting_for_the_other_costs_is_not_taken_in():
    # Stop 0, destination 1, and two lines every 10 min that both ride 10 min; boarding the second costs 5 (a
    # fare). The first alone costs 0.5 * 10 + 10 = 15. The second's 5 + 10 = 15 is not below that, so nobody
    # boards it. (The second line's node is final at 10, before the stop's cost of 15 is: its arc is tried.)
    graph = _core.Graph(4, indices([0, 2, 0, 3]), indices([2, 1, 3, 1]), bytes([1] * 4))
    volume, _ = _core.strategies(
        graph, floats([0.0, 10.0, 5.0, 10.0]), floats([0.1, NONE, 0.1, NONE]), floats([0.5, 0.0, 0.0, 0.0]),
        indices([0]), indices([1]), floats([60.0]), 1,
    )  # fmt: skip
    assert np.frombuffer(volume, "<f8").tolist() == [60.0, 60.0, 0.0, 0.0]


def test_the_wait_is_the_waiting_constant_over_the_frequency():
    # One line every 12 min, 7 min of riding: with a waiting constant of 0.5 the wait is 6 min, with 1.0 it is 12.
    for constant, minutes in ((0.5, 13.0), (1.0, 19.0)):
        _, expected = Lines(2, [(12.0, [0, 1], [7.0])], wait=constant).strategies([0], [1], [1.0])
        assert expected[0] == pytest.approx(minutes, rel=1e-12)


def test_a_pair_from_a_stop_to_itself_costs_nothing():
    _, expected = common_lines(16.0).strategies([0], [0], [5.0])
    assert expected[0] == 0.0


@pytest.mark.parametrize("threads", [2, 8])
def test_the_bytes_are_identical_at_any_number_of_threads(threads):
    net = random_lines(3)
    pairs = [(o, d) for o in range(net.n_nodes) for d in range(net.n_nodes) if o != d]  # every node a destination
    origins, destinations = [o for o, _ in pairs], [d for _, d in pairs]
    flows = np.arange(len(pairs)) / 7.0 + 0.3

    def call(t):
        return _core.strategies(
            net.graph, floats(net.cost), floats(net.frequency), floats(net.wait),
            indices(origins), indices(destinations), floats(flows), t,
        )  # fmt: skip

    assert net.n_nodes > 8 and call(threads) == call(1)


def one_line():
    return Lines(2, [(12.0, [0, 1], [7.0])])


REFUSED = {
    "a negative cost": lambda n: _core.strategies(n.graph, floats([0.0, -7.0, 0.0]), floats(n.frequency), floats(n.wait), indices([0]), indices([1]), floats([1.0]), 1),
    "a frequency of zero": lambda n: _core.strategies(n.graph, floats(n.cost), floats([0.0, NONE, NONE]), floats(n.wait), indices([0]), indices([1]), floats([1.0]), 1),
    "a negative wait": lambda n: _core.strategies(n.graph, floats(n.cost), floats(n.frequency), floats([-0.5, 0.0, 0.0, 0.0]), indices([0]), indices([1]), floats([1.0]), 1),
    "one wait too few": lambda n: _core.strategies(n.graph, floats(n.cost), floats(n.frequency), floats([0.5, 0.0, 0.0]), indices([0]), indices([1]), floats([1.0]), 1),
    "one cost too few": lambda n: _core.strategies(n.graph, floats(n.cost[:-1]), floats(n.frequency), floats(n.wait), indices([0]), indices([1]), floats([1.0]), 1),
    # Node 4 is the first node that does not exist (the network has nodes 0 to 3).
    "an origin that does not exist": lambda n: _core.strategies(n.graph, floats(n.cost), floats(n.frequency), floats(n.wait), indices([4]), indices([1]), floats([1.0]), 1),
    "a destination that does not exist": lambda n: _core.strategies(n.graph, floats(n.cost), floats(n.frequency), floats(n.wait), indices([0]), indices([4]), floats([1.0]), 1),
    "a negative flow": lambda n: _core.strategies(n.graph, floats(n.cost), floats(n.frequency), floats(n.wait), indices([0]), indices([1]), floats([-1.0]), 1),
    "two flows for one pair": lambda n: _core.strategies(n.graph, floats(n.cost), floats(n.frequency), floats(n.wait), indices([0]), indices([1]), floats([1.0, 2.0]), 1),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_wrong_input_to_the_strategies_kernel_raises_a_value_error(case):
    with pytest.raises(ValueError):
        REFUSED[case](one_line())


def test_a_node_with_arcs_with_and_without_a_frequency_is_refused():
    # Stop 0 of the two common lines has two boarding arcs; one of them is given no frequency.
    net = common_lines(16.0)
    boarding = [arc for arc, (a, kind) in enumerate(zip(net.arc_from, net.kind)) if a == 0 and kind == "board"]
    frequency = list(net.frequency)
    frequency[boarding[0]] = NONE
    with pytest.raises(ValueError, match="node 0"):
        _core.strategies(net.graph, floats(net.cost), floats(frequency), floats(net.wait), indices([0]), indices([1]), floats([1.0]), 1)
