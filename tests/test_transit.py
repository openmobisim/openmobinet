"""Transit through the public interface: the parts of a journey's cost, each with its own coefficient, worked out by
hand on small networks. (The validation test on the network of Spiess and Florian's paper is in
test_transit_validation.py.)
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn

DEMAND_COLUMNS = ["origin", "destination", "class_id", "modes", "trips_per_h"]
#: A class whose every part of a transit journey has its own price, so that a part given the wrong price shows.
PRICED = {
    "transit_access_min": 2.0,
    "transit_egress_min": 3.0,
    "transit_first_wait_min": 1.5,
    "transit_transfer_wait_min": 2.5,
    "transit_transfer_walk_min": 4.0,
    "transit_in_vehicle_min": 1.0,
    "transit_transfers": 7.0,
    "money_eur": 0.6,
}


def network_of(points, walks, zones, closed=()):
    """Nodes at `points` (name: metres east), walk links `walks` (from, to, both ways when the third value is true),
    and `zones` (zone: node). Walking takes 12.5 min per kilometre (4.8 km/h)."""
    nodes = pd.DataFrame({"node_id": list(points), "x_m": [float(x) for x in points.values()], "y_m": 0.0})
    nodes["through"] = ~nodes["node_id"].isin(closed)
    links = []
    for a, b, both in walks:
        for up, down in ((a, b), (b, a)) if both else ((a, b),):
            links.append({"link_id": f"{up}-{down}", "upstream": up, "downstream": down, "modes": "walk"})
    return omn.Network.from_tables(nodes, pd.DataFrame(links), pd.DataFrame({"zone_id": list(zones), "node_id": list(zones.values())}))


def transit_of(network, stops, lines):
    """`stops` (stop: metres east) and `lines` (line: (headway in minutes, fare in euros, the stops in order, the
    riding minutes between them))."""
    stop_table = pd.DataFrame({"stop_id": list(stops), "x_m": [float(x) for x in stops.values()], "y_m": 0.0})
    line_table = pd.DataFrame({"line_id": list(lines), "headway_min": [v[0] for v in lines.values()], "fare_eur": [v[1] for v in lines.values()]})
    calls = [
        {"line_id": line, "sequence": i, "stop_id": stop, "time_to_next_min": times[i] if i < len(times) else np.nan}
        for line, (_, _, its, times) in lines.items()
        for i, stop in enumerate(its)
    ]
    return omn.Transit.from_tables(line_table, pd.DataFrame(calls), stop_table, network)


def run(network, transit, rows, coefficients=None, **settings):
    classes = omn.Classes({"everyone": {"coefficients": coefficients}}) if coefficients else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        demand = omn.Demand.from_table(pd.DataFrame(rows, columns=DEMAND_COLUMNS), network)
        return omn.assign_transit(network, transit, demand, classes, **settings)


def cost(result):
    return result.skims["cost"].tolist()


# One transfer. Zone O sits on node n1, where stop S1 is. Line A runs every 10 min from S1 to S2 in 10 min. From S2
# (node n2) it is 240 m on foot (3 min) to S3 (node n3), where line B leaves every 20 min for S4 in 8 min. From S4
# (node n4) it is 400 m (5 min) to zone D on node n5. By hand, with the prices of PRICED:
#   first wait   0.5 * 10 = 5 min at 1.5            7.5
#   line A       10 min at 1                        10
#   walk         3 min at 4 (a transfer walk)       12
#   second wait  0.5 * 20 = 10 min at 2.5           25
#   one transfer                                    7
#   line B       8 min at 1                         8
#   walk         5 min at 3 (the egress walk)       15       in all 84.5
def one_transfer(fares=(0.0, 0.0)):
    points = {"n1": 0, "n2": 5000, "n3": 5240, "n4": 9000, "n5": 9400}
    network = network_of(points, [("n1", "n2", False), ("n2", "n3", False), ("n4", "n5", False)], {"O": "n1", "D": "n5"})
    stops = {"S1": 0, "S2": 5000, "S3": 5240, "S4": 9000}
    lines = {"A": (10.0, fares[0], ["S1", "S2"], [10.0]), "B": (20.0, fares[1], ["S3", "S4"], [8.0])}
    return network, transit_of(network, stops, lines)


JOURNEY = [("O", "D", "everyone", "transit", 100.0)]


def test_a_journey_with_one_transfer_costs_the_sum_of_its_parts_each_at_its_own_price():
    assert cost(run(*one_transfer(), JOURNEY, PRICED)) == pytest.approx([84.5], rel=1e-12)


def test_a_time_only_class_pays_the_minutes_of_the_same_journey():
    # 5 + 10 + 3 + 10 + 8 + 5 = 41 min, and nothing for the transfer.
    assert cost(run(*one_transfer(), JOURNEY)) == pytest.approx([41.0], rel=1e-12)


def test_a_fare_is_paid_at_each_boarding():
    # 2 euros on line A and 1.5 on line B at 0.6 per euro: 84.5 + 1.2 + 0.9.
    assert cost(run(*one_transfer(fares=(2.0, 1.5)), JOURNEY, PRICED)) == pytest.approx([86.6], rel=1e-12)


def test_the_wait_follows_the_wait_factor():
    # With a wait factor of 1 the two waits are 10 and 20 min: 15 + 10 + 12 + 50 + 7 + 8 + 15 = 117.
    assert cost(run(*one_transfer(), JOURNEY, PRICED, wait_factor=1.0)) == pytest.approx([117.0], rel=1e-12)


def test_the_modes_constant_is_part_of_the_cost():
    assert cost(run(*one_transfer(), JOURNEY, {**PRICED, "is_transit": 0.25})) == pytest.approx([84.75], rel=1e-12)


def test_the_lines_table_counts_the_boardings_alightings_and_riders_of_each_call():
    lines = run(*one_transfer(), JOURNEY, PRICED).lines.set_index(["line_id", "stop_id"])
    found = {call: lines.loc[call, ["boardings", "alightings", "flow"]].tolist() for call in lines.index}
    assert found == {("A", "S1"): [100.0, 0.0, 100.0], ("A", "S2"): [0.0, 100.0, 0.0], ("B", "S3"): [100.0, 0.0, 100.0], ("B", "S4"): [0.0, 100.0, 0.0]}


# A transfer at one stop: line A from S1 to S2 (10 min, every 10 min), line B from S2 to S3 (8 min, every 20 min),
# zones on the first and last stops' nodes. No walk: 7.5 + 10 + 25 + 7 + 8 = 57.5.
def test_a_transfer_at_one_stop_costs_its_wait_and_its_penalty_without_a_walk():
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S2", "S3"], [8.0])})
    assert cost(run(network, transit, JOURNEY, PRICED)) == pytest.approx([57.5], rel=1e-12)


def test_staying_on_a_line_through_a_stop_is_no_transfer():
    # One line through three stops: 7.5 + 10 + 8 = 25.5, with no second wait and no penalty.
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 9000}, {"A": (10.0, 0.0, ["S1", "S2", "S3"], [10.0, 8.0])})
    assert cost(run(network, transit, JOURNEY, PRICED)) == pytest.approx([25.5], rel=1e-12)


# A zone on a centroid with two connectors: 120 m (1.5 min) to node n1, where line A leaves, and 240 m (3 min) to
# node n2, where line B leaves; both run every 10 min to the stop at the destination's node. The centroid lies
# between the two nodes. With the access walk at 2 per minute and the rest at 1:
#   by n1 and line A (20 min):  3 + 5 + 20 = 28          by n2 and line B (`ride` min):  6 + 5 + ride
def centroid_case(ride):
    points = {"c": 120, "n1": 0, "n2": 360, "nd": 20000}
    network = network_of(points, [("c", "n1", True), ("c", "n2", True), ("n1", "nd", False)], {"O": "c", "D": "nd"}, closed=("c",))
    transit = transit_of(network, {"S1": 0, "S2": 360, "SD": 20000}, {"A": (10.0, 0.0, ["S1", "SD"], [20.0]), "B": (10.0, 0.0, ["S2", "SD"], [ride])})
    prices = {**PRICED, "transit_first_wait_min": 1.0, "transit_egress_min": 1.0}
    return run(network, transit, JOURNEY, prices)


def test_the_longer_connector_is_walked_when_its_line_is_fast_enough():
    # Line B in 10 min: 6 + 5 + 10 = 21, under the 28 by the shorter connector.
    assert cost(centroid_case(10.0)) == pytest.approx([21.0], rel=1e-12)


def test_the_shorter_connector_is_walked_when_the_other_line_is_slow():
    # Line B in 30 min: 6 + 5 + 30 = 41, above the 28 by the shorter connector.
    assert cost(centroid_case(30.0)) == pytest.approx([28.0], rel=1e-12)


def test_the_riders_board_the_line_at_the_end_of_the_connector_walked():
    lines = centroid_case(10.0).lines.set_index(["line_id", "stop_id"])["boardings"]
    assert (lines[("A", "S1")], lines[("B", "S2")]) == (0.0, 100.0)


def test_no_journey_passes_through_a_centroid():
    # A second zone P on node n1 and the stop at n2: the walk from n1 to n2 would lead through the centroid c (120 m
    # and 240 m, the only links). P is then not joined to line B, and line A at its own node costs 5 + 20 = 25.
    points = {"c": 120, "n1": 0, "n2": 360, "nd": 20000}
    network = network_of(points, [("c", "n1", True), ("c", "n2", True), ("n1", "nd", False)], {"O": "c", "P": "n1", "D": "nd"}, closed=("c",))
    transit = transit_of(network, {"S1": 0, "S2": 360, "SD": 20000}, {"A": (10.0, 0.0, ["S1", "SD"], [20.0]), "B": (10.0, 0.0, ["S2", "SD"], [1.0])})
    result = run(network, transit, [("P", "D", "everyone", "transit", 100.0)])
    assert cost(result) == pytest.approx([25.0], rel=1e-12)


# What is not a journey.

def test_a_pair_joined_on_foot_only_has_no_transit_journey():
    """A journey holds at least one ride: two zones 240 m apart are not joined by the walk between them. (The one
    line leads away to a stop from which no walk leads back.)"""
    network = network_of({"n1": 0, "n2": 240, "n3": 9000}, [("n1", "n2", True), ("n2", "n3", False)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S2": 240, "S3": 9000}, {"A": (10.0, 0.0, ["S2", "S3"], [8.0])})
    result = run(network, transit, JOURNEY)
    assert np.isinf(cost(result)[0]) and result.record["warnings"]["trips_without_route"] == 1


def test_a_row_that_does_not_name_transit_is_not_assigned():
    network, transit = one_transfer()
    result = run(network, transit, [("O", "D", "everyone", "car;bike", 50.0), ("O", "D", "everyone", "transit;walk", 100.0)])
    assert result.lines["boardings"].sum() == 200.0  # the 100 travellers board twice


def test_a_stop_that_no_walk_node_is_near_is_left_out_and_counted():
    nodes = pd.DataFrame({"node_id": ["a", "b"], "x_m": [0.0, 1000.0], "y_m": 0.0})
    links = pd.DataFrame({"link_id": ["ab"], "upstream": ["a"], "downstream": ["b"], "modes": ["car"], "car_speed_km_h": [50.0]})
    network = omn.Network.from_tables(nodes, links)
    with pytest.warns(omn.TableWarning, match="^stops_without_walk_node: 2 "):
        transit = transit_of(network, {"S1": 0, "S2": 1000}, {"A": (10.0, 0.0, ["S1", "S2"], [5.0])})
    assert transit.warnings == {"stops_without_walk_node": 2} and len(transit.stops) == 0


# A stop far from the network. Zone O on node n1, zone D on node n2, 9 000 m apart. Line A, every 10 min: S1 (at
# n1), then SX, then S2 (at n2), 4 min and 6 min.
def past_a_far_stop(x_of_far_stop, **limit):
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    stop_table = pd.DataFrame({"stop_id": ["S1", "SX", "S2"], "x_m": [0.0, float(x_of_far_stop), 9000.0], "y_m": 0.0})
    lines = pd.DataFrame({"line_id": ["A"], "headway_min": [10.0]})
    calls = pd.DataFrame({"line_id": "A", "sequence": [0, 1, 2], "stop_id": ["S1", "SX", "S2"], "time_to_next_min": [4.0, 6.0, np.nan]})
    return network, omn.Transit.from_tables(lines, calls, stop_table, network, **limit)


@pytest.mark.parametrize("x, joined", [(10_500, True), (10_501, False)])
def test_a_stop_is_joined_when_a_walk_node_is_within_1500_m_of_it(x, joined):
    # SX is 1 500 m, then 1 501 m, beyond n2.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        _, transit = past_a_far_stop(x)
    assert ("SX" in transit.stops["stop_id"].tolist()) == joined


def test_a_stop_beyond_the_limit_is_counted_in_a_warning():
    with pytest.warns(omn.TableWarning, match="^stops_far_from_network: 1 "):
        _, transit = past_a_far_stop(30_000)
    assert transit.warnings == {"stops_far_from_network": 1}


def test_the_limit_is_the_parameter_stop_walk_max():
    # 2 000 m beyond n2: not joined at the default of 1 500 m, joined at 2 000 m.
    _, transit = past_a_far_stop(11_000, stop_walk_max=2000.0)
    assert transit.stops["stop_id"].tolist() == ["S1", "SX", "S2"]


def test_the_ride_past_a_stop_that_is_not_joined_keeps_its_time():
    # SX is 21 km beyond n2. The vehicle still passes it: O to D is a wait of 0.5 * 10 = 5 min and a ride of
    # 4 + 6 = 10 min, 15 in all.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        network, transit = past_a_far_stop(30_000)
    assert cost(run(network, transit, [("O", "D", "everyone", "transit", 100.0)])) == pytest.approx([15.0], rel=1e-12)


@pytest.mark.parametrize("limit, expected", [(1500.0, 12.75), (100.0, np.inf)])
def test_nobody_alights_at_a_stop_that_is_not_joined(limit, expected):
    # Zone X on node n3, 300 m (3.75 min on foot) from where SX stands, 21 km beyond n2 on an island of the network
    # (one walk link, joined to nothing else). With SX joined, O to X is a wait of 5 min, a ride of 4 min and the
    # walk: 12.75. At a limit of 100 m SX is not joined and there is no journey.
    points = {"n1": 0, "n2": 9000, "n3": 30_300, "n4": 30_600}
    network = network_of(points, [("n1", "n2", True), ("n3", "n4", True)], {"O": "n1", "D": "n2", "X": "n3"})
    stop_table = pd.DataFrame({"stop_id": ["S1", "SX", "S2"], "x_m": [0.0, 30_000.0, 9000.0], "y_m": 0.0})
    lines = pd.DataFrame({"line_id": ["A"], "headway_min": [10.0]})
    calls = pd.DataFrame({"line_id": "A", "sequence": [0, 1, 2], "stop_id": ["S1", "SX", "S2"], "time_to_next_min": [4.0, 6.0, np.nan]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        transit = omn.Transit.from_tables(lines, calls, stop_table, network, stop_walk_max=limit)
        result = run(network, transit, [("O", "X", "everyone", "transit", 100.0)])
    assert cost(result) == pytest.approx([expected], rel=1e-12)


@pytest.mark.parametrize("limit", [-1.0, float("nan"), "far", True])
def test_a_limit_that_is_not_a_distance_is_refused(limit):
    with pytest.raises(ValueError, match="stop_walk_max"):
        past_a_far_stop(30_000, stop_walk_max=limit)


def test_a_stop_is_joined_to_the_nearest_node_of_a_walk_link_and_the_gap_is_walked():
    # The stop stands 96 m from node n1 (1.2 min on foot): with the access walk at 2 per minute, 2.4 more than 84.5.
    network, _ = one_transfer()
    stops = {"S1": 96, "S2": 5000, "S3": 5240, "S4": 9000}
    transit = transit_of(network, stops, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S3", "S4"], [8.0])})
    assert transit.stops.set_index("stop_id").loc["S1", ["node_id", "gap_m"]].tolist() == ["n1", 96.0]
    assert cost(run(network, transit, JOURNEY, PRICED)) == pytest.approx([86.9], rel=1e-12)


# A stop that stands 96 m from its node (1.2 min on foot): the gap is walked at the price of the walk it belongs to.
@pytest.mark.parametrize(
    "stop, extra",
    [
        ("S2", 4.8),  # from the vehicle to the transfer walk: 1.2 min at 4
        ("S3", 4.8),  # from the transfer walk to the platform: 1.2 min at 4
        ("S4", 3.6),  # from the vehicle to the egress walk: 1.2 min at 3
    ],
)
def test_the_gap_at_each_stop_of_a_journey_is_walked_at_its_own_price(stop, extra):
    network, _ = one_transfer()
    stops = {"S1": 0, "S2": 5000, "S3": 5240, "S4": 9000}
    # The stop is moved 96 m away from the rest of the line of nodes, off to the side: north of its node.
    table = pd.DataFrame({"stop_id": list(stops), "x_m": [float(x) for x in stops.values()], "y_m": [96.0 if name == stop else 0.0 for name in stops]})
    lines = pd.DataFrame({"line_id": ["A", "B"], "headway_min": [10.0, 20.0]})
    calls = pd.DataFrame(
        {"line_id": ["A", "A", "B", "B"], "sequence": [0, 1, 0, 1], "stop_id": ["S1", "S2", "S3", "S4"], "time_to_next_min": [10.0, np.nan, 8.0, np.nan]}
    )
    transit = omn.Transit.from_tables(lines, calls, table, network)
    assert cost(run(network, transit, JOURNEY, PRICED)) == pytest.approx([84.5 + extra], rel=1e-12)


def test_a_transfer_at_one_stop_needs_no_walk_to_its_node_and_back():
    # The stop of the transfer stands 96 m from its node: staying at it still costs 57.5, with no walk.
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    table = pd.DataFrame({"stop_id": ["S1", "S2", "S3"], "x_m": [0.0, 5000.0, 9000.0], "y_m": [0.0, 96.0, 0.0]})
    lines = pd.DataFrame({"line_id": ["A", "B"], "headway_min": [10.0, 20.0]})
    calls = pd.DataFrame(
        {"line_id": ["A", "A", "B", "B"], "sequence": [0, 1, 0, 1], "stop_id": ["S1", "S2", "S2", "S3"], "time_to_next_min": [10.0, np.nan, 8.0, np.nan]}
    )
    transit = omn.Transit.from_tables(lines, calls, table, network)
    assert cost(run(network, transit, JOURNEY, PRICED)) == pytest.approx([57.5], rel=1e-12)


def through_a_centroid(where):
    """The journey with one transfer, with a centroid c of another zone standing on its way: on the transfer walk
    (between n2 and n3) or on the egress walk (between n4 and n5). The walk's only links lead through c."""
    points = {"n1": 0, "n2": 5000, "n3": 5240, "n4": 9000, "n5": 9400, "c": 5120 if where == "transfer" else 9200}
    walks = [("n1", "n2", False)]
    walks += [("n2", "c", True), ("c", "n3", True)] if where == "transfer" else [("n2", "n3", False)]
    walks += [("n4", "c", True), ("c", "n5", True)] if where == "egress" else [("n4", "n5", False)]
    network = network_of(points, walks, {"O": "n1", "D": "n5", "C": "c"}, closed=("c",))
    stops = {"S1": 0, "S2": 5000, "S3": 5240, "S4": 9000}
    transit = transit_of(network, stops, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S3", "S4"], [8.0])})
    return run(network, transit, JOURNEY, PRICED)


@pytest.mark.parametrize("where", ["transfer", "egress"])
def test_no_walk_of_a_journey_passes_through_another_zones_centroid(where):
    """Without the centroid the journey costs 84.5; with it on the only way, there is no journey."""
    assert np.isinf(cost(through_a_centroid(where))[0])


@pytest.mark.parametrize("threads", [2, 8])
def test_a_transit_assignment_is_identical_at_any_number_of_threads(threads):
    network, transit = one_transfer()
    rows = [("O", "D", "everyone", "transit", 100.0), ("D", "O", "everyone", "transit", 30.0)]
    one, other = run(network, transit, rows, PRICED, threads=1), run(network, transit, rows, PRICED, threads=threads)
    assert one.lines.equals(other.lines) and one.skims.equals(other.skims)


def test_a_setting_that_does_not_exist_is_refused():
    with pytest.raises(ValueError, match="wait_facter"):
        run(*one_transfer(), JOURNEY, wait_facter=1.0)
