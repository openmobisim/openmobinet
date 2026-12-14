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
    "transit_fare_eur": 0.6,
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
    """The expected cost of the optimal strategy of each pair, as the skims give it."""
    return result.skims["strategy_cost"].tolist()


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


def test_a_fare_is_priced_by_transit_fare_eur_alone():
    # The same fares, the class's euro worth in cost units (`cost_per_eur`) now 5: still 84.5 + 0.6 x (2 + 1.5).
    assert cost(run(*one_transfer(fares=(2.0, 1.5)), JOURNEY, {**PRICED, "cost_per_eur": 5.0})) == pytest.approx([86.6], rel=1e-12)


def test_the_wait_follows_the_wait_factor():
    # With a wait factor of 1 the two waits are 10 and 20 min: 15 + 10 + 12 + 50 + 7 + 8 + 15 = 117.
    assert cost(run(*one_transfer(), JOURNEY, PRICED, wait_factor=1.0)) == pytest.approx([117.0], rel=1e-12)


def test_the_modes_asc_is_part_of_no_cost():
    # 84.5 without it; the ASC of 0.25 is part of no cost.
    assert cost(run(*one_transfer(), JOURNEY, {**PRICED, "asc_transit": 0.25})) == pytest.approx([84.5], rel=1e-12)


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
    assert np.isinf(cost(result)[0]) and result.record["warnings"]["rows_without_route"] == 1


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


def test_the_limit_is_the_parameter_stop_gap_max():
    # 2 000 m beyond n2: not joined at the default of 1 500 m, joined at 2 000 m.
    _, transit = past_a_far_stop(11_000, stop_gap_max=2000.0)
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
        transit = omn.Transit.from_tables(lines, calls, stop_table, network, stop_gap_max=limit)
        result = run(network, transit, [("O", "X", "everyone", "transit", 100.0)])
    assert cost(result) == pytest.approx([expected], rel=1e-12)


@pytest.mark.parametrize("limit", [-1.0, float("nan"), "far", True])
def test_a_limit_that_is_not_a_distance_is_refused(limit):
    with pytest.raises(ValueError, match="stop_gap_max"):
        past_a_far_stop(30_000, stop_gap_max=limit)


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


# Nobody boards and alights at the same call. Nodes n0, n1, n2, n3 on a line; zone O on n1 and zone D on n2, 240 m
# apart; line A every 10 min calls S0 (at n0), S1 (at n1) and S3 (at n3). From S1 the line leads only to n3, and
# no walk link leads back from n3: there is no journey with a ride from O to D.
def a_middle_call_at_the_origin():
    network = network_of({"n0": -9000, "n1": 0, "n2": 240, "n3": 9000}, [("n0", "n1", False), ("n1", "n2", True), ("n2", "n3", False)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S0": -9000, "S1": 0, "S3": 9000}, {"A": (10.0, 0.0, ["S0", "S1", "S3"], [9.0, 8.0])})
    return run(network, transit, [("O", "D", "everyone", "transit", 100.0)])


def test_a_wait_and_a_walk_without_a_ride_is_no_journey():
    assert np.isinf(cost(a_middle_call_at_the_origin())[0])


def test_nobody_boards_where_no_ride_leads_to_the_destination():
    assert a_middle_call_at_the_origin().lines["boardings"].sum() == 0.0


# Two classes in one run. One line every 10 min from S1 to S2 in 10 min; both classes wait 5 min at 1 per minute;
# class a rides at 1 per minute (cost 15), class b at 2 (cost 25). 30 and 100 trips per hour.
def two_classes(**settings):
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0])})
    time_only = {name: 1.0 for name in PRICED if name.endswith("_min")}
    classes = omn.Classes({"a": {"coefficients": time_only}, "b": {"coefficients": {**time_only, "transit_in_vehicle_min": 2.0}}})
    rows = [("O", "D", "a", "transit", 30.0), ("O", "D", "b", "transit", 100.0)]
    demand = omn.Demand.from_table(pd.DataFrame(rows, columns=DEMAND_COLUMNS), network)
    return omn.assign_transit(network, transit, demand, classes, **settings)


def test_each_class_pays_its_own_coefficients():
    skims = two_classes().skims.set_index("class_id")["cost"]
    assert [skims["a"], skims["b"]] == pytest.approx([15.0, 25.0], rel=1e-12)


def test_the_lines_carry_the_travellers_of_all_classes():
    assert two_classes().lines["boardings"].tolist() == [130.0, 0.0]


def test_the_lines_carry_the_travellers_of_all_classes_by_logit_routes():
    # One line, one route for each class: 30 + 100 = 130 board at S1.
    assert two_classes(routes="logit").lines["boardings"].tolist() == [130.0, 0.0]


def test_the_record_counts_as_assigned_only_the_trips_with_a_journey():
    # 100 trips per hour from O to D have a journey; 50 from D to O have none: the line runs one way, and so does
    # the walk link (were it two-way, a walk to S1, the ride and a walk back would be a journey).
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", False)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0])})
    result = run(network, transit, [("O", "D", "everyone", "transit", 100.0), ("D", "O", "everyone", "transit", 50.0)])
    assert result.record["found"]["modes"]["transit"]["trips_assigned_per_h"] == 100.0


# A class's barred links hold for its walks to, between and from the stops. Zone A's only walk to stop S, 1 min down
# the `steps`, is barred for class c (the column `barred`); line L leaves S every 10 min and rides 2 min to stop B,
# on zone B's node (a walk of 10 km joins S to B). Class c and class `free` (barred from nothing) have 100 trips per
# hour each from A to B, time only. With `ramp`, a second walk from A to S of 3 min that no class is barred from.
STEPS_CLASSES = omn.Classes({"c": {"barred": "barred"}, "free": {}})


def steps_case(ramp=False):
    nodes = pd.DataFrame({"node_id": ["A", "S", "B"], "x_m": [0.0, 80.0, 10_080.0], "y_m": 0.0})
    links = [
        {"link_id": "steps", "upstream": "A", "downstream": "S", "modes": "walk", "walk_time_min": 1.0, "barred": True},
        {"link_id": "long", "upstream": "S", "downstream": "B", "modes": "walk", "barred": False},
    ]
    if ramp:
        links.append({"link_id": "ramp", "upstream": "A", "downstream": "S", "modes": "walk", "walk_time_min": 3.0, "barred": False})
    network = omn.Network.from_tables(nodes, pd.DataFrame(links), pd.DataFrame({"zone_id": ["A", "B"], "node_id": ["A", "B"]}))
    transit = transit_of(network, {"S": 80.0, "B": 10_080.0}, {"L": (10.0, 0.0, ["S", "B"], [2.0])})
    rows = [("A", "B", "c", "walk;transit", 100.0), ("A", "B", "free", "walk;transit", 100.0)]
    return network, transit, omn.Demand.from_table(pd.DataFrame(rows, columns=DEMAND_COLUMNS), network)


def steps_assigned(method, ramp=False):
    network, transit, demand = steps_case(ramp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign_transit(network, transit, demand, STEPS_CLASSES, routes=method)


@pytest.mark.parametrize("method", ["strategies", "logit"])
def test_the_trips_of_a_class_barred_from_the_only_walk_to_the_stop_have_no_journey(method):
    # Class c's 100 trips per hour.
    assert steps_assigned(method).record["found"]["modes"]["transit"]["trips_without_route_per_h"] == 100.0


@pytest.mark.parametrize("method", ["strategies", "logit"])
def test_the_trips_of_a_class_barred_from_nothing_are_assigned_beside_them(method):
    # Class free's 100 trips per hour, and none of class c's.
    assert steps_assigned(method).record["found"]["modes"]["transit"]["trips_assigned_per_h"] == 100.0


@pytest.mark.parametrize("method", ["strategies", "logit"])
def test_a_class_barred_from_the_steps_walks_the_other_way_to_the_stop(method):
    # Class c: the ramp, 3 min; a wait of 0.5 * 10 = 5 min; the ride, 2 min: 10 min.
    skims = steps_assigned(method, ramp=True).skims.set_index("class_id")
    assert skims.loc["c", "time_min"] == pytest.approx(10.0, rel=1e-12)


# The same rule for the walk from the last stop (egress) and between two lines (transfer). Egress: line L rides from
# stop A (zone A's node) to stop T in 2 min, and the only walk from T to zone B is the steps. Transfer: line L1 rides
# from stop A to stop S2, line L2 from stop S3 to stop B (zone B's node), and the only walk from S2 to S3 is the
# steps. Long walks (unbarred) join the other stops' nodes to the network.
def steps_elsewhere(where):
    points = {"egress": {"A": 0.0, "T": 10_000.0, "B": 10_080.0}, "transfer": {"A": 0.0, "S2": 5_000.0, "S3": 5_080.0, "B": 10_000.0}}[where]
    nodes = pd.DataFrame({"node_id": list(points), "x_m": list(points.values()), "y_m": 0.0})
    walks = {"egress": [("A", "T", False), ("T", "B", True)], "transfer": [("A", "S2", False), ("S2", "S3", True), ("S3", "B", False)]}[where]
    links = pd.DataFrame([{"link_id": f"{a}-{b}", "upstream": a, "downstream": b, "modes": "walk", "barred": barred} for a, b, barred in walks])
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["A", "B"], "node_id": ["A", "B"]}))
    lines = {"egress": {"L": (10.0, 0.0, ["A", "T"], [2.0])}, "transfer": {"L1": (10.0, 0.0, ["A", "S2"], [2.0]), "L2": (10.0, 0.0, ["S3", "B"], [2.0])}}[where]
    transit = transit_of(network, points, lines)
    rows = [("A", "B", "c", "transit", 100.0), ("A", "B", "free", "transit", 100.0)]
    return network, transit, omn.Demand.from_table(pd.DataFrame(rows, columns=DEMAND_COLUMNS), network)


@pytest.mark.parametrize("method", ["strategies", "logit"])
@pytest.mark.parametrize("where", ["egress", "transfer"])
def test_the_trips_of_a_class_barred_from_the_only_walk_after_a_ride_have_no_journey(where, method):
    # Class c's 100 trips per hour.
    network, transit, demand = steps_elsewhere(where)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign_transit(network, transit, demand, STEPS_CLASSES, routes=method)
    assert result.record["found"]["modes"]["transit"]["trips_without_route_per_h"] == 100.0


def test_in_a_run_transit_costs_a_class_barred_from_the_only_walk_to_the_stop_infinity():
    network, transit, demand = steps_case()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        modes = omn.run(network, demand, STEPS_CLASSES, transit).modes
    assert modes[(modes["class_id"] == "c") & (modes["mode"] == "transit")]["logsum"].tolist() == [np.inf]


def test_a_class_barred_from_the_only_walk_has_no_walk_either():
    network, _, demand = steps_case()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        skims = omn.assign(network, demand, STEPS_CLASSES, mode="walk").skims.set_index("class_id")
    assert skims.loc["c", "cost"] == np.inf


# Which node a stop is joined to.
def test_a_stop_is_not_joined_to_a_centroid():
    # The stop is 10 m from the centroid c and 90 m from n1: it is joined to n1.
    network = network_of({"c": 0, "n1": 100, "n2": 9000}, [("c", "n1", True), ("n1", "n2", True)], {"O": "c", "D": "n2"}, closed=("c",))
    transit = transit_of(network, {"S1": 10, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0])})
    assert transit.stops.set_index("stop_id").loc["S1", "node_id"] == "n1"


def test_of_two_nodes_equally_near_a_stop_the_first_in_the_table_is_taken():
    network = network_of({"n2": 100, "n1": 0, "n3": 9000}, [("n1", "n2", True), ("n2", "n3", True)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S1": 50, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0])})
    assert transit.stops.set_index("stop_id").loc["S1", "node_id"] == "n2"


def test_the_gap_to_a_stop_is_walked_at_the_networks_walking_speed():
    # S1 stands 96 m north of n1. At 2.4 km/h the gap takes 2.4 min: 2.4 + a wait of 5 + a ride of 10 = 17.4.
    nodes = pd.DataFrame({"node_id": ["n1", "n2"], "x_m": [0.0, 9000.0], "y_m": 0.0})
    links = pd.DataFrame({"link_id": ["a", "b"], "upstream": ["n1", "n2"], "downstream": ["n2", "n1"], "modes": "walk"})
    zones = pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["n1", "n2"]})
    network = omn.Network.from_tables(nodes, links, zones, walk_speed=2.4)
    stop_table = pd.DataFrame({"stop_id": ["S1", "S2"], "x_m": [0.0, 9000.0], "y_m": [96.0, 0.0]})
    lines = pd.DataFrame({"line_id": ["A"], "headway_min": [10.0]})
    calls = pd.DataFrame({"line_id": "A", "sequence": [0, 1], "stop_id": ["S1", "S2"], "time_to_next_min": [10.0, np.nan]})
    transit = omn.Transit.from_tables(lines, calls, stop_table, network)
    assert cost(run(network, transit, [("O", "D", "everyone", "transit", 100.0)])) == pytest.approx([17.4], rel=1e-12)


@pytest.mark.parametrize("north, joined", [(1500.0, True), (1501.0, False)])
def test_a_stop_north_of_the_network_is_joined_up_to_1500_m(north, joined):
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    stop_table = pd.DataFrame({"stop_id": ["S1", "S2"], "x_m": [0.0, 9000.0], "y_m": [north, 0.0]})
    lines = pd.DataFrame({"line_id": ["A"], "headway_min": [10.0]})
    calls = pd.DataFrame({"line_id": "A", "sequence": [0, 1], "stop_id": ["S1", "S2"], "time_to_next_min": [10.0, np.nan]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        transit = omn.Transit.from_tables(lines, calls, stop_table, network)
    assert ("S1" in transit.stops["stop_id"].tolist()) == joined


# The calls of a line.
def test_the_time_before_a_lines_first_joined_call_is_not_ridden():
    # Line A calls F0 (30 km away, not joined), S1 and S2, 3 min and 4 min. O to D: a wait of 5 min and 4 min: 9.
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        transit = transit_of(network, {"F0": -30_000, "S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["F0", "S1", "S2"], [3.0, 4.0])})
    assert cost(run(network, transit, [("O", "D", "everyone", "transit", 100.0)])) == pytest.approx([9.0], rel=1e-12)


def test_a_lines_calls_are_taken_by_their_sequence_not_by_the_rows_order():
    # The rows of the journey with one transfer, turned round: the cost is the same 84.5.
    network, transit = one_transfer()
    turned = omn.Transit.from_tables(transit.lines, transit.line_stops.iloc[::-1], transit.stops.drop(columns=["node_id", "gap_m"]), network)
    assert cost(run(network, turned, JOURNEY, PRICED)) == pytest.approx([84.5], rel=1e-12)


def test_the_sequence_of_a_call_is_a_whole_number_in_the_lines_table():
    network, transit = one_transfer()
    sequence = run(network, transit, JOURNEY, PRICED).lines["sequence"]
    assert sequence.dtype.kind == "i" and sequence.tolist() == [0, 1, 0, 1]  # [0.0, 1.0, ...] == [0, 1, ...] in Python


# A line that calls twice at one stop. Stops A, B, C at nodes 50 km apart; zones on all three. Line L, every 20 min,
# calls A, B, A, C with rides of 2, 2 and 10 min. The vehicle met at A's first call is the vehicle that leaves A
# for C 4 min later: boarding it there gains nothing, and it must not be waited for as a second line.
def back_at_a_stop(calls=("A", "B", "A", "C"), times=(2.0, 2.0, 10.0), other=None):
    """The network (with two more stops, Z before A and D after C), and line L; `other` are more lines."""
    points = {"z": -50_000, "a": 0, "b": 50_000, "c": 100_000, "d": 150_000}
    network = network_of(points, [("z", "a", True), ("a", "b", True), ("b", "c", True), ("c", "d", True)], {f"Z{name.upper()}": name for name in points})
    lines = {"L": (20.0, 0.0, list(calls), list(times)), **(other or {})}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)  # a line back at a stop is counted: its own test below
        return network, transit_of(network, {name.upper(): x for name, x in points.items()}, lines)


def test_a_vehicle_that_is_back_at_a_stop_is_not_waited_for_as_two_lines():
    # A to C: a wait of 0.5 * 20 = 10 min and the ride of 10 min from A's second call: 20.
    assert cost(run(*back_at_a_stop(), [("ZA", "ZC", "everyone", "transit", 100.0)])) == pytest.approx([20.0], rel=1e-12)


def test_the_travellers_past_the_stop_board_at_the_lines_later_call_there():
    result = run(*back_at_a_stop(), [("ZA", "ZC", "everyone", "transit", 100.0)])
    assert result.lines["boardings"].tolist() == [0.0, 0.0, 100.0, 0.0]


def test_the_earlier_call_is_boarded_for_a_stop_before_the_vehicle_is_back():
    # A to B: only A's first call leads there: a wait of 10 min and a ride of 2 min.
    assert cost(run(*back_at_a_stop(), [("ZA", "ZB", "everyone", "transit", 100.0)])) == pytest.approx([12.0], rel=1e-12)


def test_the_ride_from_the_earlier_call_takes_its_own_segments_time():
    # Line L calls A, B, C, A, B with rides of 2, 3, 4 and 5 min. A to C from A's first call rides the first two
    # segments: a wait of 0.5 x 20 = 10 min and 2 + 3 min, 15 min. (A's later call leads only to B.)
    network, transit = back_at_a_stop(("A", "B", "C", "A", "B"), (2.0, 3.0, 4.0, 5.0))
    assert cost(run(network, transit, [("ZA", "ZC", "everyone", "transit", 100.0)])) == pytest.approx([15.0], rel=1e-12)


def test_who_boards_at_the_earlier_call_stays_on_board_through_the_calls_between():
    # Line L calls A, B, C, A, B, 2 min each. A to C: board at A's first call and stay on through B: a wait of
    # 10 min and 4 min of riding. (A's later call leads only to B.)
    network, transit = back_at_a_stop(("A", "B", "C", "A", "B"), (2.0, 2.0, 2.0, 2.0))
    assert cost(run(network, transit, [("ZA", "ZC", "everyone", "transit", 100.0)])) == pytest.approx([14.0], rel=1e-12)


def test_who_boards_at_the_earlier_call_rides_until_the_vehicle_is_next_back_not_last_back():
    # Line L calls A, B, A, C, A, D with rides of 2, 3, 4, 5 and 6 min. A to C: only A's second call leads there
    # without leaving the vehicle (the first call's riders ride until A's second call): a wait of 10 min and 4 min.
    network, transit = back_at_a_stop(("A", "B", "A", "C", "A", "D"), (2.0, 3.0, 4.0, 5.0, 6.0))
    assert cost(run(network, transit, [("ZA", "ZC", "everyone", "transit", 100.0)])) == pytest.approx([14.0], rel=1e-12)


def test_riders_who_stay_on_board_are_counted_on_each_segment_they_ride():
    # Line L calls A, B, C, A, B: 100 from A to C ride the first and the second segment. (The tie rule is off: the
    # vehicles of A's second call, 2 min to B and the same wait there, tie with waiting at A and would share them.)
    network, transit = back_at_a_stop(("A", "B", "C", "A", "B"), (2.0, 2.0, 2.0, 2.0))
    assert run(network, transit, [("ZA", "ZC", "everyone", "transit", 100.0)], tie_tolerance=0.0).lines["flow"].tolist() == [100.0, 100.0, 0.0, 0.0, 0.0]


def test_a_transfer_onto_the_line_does_not_wait_for_one_vehicle_as_two_either():
    # Line M, every 20 min, from Z to A in 3 min; then line L to C. Z to C: a wait of 10 min, 3 min, a wait of
    # 10 min for A's second call and its ride of 10 min: 33.
    network, transit = back_at_a_stop(other={"M": (20.0, 0.0, ["Z", "A"], [3.0])})
    assert cost(run(network, transit, [("ZZ", "ZC", "everyone", "transit", 100.0)])) == pytest.approx([33.0], rel=1e-12)


def test_a_line_back_at_a_stop_where_it_can_be_boarded_again_is_counted():
    network = network_of({"a": 0, "b": 50_000, "c": 100_000}, [("a", "b", True), ("b", "c", True)], {"O": "a", "D": "c"})
    with pytest.warns(omn.TableWarning, match="^lines_back_at_a_stop: 1 "):
        transit_of(network, {"A": 0, "B": 50_000, "C": 100_000}, {"L": (20.0, 0.0, ["A", "B", "A", "C"], [2.0, 2.0, 10.0])})


def test_a_line_that_ends_where_it_starts_is_not_counted_as_back_at_a_stop():
    network = network_of({"a": 0, "b": 50_000}, [("a", "b", True)], {"O": "a", "D": "b"})
    with warnings.catch_warnings():
        warnings.simplefilter("error", omn.TableWarning)
        transit = transit_of(network, {"A": 0, "B": 50_000}, {"L": (20.0, 0.0, ["A", "B", "A"], [2.0, 2.0])})
    assert transit.warnings == {}


def test_two_calls_that_both_lead_to_the_destination_are_two_chances_to_board():
    # Line L calls A, B, A, B, 2 min each: from A a vehicle leaves for B twice in every 20 min, so the wait is
    # 0.5 * 10 = 5 min, and the ride 2 min: 7.
    network, transit = back_at_a_stop(("A", "B", "A", "B"), (2.0, 2.0, 2.0))
    assert cost(run(network, transit, [("ZA", "ZB", "everyone", "transit", 100.0)])) == pytest.approx([7.0], rel=1e-12)


def test_the_riders_of_both_boardings_are_counted_on_the_segment_they_ride():
    # 100 from A to B on line A, B, A, B: half board at each call at A; each half rides one segment to B.
    network, transit = back_at_a_stop(("A", "B", "A", "B"), (2.0, 2.0, 2.0))
    result = run(network, transit, [("ZA", "ZB", "everyone", "transit", 100.0)])
    assert result.lines[["boardings", "alightings", "flow"]].to_numpy().tolist() == [[50.0, 0.0, 50.0], [0.0, 50.0, 0.0], [50.0, 0.0, 50.0], [0.0, 50.0, 0.0]]


def test_who_boarded_elsewhere_rides_through_both_calls_at_the_stop():
    # B to C on line A, B, A, C: board at B, ride 2 min to A and 10 min on to C: a wait of 10 min and 12 min.
    assert cost(run(*back_at_a_stop(), [("ZB", "ZC", "everyone", "transit", 100.0)])) == pytest.approx([22.0], rel=1e-12)


def test_a_line_that_ends_where_it_starts_carries_its_riders_to_its_last_call():
    # Line A, B, A: B to A is a wait of 10 min and a ride of 2 min.
    network, transit = back_at_a_stop(("A", "B", "A"), (2.0, 2.0))
    assert cost(run(network, transit, [("ZB", "ZA", "everyone", "transit", 100.0)])) == pytest.approx([12.0], rel=1e-12)


# One set of lines on several networks.
def test_the_same_lines_on_changed_networks_cost_each_networks_own_walk():
    # Zone O on n1; S2 on n2; line A every 10 min from S2 to S3 in 4 min. The walk from n1 to n2 is given 20, 15,
    # ... minutes on one changed network after another: the walk + a wait of 5 + a ride of 4.
    base = network_of({"n1": 0, "n2": 400, "n3": 9000}, [("n1", "n2", True), ("n2", "n3", True)], {"O": "n1", "D": "n3"})
    transit = transit_of(base, {"S2": 400, "S3": 9000}, {"A": (10.0, 0.0, ["S2", "S3"], [4.0])})
    minutes = [20.0, 15.0, 10.0, 5.0, 1.0, 30.0, 2.0, 8.0]

    def one(walk):
        return cost(run(base.with_column("walk_time_min", [walk] * 4), transit, [("O", "D", "everyone", "transit", 100.0)]))[0]

    assert [one(walk) for walk in minutes] == pytest.approx([walk + 9.0 for walk in minutes], rel=1e-12)


def test_a_changed_walking_speed_is_followed_by_the_next_assignment():
    # 400 m on foot, a wait of 5 min, a ride of 4 min: 14 min at 4.8 km/h, then 19 min at 2.4 km/h.
    network = network_of({"n1": 0, "n2": 400, "n3": 9000}, [("n1", "n2", True), ("n2", "n3", True)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S2": 400, "S3": 9000}, {"A": (10.0, 0.0, ["S2", "S3"], [4.0])})
    rows = [("O", "D", "everyone", "transit", 100.0)]
    run(network, transit, rows)
    network.walk_speed = 2.4
    assert cost(run(network, transit, rows)) == pytest.approx([19.0], rel=1e-12)


def test_lines_of_which_no_call_is_joined_give_no_journey():
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        transit = transit_of(network, {"S1": 30_000, "S2": 40_000}, {"A": (10.0, 0.0, ["S1", "S2"], [5.0])})
    assert np.isinf(cost(run(network, transit, [("O", "D", "everyone", "transit", 100.0)]))[0])


# Wrong values are refused by the name of their table, column and line.
def refused(match, **changed):
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    stop_table = pd.DataFrame({"stop_id": ["S1", "S2"], "x_m": [0.0, 9000.0], "y_m": 0.0})
    lines = pd.DataFrame({"line_id": ["A"], "headway_min": [changed.get("headway", 10.0)], "fare_eur": [changed.get("fare", 0.0)]})
    calls = pd.DataFrame({"line_id": "A", "sequence": changed.get("sequence", [0, 1]), "stop_id": ["S1", "S2"], "time_to_next_min": [changed.get("time", 10.0), np.nan]})
    with pytest.raises(ValueError, match=match):
        omn.Transit.from_tables(lines, calls, stop_table, network)


def test_a_riding_time_below_zero_is_refused_by_its_line():
    refused("time_to_next_min of line 'A'", time=-4.0)


def test_a_fare_below_zero_is_refused_by_its_line():
    refused("fare_eur of line 'A'", fare=-1.0)


def test_a_riding_time_without_end_is_refused_by_its_line():
    refused("time_to_next_min of line 'A'", time=np.inf)


def test_a_fare_without_end_is_refused_by_its_line():
    refused("fare_eur of line 'A'", fare=np.inf)


def test_a_fare_priced_below_zero_is_refused_when_a_line_has_a_fare():
    network, transit = one_transfer(fares=(1.0, 0.0))
    with pytest.raises(ValueError, match="class 'everyone' has the coefficient 'transit_fare_eur' of -0.5"):
        run(network, transit, JOURNEY, {**PRICED, "transit_fare_eur": -0.5})


def test_a_headway_without_end_is_refused_by_its_line():
    refused("headway_min of line 'A'", headway=np.inf)


def test_a_sequence_given_twice_is_refused_by_its_line():
    refused("line 'A' has the sequence 0 more than once", sequence=[0, 0])


def test_a_sequence_that_is_not_a_whole_number_is_refused():
    refused("not a whole number", sequence=[0, 0.5])


def test_a_coefficient_below_zero_is_refused_by_its_class_and_name():
    network, transit = one_transfer()
    with pytest.raises(ValueError, match="class 'everyone' has the coefficient 'transit_in_vehicle_min' of -1"):
        run(network, transit, JOURNEY, {**PRICED, "transit_in_vehicle_min": -1.0})


def test_lines_made_for_another_network_are_refused_by_stop_and_node():
    network, transit = one_transfer()
    other = network_of({"m1": 0, "m2": 9000}, [("m1", "m2", True)], {"O": "m1", "D": "m2"})
    with pytest.raises(ValueError, match="stop 'S1' is joined to node 'n1', which this network does not have"):
        run(other, transit, [("O", "D", "everyone", "transit", 100.0)])


@pytest.mark.parametrize("limit", [2000, np.int64(2000), np.float32(2000.0), np.float64(2000.0)])
def test_the_limit_may_be_any_kind_of_number(limit):
    _, transit = past_a_far_stop(11_000, stop_gap_max=limit)
    assert transit.stop_gap_max == 2000.0


@pytest.mark.parametrize("threads", [2, 8])
def test_a_transit_assignment_is_identical_at_any_number_of_threads(threads):
    case = omn.case("dotnet")  # 41 zones: more destinations than one block of the kernel, which runs without threads

    def assigned(count):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", omn.TableWarning)
            return omn.assign_transit(case.network, case.transit, case.demand, case.classes, threads=count)

    one, other = assigned(1), assigned(threads)
    assert one.lines.equals(other.lines) and one.skims.equals(other.skims)


def test_a_setting_that_does_not_exist_is_refused():
    with pytest.raises(ValueError, match="wait_facter"):
        run(*one_transfer(), JOURNEY, wait_facter=1.0)
