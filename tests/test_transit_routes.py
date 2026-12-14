"""Transit routes and the logit among them (`assign_transit(..., routes="logit")`): closed forms and hand sums on
small networks, and the graph of stops checked against the layered graph of the strategies with networkx.

The helpers and the small networks are those of test_transit.py. A time-only class pays 1 per minute of every part.
"""

import functools
import math
import time
import warnings

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from test_transit import DEMAND_COLUMNS, JOURNEY, PRICED, network_of, one_transfer, run, transit_of


def cost(result):
    """The cost of each pair's cheapest transit route, as the skims give it."""
    return result.skims["cost"].tolist()


def logsum_of(result):
    """The logsum over each pair's transit routes, as the skims give it."""
    return result.skims["logsum"].tolist()

import openmobinet as omn
from openmobinet import transit as layered

ROW = [("O", "D", "everyone", "transit", 100.0)]


# Two lines between the same two stops, on the nodes of zones O and D. Line A every 10 min rides 10 min: a wait of
# 5 min, 15 in all. Line B every 20 min rides 12 min: a wait of 10 min, 22 in all. They share no ride, so each has
# path size 1, and the share of A is 1 / (1 + exp(-(22 - 15) / nest_scale)).
def two_lines(**settings):
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S1", "S2"], [12.0])})
    return run(network, transit, ROW, routes="logit", route_set_size=2, **settings)


@pytest.mark.parametrize("nest_scale", [0.5, 1.0, 4.0])
def test_two_lines_share_the_travellers_by_the_logit_of_their_costs(nest_scale):
    share = 1 / (1 + math.exp(-(22.0 - 15.0) / nest_scale))
    assert two_lines(nest_scale=nest_scale).routes["probability"].tolist() == pytest.approx([share, 1 - share], rel=1e-12)


@pytest.mark.parametrize("nest_scale", [0.5, 4.0])
def test_the_cost_of_transit_is_the_logsum_of_the_routes(nest_scale):
    logsum = -nest_scale * math.log(math.exp(-15.0 / nest_scale) + math.exp(-22.0 / nest_scale))
    assert logsum_of(two_lines(nest_scale=nest_scale)) == pytest.approx([logsum], rel=1e-12)


def test_each_route_costs_its_wait_and_its_ride():
    assert two_lines().routes["cost"].tolist() == pytest.approx([15.0, 22.0], rel=1e-12)


def test_the_lines_carry_the_travellers_of_their_routes():
    share = 1 / (1 + math.exp(-(22.0 - 15.0) / 4.0))
    assert two_lines(nest_scale=4.0).lines["boardings"].tolist() == pytest.approx([100 * share, 0.0, 100 * (1 - share), 0.0], rel=1e-12)


def test_the_routes_table_names_each_ride_by_its_line_and_stops():
    assert two_lines().routes["legs"].tolist() == ["A:S1>S2", "B:S1>S2"]


def test_the_wait_of_a_route_follows_the_wait_factor():
    # Waits of 10 and 20 min at a factor of 1: 20 and 32.
    assert two_lines(wait_factor=1.0).routes["cost"].tolist() == pytest.approx([20.0, 32.0], rel=1e-12)


# One route only is the journey itself: the logsum of one route is its cost.
def test_with_one_route_the_cost_is_the_journeys_hand_sum_each_part_at_its_own_price():
    # The journey with one transfer of test_transit.py: 84.5.
    network, transit = one_transfer()
    assert cost(run(network, transit, JOURNEY, PRICED, routes="logit", route_set_size=1)) == pytest.approx([84.5], rel=1e-12)


def test_a_change_at_one_stop_costs_its_wait_and_its_penalty_without_a_walk():
    # Line A ends at S2 and line B starts there (test_transit.py: 57.5 by hand).
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S2", "S3"], [8.0])})
    # First wait 5 at 1.5, ride 10, second wait 10 at 2.5, a transfer at 7, ride 8: 7.5 + 10 + 25 + 7 + 8 = 57.5.
    assert cost(run(network, transit, JOURNEY, PRICED, routes="logit", route_set_size=1)) == pytest.approx([57.5], rel=1e-12)


def test_a_change_at_one_stop_is_an_alighting_and_a_boarding_there():
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S2", "S3"], [8.0])})
    lines = run(network, transit, JOURNEY, routes="logit", route_set_size=1).lines
    assert lines[["boardings", "alightings"]].to_numpy().tolist() == [[100.0, 0.0], [0.0, 100.0], [100.0, 0.0], [0.0, 100.0]]


def test_a_fare_is_paid_at_each_boarding_of_a_route():
    # Fares of 2 and 3 euros at 0.6 per euro on the journey with one transfer: 84.5 + 3.0.
    network, transit = one_transfer(fares=(2.0, 3.0))
    assert cost(run(network, transit, JOURNEY, PRICED, routes="logit", route_set_size=1)) == pytest.approx([87.5], rel=1e-12)


def test_a_fare_on_a_route_is_priced_by_transit_fare_eur_alone():
    # The same fares, `cost_per_eur` now 5: still 84.5 + 0.6 x (2 + 3).
    network, transit = one_transfer(fares=(2.0, 3.0))
    priced = {**PRICED, "cost_per_eur": 5.0}
    assert cost(run(network, transit, JOURNEY, priced, routes="logit", route_set_size=1)) == pytest.approx([87.5], rel=1e-12)


def test_the_modes_asc_is_part_of_no_logsum():
    # One route, whose logsum is its cost: 84.5 without the ASC; the ASC of 5 is part of no logsum.
    network, transit = one_transfer()
    with_asc = run(network, transit, JOURNEY, {**PRICED, "asc_transit": 5.0}, routes="logit", route_set_size=1)
    assert logsum_of(with_asc) == pytest.approx([84.5], rel=1e-12)


def test_the_routes_table_gives_each_routes_cost_without_the_modes_asc():
    # Line A: 10 min riding and a wait of 5; line B: 12 and 10. The ASC of 5 is part of no cost.
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S1", "S2"], [12.0])})
    time_only = {name: 1.0 for name in PRICED if name.endswith("_min")}
    result = run(network, transit, ROW, {**time_only, "asc_transit": 5.0}, routes="logit", route_set_size=2)
    assert result.routes["cost"].tolist() == pytest.approx([15.0, 22.0], rel=1e-12)


def test_a_fare_is_paid_at_a_change_at_one_stop():
    # Line A ends at S2 and line B starts there: 57.5 without fares; fares of 2 and 3 euros at 0.6 per euro: 60.5.
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 9000}, {"A": (10.0, 2.0, ["S1", "S2"], [10.0]), "B": (20.0, 3.0, ["S2", "S3"], [8.0])})
    assert cost(run(network, transit, JOURNEY, PRICED, routes="logit", route_set_size=1)) == pytest.approx([60.5], rel=1e-12)


# Every walk at its own price. The journey with one transfer, with zone O now 240 m (3 min on foot) before S1: the
# access walk at 2 per minute adds 6 to the 84.5. A stop that stands 96 m north of its node (1.2 min) adds that gap
# at the price of the walk it belongs to.
@pytest.mark.parametrize(
    "stop, extra",
    [
        (None, 0.0),
        ("S1", 2.4),  # the access walk: 1.2 min at 2
        ("S2", 4.8),  # the transfer walk: 1.2 min at 4
        ("S3", 4.8),  # the transfer walk: 1.2 min at 4
        ("S4", 3.6),  # the egress walk: 1.2 min at 3
    ],
)
def test_each_walk_of_a_route_and_each_stops_gap_is_paid_at_its_own_price(stop, extra):
    points = {"n0": -240, "n1": 0, "n2": 5000, "n3": 5240, "n4": 9000, "n5": 9400}
    walks = [("n0", "n1", False), ("n1", "n2", False), ("n2", "n3", False), ("n4", "n5", False)]
    network = network_of(points, walks, {"O": "n0", "D": "n5"})
    stops = {"S1": 0, "S2": 5000, "S3": 5240, "S4": 9000}
    stop_table = pd.DataFrame({"stop_id": list(stops), "x_m": [float(x) for x in stops.values()], "y_m": [96.0 if name == stop else 0.0 for name in stops]})
    lines = pd.DataFrame({"line_id": ["A", "B"], "headway_min": [10.0, 20.0]})
    calls = pd.DataFrame({"line_id": ["A", "A", "B", "B"], "sequence": [0, 1, 0, 1], "stop_id": list(stops), "time_to_next_min": [10.0, np.nan, 8.0, np.nan]})
    transit = omn.Transit.from_tables(lines, calls, stop_table, network)
    assert cost(run(network, transit, JOURNEY, PRICED, routes="logit", route_set_size=1)) == pytest.approx([90.5 + extra], rel=1e-12)


def test_each_class_has_the_routes_that_are_cheapest_at_its_own_costs():
    # Line A: every 10 min, 10 min. Line B: every 2 min, 20 min. A class at 1 per minute pays 15 on A and 21 on B;
    # a class that pays 5 per minute of waiting pays 35 on A and 25 on B.
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (2.0, 0.0, ["S1", "S2"], [20.0])})
    time_only = {name: 1.0 for name in PRICED if name.endswith("_min")}
    classes = omn.Classes({"calm": {"coefficients": time_only}, "hasty": {"coefficients": {**time_only, "transit_first_wait_min": 5.0}}})
    rows = [("O", "D", "calm", "transit", 30.0), ("O", "D", "hasty", "transit", 100.0)]
    demand = omn.Demand.from_table(pd.DataFrame(rows, columns=DEMAND_COLUMNS), network)
    routes = omn.assign_transit(network, transit, demand, classes, routes="logit", route_set_size=1).routes
    assert routes.set_index("class_id")["legs"].to_dict() == {"calm": "A:S1>S2", "hasty": "B:S1>S2"}


# Routes that share a ride. Line L, every 10 min, from S1 to S2 in 10 min; from S2 two lines go on to S3 in 5 min,
# M and N, both every 10 min. The two routes, L then M and L then N, cost the same and each rides 15 min, 10 of
# them shared with the other: path size (10 / 15) / 2 + (5 / 15) / 1 = 2 / 3.
def shared_ride(coefficients=None, **settings):
    network = network_of({"n1": 0, "n2": 50_000, "n3": 100_000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    lines = {"L": (10.0, 0.0, ["S1", "S2"], [10.0]), "M": (10.0, 0.0, ["S2", "S3"], [5.0]), "N": (10.0, 0.0, ["S2", "S3"], [5.0])}
    transit = transit_of(network, {"S1": 0, "S2": 50_000, "S3": 100_000}, lines)
    return run(network, transit, ROW, coefficients, routes="logit", route_set_size=2, **settings)


def test_routes_that_share_a_ride_have_the_path_size_of_their_shared_minutes():
    assert shared_ride().routes["path_size"].tolist() == pytest.approx([2 / 3, 2 / 3], rel=1e-12)


TIME_ONLY = {name: 1.0 for name in PRICED if name.endswith("_min")}


def test_by_default_the_logsum_is_the_plain_logits():
    # Each route: waits of 5 + 5 min and rides of 15 min: 25. Two routes of equal cost: 25 - nest_scale * ln 2,
    # nest_scale 0.5.
    assert logsum_of(shared_ride()) == pytest.approx([25.0 - 0.5 * math.log(2)], rel=1e-12)


def test_with_the_path_size_on_the_logsum_counts_routes_that_share_a_ride_as_less_than_two():
    # With the class's `transit_ln_path_size` at -1: 25 - nest_scale * ln(2 * 2 / 3).
    result = shared_ride({**TIME_ONLY, "transit_ln_path_size": -1.0})
    assert logsum_of(result) == pytest.approx([25.0 - 0.5 * math.log(4 / 3)], rel=1e-12)


# What is no route.
def test_nobody_leaves_a_line_and_boards_it_again_at_the_same_stop():
    # Line A, every 10 min, calls S1, S2, S3 (10 and 8 min); O on S1's node, D on S3's, 5 and 4 km of walk links.
    # Three routes: the whole ride (5 + 18 = 23 min); leaving at S2 and walking 50 min (65); walking 62.5 min to S2
    # and riding from there (75.5). Leaving at S2 and boarding there again (28 min) is none.
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 9000}, {"A": (10.0, 0.0, ["S1", "S2", "S3"], [10.0, 8.0])})
    assert run(network, transit, ROW, routes="logit").routes["legs"].tolist() == ["A:S1>S3", "A:S1>S2", "A:S2>S3"]


def test_a_route_may_walk_before_and_after_its_ride():
    # The same three routes cost 23, 65 and 75.5 min.
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 9000}, {"A": (10.0, 0.0, ["S1", "S2", "S3"], [10.0, 8.0])})
    assert run(network, transit, ROW, routes="logit").routes["cost"].tolist() == pytest.approx([23.0, 65.0, 75.5], rel=1e-12)


def test_routes_on_one_line_share_the_segments_they_both_ride():
    # The whole ride shares each of its two segments with one other route; each of the others rides one shared
    # segment: path size 1 / 2 for all three.
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 9000}, {"A": (10.0, 0.0, ["S1", "S2", "S3"], [10.0, 8.0])})
    assert run(network, transit, ROW, routes="logit").routes["path_size"].tolist() == pytest.approx([0.5, 0.5, 0.5], rel=1e-12)


def test_a_pair_joined_on_foot_only_has_no_route():
    network = network_of({"n1": 0, "n2": 240, "n3": 9000}, [("n1", "n2", True), ("n2", "n3", False)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S3": 9000}, {"A": (10.0, 0.0, ["S1", "S3"], [9.0])})
    assert np.isinf(cost(run(network, transit, ROW, routes="logit"))[0])


def test_a_pair_without_a_route_is_counted():
    network = network_of({"n1": 0, "n2": 240, "n3": 9000}, [("n1", "n2", True), ("n2", "n3", False)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S3": 9000}, {"A": (10.0, 0.0, ["S1", "S3"], [9.0])})
    assert run(network, transit, ROW, routes="logit").record["found"]["modes"]["transit"]["trips_without_route_per_h"] == 100.0


def test_no_walk_of_a_route_passes_through_another_zones_centroid():
    # The transfer walk of the journey with one transfer leads through the centroid c: there is then no route.
    points = {"n1": 0, "n2": 5000, "c": 5120, "n3": 5240, "n4": 9000, "n5": 9400}
    walks = [("n1", "n2", False), ("n2", "c", True), ("c", "n3", True), ("n4", "n5", False)]
    network = network_of(points, walks, {"O": "n1", "D": "n5", "C": "c"}, closed=("c",))
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 5240, "S4": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S3", "S4"], [8.0])})
    assert np.isinf(cost(run(network, transit, JOURNEY, PRICED, routes="logit"))[0])


# A route is never at one stop twice. Stops S1, S2, S3 in a row, each on a node of its own with no walk between
# them; line E calls S1, S2, S3 and line W calls S3, S2, S1, both every 4 min, 1 min a ride. O on S1's node, D on
# S2's. Riding on to S3 and back to S2 is no route: the pair has one route, E from S1 to S2.
def past_and_back():
    points = {"n1": 0, "n2": 50_000, "n3": 100_000, "x1": 10, "x2": 50_010, "x3": 100_010}
    network = network_of(points, [("n1", "x1", True), ("n2", "x2", True), ("n3", "x3", True)], {"O": "n1", "D": "n2"})
    lines = {"E": (4.0, 0.0, ["S1", "S2", "S3"], [1.0, 1.0]), "W": (4.0, 0.0, ["S3", "S2", "S1"], [1.0, 1.0])}
    priced = {"transit_in_vehicle_min": 0.1, "transit_first_wait_min": 0.145, "transit_transfer_wait_min": 0.145, "transit_transfers": 0.5}
    return run(network, transit_of(network, {"S1": 0, "S2": 50_000, "S3": 100_000}, lines), ROW, priced, routes="logit")


def test_riding_past_a_stop_and_coming_back_is_no_route():
    assert past_and_back().routes["legs"].tolist() == ["E:S1>S2"]


def test_the_cost_of_a_pair_with_one_route_is_that_routes_cost():
    # A wait of 2 min at 0.145 and a ride of 1 min at 0.1: 0.39.
    assert cost(past_and_back()) == pytest.approx([0.39], rel=1e-12)


# A line that is at a stop at two of its calls can be left at one and boarded at the other.
def ring(calls, times, origin, destination, **settings):
    points = {name.lower(): 50_000 * i for i, name in enumerate(sorted(set(calls)))}
    network = network_of({**points, "x": -10}, [(name, "x", False) for name in points], {"O": origin.lower(), "D": destination.lower()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        transit = transit_of(network, {name.upper(): x for name, x in points.items()}, {"L": (10.0, 0.0, list(calls), list(times))})
    return run(network, transit, ROW, **settings)


def test_a_ring_line_is_ridden_across_its_end():
    # Line L calls A, B, C, A, 3 min a ride, every 10 min. C to B: a wait of 5, C to A in 3, a wait of 5 for the
    # line's first call, A to B in 3: 16 min.
    assert cost(ring("ABCA", (3.0, 3.0, 3.0), "C", "B", routes="logit", route_set_size=1)) == pytest.approx([16.0], rel=1e-12)


def test_the_strategies_give_the_same_cost_across_a_ring_lines_end():
    assert cost(ring("ABCA", (3.0, 3.0, 3.0), "C", "B")) == pytest.approx([16.0], rel=1e-12)


def test_a_line_that_is_back_at_a_stop_can_be_left_there_and_boarded_at_its_later_call():
    # Line L calls P, S, T, S, U with rides of 3, 20, 20 and 3 min. P to U: leave at S and board the later call
    # there: 5 + 3 + 5 + 3 = 16 min. (Staying on round the loop would be at S twice.)
    assert cost(ring("PSTSU", (3.0, 20.0, 20.0, 3.0), "P", "U", routes="logit", route_set_size=1)) == pytest.approx([16.0], rel=1e-12)


def test_staying_on_board_round_a_lines_own_loop_is_one_ride():
    # The same line with a loop of 1 + 1 min: staying on board is 5 + 3 + 2 + 3 = 13 min, cheaper than leaving
    # at S and waiting 5 min for the later call (16).
    assert cost(ring("PSTSU", (3.0, 1.0, 1.0, 3.0), "P", "U", routes="logit", route_set_size=1)) == pytest.approx([13.0], rel=1e-12)


def test_the_riders_round_a_loop_are_counted_on_each_of_its_segments():
    lines = ring("PSTSU", (3.0, 1.0, 1.0, 3.0), "P", "U", routes="logit", route_set_size=1).lines
    assert lines["flow"].tolist() == [100.0, 100.0, 100.0, 100.0, 0.0]


def test_staying_on_board_round_two_loops_at_one_stop_is_one_ride():
    # Line L calls P, S, T, S, V, S, U with rides of 3, 1, 1, 1, 1 and 3 min: staying on board through S three
    # times is 5 + 10 = 15 min.
    assert cost(ring("PSTSVSU", (3.0, 1.0, 1.0, 1.0, 1.0, 3.0), "P", "U", routes="logit", route_set_size=1)) == pytest.approx([15.0], rel=1e-12)


def test_who_boards_at_a_stop_that_the_line_comes_back_to_boards_the_later_call():
    # Line L calls P, S, T, S, U with rides of 3, 1, 1 and 3 min. From S to U there is one route: boarding the
    # later call at S (a wait of 5 min and 3 min). Boarding the first call and riding the loop (10 min) would be
    # at S twice, by one and the same vehicle.
    routes = ring("PSTSU", (3.0, 1.0, 1.0, 3.0), "S", "U", routes="logit").routes
    assert (routes["legs"].tolist(), routes["cost"].tolist()) == (["L:S>U"], [8.0])


def test_a_rider_round_one_loop_can_alight_inside_the_next():
    # Line L calls P, S, T, S, V, S, U, 3 min to S and 1 min a ride after. P to V: stay on board round the first
    # loop and alight at V: 5 + 3 + 2 + 1 = 11 min.
    assert cost(ring("PSTSVSU", (3.0, 1.0, 1.0, 1.0, 1.0, 3.0), "P", "V", routes="logit", route_set_size=1)) == pytest.approx([11.0], rel=1e-12)


def test_a_long_corridor_of_stops_is_searched_in_little_time_and_memory():
    # Fourteen stops 5 km apart; four lines run out along them and one back, each every 10 min, 5 min a hop. O is
    # at the first stop and D 400 m along the corridor. By hand: a line out one hop and 4.6 km back on foot
    # (5 + 5 + 57.5 = 67.5 min, four lines); 5 km on foot to the second stop and the line back (62.5 + 5 + 5 + 5 =
    # 77.5); a line out two hops and 9.6 km on foot (5 + 10 + 120 = 135). Coming back by another ride is no route.
    points = {"n0": 0, "d": 400, **{f"n{i}": 5000 * i for i in range(1, 14)}}
    order = sorted(points, key=points.get)
    network = network_of(points, [(a, b, True) for a, b in zip(order, order[1:])], {"O": "n0", "D": "d"})
    stops = [f"S{i}" for i in range(14)]
    lines = {f"out{i}": (10.0, 0.0, stops, [5.0] * 13) for i in range(4)}
    lines["back"] = (10.0, 0.0, stops[::-1], [5.0] * 13)
    transit = transit_of(network, {f"S{i}": 5000 * i for i in range(14)}, lines)
    costs = run(network, transit, ROW, routes="logit").routes["cost"].tolist()
    assert costs == pytest.approx([67.5] * 4 + [77.5, 135.0], rel=1e-12)


# A mesh of lines: fifteen stops in a row 5 km apart and a line each way between every two of them (210 lines, each
# every 10 min, 3 min a ride). O is 100 m before the first stop and D on its node, so both walk to the first stop
# for next to nothing, and a ride from any stop back to it is cheap but makes no route. With `walks` the stops'
# nodes are joined on foot, each to the next; without, no stop is reached on foot from another.
@functools.cache
def mesh_of_lines(walks):
    """The result of the logit among routes on the mesh, and the seconds the assignment took."""
    stops = [f"S{i}" for i in range(15)]
    points = {"o": -100, **{f"n{i}": 5000 * i for i in range(15)}}
    if walks:
        links = [("o", "n0", True)] + [(f"n{i}", f"n{i + 1}", True) for i in range(14)]
    else:
        points.update({f"x{i}": 5000 * i + 10 for i in range(15)})
        links = [("o", "n0", True)] + [(f"n{i}", f"x{i}", True) for i in range(15)]
    network = network_of(points, links, {"O": "o", "D": "n0"})
    lines = {f"{a}{b}": (10.0, 0.0, [a, b], [3.0]) for a in stops for b in stops if a != b}
    transit = transit_of(network, {f"S{i}": 5000 * i for i in range(15)}, lines)
    started = time.perf_counter()
    result = run(network, transit, ROW, routes="logit")
    return result, time.perf_counter() - started


def test_a_pair_that_must_board_and_leave_at_one_stop_has_no_route_in_a_mesh_of_lines():
    # Without walks between the stops, O walks only to the first stop and D is walked to only from it: every route
    # would be at that stop twice.
    assert len(mesh_of_lines(walks=False)[0].routes) == 0


def test_the_routes_of_a_mesh_of_lines_cost_what_they_cost_by_hand():
    # With walks, two routes at 71.75 min: 100 m to the first stop (1.25), a wait of 5, a ride of 3 to the second
    # stop and 5 km back on foot (62.5); or 5.1 km on foot to the second stop (63.75), a wait of 5 and a ride of 3
    # back. Then each of the two by one more stop in between, 5 + 3 more: 79.75, twenty-six routes.
    assert mesh_of_lines(walks=True)[0].routes["cost"].tolist() == pytest.approx([71.75] * 2 + [79.75] * 4, rel=1e-12)


@pytest.mark.parametrize("walks", [False, True])
def test_a_mesh_of_lines_is_searched_in_little_time(walks):
    # The ways through the mesh are as many as the orders of its stops, and by the plain cost to go each is one
    # ride from the destination. Counted only by node and stops reached they took 8 to 30 s and 1 to 2 GB here;
    # with the cost to go without each stop reached they take hundredths of a second.
    assert mesh_of_lines(walks)[1] < 2.0


def test_six_routes_are_found_however_many_cheaper_ways_come_back_to_a_stop():
    # O on n1, D on n2 400 m away, stop S on n1; stop F on n3, 9 km from n1. Four lines run from S to F and four
    # back, each every 10 min in 10 min. Riding out and back (35 min, 16 ways and more) is at S twice. The eight
    # routes: a line out and 9.4 km on foot, or 9 km on foot and a line back and 400 m on foot, each 132.5 min.
    network = network_of({"n1": 0, "n2": 400, "n3": -9000}, [("n1", "n2", True), ("n1", "n3", True)], {"O": "n1", "D": "n2"})
    lines = {f"out{i}": (10.0, 0.0, ["S", "F"], [10.0]) for i in range(4)}
    lines.update({f"back{i}": (10.0, 0.0, ["F", "S"], [10.0]) for i in range(4)})
    transit = transit_of(network, {"S": 0, "F": -9000}, lines)
    assert run(network, transit, ROW, routes="logit").routes["cost"].tolist() == pytest.approx([132.5] * 6, rel=1e-12)


# The cheapest routes against every route listed in the test. Stops 0 to 4 stand on nodes in a row, 400 m apart,
# with walk links both ways (5 min a link); a zone on every node. A route here is a list of rides (line, call
# boarded, call left) that is never at one stop twice; its cost is summed by hand from PRICED.
def random_lines(seed):
    rng = np.random.default_rng(seed)
    lines = {}
    for name in "ABC"[: int(rng.integers(2, 4))]:
        calls = [int(stop) for stop in rng.choice(5, int(rng.integers(2, 5)), replace=False)]
        lines[name] = (float(rng.integers(4, 21)), float(rng.integers(0, 3)), calls, [float(t) for t in rng.integers(1, 9, len(calls) - 1)])
    return lines


def every_route(lines, origin, destination, prices=PRICED, spread=1):
    """The cost of every route from the node `origin` to the node `destination`; stop s stands on the node
    `spread` * s, and the class pays `prices`."""
    found = []
    PRICED = prices  # the names below are the coefficients' own
    lines = {name: (h, f, [spread * c for c in calls], t) for name, (h, f, calls, t) in lines.items()}

    def extend(stops, spent, last, left=None):
        for name, (headway, fare, calls, times) in lines.items():
            for i in range(len(calls) - 1):
                if (name, i) == left:
                    continue  # boarding the call just left is staying on board: the longer ride, listed already
                walk = 5.0 * abs(calls[i] - last)
                if not stops:  # the first ride: the access walk and the first wait
                    start = spent + PRICED["transit_access_min"] * walk + PRICED["transit_first_wait_min"] * 0.5 * headway
                else:  # a later ride: the transfer, the transfer walk if the stop is another, the later wait
                    start = spent + PRICED["transit_transfers"] + PRICED["transit_transfer_walk_min"] * walk + PRICED["transit_transfer_wait_min"] * 0.5 * headway
                start += PRICED["transit_fare_eur"] * fare
                for j in range(i + 1, len(calls)):
                    ride = calls[i : j + 1]
                    new = ride[1:] if stops and stops[-1] == ride[0] else ride
                    if set(new) & set(stops):
                        continue  # at one stop twice
                    after = start + PRICED["transit_in_vehicle_min"] * sum(times[i:j])
                    found.append(after + PRICED["transit_egress_min"] * 5.0 * abs(calls[j] - destination))
                    extend(stops + new, after, calls[j], (name, j))

    extend([], 0.0, origin)
    return sorted(found)


@pytest.mark.parametrize("seed", range(20))
def test_the_six_cheapest_routes_cost_what_listing_every_route_gives(seed):
    lines = random_lines(seed)
    network = network_of({f"n{i}": 400 * i for i in range(5)}, [(f"n{i}", f"n{i + 1}", True) for i in range(4)], {f"Z{i}": f"n{i}" for i in range(5)})
    transit = transit_of(network, {str(i): 400 * i for i in range(5)}, {name: (h, f, [str(c) for c in calls], t) for name, (h, f, calls, t) in lines.items()})
    rows = [(f"Z{o}", f"Z{d}", "everyone", "transit", 10.0) for o in range(5) for d in range(5) if o != d]
    routes = run(network, transit, rows, PRICED, routes="logit").routes
    for (o, d), its in routes.groupby(["origin", "destination"], sort=False):
        assert its["cost"].tolist() == pytest.approx(every_route(lines, int(o[1]), int(d[1]))[:6], rel=1e-9)


def test_two_classes_whose_costs_differ_only_on_the_lines_have_each_their_own_routes():
    """61 zones on a row of nodes and five stops on every fifteenth node: 610 arcs are walks, the same for both
    classes, before the first arc of a line. The hasty class pays five times as much per minute of a first wait."""
    lines = random_lines(3)
    network = network_of({f"n{i}": 400 * i for i in range(61)}, [(f"n{i}", f"n{i + 1}", True) for i in range(60)], {f"Z{i}": f"n{i}" for i in range(61)})
    transit = transit_of(network, {str(i): 6000 * i for i in range(5)}, {name: (h, f, [str(c) for c in calls], t) for name, (h, f, calls, t) in lines.items()})
    hasty = {**PRICED, "transit_first_wait_min": 5 * PRICED["transit_first_wait_min"]}
    classes = omn.Classes({"calm": {"coefficients": PRICED}, "hasty": {"coefficients": hasty}})
    rows = [(f"Z{o}", f"Z{d}", name, "transit", 10.0) for o in (0, 20, 40, 60) for d in (10, 30, 50) for name in ("calm", "hasty")]
    demand = omn.Demand.from_table(pd.DataFrame(rows, columns=DEMAND_COLUMNS), network)
    routes = omn.assign_transit(network, transit, demand, classes, routes="logit").routes
    for (o, d, name), its in routes.groupby(["origin", "destination", "class_id"], sort=False):
        expected = every_route(lines, int(o[1:]), int(d[1:]), PRICED if name == "calm" else hasty, spread=15)[:6]
        assert its["cost"].tolist() == pytest.approx(expected, rel=1e-9)


# Properties of the routes, on the built-in case DOTNET (41 zones, 14 lines).
@pytest.fixture(scope="module")
def dotnet():
    case = omn.case("dotnet")
    table = case.demand.table
    rows = table[(table["class_id"] == "transit") & table["modes"].str.contains("transit")].assign(modes="transit")
    return case, omn.Demand.from_table(rows, case.network)


def logit_on(dotnet, **settings):
    case, demand = dotnet
    return omn.assign_transit(case.network, case.transit, demand, case.classes, routes="logit", **settings)


def test_the_flows_of_a_pairs_routes_sum_to_its_trips(dotnet):
    result = logit_on(dotnet)
    trips = dotnet[1].table.groupby(["origin", "destination"])["trips_per_h"].sum()
    flows = result.routes.groupby(["origin", "destination"])["flow"].sum()
    assert flows.reindex(trips.index).to_numpy() == pytest.approx(trips.to_numpy(), rel=1e-9)


def test_the_routes_of_a_pair_are_listed_cheapest_first(dotnet):
    routes = logit_on(dotnet).routes
    assert (routes.groupby(["origin", "destination"])["cost"].diff().dropna() >= -1e-12).all()


def test_the_routes_for_five_are_among_the_routes_for_six(dotnet):
    """(Which of several routes of equal cost takes the last place is fixed, but follows no rule to rely on.)"""
    five, six = logit_on(dotnet, route_set_size=5).routes, logit_on(dotnet, route_set_size=6).routes
    of_six = set(zip(six["origin"], six["destination"], six["legs"]))
    assert all(route in of_six for route in zip(five["origin"], five["destination"], five["legs"]))


def stops_of_a_route(legs, calls_of_line):
    """The stops a route is at, in order, from its `legs` text and the lines' calls: every call of each ride, a
    stop where the route changes from one ride to the next counted once."""
    stops = []
    for leg in legs.split(";"):
        line, ends = leg.rsplit(":", 1)
        boarded, left = ends.split(">")
        its = calls_of_line[line]
        # The ride: from a call at the stop boarded to the next call at the stop left.
        start = next(i for i, stop in enumerate(its[:-1]) if stop == boarded and left in its[i + 1 :])
        ride = its[start : start + 1 + its[start + 1 :].index(left) + 1]
        stops += ride[1:] if stops and stops[-1] == ride[0] else ride
    return stops


def test_no_route_is_at_one_stop_twice(dotnet):
    calls = dotnet[0].transit.line_stops.sort_values(["line_id", "sequence"])
    calls_of_line = {line: its["stop_id"].tolist() for line, its in calls.groupby("line_id")}
    for legs in logit_on(dotnet).routes["legs"]:
        stops = stops_of_a_route(legs, calls_of_line)
        assert len(set(stops)) == len(stops), legs


def test_riders_add_up_along_every_line(dotnet):
    """The riders leaving a call are those arriving, plus the boardings, minus the alightings."""
    lines = logit_on(dotnet).lines
    for _, its in lines.groupby("line_id", sort=False):
        arriving = np.concatenate([[0.0], its["flow"].to_numpy()[:-1]])
        assert its["flow"].to_numpy() == pytest.approx(arriving + its["boardings"].to_numpy() - its["alightings"].to_numpy(), abs=1e-9)


@pytest.mark.parametrize("threads", [1, 8])
def test_the_tables_are_identical_at_any_number_of_threads(dotnet, threads):
    one, other = logit_on(dotnet, threads=2), logit_on(dotnet, threads=threads)
    pd.testing.assert_frame_equal(one.routes, other.routes)
    pd.testing.assert_frame_equal(one.lines, other.lines)


def test_the_cheapest_route_costs_what_networkx_finds_on_the_layered_graph(dotnet):
    """The graph of stops takes every walk as one arc at its least time. The layered graph of the strategies holds
    every walk link, three times. With each line waited for on its own (the wait put on its boarding arcs), the
    least cost that networkx finds there is the cost of the cheapest route here, for 40 pairs."""
    case, demand = dotnet
    result = logit_on(dotnet, route_set_size=1)
    layers = layered.layers_of(case.network, case.transit)
    arc_cost, wait = layers.costs_of(case.classes, "transit", 0.5)
    graph = nx.DiGraph()
    for a, b, value, frequency in zip(layers.arc_from.tolist(), layers.arc_to.tolist(), arc_cost, layers.frequency):
        value = value + (wait[a] / frequency if np.isfinite(frequency) else 0.0)
        if not graph.has_edge(a, b) or graph[a][b]["weight"] > value:
            graph.add_edge(a, b, weight=float(value))
    node = pd.Series(np.arange(len(case.network.nodes)), index=case.network.nodes["node_id"].to_numpy())
    zone_node = case.network.zones.set_index("zone_id")["node_id"]
    picked = result.skims.sample(40, random_state=1)
    expected = [
        nx.dijkstra_path_length(graph, int(node[zone_node[o]]), 2 * layers.n_network_nodes + int(node[zone_node[d]]))
        for o, d in zip(picked["origin"], picked["destination"])
    ]
    assert picked["cost"].to_numpy() == pytest.approx(expected, rel=1e-9)


# Settings.
def test_a_way_to_assign_transit_that_does_not_exist_is_refused():
    network, transit = one_transfer()
    with pytest.raises(ValueError, match="routes is 'fastest'"):
        run(network, transit, JOURNEY, routes="fastest")


@pytest.mark.parametrize("count", [0, 2.5, True])
def test_a_number_of_routes_that_is_not_a_whole_number_above_zero_is_refused(count):
    network, transit = one_transfer()
    with pytest.raises(ValueError, match="max_routes"):
        run(network, transit, JOURNEY, routes="logit", max_routes=count)


def test_a_scale_of_zero_is_refused():
    network, transit = one_transfer()
    with pytest.raises(ValueError, match="nest_scale"):
        run(network, transit, JOURNEY, routes="logit", nest_scale=0.0)


def test_the_record_of_a_run_by_strategies_holds_the_settings_its_skims_read():
    # The skims give the cheapest routes and their logsum: they read route_set_size, max_routes and nest_scale.
    network, transit = one_transfer()
    assert sorted(run(network, transit, JOURNEY).record["settings"]) == ["max_routes", "nest_scale", "route_set_size", "routes", "skim_pairs", "threads", "tie_tolerance", "wait_factor"]


def test_the_record_of_a_run_by_routes_holds_their_number_and_scale():
    network, transit = one_transfer()
    settings = run(network, transit, JOURNEY, routes="logit", route_set_size=3).record["settings"]
    assert (settings["routes"], settings["route_set_size"], settings["nest_scale"]) == ("logit", 3, 0.5)


def test_a_run_by_strategies_has_no_routes_table():
    network, transit = one_transfer()
    assert run(network, transit, JOURNEY).routes is None


# Classes, zones and changed networks.
def test_each_class_pays_its_own_coefficients_on_its_routes():
    # One line every 10 min riding 10 min: class a at 1 per minute pays 15, class b rides at 2 and pays 25.
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0])})
    time_only = {name: 1.0 for name in PRICED if name.endswith("_min")}
    classes = omn.Classes({"a": {"coefficients": time_only}, "b": {"coefficients": {**time_only, "transit_in_vehicle_min": 2.0}}})
    rows = [("O", "D", "a", "transit", 30.0), ("O", "D", "b", "transit", 100.0)]
    demand = omn.Demand.from_table(pd.DataFrame(rows, columns=DEMAND_COLUMNS), network)
    skims = omn.assign_transit(network, transit, demand, classes, routes="logit", route_set_size=1).skims.set_index("class_id")["cost"]
    assert [skims["a"], skims["b"]] == pytest.approx([15.0, 25.0], rel=1e-12)


def test_a_changed_walking_speed_is_followed_by_the_next_run_by_routes():
    # 400 m on foot, a wait of 5 min, a ride of 4 min: 14 min at 4.8 km/h, then 19 min at 2.4 km/h.
    network = network_of({"n1": 0, "n2": 400, "n3": 9000}, [("n1", "n2", True), ("n2", "n3", True)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S2": 400, "S3": 9000}, {"A": (10.0, 0.0, ["S2", "S3"], [4.0])})
    run(network, transit, ROW, routes="logit", route_set_size=1)
    network.walk_speed = 2.4
    assert cost(run(network, transit, ROW, routes="logit", route_set_size=1)) == pytest.approx([19.0], rel=1e-12)


def test_the_gap_between_a_stop_and_its_node_is_walked_on_a_route():
    # S1 stands 96 m north of n1 (1.2 min): 1.2 + a wait of 5 + a ride of 10 = 16.2.
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    stop_table = pd.DataFrame({"stop_id": ["S1", "S2"], "x_m": [0.0, 9000.0], "y_m": [96.0, 0.0]})
    lines = pd.DataFrame({"line_id": ["A"], "headway_min": [10.0]})
    calls = pd.DataFrame({"line_id": "A", "sequence": [0, 1], "stop_id": ["S1", "S2"], "time_to_next_min": [10.0, np.nan]})
    transit = omn.Transit.from_tables(lines, calls, stop_table, network)
    assert cost(run(network, transit, ROW, routes="logit", route_set_size=1)) == pytest.approx([16.2], rel=1e-12)


def test_lines_of_which_no_call_is_joined_give_no_route():
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        transit = transit_of(network, {"S1": 30_000, "S2": 40_000}, {"A": (10.0, 0.0, ["S1", "S2"], [5.0])})
    assert np.isinf(cost(run(network, transit, ROW, routes="logit"))[0])


# More of the walks, the waits and the tables.
def test_the_gap_of_a_stop_is_walked_at_the_networks_walking_speed_on_a_route():
    # S1 stands 96 m north of n1. At 2.4 km/h the gap takes 2.4 min: 2.4 + a wait of 5 + a ride of 10 = 17.4.
    nodes = pd.DataFrame({"node_id": ["n1", "n2"], "x_m": [0.0, 9000.0], "y_m": 0.0})
    links = pd.DataFrame({"link_id": ["a", "b"], "upstream": ["n1", "n2"], "downstream": ["n2", "n1"], "modes": "walk"})
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["n1", "n2"]}), walk_speed=2.4)
    stop_table = pd.DataFrame({"stop_id": ["S1", "S2"], "x_m": [0.0, 9000.0], "y_m": [96.0, 0.0]})
    calls = pd.DataFrame({"line_id": "A", "sequence": [0, 1], "stop_id": ["S1", "S2"], "time_to_next_min": [10.0, np.nan]})
    transit = omn.Transit.from_tables(pd.DataFrame({"line_id": ["A"], "headway_min": [10.0]}), calls, stop_table, network)
    assert cost(run(network, transit, ROW, routes="logit", route_set_size=1)) == pytest.approx([17.4], rel=1e-12)


def test_a_transfer_between_two_stops_on_one_node_walks_their_gaps_only():
    # Line A ends at S2, on node n2; line B starts at S3, which stands 96 m north of n2 and is joined to it. The
    # transfer walk is S3's gap, 1.2 min at 4: 4.8 on top of 7.5 + 10 + 25 + 7 + 8 = 57.5.
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    stop_table = pd.DataFrame({"stop_id": ["S1", "S2", "S3", "S4"], "x_m": [0.0, 5000.0, 5000.0, 9000.0], "y_m": [0.0, 0.0, 96.0, 0.0]})
    lines = pd.DataFrame({"line_id": ["A", "B"], "headway_min": [10.0, 20.0]})
    calls = pd.DataFrame({"line_id": ["A", "A", "B", "B"], "sequence": [0, 1, 0, 1], "stop_id": ["S1", "S2", "S3", "S4"], "time_to_next_min": [10.0, np.nan, 8.0, np.nan]})
    transit = omn.Transit.from_tables(lines, calls, stop_table, network)
    assert cost(run(network, transit, JOURNEY, PRICED, routes="logit", route_set_size=1)) == pytest.approx([62.3], rel=1e-12)


def test_the_wait_factor_counts_at_a_later_boarding_too():
    # The journey with one transfer at a factor of 1: the first wait 10 min at 1.5 and the second 20 min at 2.5,
    # 7.5 and 25 more than the 84.5 at a factor of 0.5.
    network, transit = one_transfer()
    assert cost(run(network, transit, JOURNEY, PRICED, routes="logit", route_set_size=1, wait_factor=1.0)) == pytest.approx([117.0], rel=1e-12)


def test_a_coefficient_below_zero_is_refused_under_the_logit_too():
    network, transit = one_transfer()
    with pytest.raises(ValueError, match="class 'everyone' has the coefficient 'transit_egress_min' of -1"):
        run(network, transit, JOURNEY, {**PRICED, "transit_egress_min": -1.0}, routes="logit")


def test_two_demand_rows_of_one_pair_are_assigned_together():
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0])})
    result = run(network, transit, [("O", "D", "everyone", "transit", 100.0), ("O", "D", "everyone", "transit;walk", 40.0)], routes="logit")
    assert result.routes["flow"].tolist() == [140.0]


def test_the_routes_table_gives_each_routes_riding_minutes():
    assert two_lines().routes["in_vehicle_min"].tolist() == [10.0, 12.0]


def test_the_routes_of_a_pair_are_numbered_from_0():
    assert two_lines().routes["route"].tolist() == [0, 1]


def test_a_routes_table_without_a_route_has_its_columns():
    network = network_of({"n1": 0, "n2": 240, "n3": 9000}, [("n1", "n2", True), ("n2", "n3", False)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S3": 9000}, {"A": (10.0, 0.0, ["S1", "S3"], [9.0])})
    routes = run(network, transit, ROW, routes="logit").routes
    assert (len(routes), routes.columns.tolist()[4:7]) == (0, ["route", "legs", "in_vehicle_min"])


def test_a_transit_routes_table_cannot_be_drawn_as_links():
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0])})
    with pytest.raises(ValueError, match="no column 'links'"):
        omn.plot.routes(network, run(network, transit, ROW, routes="logit").routes)


# Routes of equal cost and unequal path size. Line L from S1 to S2 in 10 min, then M or N on to S3 in 5 min; and
# line X from S1 to S3 in 20 min; all every 10 min. Each route costs 25 min. L then M and L then N share L's ride
# (path size 2 / 3 each); X shares nothing (1). With the class's path-size coefficient at -1 the shares follow
# the path sizes: 2 / 7, 2 / 7 and 3 / 7.
def test_among_routes_of_equal_cost_the_shares_follow_the_path_sizes():
    network = network_of({"n1": 0, "n2": 50_000, "n3": 100_000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    lines = {"L": (10.0, 0.0, ["S1", "S2"], [10.0]), "M": (10.0, 0.0, ["S2", "S3"], [5.0]), "N": (10.0, 0.0, ["S2", "S3"], [5.0]), "X": (10.0, 0.0, ["S1", "S3"], [20.0])}
    transit = transit_of(network, {"S1": 0, "S2": 50_000, "S3": 100_000}, lines)
    path_size_on = {**TIME_ONLY, "transit_ln_path_size": -1.0}
    routes = run(network, transit, ROW, path_size_on, routes="logit", route_set_size=3).routes.set_index("legs")["probability"]
    assert [routes["L:S1>S2;M:S2>S3"], routes["L:S1>S2;N:S2>S3"], routes["X:S1>S3"]] == pytest.approx([2 / 7, 2 / 7, 3 / 7], rel=1e-12)


def test_no_egress_walk_passes_through_another_zones_centroid():
    # The last walk of the journey with one transfer leads through the centroid c: there is then no route.
    points = {"n1": 0, "n2": 5000, "n3": 5240, "n4": 9000, "c": 9200, "n5": 9400}
    walks = [("n1", "n2", False), ("n2", "n3", False), ("n4", "c", True), ("c", "n5", True)]
    network = network_of(points, walks, {"O": "n1", "D": "n5", "C": "c"}, closed=("c",))
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 5240, "S4": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S3", "S4"], [8.0])})
    assert np.isinf(cost(run(network, transit, JOURNEY, PRICED, routes="logit"))[0])


# A stop whose node has become a centroid in a changed copy of the network is walked to only from that node itself,
# under both ways. Nodes n0, n1, n2; O on n0 and P on n1; stop S1 on n1, S2 on n2; line A every 10 min, 10 min.
def onto_a_centroid(origin, routes):
    def network(closed):
        return network_of({"n0": 0, "n1": 240, "n2": 9000}, [("n0", "n1", True), ("n1", "n2", False)], {"O": "n0", "P": "n1", "D": "n2"}, closed=closed)

    transit = transit_of(network(()), {"S1": 240, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0])})
    return cost(run(network(("n1",)), transit, [(origin, "D", "everyone", "transit", 100.0)], routes=routes))[0]


@pytest.mark.parametrize("routes", ["strategies", "logit"])
def test_a_stop_on_another_zones_centroid_is_not_walked_to(routes):
    assert np.isinf(onto_a_centroid("O", routes))


@pytest.mark.parametrize("routes", ["strategies", "logit"])
def test_a_stop_on_the_zones_own_centroid_is_boarded_from_there(routes):
    # A wait of 5 min and a ride of 10 min.
    assert onto_a_centroid("P", routes) == pytest.approx(15.0, rel=1e-12)


@pytest.mark.parametrize("routes", ["strategies", "logit"])
def test_a_stop_on_another_zones_centroid_is_not_walked_from(routes):
    # Line A from S1 (on n0, where O is) to S2 on n1; zone D on n2, 400 m on. In the changed copy n1 is the centroid
    # of zone P: nobody walks on from the stop there.
    def network(closed):
        return network_of({"n0": 0, "n1": 9000, "n2": 9400}, [("n0", "n1", False), ("n1", "n2", True)], {"O": "n0", "P": "n1", "D": "n2"}, closed=closed)

    transit = transit_of(network(()), {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0])})
    assert np.isinf(cost(run(network(("n1",)), transit, ROW, routes=routes))[0])


@pytest.mark.parametrize("routes", ["strategies", "logit"])
@pytest.mark.parametrize("closed", ["n2", "n3"])
def test_no_transfer_walk_starts_or_ends_at_a_stop_on_another_zones_centroid(routes, closed):
    # The journey with one transfer walks from S2 on n2 to S3 on n3. In a changed copy one of the two nodes is the
    # centroid of a zone of its own: there is then no journey.
    def network(shut):
        points = {"n1": 0, "n2": 5000, "n3": 5240, "n4": 9000, "n5": 9400}
        walks = [("n1", "n2", False), ("n2", "n3", False), ("n4", "n5", False)]
        return network_of(points, walks, {"O": "n1", "D": "n5", "C": closed}, closed=shut)

    lines = {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S3", "S4"], [8.0])}
    transit = transit_of(network(()), {"S1": 0, "S2": 5000, "S3": 5240, "S4": 9000}, lines)
    assert np.isinf(cost(run(network((closed,)), transit, JOURNEY, PRICED, routes=routes))[0])


@pytest.mark.parametrize("routes", ["strategies", "logit"])
def test_two_stops_on_one_centroid_are_changed_between(routes):
    # Line A ends at S2 and line B starts at S3; both stops stand on n2, which in the changed copy is the centroid
    # of zone C. Changing there needs no walk through the centroid: 5 + 10 + 10 + 8 = 33 min.
    def network(shut):
        return network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3", "C": "n2"}, closed=shut)

    lines = {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S3", "S4"], [8.0])}
    transit = transit_of(network(()), {"S1": 0, "S2": 5000, "S3": 5000, "S4": 9000}, lines)
    assert cost(run(network(("n2",)), transit, JOURNEY, routes=routes)) == pytest.approx([33.0], rel=1e-12)


def test_a_wait_factor_below_zero_is_refused():
    network, transit = one_transfer()
    with pytest.raises(ValueError, match="wait_factor"):
        run(network, transit, JOURNEY, routes="logit", wait_factor=-0.5)


def test_a_routes_table_without_a_row_keeps_the_kinds_of_its_columns():
    network = network_of({"n1": 0, "n2": 240, "n3": 9000}, [("n1", "n2", True), ("n2", "n3", False)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S3": 9000}, {"A": (10.0, 0.0, ["S1", "S3"], [9.0])})
    kinds = run(network, transit, ROW, routes="logit").routes.dtypes
    assert (kinds["route"].kind, kinds["in_vehicle_min"].kind, kinds["flow"].kind) == ("i", "f", "f")


# What is kept between runs.
def test_two_networks_in_use_at_once_have_each_their_own_routes():
    # The walk from n1 to the stop on n2 takes 20 min on one network and 1 min on the other; both are kept and
    # used in turn: 20 + 9, 1 + 9, and 20 + 9 again.
    base = network_of({"n1": 0, "n2": 400, "n3": 9000}, [("n1", "n2", True), ("n2", "n3", True)], {"O": "n1", "D": "n3"})
    transit = transit_of(base, {"S2": 400, "S3": 9000}, {"A": (10.0, 0.0, ["S2", "S3"], [4.0])})
    slow, fast = base.with_column("walk_time_min", [20.0] * 4), base.with_column("walk_time_min", [1.0] * 4)
    found = [cost(run(network, transit, ROW, routes="logit", route_set_size=1))[0] for network in (slow, fast, slow)]
    assert found == pytest.approx([29.0, 10.0, 29.0], rel=1e-12)



def test_the_same_lines_on_changed_networks_have_each_networks_own_routes():
    # Zone O on n1; S2 on n2; line A every 10 min from S2 to S3 in 4 min. The walk from n1 to n2 takes 20, 15, ...
    # minutes on one changed network after another: the walk + a wait of 5 + a ride of 4.
    base = network_of({"n1": 0, "n2": 400, "n3": 9000}, [("n1", "n2", True), ("n2", "n3", True)], {"O": "n1", "D": "n3"})
    transit = transit_of(base, {"S2": 400, "S3": 9000}, {"A": (10.0, 0.0, ["S2", "S3"], [4.0])})
    minutes = [20.0, 15.0, 10.0, 5.0, 1.0, 30.0, 2.0, 8.0]
    found = [cost(run(base.with_column("walk_time_min", [walk] * 4), transit, ROW, routes="logit", route_set_size=1))[0] for walk in minutes]
    assert found == pytest.approx([walk + 9.0 for walk in minutes], rel=1e-12)


def test_a_run_with_fewer_routes_after_one_with_more_has_its_own_number():
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S1", "S2"], [12.0])})
    counts = [len(run(network, transit, ROW, routes="logit", route_set_size=k).routes) for k in (2, 1, 2)]
    assert counts == [2, 1, 2]


def test_the_number_of_routes_is_six_unless_given():
    network, transit = one_transfer()
    assert run(network, transit, JOURNEY, routes="logit").record["settings"]["route_set_size"] == 6


# The logit loads each pair's `route_set_size` cheapest routes; the skims' logsum (and the choice of mode of a run)
# takes the `max_routes` cheapest of them. Lines A (15 min) and B (22 min) of `two_lines`, time-only.
def test_the_logit_loads_the_route_set_size_cheapest_routes_whatever_max_routes():
    assert sorted(two_lines(max_routes=1).routes["time_min"]) == pytest.approx([15.0, 22.0], rel=1e-12)


def test_the_logsum_of_transit_takes_its_max_routes_cheapest_routes():
    assert logsum_of(two_lines(max_routes=1)) == pytest.approx([15.0], rel=1e-12)


@pytest.mark.parametrize("count", [0, 2.5, True, None])
def test_a_route_set_size_that_is_not_a_whole_number_above_zero_is_refused(count):
    network, transit = one_transfer()
    with pytest.raises(ValueError, match="route_set_size"):
        run(network, transit, JOURNEY, routes="logit", route_set_size=count)


@pytest.mark.parametrize("scale", [-1.0, float("inf"), float("nan"), None, True, "0.5"])
def test_a_scale_that_is_not_a_number_above_zero_is_refused(scale):
    network, transit = one_transfer()
    with pytest.raises(ValueError, match="nest_scale"):
        run(network, transit, JOURNEY, routes="logit", nest_scale=scale)


@pytest.mark.parametrize("count", [None, float("nan"), float("inf"), np.True_, [3]])
def test_a_number_of_routes_that_is_no_number_is_refused(count):
    network, transit = one_transfer()
    with pytest.raises(ValueError, match="max_routes"):
        run(network, transit, JOURNEY, routes="logit", max_routes=count)
