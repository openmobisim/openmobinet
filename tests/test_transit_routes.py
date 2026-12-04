"""Transit routes and the logit among them (`assign_transit(..., routes="logit")`): closed forms and hand sums on
small networks, and the graph of stops checked against the layered graph of the strategies with networkx.

The helpers and the small networks are those of test_transit.py. A time-only class pays 1 per minute of every part.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from test_transit import DEMAND_COLUMNS, JOURNEY, PRICED, cost, network_of, one_transfer, run, transit_of

import openmobinet as omn
from openmobinet import transit as layered

ROW = [("O", "D", "everyone", "transit", 100.0)]


# Two lines between the same two stops, on the nodes of zones O and D. Line A every 10 min rides 10 min: a wait of
# 5 min, 15 in all. Line B every 20 min rides 12 min: a wait of 10 min, 22 in all. They share no ride, so each has
# path size 1, and the share of A is 1 / (1 + exp(-(22 - 15) / mu)).
def two_lines(**settings):
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S1", "S2"], [12.0])})
    return run(network, transit, ROW, routes="logit", max_routes=2, **settings)


@pytest.mark.parametrize("mu", [0.5, 1.0, 4.0])
def test_two_lines_share_the_travellers_by_the_logit_of_their_costs(mu):
    share = 1 / (1 + math.exp(-(22.0 - 15.0) / mu))
    assert two_lines(nest_scale=mu).routes["probability"].tolist() == pytest.approx([share, 1 - share], rel=1e-12)


@pytest.mark.parametrize("mu", [0.5, 4.0])
def test_the_cost_of_transit_is_the_logsum_of_the_routes(mu):
    logsum = -mu * math.log(math.exp(-15.0 / mu) + math.exp(-22.0 / mu))
    assert cost(two_lines(nest_scale=mu)) == pytest.approx([logsum], rel=1e-12)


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
    assert cost(run(network, transit, JOURNEY, PRICED, routes="logit", max_routes=1)) == pytest.approx([84.5], rel=1e-12)


def test_a_change_at_one_stop_costs_its_wait_and_its_penalty_without_a_walk():
    # Line A ends at S2 and line B starts there (test_transit.py: 57.5 by hand).
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S2", "S3"], [8.0])})
    # First wait 5 at 1.5, ride 10, second wait 10 at 2.5, a transfer at 7, ride 8: 7.5 + 10 + 25 + 7 + 8 = 57.5.
    assert cost(run(network, transit, JOURNEY, PRICED, routes="logit", max_routes=1)) == pytest.approx([57.5], rel=1e-12)


def test_a_change_at_one_stop_is_an_alighting_and_a_boarding_there():
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S2", "S3"], [8.0])})
    lines = run(network, transit, JOURNEY, routes="logit", max_routes=1).lines
    assert lines[["boardings", "alightings"]].to_numpy().tolist() == [[100.0, 0.0], [0.0, 100.0], [100.0, 0.0], [0.0, 100.0]]


def test_a_fare_is_paid_at_each_boarding_of_a_route():
    # Fares of 2 and 3 euros at 0.6 per euro on the journey with one transfer: 84.5 + 3.0.
    network, transit = one_transfer(fares=(2.0, 3.0))
    assert cost(run(network, transit, JOURNEY, PRICED, routes="logit", max_routes=1)) == pytest.approx([87.5], rel=1e-12)


def test_the_modes_constant_is_part_of_the_logsum():
    network, transit = one_transfer()
    with_constant = run(network, transit, JOURNEY, {**PRICED, "is_transit": 5.0}, routes="logit", max_routes=1)
    assert cost(with_constant) == pytest.approx([89.5], rel=1e-12)


def test_the_routes_table_gives_each_routes_cost_with_the_modes_constant():
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S1", "S2"], [12.0])})
    time_only = {name: 1.0 for name in PRICED if name.endswith("_min")}
    result = run(network, transit, ROW, {**time_only, "is_transit": 5.0}, routes="logit", max_routes=2)
    assert result.routes["cost"].tolist() == pytest.approx([20.0, 27.0], rel=1e-12)


def test_a_fare_is_paid_at_a_change_at_one_stop():
    # Line A ends at S2 and line B starts there: 57.5 without fares; fares of 2 and 3 euros at 0.6 per euro: 60.5.
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 9000}, {"A": (10.0, 2.0, ["S1", "S2"], [10.0]), "B": (20.0, 3.0, ["S2", "S3"], [8.0])})
    assert cost(run(network, transit, JOURNEY, PRICED, routes="logit", max_routes=1)) == pytest.approx([60.5], rel=1e-12)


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
    assert cost(run(network, transit, JOURNEY, PRICED, routes="logit", max_routes=1)) == pytest.approx([90.5 + extra], rel=1e-12)


def test_each_class_has_the_routes_that_are_cheapest_at_its_own_costs():
    # Line A: every 10 min, 10 min. Line B: every 2 min, 20 min. A class at 1 per minute pays 15 on A and 21 on B;
    # a class that pays 5 per minute of waiting pays 35 on A and 25 on B.
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (2.0, 0.0, ["S1", "S2"], [20.0])})
    time_only = {name: 1.0 for name in PRICED if name.endswith("_min")}
    classes = omn.Classes({"calm": {"coefficients": time_only}, "hasty": {"coefficients": {**time_only, "transit_first_wait_min": 5.0}}})
    rows = [("O", "D", "calm", "transit", 30.0), ("O", "D", "hasty", "transit", 100.0)]
    demand = omn.Demand.from_table(pd.DataFrame(rows, columns=DEMAND_COLUMNS), network)
    routes = omn.assign_transit(network, transit, demand, classes, routes="logit", max_routes=1).routes
    assert routes.set_index("class_id")["legs"].to_dict() == {"calm": "A:S1>S2", "hasty": "B:S1>S2"}


# Routes that share a ride. Line L, every 10 min, from S1 to S2 in 10 min; from S2 two lines go on to S3 in 5 min,
# M and N, both every 10 min. The two routes, L then M and L then N, cost the same and each rides 15 min, 10 of
# them shared with the other: path size (10 / 15) / 2 + (5 / 15) / 1 = 2 / 3.
def shared_ride(coefficients=None, **settings):
    network = network_of({"n1": 0, "n2": 50_000, "n3": 100_000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    lines = {"L": (10.0, 0.0, ["S1", "S2"], [10.0]), "M": (10.0, 0.0, ["S2", "S3"], [5.0]), "N": (10.0, 0.0, ["S2", "S3"], [5.0])}
    transit = transit_of(network, {"S1": 0, "S2": 50_000, "S3": 100_000}, lines)
    return run(network, transit, ROW, coefficients, routes="logit", max_routes=2, **settings)


def test_routes_that_share_a_ride_have_the_path_size_of_their_shared_minutes():
    assert shared_ride().routes["path_size"].tolist() == pytest.approx([2 / 3, 2 / 3], rel=1e-12)


def test_the_logsum_counts_routes_that_share_a_ride_as_less_than_two():
    # Each route: waits of 5 + 5 min and rides of 15 min: 25. The logsum: 25 - mu * ln(2 * 2 / 3), mu 0.5.
    assert cost(shared_ride()) == pytest.approx([25.0 - 0.5 * math.log(4 / 3)], rel=1e-12)


def test_a_class_that_switches_the_path_size_off_counts_them_as_two():
    time_only = {name: 1.0 for name in PRICED if name.endswith("_min")}
    result = shared_ride({**time_only, "transit_ln_path_size": 0.0})
    assert cost(result) == pytest.approx([25.0 - 0.5 * math.log(2)], rel=1e-12)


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


# Properties of the routes, on the built-in case DOTNET (41 zones, 14 lines).
@pytest.fixture(scope="module")
def dotnet():
    case = omn.case("dotnet")
    table = case.demand.table
    rows = table[(table["class_id"] == "no_vehicle") & table["modes"].str.contains("transit")].assign(modes="transit")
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
    five, six = logit_on(dotnet, max_routes=5).routes, logit_on(dotnet, max_routes=6).routes
    of_six = set(zip(six["origin"], six["destination"], six["legs"]))
    assert all(route in of_six for route in zip(five["origin"], five["destination"], five["legs"]))


def test_no_route_boards_a_line_at_the_stop_where_it_was_left(dotnet):
    for legs in logit_on(dotnet).routes["legs"]:
        rides = [(leg.rsplit(":", 1)[0], *leg.rsplit(":", 1)[1].split(">")) for leg in legs.split(";")]
        assert all(not (before[0] == after[0] and before[2] == after[1]) for before, after in zip(rides, rides[1:]))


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
    result = logit_on(dotnet, max_routes=1)
    layers = layered.layers_of(case.network, case.transit)
    arc_cost, wait = layers.costs_of(case.classes, "no_vehicle", 0.5)
    graph = nx.DiGraph()
    for a, b, value, frequency in zip(layers.arc_from.tolist(), layers.arc_to.tolist(), arc_cost, layers.frequency):
        value = value + (wait[a] / frequency if np.isfinite(frequency) else 0.0)
        if not graph.has_edge(a, b) or graph[a][b]["weight"] > value:
            graph.add_edge(a, b, weight=float(value))
    node = pd.Series(np.arange(len(case.network.nodes)), index=case.network.nodes["node_id"].to_numpy())
    zone_node = case.network.zones.set_index("zone_id")["node_id"]
    constant = case.classes["no_vehicle"]["coefficients"]["is_transit"]
    picked = result.skims.sample(40, random_state=1)
    expected = [
        nx.dijkstra_path_length(graph, int(node[zone_node[o]]), 2 * layers.n_network_nodes + int(node[zone_node[d]])) + constant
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


def test_the_record_of_a_run_by_strategies_holds_no_setting_of_the_routes():
    network, transit = one_transfer()
    assert sorted(run(network, transit, JOURNEY).record["settings"]) == ["routes", "threads", "wait_factor"]


def test_the_record_of_a_run_by_routes_holds_their_number_and_scale():
    network, transit = one_transfer()
    settings = run(network, transit, JOURNEY, routes="logit", max_routes=3).record["settings"]
    assert (settings["routes"], settings["max_routes"], settings["nest_scale"]) == ("logit", 3, 0.5)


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
    skims = omn.assign_transit(network, transit, demand, classes, routes="logit", max_routes=1).skims.set_index("class_id")["cost"]
    assert [skims["a"], skims["b"]] == pytest.approx([15.0, 25.0], rel=1e-12)


def test_two_zones_on_one_node_keep_their_own_rows():
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "P": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0])})
    result = run(network, transit, [("O", "D", "everyone", "transit", 100.0), ("P", "D", "everyone", "transit", 40.0)], routes="logit")
    assert result.routes[["origin", "flow"]].to_numpy().tolist() == [["O", 100.0], ["P", 40.0]]


def test_a_changed_walking_speed_is_followed_by_the_next_run_by_routes():
    # 400 m on foot, a wait of 5 min, a ride of 4 min: 14 min at 4.8 km/h, then 19 min at 2.4 km/h.
    network = network_of({"n1": 0, "n2": 400, "n3": 9000}, [("n1", "n2", True), ("n2", "n3", True)], {"O": "n1", "D": "n3"})
    transit = transit_of(network, {"S2": 400, "S3": 9000}, {"A": (10.0, 0.0, ["S2", "S3"], [4.0])})
    run(network, transit, ROW, routes="logit", max_routes=1)
    network.walk_speed = 2.4
    assert cost(run(network, transit, ROW, routes="logit", max_routes=1)) == pytest.approx([19.0], rel=1e-12)


def test_the_gap_between_a_stop_and_its_node_is_walked_on_a_route():
    # S1 stands 96 m north of n1 (1.2 min): 1.2 + a wait of 5 + a ride of 10 = 16.2.
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    stop_table = pd.DataFrame({"stop_id": ["S1", "S2"], "x_m": [0.0, 9000.0], "y_m": [96.0, 0.0]})
    lines = pd.DataFrame({"line_id": ["A"], "headway_min": [10.0]})
    calls = pd.DataFrame({"line_id": "A", "sequence": [0, 1], "stop_id": ["S1", "S2"], "time_to_next_min": [10.0, np.nan]})
    transit = omn.Transit.from_tables(lines, calls, stop_table, network)
    assert cost(run(network, transit, ROW, routes="logit", max_routes=1)) == pytest.approx([16.2], rel=1e-12)


def test_lines_of_which_no_call_is_joined_give_no_route():
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        transit = transit_of(network, {"S1": 30_000, "S2": 40_000}, {"A": (10.0, 0.0, ["S1", "S2"], [5.0])})
    assert np.isinf(cost(run(network, transit, ROW, routes="logit"))[0])
