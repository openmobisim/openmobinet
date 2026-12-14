"""The statistics of a route set (`omn.route_stats`): every expected value is counted by hand on a routes table
written here.

The network: O -> M (a, 1 000 m), M -> D twice side by side (b and b2, 1 000 m each), O -> N -> M (e and f, 650 m
each), O -> D (c, 1 800 m, slow). The routes of class x by bike:

    pair O to D   links    length   cost   trips   over the pair's cheapest: cost, length
       0          a;b      2 000     8.0    60.0    1       1
       1          a;b2     2 000     8.4    30.0    1.05    1         the same nodes as route 0; shares a (0.5 of it)
       2          e;f;b    2 300     9.0     9.5    1.125   1.15      shares b with route 0 (1 000 / 2 300 = 0.43)
       3          c        1 800    12.4     0.5    1.55    0.9       the shortest route, and the dearest
    pair O to M (numbered in the order found, as in a set that grows: its cheapest route is route 1)
       0          e;f      1 300     4.8     4.0    1.2     1.3
       1          a        1 000     4.0    16.0    1       1
"""

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn


def network():
    nodes = {"node_id": ["O", "N", "M", "D"], "x_m": [0.0, 450.0, 900.0, 1800.0], "y_m": [0.0, 400.0, 0.0, 0.0]}
    links = {
        "link_id": ["a", "b", "b2", "e", "f", "c"],
        "upstream": ["O", "M", "M", "O", "N", "O"],
        "downstream": ["M", "D", "D", "N", "M", "D"],
        "modes": "bike",
        "length_m": [1000.0, 1000.0, 1000.0, 650.0, 650.0, 1800.0],
    }
    zones = pd.DataFrame({"zone_id": ["O", "M", "D"], "node_id": ["O", "M", "D"]})
    return omn.Network.from_tables(pd.DataFrame(nodes), pd.DataFrame(links), zones)


def routes(class_id="x", flows=True):
    rows = [
        ("O", "D", 0, "a;b", 2000.0, 8.0, 0.75, 0.6, 60.0),
        ("O", "D", 1, "a;b2", 2000.0, 8.4, 0.75, 0.3, 30.0),
        ("O", "D", 2, "e;f;b", 2300.0, 9.0, 0.78, 0.095, 9.5),
        ("O", "D", 3, "c", 1800.0, 12.4, 1.0, 0.005, 0.5),
        ("O", "M", 0, "e;f", 1300.0, 4.8, 1.0, 0.2, 4.0),
        ("O", "M", 1, "a", 1000.0, 4.0, 1.0, 0.8, 16.0),
    ]
    table = pd.DataFrame(rows, columns=["origin", "destination", "route", "links", "length_m", "cost", "path_size", "probability", "flow"])
    table["time_min"] = table["cost"]
    table["flow"] = table["flow"] if flows else np.nan
    return table.assign(class_id=class_id, mode="bike")


def stats(**arguments):
    return omn.route_stats(routes(), network(), **arguments).iloc[0]


def test_the_pairs_and_the_routes_per_pair_are_counted():
    found = stats()
    assert [found[name] for name in ("pairs", "routes", "routes_mean", "routes_median", "routes_max")] == [2, 6, 3.0, 3.0, 4]


def test_the_detour_by_cost_is_against_the_cheapest_route_of_the_pair():
    # 1, 1.05, 1.125, 1.55 and 1.2, 1: their mean 6.925 / 6, the largest 1.55; above 1.1 three, above 1.25 and 1.5 one.
    found = stats()
    names = ("cost_detour_mean", "cost_detour_max", "cost_over_110", "cost_over_125", "cost_over_150")
    assert [found[name] for name in names] == pytest.approx([6.925 / 6, 1.55, 3 / 6, 1 / 6, 1 / 6])


def test_the_detour_by_length_is_against_the_length_of_the_cheapest_route_of_the_pair():
    # 1, 1, 1.15, 0.9 (against the 2 000 m of route 0, not the 1 800 m of the shortest) and 1.3, 1: their mean
    # 6.35 / 6, the largest 1.3; above 1.1 two, above 1.25 one, above 1.5 none.
    found = stats()
    names = ("length_detour_mean", "length_detour_max", "length_over_110", "length_over_125", "length_over_150")
    assert [found[name] for name in names] == pytest.approx([6.35 / 6, 1.3, 2 / 6, 1 / 6, 0.0])


def test_the_mean_path_size_is_that_of_the_routes():
    assert stats()["path_size_mean"] == pytest.approx((0.75 + 0.75 + 0.78 + 3.0) / 6)


@pytest.mark.parametrize(("overlap", "count"), [(0.45, 2), (0.4, 3), (0.8, 0)])
def test_a_route_overlaps_when_it_shares_more_than_the_given_share_of_its_length_with_one_other_route(overlap, count):
    # Routes 0 and 1 of O to D share a, half of each; route 2 shares b with route 0, 0.43 of its own length.
    assert stats(overlap=overlap)["routes_overlapping"] == count


def test_the_routes_through_the_same_nodes_are_counted_as_parallel():
    # Routes 0 and 1 of O to D pass O, M, D by the links b and b2 side by side.
    assert stats()["routes_parallel"] == 2


def test_the_share_of_the_trips_off_the_cheapest_route():
    # O to D: 40 of 100 trips are not on its cheapest route (route 0); O to M: 4 of 20 (its cheapest is route 1).
    assert stats()["trips_off_cheapest"] == pytest.approx(44.0 / 120.0)


@pytest.mark.parametrize(("tiny", "count"), [(0.01, 1), (0.1, 2), (0.001, 0)])
def test_a_route_is_tiny_when_it_has_less_than_the_given_share_of_the_trips_of_its_pair(tiny, count):
    # Of the 100 trips from O to D route 3 has 0.5 (0.005) and route 2 has 9.5 (0.095).
    assert stats(tiny=tiny)["routes_tiny"] == count


def test_a_route_with_exactly_the_given_share_of_the_trips_of_its_pair_is_not_tiny():
    # O to M with 99 and 1 trips: the second route has exactly 0.01 of them. O to D's route 3 (0.005) is the one counted.
    table = routes()
    table.loc[[4, 5], "flow"] = [99.0, 1.0]
    assert omn.route_stats(table, network(), tiny=0.01).iloc[0]["routes_tiny"] == 1


def test_the_detours_counted_are_those_given_and_a_route_exactly_at_one_is_not_above_it():
    # At 1.2 times: of the cost ratios 1, 1.05, 1.125, 1.55 and 1.2, 1 only 1.55 is above (4.8 over 4.0 is 1.2 itself).
    found = omn.route_stats(routes(), network(), detours=(1.2,)).iloc[0]
    assert (found["cost_over_120"], "cost_over_110" in found.index) == (pytest.approx(1 / 6), False)


def test_a_transit_route_without_links_is_counted_and_has_no_overlap():
    # A table of a run holds transit routes, whose `links` and `length_m` are missing: their rows are counted, and
    # the two counts that need the network's links are missing for them.
    transit = pd.DataFrame({"origin": ["O", "O"], "destination": ["D", "D"], "route": [0, 1], "links": [np.nan, np.nan], "length_m": [np.nan, np.nan], "cost": [3.0, 3.6],
                            "path_size": [1.0, 1.0], "probability": [0.7, 0.3], "flow": [7.0, 3.0], "time_min": [20.0, 24.0], "class_id": "x", "mode": "transit"})  # fmt: skip
    found = omn.route_stats(pd.concat([routes(), transit], ignore_index=True), network()).set_index("mode")
    assert (found.loc["transit", "routes"], found.loc["transit", "cost_detour_max"], np.isnan(found.loc["transit", "routes_overlapping"])) == (2, pytest.approx(1.2), True)
    assert found.loc["bike", "routes_parallel"] == 2


def test_a_pair_without_flows_beside_pairs_with_flows_counts_as_one_trip():
    # O to D has its flows (40 of 100 trips off the cheapest route); O to M has none, as a row of `omn.routes`: one
    # trip, 0.2 of it off the cheapest route. In all 40.2 of 101.
    table = routes()
    table.loc[[4, 5], "flow"] = np.nan
    assert omn.route_stats(table, network()).iloc[0]["trips_off_cheapest"] == pytest.approx(40.2 / 101.0)


def test_there_is_one_row_per_mode_and_class():
    both = pd.concat([routes("x"), routes("y").iloc[4:]], ignore_index=True)
    found = omn.route_stats(both, network())
    assert found[["mode", "class_id", "pairs", "routes"]].values.tolist() == [["bike", "x", 2, 6], ["bike", "y", 1, 2]]


def test_without_flows_each_pair_counts_as_one_trip_spread_by_the_probabilities():
    # O to D: 0.4 of a trip off the cheapest route; O to M: 0.2. Of two trips 0.6.
    found = omn.route_stats(routes(flows=False), network()).iloc[0]
    assert found["trips_off_cheapest"] == pytest.approx(0.6 / 2)


def test_without_a_network_the_overlap_and_the_parallel_routes_are_missing():
    found = omn.route_stats(routes()).iloc[0]
    assert (np.isnan(found["routes_overlapping"]), np.isnan(found["routes_parallel"]), found["routes"]) == (True, True, 6)


def test_a_table_without_routes_gives_a_table_without_rows():
    assert len(omn.route_stats(routes().iloc[:0], network())) == 0


def test_the_statistics_of_a_set_made_by_the_tool_count_its_small_detour():
    # The hand network of the route-set tests: of its three cheapest routes A and B share M -> D, 1 500 m: 0.6 of
    # A's length and 0.59 of B's. At `overlap` 0.5 both overlap; C shares nothing.
    from test_route_sets import ways

    found = omn.routes(ways().network, "O", "D", mode="bike", route_generators=["cheapest"], route_candidates=3)
    assert omn.route_stats(found, ways().network, overlap=0.5).iloc[0]["routes_overlapping"] == 2
