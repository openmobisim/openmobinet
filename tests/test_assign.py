"""All-or-nothing assignment, skims and the shortest route, through the public interface.

Sioux Falls: expected costs are networkx's on the links read from the same files; expected totals follow from them.
The hand network: every expected flow is worked out by hand below.
"""

import time
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import openmobinet as omn

SIOUX_FALLS = Path(__file__).parent / "fixtures" / "sioux_falls"


@pytest.fixture(scope="module")
def sioux_falls():
    return omn.convert.from_tntp(
        SIOUX_FALLS / "SiouxFalls_net.tntp", SIOUX_FALLS / "SiouxFalls_trips.tntp", SIOUX_FALLS / "SiouxFalls_node.tntp"
    )


@pytest.fixture(scope="module")
def sioux_falls_times(sioux_falls):
    """networkx's least free-flow time between every pair of nodes of Sioux Falls, from the links table."""
    links = sioux_falls.network.links
    graph = nx.DiGraph()
    graph.add_weighted_edges_from(zip(links["upstream"], links["downstream"], links["car_time_min"]))
    return dict(nx.all_pairs_dijkstra_path_length(graph))


def all_or_nothing(case, **settings):
    return omn.assign(case.network, case.demand, case.classes, mode="car", congestion=False, **settings)


def test_sioux_falls_skims_equal_networkx_least_times(sioux_falls, sioux_falls_times):
    skims = omn.skim(sioux_falls.network, mode="car")
    assert len(skims) == 24 * 24
    expected = [sioux_falls_times[o][d] for o, d in zip(skims["origin"], skims["destination"])]
    assert skims["cost"].to_numpy() == pytest.approx(expected, rel=1e-9)


def test_sioux_falls_vehicle_minutes_are_the_trips_times_networkx_least_times(sioux_falls, sioux_falls_times):
    """Whatever route a tie picks, all-or-nothing puts every trip on a least-time route, so the vehicle minutes on
    the links are the sum over the pairs of trips times least time."""
    links = all_or_nothing(sioux_falls).links
    demand = sioux_falls.demand.table
    expected = sum(
        trips * sioux_falls_times[o][d] for o, d, trips in zip(demand["origin"], demand["destination"], demand["trips_per_h"])
    )
    assert (links["flow"] * links["free_flow_min"]).sum() == pytest.approx(expected, rel=1e-9)


def test_sioux_falls_flow_is_conserved_at_every_node(sioux_falls):
    links = sioux_falls.network.links.merge(all_or_nothing(sioux_falls).links, on="link_id")
    demand = sioux_falls.demand.table
    produced = demand.groupby("origin")["trips_per_h"].sum()
    attracted = demand.groupby("destination")["trips_per_h"].sum()
    flow_in = links.groupby("downstream")["flow"].sum()
    flow_out = links.groupby("upstream")["flow"].sum()
    for node in sioux_falls.network.nodes["node_id"]:
        assert flow_in[node] + produced[node] == pytest.approx(flow_out[node] + attracted[node], rel=1e-9)


def test_sioux_falls_all_or_nothing_runs_under_a_tenth_of_a_second(sioux_falls):
    all_or_nothing(sioux_falls)  # the first run makes the graph
    started = time.perf_counter()
    all_or_nothing(sioux_falls)
    assert time.perf_counter() - started < 0.1


# The hand network: zones A and B on centroids with three connectors each, zone C on a network node.
#
#   c --1--> a1 --10--> b1          street links, with their car time in minutes; the three back links are
#            a2 --12--> b2          b1 -> a1: 10, b2 -> a2: 3, b3 -> a3: 20
#            a3 ---2--> b3
#   centroid_A is joined to a1, a2, a3 and centroid_B to b1, b2, b3, each connector 0.1 min in each direction.
#
# Least-cost routes, by hand:
#   A to B: by a1: 0.1 + 10 + 0.1 = 10.2; by a2: 12.2; by a3: 0.1 + 2 + 0.1 = 2.2, the least.
#   B to A: by b1: 10.2; by b2: 0.1 + 3 + 0.1 = 3.2, the least; by b3: 20.2.
#   C to B: c, a1, b1, centroid_B: 1 + 10 + 0.1 = 11.1. The cheaper way c, a1, centroid_A, a3, b3, centroid_B
#           (1 + 0.1 + 0.1 + 2 + 0.1 = 3.3) passes through centroid A and is not a route.
STREETS = [("c", "a1", 1.0), ("a1", "b1", 10.0), ("a2", "b2", 12.0), ("a3", "b3", 2.0)]
STREETS += [("b1", "a1", 10.0), ("b2", "a2", 3.0), ("b3", "a3", 20.0)]


def hand_case(demand_rows):
    names = ["c", "a1", "a2", "a3", "b1", "b2", "b3", "centroid_A", "centroid_B"]
    nodes = pd.DataFrame({"node_id": names, "x_m": np.arange(9.0) * 100, "y_m": 0.0})
    nodes["through"] = ~nodes["node_id"].str.startswith("centroid")
    links = [
        {"link_id": f"{a}-{b}", "upstream": a, "downstream": b, "modes": "car", "car_time_min": t, "road_class": "street"}
        for a, b, t in STREETS
    ]
    for zone, ends in (("A", ("a1", "a2", "a3")), ("B", ("b1", "b2", "b3"))):
        for n, end in enumerate(ends, start=1):
            for way, a, b in (("out", f"centroid_{zone}", end), ("in", end, f"centroid_{zone}")):
                link = {"link_id": f"connector_{zone}_{n}_{way}", "upstream": a, "downstream": b, "modes": "car"}
                links.append({**link, "car_time_min": 0.1, "road_class": "connector"})
    zones = pd.DataFrame({"zone_id": ["A", "B", "C"], "node_id": ["centroid_A", "centroid_B", "c"]})
    network = omn.Network.from_tables(nodes, pd.DataFrame(links), zones)
    table = pd.DataFrame(demand_rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    return network, omn.Demand.from_table(table, network)


HAND_DEMAND = [("A", "B", "everyone", "car", 100.0), ("B", "A", "everyone", "car", 50.0), ("C", "B", "everyone", "car", 30.0)]
HAND_FLOWS = {
    "connector_A_3_out": 100.0, "a3-b3": 100.0, "connector_B_3_in": 100.0,  # A to B
    "connector_B_2_out": 50.0, "b2-a2": 50.0, "connector_A_2_in": 50.0,  # B to A
    "c-a1": 30.0, "a1-b1": 30.0, "connector_B_1_in": 30.0,  # C to B
}  # fmt: skip


def test_each_trip_uses_the_connectors_of_its_least_cost_route():
    network, demand = hand_case(HAND_DEMAND)
    links = omn.assign(network, demand, mode="car", congestion=False).links.set_index("link_id")
    expected = {link: HAND_FLOWS.get(link, 0.0) for link in links.index}
    assert links["flow"].to_dict() == expected


def test_no_flow_passes_through_a_centroid():
    """The 30 trips from C to B would save 7.8 min through centroid A: its connectors carry none of them."""
    network, demand = hand_case([("C", "B", "everyone", "car", 30.0)])
    links = omn.assign(network, demand, mode="car", congestion=False).links.set_index("link_id")
    at_centroid_a = links[links.index.str.startswith("connector_A_")]
    assert len(at_centroid_a) == 6 and (at_centroid_a["flow"] == 0.0).all()
    assert links.loc["a1-b1", "flow"] == 30.0


def test_the_skims_of_a_run_are_the_hand_costs_of_its_pairs():
    network, demand = hand_case(HAND_DEMAND)
    skims = omn.assign(network, demand, mode="car", congestion=False).skims.set_index(["origin", "destination"])
    assert skims["cost"].to_dict() == pytest.approx({("A", "B"): 2.2, ("B", "A"): 3.2, ("C", "B"): 11.1}, rel=1e-12)


def test_the_shortest_route_is_the_hand_route():
    network, _ = hand_case(HAND_DEMAND)
    route = omn.shortest_route(network, "C", "B", mode="car")
    assert route["links"].tolist() == ["c-a1;a1-b1;connector_B_1_in"]
    assert route["time_min"].tolist() == pytest.approx([11.1], rel=1e-12)


def test_a_row_without_a_route_loads_nothing_and_is_counted_once_per_row():
    """No link reaches c: the two rows to zone C have no route. Their 15 trips are on no link."""
    rows = [("A", "C", "everyone", "car", 10.0), ("B", "C", "everyone", "car;bike", 5.0)]
    network, demand = hand_case(rows)
    with pytest.warns(omn.TableWarning, match="^trips_without_route: 2 "):
        result = omn.assign(network, demand, mode="car", congestion=False)
    assert result.record["warnings"]["trips_without_route"] == 2
    assert result.record["found"]["trips_without_route_per_h"] == 15.0
    assert (result.links["flow"] == 0.0).all()


def test_a_row_from_a_zone_to_itself_is_counted_and_not_loaded():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        network, demand = hand_case([("A", "A", "everyone", "car", 7.0), ("A", "B", "everyone", "car", 100.0)])
        result = omn.assign(network, demand, mode="car", congestion=False)
    assert result.record["warnings"]["intrazonal_trips"] == 1
    assert result.record["found"]["trips_inside_one_zone_per_h"] == 7.0
    assert result.record["found"]["trips_assigned_per_h"] == 100.0
    assert result.links["flow"].sum() == 300.0  # the 100 trips of A to B on their three links, nothing else


def test_a_row_naming_another_mode_only_is_not_assigned():
    network, demand = hand_case([("A", "B", "everyone", "bike", 40.0), ("A", "B", "everyone", "car;bike", 100.0)])
    links = omn.assign(network, demand, mode="car", congestion=False).links.set_index("link_id")
    assert links.loc["a3-b3", "flow"] == 100.0


def test_given_link_times_replace_the_free_flow_times_in_a_skim():
    # With a3 -> b3 at 30 min instead of 2, A to B goes by a1: 0.1 + 10 + 0.1 = 10.2.
    network, _ = hand_case(HAND_DEMAND)
    skims = omn.skim(network, mode="car", link_times=pd.Series({"a3-b3": 30.0})).set_index(["origin", "destination"])
    assert skims.loc[("A", "B"), "cost"] == pytest.approx(10.2, rel=1e-12)
    assert skims.loc[("B", "A"), "cost"] == pytest.approx(3.2, rel=1e-12)


def test_a_skim_sums_the_time_the_length_and_the_toll_along_the_least_cost_route():
    # Two routes from p to q. Route 1: one link, 10 min, 4 000 m, toll 3 euros. Route 2: two links by r, 6 + 6 min,
    # 2 500 + 2 500 m, no toll. Coefficients 0.1 per minute and 0.5 per euro: route 1 costs 1.0 + 1.5 = 2.5,
    # route 2 costs 1.2, the least: time 12 min, length 5 000 m, toll 0.
    nodes = pd.DataFrame({"node_id": ["p", "q", "r"], "x_m": [0.0, 4000.0, 2000.0], "y_m": [0.0, 0.0, 1500.0]})
    links = pd.DataFrame(
        {
            "link_id": ["direct", "first", "second"],
            "upstream": ["p", "p", "r"],
            "downstream": ["q", "r", "q"],
            "modes": "car",
            "car_time_min": [10.0, 6.0, 6.0],
            "length_m": [4000.0, 2500.0, 2500.0],
            "toll_eur": [3.0, 0.0, 0.0],
        }
    )
    zones = pd.DataFrame({"zone_id": ["P", "Q"], "node_id": ["p", "q"]})
    network = omn.Network.from_tables(nodes, links, zones)
    classes = omn.Classes({"payer": {"coefficients": {"car_drive_min": 0.1, "money_eur": 0.5}}})
    row = omn.skim(network, classes, mode="car").set_index(["origin", "destination"]).loc[("P", "Q")]
    assert row[["cost", "time_min", "length_m", "toll_eur"]].tolist() == pytest.approx([1.2, 12.0, 5000.0, 0.0], rel=1e-12)
    # A class that does not pay tolls takes the direct link: 10 min, 4 000 m.
    row = omn.skim(network, mode="car").set_index(["origin", "destination"]).loc[("P", "Q")]
    assert row[["cost", "time_min", "length_m"]].tolist() == pytest.approx([10.0, 10.0, 4000.0], rel=1e-12)


def numbers(table):
    """A table's numeric columns as bytes, without the run time, and its other columns as lists."""
    table = table.drop(columns=["seconds"], errors="ignore")
    numeric = table.select_dtypes("number")
    return numeric.to_numpy(dtype=float).tobytes(), table.drop(columns=numeric.columns).to_numpy().tolist()


@pytest.mark.parametrize("threads", [2, 8])
def test_every_table_is_identical_at_any_number_of_threads_and_over_two_runs(sioux_falls, threads):
    one = all_or_nothing(sioux_falls, threads=1)
    for other in (all_or_nothing(sioux_falls, threads=threads), all_or_nothing(sioux_falls, threads=1)):
        for name in ("links", "link_classes", "skims", "iterations"):
            assert numbers(getattr(one, name)) == numbers(getattr(other, name)), name
    assert numbers(omn.skim(sioux_falls.network, threads=1)) == numbers(omn.skim(sioux_falls.network, threads=threads))


def test_a_saved_result_opens_with_equal_tables_and_record(sioux_falls, tmp_path):
    result = all_or_nothing(sioux_falls)
    result.save(tmp_path / "run")
    opened = omn.Result.open(tmp_path / "run")
    for name in ("links", "link_classes", "skims", "iterations"):
        pd.testing.assert_frame_equal(getattr(opened, name), getattr(result, name), check_exact=True)
    assert opened.routes is None and opened.modes is None and opened.lines is None
    assert opened.record == result.record


def test_the_record_holds_the_settings_the_run_used():
    network, demand = hand_case(HAND_DEMAND)
    record = omn.assign(network, demand, mode="car", congestion=False, threads=2).record
    assert record["settings"] == {"routes": "least_cost", "congestion": False, "threads": 2}
    assert record["parameters"] == {"bike_speed": 15.0, "walk_speed": 4.8}
    assert record["found"]["trips_assigned_per_h"] == 180.0


def test_the_record_holds_the_hours_the_kilometres_and_the_mean_trip_time_found_by_hand():
    # Links other than connectors: A to B 100 trips * 2 min, B to A 50 * 3 min, C to B 30 * (1 + 10) min:
    # 200 + 150 + 330 = 680 min = 34 / 3 hours. The nodes are 100 m apart in table order (c, a1, a2, a3, b1, b2, b3),
    # so a3-b3, b2-a2 and a1-b1 are 300 m and c-a1 100 m: (100 * 300 + 50 * 300 + 30 * 400) m = 57 km.
    # With connectors: 100 * 2.2 + 50 * 3.2 + 30 * 11.1 = 713 min over 180 trips.
    network, demand = hand_case(HAND_DEMAND)
    found = omn.assign(network, demand, mode="car", congestion=False).record["found"]
    assert found["hours_travelled_per_h"] == pytest.approx(34 / 3, rel=1e-12)
    assert found["km_travelled_per_h"] == pytest.approx(57.0, rel=1e-12)
    assert found["mean_trip_time_min"] == pytest.approx(713 / 180, rel=1e-12)


def test_a_setting_that_does_not_exist_is_refused():
    network, demand = hand_case(HAND_DEMAND)
    with pytest.raises(ValueError, match="congestoin"):
        omn.assign(network, demand, mode="car", congestoin=False)
