"""All-or-nothing assignment, skims and the shortest route, through the public interface.

Sioux Falls: expected costs are networkx's on the links read from the same files; expected totals follow from them.
DOTNET: each mode's skim times are networkx's on that mode's links.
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
from openmobinet.assign import settings_of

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
    return omn.assign(case.network, case.demand, case.classes, mode="car", routes="shortest", congestion=False, **settings)


def test_sioux_falls_skims_equal_networkx_least_times(sioux_falls, sioux_falls_times):
    skims = omn.skim(sioux_falls.network, mode="car")
    assert len(skims) == 24 * 24
    between = skims[skims["origin"] != skims["destination"]]  # a zone to itself has its own rule
    expected = [sioux_falls_times[o][d] for o, d in zip(between["origin"], between["destination"])]
    assert between["cost"].to_numpy() == pytest.approx(expected, rel=1e-9)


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


def dotnet_times(network, mode):
    """networkx's least time from every zone's node to every node of the built-in case DOTNET by `mode`, on the
    links whose `modes` name it: a link's time is its length over the mode's speed (the link's car_speed_km_h for
    cars, the network's bike_speed and walk_speed for bikes and walkers), the quicker of parallel links, and no route
    leaving a node with `through = false` other than its origin."""
    links = network.links[network.links["modes"].str.split(";").apply(lambda modes: mode in modes)]
    speed = links["car_speed_km_h"] if mode == "car" else network.parameters[f"{mode}_speed"]
    graph = nx.DiGraph()
    for a, b, minutes in zip(links["upstream"], links["downstream"], links["length_m"] / 1000.0 / speed * 60.0):
        if not graph.has_edge(a, b) or minutes < graph[a][b]["minutes"]:
            graph.add_edge(a, b, minutes=minutes)
    closed = set(network.nodes["node_id"][~network.nodes["through"]])
    least = {}
    for start in network.zones["node_id"]:
        weight = lambda u, v, data, start=start: None if (u in closed and u != start) else data["minutes"]  # noqa: E731
        least[start] = nx.single_source_dijkstra_path_length(graph, start, weight=weight)
    return least


@pytest.mark.parametrize("mode", ["car", "bike", "walk"])
def test_dotnet_skims_equal_networkx_least_times_by_each_mode(mode):
    network = omn.case("dotnet").network
    least, node = dotnet_times(network, mode), dict(zip(network.zones["zone_id"], network.zones["node_id"]))
    skims = omn.skim(network, mode=mode)
    assert len(skims) == len(node) ** 2
    between = skims[skims["origin"] != skims["destination"]]  # a zone to itself has its own rule
    # A pair without a route has no time (NaN), in the skim as here.
    expected = [least[node[o]].get(node[d], np.nan) for o, d in zip(between["origin"], between["destination"])]
    assert between["time_min"].to_numpy() == pytest.approx(expected, rel=1e-9, nan_ok=True)


# The hand network: zones A and B on centroids with three connectors each, zone C on a network node.
#
#   c --1--> a1 --10--> b1          street links, with their car time in minutes; the three back links are
#            a2 --12--> b2          b1 -> a1: 10, b2 -> a2: 3, b3 -> a3: 20
#            a3 ---2--> b3
#   centroid_A is joined to a1, a2, a3 and centroid_B to b1, b2, b3, each connector 0.1 min in each direction.
#
# Shortest routes, by hand:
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


def test_each_trip_uses_the_connectors_of_its_shortest_route():
    network, demand = hand_case(HAND_DEMAND)
    links = omn.assign(network, demand, mode="car", routes="shortest", congestion=False).links.set_index("link_id")
    expected = {link: HAND_FLOWS.get(link, 0.0) for link in links.index}
    assert links["flow"].to_dict() == expected


def test_no_flow_passes_through_a_centroid():
    """The 30 trips from C to B would save 7.8 min through centroid A: its connectors carry none of them."""
    network, demand = hand_case([("C", "B", "everyone", "car", 30.0)])
    links = omn.assign(network, demand, mode="car", routes="shortest", congestion=False).links.set_index("link_id")
    at_centroid_a = links[links.index.str.startswith("connector_A_")]
    assert len(at_centroid_a) == 6 and (at_centroid_a["flow"] == 0.0).all()
    assert links.loc["a1-b1", "flow"] == 30.0


def test_the_skims_of_a_run_are_the_hand_costs_of_its_pairs():
    network, demand = hand_case(HAND_DEMAND)
    skims = omn.assign(network, demand, mode="car", routes="shortest", congestion=False).skims.set_index(["origin", "destination"])
    assert skims["cost"].to_dict() == pytest.approx({("A", "B"): 2.2, ("B", "A"): 3.2, ("C", "B"): 11.1}, rel=1e-12)


def test_the_shortest_route_is_the_hand_route():
    network, _ = hand_case(HAND_DEMAND)
    route = omn.shortest_route(network, "C", "B", mode="car")
    assert route["links"].tolist() == ["c-a1;a1-b1;connector_B_1_in"]
    assert route["time_min"].tolist() == pytest.approx([11.1], rel=1e-12)


# No link reaches c, so a row to zone C has no route. Three such rows on two pairs, and one row with a route.
WITHOUT_ROUTE = [
    ("A", "C", "everyone", "car", 10.0),
    ("A", "C", "everyone", "car;bike", 5.0),
    ("B", "C", "everyone", "car", 1.0),
    ("A", "B", "everyone", "car", 100.0),
]


def run_without_route():
    network, demand = hand_case(WITHOUT_ROUTE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign(network, demand, mode="car", routes="shortest", congestion=False)


def run_without_route_only():
    network, demand = hand_case(WITHOUT_ROUTE[:3])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign(network, demand, mode="car", routes="shortest", congestion=False)


def test_a_row_without_a_route_is_counted_once_per_demand_row():
    assert run_without_route().record["warnings"]["rows_without_route"] == 3  # three rows, on two pairs


def test_a_row_without_a_route_is_shown_in_a_warning():
    network, demand = hand_case(WITHOUT_ROUTE)
    with pytest.warns(omn.TableWarning, match="^rows_without_route: 3 "):
        omn.assign(network, demand, mode="car", routes="shortest", congestion=False)


def test_the_trips_without_a_route_are_in_the_record():
    assert run_without_route().record["found"]["modes"]["car"]["trips_without_route_per_h"] == 16.0  # 10 + 5 + 1


def test_a_row_without_a_route_loads_nothing():
    """Only the 100 trips of A to B are on links: on the three links of their route."""
    assert run_without_route().links["flow"].sum() == 300.0


def run_with_a_row_inside_one_zone():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        network, demand = hand_case([("A", "A", "everyone", "car", 7.0), ("A", "B", "everyone", "car", 100.0)])
        return omn.assign(network, demand, mode="car", routes="shortest", congestion=False)


def test_a_row_from_a_zone_to_itself_is_counted():
    assert run_with_a_row_inside_one_zone().record["warnings"]["rows_inside_one_zone"] == 1


def test_the_iterations_table_names_the_loop_of_each_row_by_its_mode():
    assert run_with_a_row_inside_one_zone().iterations["loop"].tolist() == ["car"]


def test_the_trips_inside_one_zone_are_in_the_record():
    assert run_with_a_row_inside_one_zone().record["found"]["modes"]["car"]["trips_inside_one_zone_per_h"] == 7.0


def test_a_row_from_a_zone_to_itself_is_not_assigned():
    """Of the 107 trips only the 100 from A to B are assigned."""
    assert run_with_a_row_inside_one_zone().record["found"]["modes"]["car"]["trips_assigned_per_h"] == 100.0


def test_a_row_naming_another_mode_only_is_not_assigned():
    network, demand = hand_case([("A", "B", "everyone", "bike", 40.0), ("A", "B", "everyone", "car;bike", 100.0)])
    links = omn.assign(network, demand, mode="car", routes="shortest", congestion=False).links.set_index("link_id")
    assert links.loc["a3-b3", "flow"] == 100.0


def test_the_shortest_route_from_a_zone_to_itself_is_an_empty_table():
    network, _ = hand_case(HAND_DEMAND)
    assert len(omn.shortest_route(network, "A", "A", mode="car")) == 0


def test_a_link_column_called_cost_does_not_replace_a_pairs_cost_in_a_shortest_route_skim():
    # A to B costs 2.2 min on its links; a link column named `cost` (7 on every link) at a coefficient of 0.1 adds
    # 0.7 on each of the route's three links: the pair's cost is 4.3, and the column's sum, 21, is in `link_cost`.
    network, _ = hand_case(HAND_DEMAND)
    network = network.with_column("cost", [7.0] * len(network.links))
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "car.cost": 0.1}}})
    row = omn.skim(network, classes, mode="car").set_index(["origin", "destination"]).loc[("A", "B")]
    assert row[["cost", "link_cost"]].tolist() == pytest.approx([4.3, 21.0], rel=1e-12)


def test_given_link_times_replace_the_free_flow_times_in_a_skim():
    # With a3 -> b3 at 30 min instead of 2, A to B goes by a1: 0.1 + 10 + 0.1 = 10.2.
    network, _ = hand_case(HAND_DEMAND)
    skims = omn.skim(network, mode="car", link_times=pd.Series({"a3-b3": 30.0})).set_index(["origin", "destination"])
    assert skims.loc[("A", "B"), "cost"] == pytest.approx(10.2, rel=1e-12)
    assert skims.loc[("B", "A"), "cost"] == pytest.approx(3.2, rel=1e-12)


def tolled(mode="car"):
    """Two routes from p to q. Route 1: one link, 10 min, 4 000 m, toll 3 euros. Route 2: two links by r, 6 + 6 min,
    2 500 + 2 500 m, no toll."""
    nodes = pd.DataFrame({"node_id": ["p", "q", "r"], "x_m": [0.0, 4000.0, 2000.0], "y_m": [0.0, 0.0, 1500.0]})
    links = pd.DataFrame(
        {
            "link_id": ["direct", "first", "second"],
            "upstream": ["p", "p", "r"],
            "downstream": ["q", "r", "q"],
            "modes": mode,
            f"{mode}_time_min": [10.0, 6.0, 6.0],
            "length_m": [4000.0, 2500.0, 2500.0],
            "toll_eur": [3.0, 0.0, 0.0],
        }
    )
    zones = pd.DataFrame({"zone_id": ["P", "Q"], "node_id": ["p", "q"]})
    return omn.Network.from_tables(nodes, links, zones)


def test_a_skim_sums_the_time_the_length_and_the_toll_along_the_shortest_route():
    # Coefficients 0.1 per minute and 0.5 per euro of toll (`car.toll_eur`): route 1 costs 1.0 + 1.5 = 2.5, route 2
    # costs 1.2, the least: time 12 min, length 5 000 m, toll 0.
    classes = omn.Classes({"payer": {"coefficients": {"car_drive_min": 0.1, "car.toll_eur": 0.5}}})
    row = omn.skim(tolled(), classes, mode="car").set_index(["origin", "destination"]).loc[("P", "Q")]
    assert row[["cost", "time_min", "length_m", "toll_eur"]].tolist() == pytest.approx([1.2, 12.0, 5000.0, 0.0], rel=1e-12)


@pytest.mark.filterwarnings("ignore:tolls_not_priced")  # a time-only class prices no toll, as the warning says
def test_a_time_only_class_takes_the_tolled_link_when_it_is_the_fastest():
    # Time-only: the direct link, 10 min against 12, 4 000 m.
    row = omn.skim(tolled(), mode="car").set_index(["origin", "destination"]).loc[("P", "Q")]
    assert row[["cost", "time_min", "length_m"]].tolist() == pytest.approx([10.0, 10.0, 4000.0], rel=1e-12)


def test_a_toll_is_priced_by_car_toll_eur_alone_and_not_by_the_coefficients_on_euros():
    # 0.1 per minute, 0.5 per euro of a transit fare and 0.5 cost units a euro is worth, and 0.02 per euro of toll.
    # The toll of 3 euros is priced by `car.toll_eur` alone: route 1 costs 1.0 + 0.06 = 1.06, below route 2's 1.2.
    # Priced by either coefficient on euros as well it would cost 2.56 or more, and route 2 would be taken.
    classes = omn.Classes({"payer": {"coefficients": {"car_drive_min": 0.1, "transit_fare_eur": 0.5, "cost_per_eur": 0.5, "car.toll_eur": 0.02}}})
    row = omn.skim(tolled(), classes, mode="car").set_index(["origin", "destination"]).loc[("P", "Q")]
    assert row[["cost", "time_min", "toll_eur"]].tolist() == pytest.approx([1.06, 10.0, 3.0], rel=1e-12)


def test_a_toll_is_the_cars_and_a_walker_does_not_pay_it():
    # The same links for walkers, 0.1 per minute and 0.5 per euro of a car's toll: the toll is not theirs, so the
    # direct link at 10 min costs 1.0, below 1.2. Were the toll priced, 2.5 would send them round.
    classes = omn.Classes({"payer": {"coefficients": {"walk_min": 0.1, "car.toll_eur": 0.5}}})
    row = omn.skim(tolled("walk"), classes, mode="walk").set_index(["origin", "destination"]).loc[("P", "Q")]
    assert row[["cost", "time_min"]].tolist() == pytest.approx([1.0, 10.0], rel=1e-12)


def test_a_cyclist_does_not_pay_the_toll_either():
    # The same links for bikes, 0.1 per minute and 0.5 per euro of a car's toll: the direct link at 10 min costs 1.0.
    classes = omn.Classes({"payer": {"coefficients": {"bike_ride_min": 0.1, "car.toll_eur": 0.5}}})
    row = omn.skim(tolled("bike"), classes, mode="bike").set_index(["origin", "destination"]).loc[("P", "Q")]
    assert row[["cost", "time_min"]].tolist() == pytest.approx([1.0, 10.0], rel=1e-12)


def test_a_walkers_skim_does_not_list_the_toll_it_does_not_pay():
    classes = omn.Classes({"payer": {"coefficients": {"walk_min": 0.1, "car.toll_eur": 0.5}}})
    assert "toll_eur" not in omn.skim(tolled("walk"), classes, mode="walk").columns


# A toll is priced only by a class's coefficient `car.toll_eur`: a class with car trips on links that carry a toll and
# without that coefficient is warned of (`tolls_not_priced`), counted once per class. Classes a (0.1 per minute, 0.5
# cost units per euro, no toll coefficient) and b (0.5 per euro of toll) on the tolled links.
TOLL_CLASSES = {"a": {"coefficients": {"car_drive_min": 0.1, "cost_per_eur": 0.5}}, "b": {"coefficients": {"car_drive_min": 0.1, "car.toll_eur": 0.5}}}


def tolled_assignment(rows, **settings):
    network = tolled()
    demand = omn.Demand.from_table(pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), network)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign(network, demand, omn.Classes(TOLL_CLASSES), mode="car", routes="shortest", congestion=False, **settings)


def test_a_class_with_car_trips_on_tolled_links_and_no_car_toll_eur_is_counted():
    result = tolled_assignment([("P", "Q", "a", "car", 10.0), ("P", "Q", "b", "car", 10.0)])
    assert result.record["warnings"]["tolls_not_priced"] == 1  # class a


def test_a_class_without_car_trips_is_not_warned_of_the_toll():
    assert "tolls_not_priced" not in tolled_assignment([("P", "Q", "b", "car", 10.0)]).record["warnings"]


def test_a_class_without_car_toll_eur_is_warned_of_the_toll_once():
    network = tolled()
    demand = omn.Demand.from_table(pd.DataFrame([("P", "Q", "a", "car", 10.0)], columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), network)
    with pytest.warns(omn.TableWarning, match="^tolls_not_priced: 1 ") as caught:
        omn.assign(network, demand, omn.Classes(TOLL_CLASSES), mode="car", routes="shortest", congestion=False)
    assert len([one for one in caught if str(one.message).startswith("tolls_not_priced")]) == 1


def test_the_cost_of_a_pair_leaves_out_the_modes_asc():
    # A to B on the hand network: 2.2 min on its links at 1 per minute. The car's ASC of 5 is part of no cost: 2.2.
    network, _ = hand_case(HAND_DEMAND)
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "asc_car": 5.0}}})
    skims = omn.skim(network, classes, mode="car").set_index(["origin", "destination"])
    assert skims.loc[("A", "B"), "cost"] == pytest.approx(2.2, rel=1e-12)


def test_a_zone_to_itself_costs_half_the_cost_to_its_nearest_zone():
    # From A the car reaches B in 2.2 min and never C (no link leads into c): A to itself costs 0.5 * 2.2 = 1.1.
    network, _ = hand_case(HAND_DEMAND)
    skims = omn.skim(network, mode="car").set_index(["origin", "destination"])
    assert skims.loc[("A", "A"), "cost"] == pytest.approx(1.1, rel=1e-12)


def test_the_cost_of_a_route_leaves_out_the_modes_asc():
    # 2.2 min at 1 per minute; the car's ASC of 5 is part of no cost.
    network, _ = hand_case(HAND_DEMAND)
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "asc_car": 5.0}}})
    assert omn.shortest_route(network, "A", "B", mode="car", classes=classes)["cost"][0] == pytest.approx(2.2, rel=1e-12)


# Three modes on one network, their links in turn in the table, so that a mode's links are not the first rows:
#   walk p -> q, 3 000 m: 37.5 min at 4.8 km/h        car p -> r: 1 min        bike p -> q, 3 000 m: 12 min at 15 km/h
#   car r -> q: 1 min                                  car p -> q: 5 min
# By car p to q is 2 min by r (5 min direct); by bike 12 min; on foot 37.5 min.
def three_modes(demand_rows):
    nodes = pd.DataFrame({"node_id": ["p", "q", "r"], "x_m": [0.0, 3000.0, 1500.0], "y_m": [0.0, 0.0, 0.0]})
    links = pd.DataFrame(
        {
            "link_id": ["walk", "car_first", "bike", "car_second", "car_direct"],
            "upstream": ["p", "p", "p", "r", "p"],
            "downstream": ["q", "r", "q", "q", "q"],
            "modes": ["walk", "car", "bike", "car", "car"],
            "length_m": [3000.0, 1500.0, 3000.0, 1500.0, 3000.0],
            "car_time_min": [np.nan, 1.0, np.nan, 1.0, 5.0],
            "capacity_veh_h": [np.nan, 100.0, np.nan, np.nan, np.nan],
        }
    )
    zones = pd.DataFrame({"zone_id": ["P", "Q"], "node_id": ["p", "q"]})
    network = omn.Network.from_tables(nodes, links, zones)
    table = pd.DataFrame(demand_rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    return network, omn.Demand.from_table(table, network)


BY_MODE = [("P", "Q", "everyone", "car", 10.0), ("P", "Q", "everyone", "bike", 20.0), ("P", "Q", "everyone", "walk", 30.0)]


@pytest.mark.parametrize(
    "mode, flows",
    [("car", {"car_first": 10.0, "car_second": 10.0, "car_direct": 0.0}), ("bike", {"bike": 20.0}), ("walk", {"walk": 30.0})],
)
def test_each_mode_is_loaded_on_its_own_links(mode, flows):
    network, demand = three_modes(BY_MODE)
    links = omn.assign(network, demand, mode=mode, congestion=False, routes="shortest").links
    assert links.set_index("link_id")["flow"].to_dict() == flows


@pytest.mark.parametrize("mode, links", [("car", "car_first;car_second"), ("bike", "bike"), ("walk", "walk")])
def test_each_modes_route_names_its_own_links(mode, links):
    network, _ = three_modes(BY_MODE)
    assert omn.shortest_route(network, "P", "Q", mode=mode)["links"].tolist() == [links]


@pytest.mark.parametrize("mode, minutes", [("car", 2.0), ("bike", 12.0), ("walk", 37.5)])
def test_each_mode_has_its_own_least_time(mode, minutes):
    network, _ = three_modes(BY_MODE)
    skims = omn.skim(network, mode=mode).set_index(["origin", "destination"])
    assert skims.loc[("P", "Q"), "time_min"] == pytest.approx(minutes, rel=1e-12)


# Two classes by car from P to Q: 10 cars at 1 per minute, 4 trucks at 2 per minute, a truck counting as 2.5 cars.
TWO_CLASSES = omn.Classes(
    {"car": {"coefficients": {"car_drive_min": 1.0}}, "truck": {"coefficients": {"car_drive_min": 2.0}, "car_equivalent": 2.5}}
)
TWO_CLASS_DEMAND = [("P", "Q", "car", "car", 10.0), ("P", "Q", "truck", "car", 4.0)]


def two_class_run():
    network, demand = three_modes(TWO_CLASS_DEMAND)
    return omn.assign(network, demand, TWO_CLASSES, mode="car", routes="shortest", congestion=False)


def test_the_flow_of_each_class_on_each_link():
    # Both classes go by r (2 min against 5): 10 cars and 4 trucks on its two links, none on the direct link.
    flows = two_class_run().link_classes.set_index(["link_id", "class_id"])["flow"].to_dict()
    assert flows == {
        ("car_first", "car"): 10.0, ("car_second", "car"): 10.0, ("car_direct", "car"): 0.0,
        ("car_first", "truck"): 4.0, ("car_second", "truck"): 4.0, ("car_direct", "truck"): 0.0,
    }  # fmt: skip


def test_the_cost_of_each_link_for_each_class():
    # A link's cost is its minutes times the class's coefficient: 1, 1, 5 for cars and 2, 2, 10 for trucks.
    costs = two_class_run().link_classes.set_index(["link_id", "class_id"])["cost"].to_dict()
    assert costs == {
        ("car_first", "car"): 1.0, ("car_second", "car"): 1.0, ("car_direct", "car"): 5.0,
        ("car_first", "truck"): 2.0, ("car_second", "truck"): 2.0, ("car_direct", "truck"): 10.0,
    }  # fmt: skip


def test_the_flow_in_car_equivalents_weighs_each_class():
    # 10 cars + 4 trucks * 2.5 = 20 car equivalents on each link by r; the flow itself is 14 vehicles.
    links = two_class_run().links.set_index("link_id")
    assert links.loc["car_first", ["flow", "flow_car_equivalent"]].tolist() == [14.0, 20.0]


def test_volume_over_capacity_is_the_car_equivalents_over_the_capacity():
    # 20 car equivalents on a capacity of 100 vehicles per hour: 0.2.
    assert two_class_run().links.set_index("link_id").loc["car_first", "volume_capacity"] == pytest.approx(0.2, rel=1e-12)


def test_a_link_without_a_capacity_has_no_volume_over_capacity():
    # car_second and car_direct have no capacity.
    links = two_class_run().links.set_index("link_id")
    assert links.loc[["car_second", "car_direct"], "volume_capacity"].isna().all()


def numbers(table):
    """A table's numeric columns as bytes, without the run time, and its other columns as lists."""
    table = table.drop(columns=["seconds"], errors="ignore")
    numeric = table.select_dtypes("number")
    return numeric.to_numpy(dtype=float).tobytes(), table.drop(columns=numeric.columns).to_numpy().tolist()


@pytest.fixture(scope="module")
def sixty_zones():
    """60 nodes, each a zone (eight blocks of origins), 360 random links, and trips that are not round numbers, so
    that sums added in another order would differ in their last bits."""
    rng = np.random.default_rng(5)
    names = [f"n{i}" for i in range(60)]
    nodes = pd.DataFrame({"node_id": names, "x_m": rng.uniform(0, 5000, 60), "y_m": rng.uniform(0, 5000, 60)})
    pairs = sorted({(int(a), int(b)) for a, b in rng.integers(0, 60, (360, 2)) if a != b})
    links = pd.DataFrame(
        {
            "link_id": [f"l{i}" for i in range(len(pairs))],
            "upstream": [names[a] for a, _ in pairs],
            "downstream": [names[b] for _, b in pairs],
            "modes": "car",
            "car_time_min": rng.uniform(1.0, 10.0, len(pairs)),
            "capacity_veh_h": 1000.0,
        }
    )
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": names, "node_id": names}))
    rows = [(o, d, "everyone", "car", float(rng.uniform(0.5, 300.0) / 7.0)) for o in names for d in names if o != d and rng.random() < 0.3]
    table = pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    return omn.Case("sixty", network, omn.Demand.from_table(table, network))


def quiet_all_or_nothing(case, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)  # some random pairs have no route
        return all_or_nothing(case, **settings)


@pytest.mark.parametrize("table", ["links", "link_classes", "skims", "iterations"])
@pytest.mark.parametrize("threads", [2, 8])
def test_a_table_is_identical_at_any_number_of_threads(sixty_zones, table, threads):
    one, other = quiet_all_or_nothing(sixty_zones, threads=1), quiet_all_or_nothing(sixty_zones, threads=threads)
    assert numbers(getattr(one, table)) == numbers(getattr(other, table))


@pytest.mark.parametrize("table", ["links", "link_classes", "skims", "iterations"])
def test_a_table_is_identical_over_two_runs(sixty_zones, table):
    one, other = quiet_all_or_nothing(sixty_zones), quiet_all_or_nothing(sixty_zones)
    assert numbers(getattr(one, table)) == numbers(getattr(other, table))


@pytest.mark.parametrize("threads", [2, 8])
def test_a_skim_is_identical_at_any_number_of_threads(sixty_zones, threads):
    assert numbers(omn.skim(sixty_zones.network, threads=1)) == numbers(omn.skim(sixty_zones.network, threads=threads))


def test_a_saved_result_opens_with_equal_tables_and_record(sioux_falls, tmp_path):
    result = all_or_nothing(sioux_falls)
    result.save(tmp_path / "run")
    opened = omn.Result.open(tmp_path / "run")
    for name in ("links", "link_classes", "skims", "iterations"):
        pd.testing.assert_frame_equal(getattr(opened, name), getattr(result, name), check_exact=True)
    assert opened.routes is None and opened.modes is None and opened.lines is None
    assert opened.record == result.record


def saved_twice(folder):
    """Into one folder: a result by the logit, which holds a routes table, then one on shortest routes, which holds
    none."""
    network, demand = hand_case(HAND_DEMAND)
    omn.assign(network, demand, mode="car", routes="logit", congestion=False, route_set_size=2).save(folder)
    omn.assign(network, demand, mode="car", routes="shortest", congestion=False).save(folder)


def test_a_result_saved_over_one_with_routes_opens_without_routes(tmp_path):
    saved_twice(tmp_path / "run")
    assert omn.Result.open(tmp_path / "run").routes is None


def test_a_result_saved_into_a_folder_leaves_the_folders_other_files(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "notes.txt").write_text("my notes", encoding="utf-8")
    saved_twice(tmp_path / "run")
    assert (tmp_path / "run" / "notes.txt").read_text(encoding="utf-8") == "my notes"


def hand_record(**settings):
    network, demand = hand_case(HAND_DEMAND)
    return omn.assign(network, demand, mode="car", routes="shortest", congestion=False, **settings).record


def test_the_record_holds_the_settings_the_run_used():
    assert hand_record(threads=2)["settings"] == {"routes": "shortest", "congestion": False, "skim_pairs": "demand", "threads": 2}


SKIMS_SETTINGS = ("nest_scale", "max_routes", "route_cost_tolerance", "route_set_size", "link_penalty", "path_size_penalty")


@pytest.mark.parametrize("skim_pairs", ["demand", "all"])
def test_the_record_of_an_all_or_nothing_assignment_names_what_its_skims_depend_on(skim_pairs):
    # A pair with demand has one route, whose cost is its skim: nothing more is read. Every pair (`all`): a pair
    # without demand is searched (route_set_size routes that differ by link_penalty and path_size_penalty) and has
    # the cost of the cheapest of its max_routes picked at route_cost_tolerance. All-or-nothing has no logsum, so
    # nest_scale is never read. The defaults: 6, 0.0001, 6, 0.2, 0.
    settings = hand_record(skim_pairs=skim_pairs)["settings"]
    expected = dict(zip(SKIMS_SETTINGS, (None, 6, 0.0001, 6, 0.2, 0.0))) if skim_pairs == "all" else dict.fromkeys(SKIMS_SETTINGS)
    assert {name: settings.get(name) for name in SKIMS_SETTINGS} == expected


def test_the_record_holds_the_networks_parameters():
    assert hand_record()["parameters"] == {"bike_speed": 15.0, "walk_speed": 4.8}


def test_the_record_holds_the_trips_assigned():
    assert hand_record()["found"]["modes"]["car"]["trips_assigned_per_h"] == 180.0  # 100 + 50 + 30


def test_the_record_holds_the_hours_travelled_on_links_other_than_connectors():
    # A to B 100 trips * 2 min, B to A 50 * 3 min, C to B 30 * (1 + 10) min: 200 + 150 + 330 = 680 min = 34 / 3 h.
    assert hand_record()["found"]["modes"]["car"]["hours_travelled_per_h"] == pytest.approx(34 / 3, rel=1e-12)


def test_the_record_holds_the_kilometres_travelled_on_links_other_than_connectors():
    # The nodes are 100 m apart in table order (c, a1, a2, a3, b1, b2, b3), so a3-b3, b2-a2 and a1-b1 are 300 m
    # and c-a1 100 m: (100 * 300 + 50 * 300 + 30 * 400) m = 57 km.
    assert hand_record()["found"]["modes"]["car"]["km_travelled_per_h"] == pytest.approx(57.0, rel=1e-12)


def test_the_record_holds_the_mean_time_of_a_trip_with_its_connectors():
    # 100 * 2.2 + 50 * 3.2 + 30 * 11.1 = 713 min over 180 trips.
    assert hand_record()["found"]["modes"]["car"]["mean_trip_time_min"] == pytest.approx(713 / 180, rel=1e-12)


def test_a_record_without_an_assigned_trip_is_equal_to_itself_when_opened(tmp_path):
    """No trip is assigned, so there is no mean trip time: the record must hold no value that differs from itself."""
    result = run_without_route_only()
    result.save(tmp_path / "run")
    assert omn.Result.open(tmp_path / "run").record == result.record



@pytest.mark.parametrize("mode, routes, congestion", [("car", "logit", True), ("bike", "logit", False), ("walk", "shortest", False)])
def test_the_default_routes_and_congestion_of_each_mode(mode, routes, congestion):
    run = settings_of(mode, {})
    assert (run["routes"], run["congestion"]) == (routes, congestion)


@pytest.mark.parametrize("mode, route_set", [("car", "grown"), ("bike", "fixed")])
def test_the_default_route_set_of_each_mode(mode, route_set):
    # Cars at the link-based SUE, bikes by the logit on a set made once.
    assert settings_of(mode, {})["route_set"] == route_set


def test_routes_least_cost_is_refused_as_any_unknown_word():
    # The routes of all-or-nothing and of the DUE are named `shortest`.
    with pytest.raises(ValueError, match="routes is 'least_cost'"):
        settings_of("car", {"routes": "least_cost"})


def test_walking_asked_by_logit_takes_its_shortest_path_and_is_warned_of():
    # Walking never has an alternative.
    with pytest.warns(omn.TableWarning, match="^walking_by_logit"):
        assert settings_of("walk", {"routes": "logit"})["routes"] == "shortest"


def test_congestion_asked_for_bikes_stays_off():
    assert settings_of("bike", {"congestion": True})["congestion"] is False


def test_walkers_are_assigned_with_the_default_settings():
    """The defaults of walk are shortest routes without congestion: all-or-nothing."""
    network, demand = three_modes(BY_MODE)
    assert omn.assign(network, demand, mode="walk").links.set_index("link_id")["flow"].to_dict() == {"walk": 30.0}


def test_a_setting_that_does_not_exist_is_refused():
    network, demand = hand_case(HAND_DEMAND)
    with pytest.raises(ValueError, match="congestoin"):
        omn.assign(network, demand, mode="car", congestoin=False)


@pytest.mark.parametrize("threads", [-1, 2.7, "two", True])
def test_threads_that_are_not_a_whole_number_from_zero_are_refused(threads):
    network, demand = hand_case(HAND_DEMAND)
    with pytest.raises(ValueError, match="threads"):
        omn.assign(network, demand, mode="car", routes="shortest", congestion=False, threads=threads)


def test_a_mode_that_does_not_exist_is_refused_by_a_skim():
    network, _ = hand_case(HAND_DEMAND)
    with pytest.raises(ValueError, match="boat"):
        omn.skim(network, mode="boat")


def test_a_class_that_does_not_exist_is_refused_by_the_shortest_route():
    network, _ = hand_case(HAND_DEMAND)
    with pytest.raises(ValueError, match="nobody"):
        omn.shortest_route(network, "A", "B", class_id="nobody")


def test_no_class_at_all_is_refused():
    with pytest.raises(ValueError, match="class"):
        omn.Classes({})


def test_a_negative_cost_is_refused_by_the_name_of_its_link():
    # A coefficient of -1 per minute makes every car link's cost negative; the first in the table is c-a1.
    network, _ = hand_case(HAND_DEMAND)
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": -1.0}}})
    with pytest.raises(ValueError, match="'c-a1'"):
        omn.skim(network, classes, mode="car")
