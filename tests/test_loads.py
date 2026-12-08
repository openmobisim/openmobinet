"""The routes behind an assignment (`Result.routes_between`, `openmobinet.loads`): the weights of the loads by hand,
and properties every equilibrium's routes have: a pair's weights add up to 1, its routes' flows to its trips, and
the routes of all pairs to the flows on the links. Without congestion a pair's route is its shortest route,
against networkx. The routes of the network of Braess are validation tests, in test_equilibrium_validation.py.
"""

import warnings

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import openmobinet as omn
from openmobinet.assign import Mix
from openmobinet.loads import picked
from test_equilibrium import case_of

METHODS = ("msa", "frank_wolfe", "biconjugate_frank_wolfe")
# Five links, three pairs, two classes that pay a toll of 4 euros on link ab differently (a car 1 minute per euro, a
# truck 0.25): the classes pay different costs, so each has its own routes.
FIVE_LINKS = [
    ("am0", "A", "M", 14.0, 1200.0, 0.15, 4.0),
    ("am1", "A", "M", 10.0, 800.0, 0.15, 4.0),
    ("mb0", "M", "B", 7.0, 600.0, 0.15, 4.0),
    ("mb1", "M", "B", 7.0, 600.0, 0.15, 4.0),
    ("ab", "A", "B", 18.0, 900.0, 0.15, 4.0),
]
TRIPS = [("A", "B", "car", 900.0), ("A", "B", "truck", 400.0), ("A", "M", "car", 300.0), ("A", "M", "truck", 100.0), ("M", "B", "car", 1200.0)]
CLASSES = {"car": {"coefficients": {"car_drive_min": 1.0, "money_eur": 1.0}}, "truck": {"coefficients": {"car_drive_min": 1.0, "money_eur": 0.25}}}


def five_links(method, **settings):
    case = case_of(FIVE_LINKS, TRIPS, omn.Classes(CLASSES))
    network = case.network.with_column("toll_eur", [0.0, 0.0, 0.0, 0.0, 4.0])
    demand = omn.Demand.from_table(case.demand.table, network)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign(network, demand, case.classes, mode="car", routes="shortest", method=method, gap=0.0, max_iterations=40, **settings)


def all_routes(result):
    return pd.concat([result.routes_between(o, d) for o, d in (("A", "B"), ("A", "M"), ("M", "B"))], ignore_index=True)


# The weights of the loads, by hand: x = y0; a move of 1/2 towards y1 gives (1/2, 1/2); a conjugate move of 1/2 towards
# 0.6 y2 + 0.4 y1 gives (1/4, 1/2 * 1/2 + 1/2 * 0.4, 1/2 * 0.6) = (0.25, 0.45, 0.3); a biconjugate move of 1/2 towards
# 0.5 y3 + 0.3 * (the last point, 0.4 y1 + 0.6 y2) + 0.2 * (the point before it, y1) = 0.32 y1 + 0.18 y2 + 0.5 y3
# gives (0.125, 0.225 + 0.16, 0.15 + 0.09, 0.25) = (0.125, 0.385, 0.24, 0.25).
def test_the_weights_of_the_loads_follow_the_moves_by_hand():
    mix = Mix({}, np.zeros(1))
    mix.move(np.zeros(1), 0.5, (1.0, 0.0, 0.0))
    mix.move(np.zeros(1), 0.5, (0.6, 0.4, 0.0))
    mix.move(np.zeros(1), 0.5, (0.5, 0.3, 0.2))
    assert mix.weights == pytest.approx([0.125, 0.385, 0.24, 0.25], abs=1e-15)


@pytest.mark.parametrize("method", METHODS)
def test_the_weights_of_a_pairs_routes_add_up_to_one(method):
    weights = all_routes(five_links(method)).groupby(["origin", "destination", "class_id"])["weight"].sum()
    assert weights.to_numpy() == pytest.approx(np.ones(5), abs=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_the_flows_of_a_pairs_routes_add_up_to_its_trips(method):
    flows = all_routes(five_links(method)).groupby(["origin", "destination", "class_id"])["flow"].sum()
    assert flows.to_dict() == pytest.approx({(o, d, c): trips for o, d, c, trips in TRIPS}, rel=1e-12)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("objective", ["user", "system"])
def test_the_routes_of_all_pairs_carry_each_classs_flow_on_every_link(method, objective):
    """Every pair's routes, each with its flow, put back on the links: the flow of each class on each link."""
    result = five_links(method, objective=objective)
    on_links = {}
    for _, route in all_routes(result).iterrows():
        for link in route["links"].split(";"):
            on_links[(link, route["class_id"])] = on_links.get((link, route["class_id"]), 0.0) + route["flow"]
    table = result.link_classes.set_index(["link_id", "class_id"])["flow"]
    assert pd.Series(on_links).reindex(table.index).fillna(0.0).to_numpy() == pytest.approx(table.to_numpy(), abs=1e-9)


def test_the_classes_paying_different_costs_take_different_routes():
    """The toll of 4 costs a car 4 minutes and a truck 1: at the equilibrium the trucks from A to B take link ab
    more than the cars do (a property of the classes' costs, whatever the flows)."""
    routes = all_routes(five_links("biconjugate_frank_wolfe"))
    on_ab = routes[(routes["origin"] == "A") & (routes["destination"] == "B") & (routes["links"] == "ab")].set_index("class_id")["weight"]
    assert on_ab.get("truck", 0.0) > on_ab.get("car", 0.0)


def test_without_congestion_a_pairs_route_is_its_shortest_route_by_networkx():
    # P to U: 5 routes; the quickest, by T, takes 3.03 min; the direct link takes 9.17 min.
    rng = np.random.default_rng(35)
    links = [(f"{a}{b}", a, b, float(rng.uniform(1.0, 10.0)), np.nan, 0.15, 4.0) for a in "PQRSTU" for b in "PQRSTU" if a != b and rng.random() < 0.5]
    case = case_of(links, [("P", "U", 10.0)])
    graph = nx.DiGraph([(up, down, {"weight": minutes, "id": link}) for link, up, down, minutes, *_ in links])
    assert len(list(nx.all_simple_paths(graph, "P", "U"))) >= 2  # the pair has a choice
    path = nx.shortest_path(graph, "P", "U", weight="weight")
    expected = ";".join(graph.edges[a, b]["id"] for a, b in zip(path, path[1:]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign(case.network, case.demand, mode="car", routes="shortest", congestion=False)
    assert result.routes_between("P", "U")[["links", "weight", "flow"]].values.tolist() == [[expected, 1.0, 10.0]]


@pytest.mark.parametrize("congestion", [False, True], ids=["all_or_nothing", "due"])
def test_a_routes_cost_leaves_out_the_modes_asc(congestion):
    # One link of 10 min without a capacity (its time never changes), 1 per minute: 10. The car's ASC of +3 is part
    # of no cost (the user, 2026-12-08).
    classes = omn.Classes({"everyone": {"coefficients": {"car_drive_min": 1.0, "is_car": 3.0}}})
    case = case_of([("ab", "A", "B", 10.0, np.nan, 0.15, 4.0)], [("A", "B", 100.0)], classes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign(case.network, case.demand, case.classes, mode="car", routes="shortest", congestion=congestion)
    assert result.routes_between("A", "B")["cost"].tolist() == pytest.approx([10.0], rel=1e-12)


def test_a_pair_without_trips_has_no_routes():
    assert len(five_links("frank_wolfe").routes_between("B", "A")) == 0


def test_a_result_opened_from_a_folder_keeps_no_loads(tmp_path):
    five_links("frank_wolfe").save(tmp_path / "saved")
    with pytest.raises(ValueError, match="keeps no loads"):
        omn.Result.open(tmp_path / "saved").routes_between("A", "B")


def test_a_mode_assigned_by_the_logit_has_its_routes_in_the_routes_table():
    case = case_of(FIVE_LINKS, [("A", "B", 100.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign(case.network, case.demand, mode="car", routes="logit", congestion=False)
    with pytest.raises(ValueError, match="routes table"):
        result.routes_between("A", "B")


def test_a_run_keeps_its_last_car_assignment_so_a_pairs_routes_carry_its_car_trips():
    """`omn.run` between two zones with car and walk: the car routes of the pair add up to the car trips the run
    gave it (its `modes` table)."""
    nodes = pd.DataFrame({"node_id": ["A", "M", "B"], "x_m": [0.0, 1500.0, 3000.0], "y_m": [0.0, 500.0, 0.0]})
    links = [
        {"link_id": "AB", "upstream": "A", "downstream": "B", "modes": "car", "length_m": 3000.0, "car_time_min": 6.0, "capacity_veh_h": 300.0},
        {"link_id": "AM", "upstream": "A", "downstream": "M", "modes": "car", "length_m": 1600.0, "car_time_min": 4.0, "capacity_veh_h": 300.0},
        {"link_id": "MB", "upstream": "M", "downstream": "B", "modes": "car", "length_m": 1600.0, "car_time_min": 4.0, "capacity_veh_h": 300.0},
        {"link_id": "wAB", "upstream": "A", "downstream": "B", "modes": "walk", "length_m": 3000.0},
    ]
    network = omn.Network.from_tables(nodes, pd.DataFrame(links), pd.DataFrame({"zone_id": ["A", "B"], "node_id": ["A", "B"]}))
    demand = omn.Demand.from_table(pd.DataFrame({"origin": ["A"], "destination": ["B"], "class_id": ["everyone"], "modes": ["car;walk"], "trips_per_h": [900.0]}), network)
    result = omn.run(network, demand, routes={"car": "shortest"})
    car_trips = result.modes.set_index("mode")["trips_per_h"]["car"]
    assert result.routes_between("A", "B")["flow"].sum() == pytest.approx(car_trips, rel=1e-12)


def test_the_routes_picked_are_the_cheapest_then_of_most_flow_then_found_first():
    # Pair O-D, class c: five routes, numbered in the order found, of cost 5, 3, 3, 3, 9 and flow 1, 2, 4, 4, 0; at
    # most 3: the three of cost 3, the two of flow 4 first (route 2 found before route 3), then route 1. Pair O-E
    # has one route, which it keeps.
    found = pd.DataFrame({
        "origin": ["O"] * 6, "destination": ["D"] * 5 + ["E"], "class_id": "c", "number": [0, 1, 2, 3, 4, 0],
        "cost": [5.0, 3.0, 3.0, 3.0, 9.0, 7.0], "flow": [1.0, 2.0, 4.0, 4.0, 0.0, 6.0],
    })  # fmt: skip
    assert picked(found, 3).groupby("destination")["number"].apply(list).to_dict() == {"D": [2, 3, 1], "E": [0]}


def test_at_a_due_the_routes_picked_of_equal_cost_to_the_gap_are_those_of_most_flow():
    # Three links of 10 min, 1 000, 800 and 600 veh/h, 2 400 trips, at DUE: equal times, the flows in proportion to
    # the capacities, 1 000, 800 and 600. Their costs are equal to the gap; at most 2: links one and two.
    from test_sue_link_based import parallel

    case = parallel([("one", 10.0, 1000.0), ("two", 10.0, 800.0), ("three", 10.0, 600.0)], 2400.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign(case.network, case.demand, mode="car", routes="shortest")
    kept = result.loads["car"]
    found = picked(kept.found(["O"], ["D"]), 2, result.record["settings"]["gap"])
    assert sorted(kept.graph.link_ids[arcs][0] for arcs in found["arcs"]) == ["one", "two"]
