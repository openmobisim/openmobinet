"""Logit loading on route sets and the stochastic user equilibrium: every expected value is worked out by hand, at
closed form, or as a root found in the test.
"""

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn
from openmobinet.logit import RouteSet

SIOUX_FALLS = Path(__file__).parent / "fixtures" / "sioux_falls"
ROUTE_COLUMNS = ["origin", "destination", "class_id", "mode", "route", "links", "length_m", "time_min", "cost", "path_size", "probability", "flow"]


def case_of(nodes, links, trips, mode, classes=None):
    """A case with zones O and D on the nodes of those names and `trips` per hour from O to D by `mode`."""
    zones = pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]})
    network = omn.Network.from_tables(pd.DataFrame(nodes), pd.DataFrame(links), zones)
    class_id = "everyone" if classes is None else classes.ids[0]
    table = pd.DataFrame([("O", "D", class_id, mode, trips)], columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    return omn.Case("hand", network, omn.Demand.from_table(table, network), classes)


def run(case, mode, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign(case.network, case.demand, case.classes, mode=mode, **{"route_set": "fixed", **settings})


# Three bike routes of the same length: O -> A is 2 km, two links side by side from A to D are 4 km each, and a
# direct link from O to D is 6 km. At one speed the three routes cost the same.
#
# Path sizes by length: the two routes by A share O -> A (2 of their 6 km) between the two of them and have their
# own 4 km: (2 / 6) / 2 + 4 / 6 = 5 / 6. The direct route shares nothing: 1.
# Plain logit (b = 0): equal costs, 1 / 3 each.
# Path-size logit (b = -1): P is proportional to exp(ln PS) = PS: 5/6, 5/6, 1, that is 5/16, 5/16, 6/16.
def three_routes(classes=None, trips=96.0):
    nodes = {"node_id": ["O", "A", "D"], "x_m": [0.0, 2000.0, 6000.0], "y_m": [0.0, 0.0, 0.0]}
    links = {
        "link_id": ["oa", "ad1", "ad2", "od"],
        "upstream": ["O", "A", "A", "O"],
        "downstream": ["A", "D", "D", "D"],
        "modes": "bike",
        "length_m": [2000.0, 4000.0, 4000.0, 6000.0],
    }
    return case_of(nodes, links, trips, "bike", classes)


PATH_SIZE_LOGIT = omn.Classes({"c": {"coefficients": {"bike_ride_min": 1.0, "bike_ln_path_size": -1.0}}})


def by_links(table, column):
    return table.set_index("links")[column].to_dict()


def test_the_routes_table_has_its_columns():
    assert list(run(three_routes(), "bike").routes.columns) == ROUTE_COLUMNS


def test_three_equal_routes_take_a_third_each_under_the_plain_logit():
    shares = by_links(run(three_routes(), "bike").routes, "probability")
    assert shares == pytest.approx({"oa;ad1": 1 / 3, "oa;ad2": 1 / 3, "od": 1 / 3}, rel=1e-12)


def test_the_path_sizes_of_the_three_routes_are_five_sixths_five_sixths_and_one():
    sizes = by_links(run(three_routes(), "bike").routes, "path_size")
    assert sizes == pytest.approx({"oa;ad1": 5 / 6, "oa;ad2": 5 / 6, "od": 1.0}, rel=1e-12)


def test_the_path_size_logit_gives_five_five_and_six_sixteenths():
    shares = by_links(run(three_routes(PATH_SIZE_LOGIT), "bike").routes, "probability")
    assert shares == pytest.approx({"oa;ad1": 5 / 16, "oa;ad2": 5 / 16, "od": 6 / 16}, rel=1e-12)


def test_a_routes_flow_is_its_pairs_trips_times_its_probability():
    # 96 trips per hour: 30, 30 and 36 under the path-size logit.
    flows = by_links(run(three_routes(PATH_SIZE_LOGIT), "bike").routes, "flow")
    assert flows == pytest.approx({"oa;ad1": 30.0, "oa;ad2": 30.0, "od": 36.0}, rel=1e-12)


def test_the_links_carry_the_flows_of_the_routes_that_use_them():
    # Plain logit, 96 trips per hour, 32 per route: O -> A carries two routes.
    flows = run(three_routes(), "bike").links.set_index("link_id")["flow"].to_dict()
    assert flows == pytest.approx({"oa": 64.0, "ad1": 32.0, "ad2": 32.0, "od": 32.0}, rel=1e-12)


def test_the_cost_of_a_pair_under_logit_routes_is_the_logsum():
    # Three routes of 24 min (6 km at 15 km/h) at nest_scale = 0.5: -0.5 * ln(3 * exp(-24 / 0.5)) = 24 - 0.5 * ln 3.
    assert run(three_routes(), "bike").skims["cost"].tolist() == pytest.approx([24 - 0.5 * math.log(3)], rel=1e-12)


def test_the_logsum_holds_the_path_size_term():
    # Path-size logit at nest_scale = 0.5: -0.5 * ln((5/6 + 5/6 + 1) * exp(-48)) = 24 - 0.5 * ln(8 / 3).
    assert run(three_routes(PATH_SIZE_LOGIT), "bike").skims["cost"].tolist() == pytest.approx([24 - 0.5 * math.log(8 / 3)], rel=1e-12)


def test_the_path_size_counts_a_links_routes_within_the_pair_only():
    # A second origin P, joined to A like O (2 km) and to D directly (6 km): the links from A to D are now used by
    # one route of each pair. Within a pair nothing changed: 5/6, 5/6 and 1 for both pairs.
    nodes = {"node_id": ["O", "P", "A", "D"], "x_m": [0.0, 0.0, 2000.0, 6000.0], "y_m": [0.0, 500.0, 0.0, 0.0]}
    links = {
        "link_id": ["oa", "pa", "ad1", "ad2", "od", "pd"],
        "upstream": ["O", "P", "A", "A", "O", "P"],
        "downstream": ["A", "A", "D", "D", "D", "D"],
        "modes": "bike",
        "length_m": [2000.0, 2000.0, 4000.0, 4000.0, 6000.0, 6000.0],
    }
    zones = pd.DataFrame({"zone_id": ["O", "P", "D"], "node_id": ["O", "P", "D"]})
    network = omn.Network.from_tables(pd.DataFrame(nodes), pd.DataFrame(links), zones)
    rows = [("O", "D", "everyone", "bike", 96.0), ("P", "D", "everyone", "bike", 96.0)]
    demand = omn.Demand.from_table(pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), network)
    sizes = by_links(omn.assign(network, demand, mode="bike").routes, "path_size")
    assert sizes == pytest.approx({"oa;ad1": 5 / 6, "oa;ad2": 5 / 6, "od": 1.0, "pa;ad1": 5 / 6, "pa;ad2": 5 / 6, "pd": 1.0}, rel=1e-12)


def test_two_zones_on_one_node_keep_their_own_rows():
    # Zones O2 and D2 share the nodes of O and D. 96 trips from O to D and 48 from O2 to D2: a third each way.
    case = three_routes()
    zones = pd.DataFrame({"zone_id": ["O", "D", "O2", "D2"], "node_id": ["O", "D", "O", "D"]})
    network = case.network.replace(zones=zones)
    rows = [("O", "D", "everyone", "bike", 96.0), ("O2", "D2", "everyone", "bike", 48.0)]
    demand = omn.Demand.from_table(pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), network)
    routes = omn.assign(network, demand, mode="bike").routes
    flows = {pair: sorted(group["flow"]) for pair, group in routes.groupby(["origin", "destination"])}
    assert sorted(flows) == [("O", "D"), ("O2", "D2")]
    assert flows[("O", "D")] + flows[("O2", "D2")] == pytest.approx([32.0] * 3 + [16.0] * 3, rel=1e-12)


def test_routes_names_the_zones_asked_when_another_zone_shares_their_node():
    case = three_routes()
    zones = pd.DataFrame({"zone_id": ["O", "D", "O2", "D2"], "node_id": ["O", "D", "O", "D"]})
    # The second zone on the origin's node and the first on the destination's: neither "the first zone on the node"
    # nor "the last zone on the node" names both.
    table = omn.routes(case.network.replace(zones=zones), "O2", "D", mode="bike", k=1)
    assert (table["origin"].tolist(), table["destination"].tolist()) == (["O2"], ["D"])


def test_two_demand_rows_of_one_pair_and_class_are_loaded_together():
    # 60 trips that may only cycle and 36 that may cycle or walk: 96 cyclists on the pair, 32 per route.
    case = three_routes()
    rows = [("O", "D", "everyone", "bike", 60.0), ("O", "D", "everyone", "bike;walk", 36.0)]
    demand = omn.Demand.from_table(pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), case.network)
    assert omn.assign(case.network, demand, mode="bike").routes["flow"].tolist() == pytest.approx([32.0] * 3, rel=1e-12)


def test_routes_of_equal_cost_are_listed_by_their_links_order_in_the_table():
    # Of the three tied routes two are asked: whichever two they are, the one that starts with link oa (earlier in
    # the links table than od) comes first.
    listed = omn.routes(three_routes().network, "O", "D", mode="bike", k=2)["links"].tolist()
    assert listed == sorted(listed, key=lambda links: ["oa", "ad1", "ad2", "od"].index(links.split(";")[0]))


def test_the_cost_of_a_pair_under_logit_routes_holds_the_modes_constant():
    # The logsum 24 - 0.5 * ln 3 plus the bike's constant of 2.
    classes = omn.Classes({"c": {"coefficients": {"bike_ride_min": 1.0, "is_bike": 2.0}}})
    assert run(three_routes(classes), "bike").skims["cost"].tolist() == pytest.approx([26 - 0.5 * math.log(3)], rel=1e-12)


def test_the_time_of_a_pair_under_logit_routes_is_the_expected_time_over_its_routes():
    # Routes of 10 and 13 min at nest_scale = 1: P = 1 / (1 + exp(-3)) on the first; 10 P + 13 (1 - P) min.
    share = 1 / (1 + math.exp(-3.0))
    skims = run(two_routes(), "car", routes="logit", congestion=False, nest_scale=1.0).skims
    assert skims["time_min"].tolist() == pytest.approx([10 * share + 13 * (1 - share)], rel=1e-12)


def test_a_skim_under_logit_routes_holds_the_expected_value_of_a_cost_attribute():
    # Link two has 600 m of stress; the class pays 0.005 per metre of it: costs 10 and 13 + 3 = 16 at nest_scale = 1,
    # P(two) = 1 / (1 + exp(6)); the expected stress is 600 m times that.
    case = two_routes()
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "car.stress_m": 0.005}}})
    network = case.network.with_column("stress_m", [0.0, 600.0])
    table = pd.DataFrame([("O", "D", "c", "car", 2000.0)], columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    skims = omn.assign(network, omn.Demand.from_table(table, network), classes, mode="car", routes="logit", route_set="fixed", congestion=False, nest_scale=1.0).skims
    assert skims["stress_m"].tolist() == pytest.approx([600.0 / (1 + math.exp(6.0))], rel=1e-12)


def test_the_route_set_is_made_at_the_classs_own_cost():
    # The same stress makes link two cost 16 against link one's 10: no change. With 0.02 per metre link two would
    # cost 25, and with the stress on link one instead, link one costs 22 against 13: a set of one route is link two.
    case = two_routes()
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "car.stress_m": 0.02}}})
    network = case.network.with_column("stress_m", [600.0, 0.0])
    table = pd.DataFrame([("O", "D", "c", "car", 2000.0)], columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    routes = omn.assign(network, omn.Demand.from_table(table, network), classes, mode="car", routes="logit", congestion=False, max_routes=1).routes
    assert routes["links"].tolist() == ["two"]


def test_the_links_flows_are_the_sums_of_the_route_flows_after_a_stochastic_equilibrium():
    result = stochastic(9)
    assert result.links.set_index("link_id")["flow"].to_dict() == pytest.approx(by_links(result.routes, "flow"), rel=1e-12)


def test_the_path_size_term_acts_under_congestion_too():
    # The three equal car routes without capacities: the loop runs, the times never change, and the 96 trips stay
    # where the path-size logit puts them: 30, 30 and 36.
    nodes = {"node_id": ["O", "A", "D"], "x_m": [0.0, 2000.0, 6000.0], "y_m": [0.0, 0.0, 0.0]}
    links = {
        "link_id": ["oa", "ad1", "ad2", "od"],
        "upstream": ["O", "A", "A", "O"],
        "downstream": ["A", "D", "D", "D"],
        "modes": "car",
        "length_m": [2000.0, 4000.0, 4000.0, 6000.0],
        "car_speed_km_h": 30.0,
    }
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "car_ln_path_size": -1.0}}})
    result = run(case_of(nodes, links, 96.0, "car", classes), "car", routes="logit", gap=0.0, max_iterations=4)
    assert by_links(result.routes, "flow") == pytest.approx({"oa;ad1": 30.0, "oa;ad2": 30.0, "od": 36.0}, rel=1e-12)


def test_max_routes_limits_the_set():
    assert len(run(three_routes(), "bike", max_routes=2).routes) == 2


def test_a_route_of_length_zero_has_path_size_one():
    nodes = {"node_id": ["O", "D"], "x_m": [0.0, 0.0], "y_m": [0.0, 0.0]}
    links = {"link_id": ["a", "b"], "upstream": ["O", "O"], "downstream": ["D", "D"], "modes": "bike", "length_m": [0.0, 0.0], "bike_time_min": [1.0, 1.0]}
    assert run(case_of(nodes, links, 10.0, "bike"), "bike", routes="logit").routes["path_size"].tolist() == [1.0, 1.0]


# Two car routes of different cost, no congestion: a link of 10 min and a link of 13 min.
def two_routes(first=10.0, second=13.0, capacities=(np.nan, np.nan), trips=2000.0):
    nodes = {"node_id": ["O", "D"], "x_m": [0.0, 5000.0], "y_m": [0.0, 0.0]}
    links = {
        "link_id": ["one", "two"],
        "upstream": ["O", "O"],
        "downstream": ["D", "D"],
        "modes": "car",
        "car_time_min": [first, second],
        "capacity_veh_h": list(capacities),
    }
    return case_of(nodes, links, trips, "car")


@pytest.mark.parametrize("scale", [0.5, 1.0, 3.0])
def test_two_routes_split_by_the_binary_logit_of_their_cost_difference(scale):
    # P(the cheaper) = 1 / (1 + exp(-(13 - 10) / nest_scale)).
    shares = by_links(run(two_routes(), "car", routes="logit", congestion=False, nest_scale=scale).routes, "probability")
    assert shares["one"] == pytest.approx(1 / (1 + math.exp(-3.0 / scale)), rel=1e-12)


def test_one_route_per_pair_is_all_or_nothing():
    # With a set of one route, all 2 000 trips take the cheaper link, 10 min against 13.
    result = run(two_routes(), "car", routes="logit", congestion=False, max_routes=1)
    assert by_links(result.routes, "flow") == {"one": 2000.0}


# The stochastic user equilibrium of two parallel links: free-flow 10 and 12 min, capacities 1 000 and 2 000,
# 2 000 veh/h, time-only, nest_scale = 1. The flow x on link one solves x = 2 000 / (1 + exp(t1(x) - t2(2 000 - x))).
def bpr(free_flow, flow, capacity):
    return free_flow * (1 + 0.15 * (flow / capacity) ** 4)


def stochastic_root():
    def excess(x):
        return x - 2000.0 / (1 + math.exp(bpr(10.0, x, 1000.0) - bpr(12.0, 2000.0 - x, 2000.0)))

    low, high = 0.0, 2000.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if excess(middle) > 0 else (middle, high)
    return 0.5 * (low + high)


def stochastic(iterations, **settings):
    """The SUE of the two links by successive averages (unless another method is given)."""
    case = two_routes(10.0, 12.0, capacities=(1000.0, 2000.0))
    return run(case, "car", routes="logit", nest_scale=1.0, gap=0.0, max_iterations=iterations, **{"method": "msa", **settings})


def test_the_stochastic_equilibrium_nears_the_fixed_point_with_more_iterations():
    """Two tiers: the difference from the root after 50 iterations, and a smaller one after 2 000 that is under
    0.001 of the root."""
    root = stochastic_root()
    after_50, after_2000 = (abs(by_links(stochastic(n, step_exponent=1.0).routes, "flow")["one"] - root) / root for n in (50, 2000))
    print(f"stochastic equilibrium, relative error of link one: {after_50:.2e} after 50, {after_2000:.2e} after 2 000 iterations")
    assert after_2000 < after_50 and after_2000 < 1e-3


def test_the_first_residual_is_the_formula_by_hand():
    # The first loading is at free-flow times: f1 = 2 000 / (1 + exp(10 - 12)), f2 = 2 000 - f1. At those flows
    # the times are t1 and t2, the target is g1 = 2 000 / (1 + exp(t1 - t2)), and the residual is
    # (|f1 - g1| + |f2 - g2|) / 2 000 = 2 * |f1 - g1| / 2 000.
    f1 = 2000.0 / (1 + math.exp(10.0 - 12.0))
    g1 = 2000.0 / (1 + math.exp(bpr(10.0, f1, 1000.0) - bpr(12.0, 2000.0 - f1, 2000.0)))
    assert stochastic(1).iterations["gap"].iloc[0] == pytest.approx(2 * abs(f1 - g1) / 2000.0, rel=1e-9)


def test_the_route_flows_move_by_one_over_n_plus_one():
    assert stochastic(4, step_exponent=1.0).iterations["step"].tolist()[:3] == [1 / 2, 1 / 3, 1 / 4]


def test_by_default_the_steps_are_one_over_n_plus_one_to_the_power_three_quarters():
    assert stochastic(3).iterations["step"].tolist()[:2] == pytest.approx([2**-0.75, 3**-0.75], rel=1e-12)


def test_the_stochastic_equilibrium_nears_the_fixed_point_with_more_iterations_at_the_default_step():
    """Two tiers at the default step exponent: the difference from the root after 5 iterations, and a smaller one
    after 20 that is under 1e-9 of the root."""
    root = stochastic_root()
    after_5, after_20 = (abs(by_links(stochastic(n).routes, "flow")["one"] - root) / root for n in (5, 20))
    assert after_20 < after_5 and after_20 < 1e-9


def test_the_step_exponent_bends_the_steps():
    # 1 / (n + 1) ** 0.5: one over the root of 2, one over the root of 3.
    assert stochastic(3, step_exponent=0.5).iterations["step"].tolist()[:2] == pytest.approx([2**-0.5, 3**-0.5], rel=1e-12)


def test_a_step_exponent_above_one_is_taken():
    # 1 / (n + 1) ** 2: a quarter, a ninth. (Such steps die out before the equilibrium is reached; the
    # setting is taken as given.)
    assert stochastic(3, step_exponent=2.0).iterations["step"].tolist()[:2] == [1 / 4, 1 / 9]


def first_loading():
    """The flow on link one at the first loading, f1 = 2 000 / (1 + exp(10 - 12)), and its target at the times of
    that loading, g1 = 2 000 / (1 + exp(t1 - t2))."""
    f1 = 2000.0 / (1 + math.exp(10.0 - 12.0))
    g1 = 2000.0 / (1 + math.exp(bpr(10.0, f1, 1000.0) - bpr(12.0, 2000.0 - f1, 2000.0)))
    return f1, g1


def test_a_run_of_one_iteration_returns_the_first_loading():
    # The one iteration computes its residual and stops without a step: the flows are the first loading's.
    assert by_links(stochastic(1).routes, "flow")["one"] == pytest.approx(first_loading()[0], rel=1e-12)


def test_the_first_step_moves_the_flows_halfway_to_their_target():
    # The second iteration's flows are f1 + (g1 - f1) / 2.
    f1, g1 = first_loading()
    assert by_links(stochastic(2, step_exponent=1.0).routes, "flow")["one"] == pytest.approx(0.5 * (f1 + g1), rel=1e-12)


def test_the_links_times_after_a_stochastic_equilibrium_are_the_delay_function_at_the_flows_returned():
    result = stochastic(7)
    flow = by_links(result.routes, "flow")
    expected = [bpr(10.0, flow["one"], 1000.0), bpr(12.0, flow["two"], 2000.0)]
    assert result.links.set_index("link_id")["time_min"].tolist() == pytest.approx(expected, rel=1e-12)


def test_a_stochastic_run_stops_at_the_first_residual_at_or_under_its_gap():
    residuals = run(two_routes(10.0, 12.0, capacities=(1000.0, 2000.0)), "car", routes="logit", method="msa", nest_scale=1.0, gap=1e-3).iterations["gap"]
    assert residuals.iloc[-1] <= 1e-3 and (residuals.iloc[:-1] > 1e-3).all() and len(residuals) > 2


def test_the_flows_of_a_pair_add_up_to_its_trips_at_every_stop():
    assert stochastic(7).routes["flow"].sum() == pytest.approx(2000.0, rel=1e-12)


# Route sets are kept with the network; a changed network is a new network with its own.

def test_a_closed_link_is_in_no_route_of_the_changed_network():
    case = three_routes()
    run(case, "bike")  # makes and keeps the route sets of the first network
    closed = case.network.close("ad2")
    routes = omn.assign(closed, omn.Demand.from_table(case.demand.table, closed), mode="bike").routes
    assert sorted(routes["links"]) == ["oa;ad1", "od"]


def test_a_network_with_the_same_costs_and_a_link_turned_round_has_its_own_routes():
    """The direct link turned round costs the same and leads nowhere useful: the routes kept for the first
    network, at the same link costs, must not serve the second."""
    case = three_routes()
    run(case, "bike")
    turned = case.network.update(["od"], upstream="D", downstream="O")
    routes = omn.assign(turned, omn.Demand.from_table(case.demand.table, turned), mode="bike").routes
    assert sorted(routes["links"]) == ["oa;ad1", "oa;ad2"]


def test_the_first_network_keeps_its_own_routes_after_a_closure():
    case = three_routes()
    run(case, "bike")  # the first network's sets are made
    closed = case.network.close("ad2")
    omn.assign(closed, omn.Demand.from_table(case.demand.table, closed), mode="bike")  # and the changed network's
    assert len(run(case, "bike").routes) == 3


def test_a_larger_route_set_is_made_when_more_routes_are_asked_of_the_same_network():
    case = three_routes()
    assert (len(run(case, "bike", max_routes=2).routes), len(run(case, "bike", max_routes=3).routes)) == (2, 3)


def test_a_class_with_other_costs_gets_its_own_route_set_on_the_same_network():
    # First a time-only class (link one, 10 min against 13), then a class to whom link one's stress costs 12 more.
    case = two_routes()
    network = case.network.with_column("stress_m", [600.0, 0.0])
    table = pd.DataFrame([("O", "D", "c", "car", 2000.0)], columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    demand = omn.Demand.from_table(table, network)
    found = []
    for coefficients in ({"car_drive_min": 1.0}, {"car_drive_min": 1.0, "car.stress_m": 0.02}):
        classes = omn.Classes({"c": {"coefficients": coefficients}})
        found.append(omn.assign(network, demand, classes, mode="car", routes="logit", congestion=False, max_routes=1).routes["links"].tolist())
    assert found == [["one"], ["two"]]


def test_each_mode_has_its_own_route_sets_on_the_same_network():
    # Car links c1 (10 min) and c2 (12 min) from O to D. Bike links b1 (10 min) from O to D and b2 (12 min) back
    # from D to O: the same costs in the same order as the car links, but only b1 is a route from O to D.
    nodes = {"node_id": ["O", "D"], "x_m": [0.0, 5000.0], "y_m": [0.0, 0.0]}
    links = {
        "link_id": ["c1", "c2", "b1", "b2"],
        "upstream": ["O", "O", "O", "D"],
        "downstream": ["D", "D", "D", "O"],
        "modes": ["car", "car", "bike", "bike"],
        "car_time_min": [10.0, 12.0, np.nan, np.nan],
        "bike_time_min": [np.nan, np.nan, 10.0, 12.0],
    }
    network = omn.Network.from_tables(pd.DataFrame(nodes), pd.DataFrame(links), pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]}))
    omn.routes(network, "O", "D", mode="car", k=2)  # the car's two routes are made and kept
    assert omn.routes(network, "O", "D", mode="bike", k=2)["links"].tolist() == ["b1"]


def test_the_route_set_is_made_at_free_flow_costs_and_kept_through_the_loop():
    """Links one and two (10 and 11 min, capacity 500 each) and link three (12 min, no capacity): a set of two
    routes is the first two. Loaded with 2 000 veh/h they take far more than 12 min, and the set stays."""
    nodes = {"node_id": ["O", "D"], "x_m": [0.0, 5000.0], "y_m": [0.0, 0.0]}
    links = {
        "link_id": ["one", "two", "three"],
        "upstream": ["O"] * 3,
        "downstream": ["D"] * 3,
        "modes": "car",
        "car_time_min": [10.0, 11.0, 12.0],
        "capacity_veh_h": [500.0, 500.0, np.nan],
    }
    result = run(case_of(nodes, links, 2000.0, "car"), "car", routes="logit", max_routes=2, max_iterations=30)
    assert sorted(result.routes["links"]) == ["one", "two"] and result.links.set_index("link_id")["time_min"]["one"] > 12.0


# omn.routes.

def test_routes_gives_the_k_cheapest_routes_of_a_pair():
    table = omn.routes(three_routes().network, "O", "D", mode="bike", k=3)
    assert sorted(table["links"]) == ["oa;ad1", "oa;ad2", "od"]


def test_routes_gives_each_routes_time():
    # 6 km at 15 km/h: 24 min each.
    assert omn.routes(three_routes().network, "O", "D", mode="bike", k=3)["time_min"].tolist() == pytest.approx([24.0] * 3, rel=1e-12)


def test_routes_gives_no_more_than_k_routes():
    assert len(omn.routes(three_routes().network, "O", "D", mode="bike", k=2)) == 2


def test_routes_gives_each_routes_probability_with_the_classs_path_size_coefficient():
    table = omn.routes(three_routes().network, "O", "D", mode="bike", k=3, classes=PATH_SIZE_LOGIT)
    assert by_links(table, "probability") == pytest.approx({"oa;ad1": 5 / 16, "oa;ad2": 5 / 16, "od": 6 / 16}, rel=1e-12)


def test_routes_from_a_zone_to_itself_is_an_empty_table():
    assert len(omn.routes(three_routes().network, "O", "O", mode="bike")) == 0


@pytest.mark.parametrize("arguments", [{"k": 0}, {"k": 2.5}, {"nest_scale": 0.0}, {"nest_scale": float("inf")}])
def test_routes_refuses_a_k_or_a_scale_out_of_its_range(arguments):
    with pytest.raises(ValueError, match=next(iter(arguments))):
        omn.routes(three_routes().network, "O", "D", mode="bike", **arguments)


def test_the_system_optimum_is_refused_under_logit_routes():
    with pytest.raises(ValueError, match="objective"):
        stochastic(3, objective="system")


def test_routes_whose_costs_are_all_infinite_share_equally():
    # Two routes of one pair, both costing infinity (times beyond what a number holds): a half each, not no number.
    routes = RouteSet(2, [[np.array([0]), np.array([1])]], np.array([1000.0, 1000.0]))
    probability, _ = routes.probabilities(np.array([np.inf, np.inf]), 0.5, 0.0)
    assert probability.tolist() == [0.5, 0.5]


def test_the_system_optimum_asked_for_a_logit_loading_without_congestion_is_passed_over():
    # A run of all modes may ask the system optimum for its cars: the bikes' logit loading must not refuse it.
    assert len(run(three_routes(), "bike", objective="system").routes) == 3


def test_a_link_column_called_cost_does_not_replace_a_pairs_cost_in_the_skims():
    # A class paying 0.1 per unit of a link column named `cost` (0 on link one, 30 on link two): the pair's cost is
    # still the logsum, and the attribute's expected value is in `link_cost`.
    case = two_routes()
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "car.cost": 0.1}}})
    network = case.network.with_column("cost", [0.0, 30.0])
    table = pd.DataFrame([("O", "D", "c", "car", 2000.0)], columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    skims = omn.assign(network, omn.Demand.from_table(table, network), classes, mode="car", routes="logit", route_set="fixed", congestion=False, nest_scale=1.0).skims
    # Costs 10 and 13 + 3 = 16: P(two) = 1 / (1 + exp(6)); logsum = 10 - ln(1 + exp(-6)).
    assert skims["cost"].tolist() == pytest.approx([10 - math.log(1 + math.exp(-6.0))], rel=1e-12)
    assert skims["link_cost"].tolist() == pytest.approx([30.0 / (1 + math.exp(6.0))], rel=1e-12)


def test_routes_of_a_pair_without_a_route_is_an_empty_table():
    assert len(omn.routes(three_routes().network, "D", "O", mode="bike")) == 0


# A pair without a route, and the tables at any number of threads.

def test_a_row_without_a_route_is_counted_under_logit_routes():
    case = three_routes()
    table = pd.DataFrame([("D", "O", "everyone", "bike", 5.0)], columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    result = run(omn.Case("back", case.network, omn.Demand.from_table(table, case.network)), "bike")
    assert result.record["warnings"]["trips_without_route"] == 1


def numbers(table):
    table = table.drop(columns=["seconds"], errors="ignore")
    numeric = table.select_dtypes("number")
    return numeric.to_numpy(dtype=float).tobytes(), table.drop(columns=numeric.columns).to_numpy().tolist()


def read_sioux_falls():
    return omn.convert.from_tntp(SIOUX_FALLS / "SiouxFalls_net.tntp", SIOUX_FALLS / "SiouxFalls_trips.tntp", SIOUX_FALLS / "SiouxFalls_node.tntp")


@pytest.fixture(scope="module")
def sioux_falls():
    return read_sioux_falls()


@pytest.mark.parametrize("threads", [2, 8])
def test_a_stochastic_equilibrium_is_identical_at_any_number_of_threads(threads):
    # A network of its own for each run: a network keeps the route sets it made, so on one network the second run
    # would take the first run's sets and never search its routes at its own number of threads.
    one, other = (run(read_sioux_falls(), "car", routes="logit", max_iterations=20, threads=t) for t in (1, threads))
    assert all(numbers(getattr(one, name)) == numbers(getattr(other, name)) for name in ("links", "link_classes", "routes", "skims", "iterations"))


def test_the_route_flows_of_sioux_falls_add_up_to_its_trips(sioux_falls):
    result = run(sioux_falls, "car", routes="logit", max_iterations=5)
    assert result.routes["flow"].sum() == pytest.approx(360600.0, rel=1e-12)


def test_the_record_of_a_logit_loading_holds_the_settings_of_the_logit():
    settings = run(three_routes(), "bike", threads=1).record["settings"]
    assert settings == {
        "routes": "logit", "congestion": False, "nest_scale": 0.5, "max_routes": 6, "link_penalty": 0.2, "path_size_penalty": 0.0,
        "threads": 1,
    }  # fmt: skip


def test_the_record_of_a_stochastic_equilibrium_holds_its_settings():
    settings = stochastic(3, threads=1).record["settings"]
    assert settings == {
        "routes": "logit", "congestion": True, "nest_scale": 1.0, "max_routes": 6, "link_penalty": 0.2, "path_size_penalty": 0.0,
        "bpr_alpha": 0.15, "bpr_beta": 4.0, "max_iterations": 3, "gap": 0.0, "max_seconds": 3600.0, "step_exponent": 0.75,
        "threads": 1,
    }  # fmt: skip


def test_a_stochastic_equilibrium_without_time_stops_after_its_first_iteration():
    result = stochastic(50, max_seconds=0.0)
    assert (len(result.iterations), result.record["found"]["stopped_by"]) == (1, "max_seconds")
