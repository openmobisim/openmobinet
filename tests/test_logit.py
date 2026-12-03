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
        return omn.assign(case.network, case.demand, case.classes, mode=mode, **settings)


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
    # Three routes of 24 min (6 km at 15 km/h) at mu = 0.5: -0.5 * ln(3 * exp(-24 / 0.5)) = 24 - 0.5 * ln 3.
    assert run(three_routes(), "bike").skims["cost"].tolist() == pytest.approx([24 - 0.5 * math.log(3)], rel=1e-12)


def test_the_logsum_holds_the_path_size_term():
    # Path-size logit at mu = 0.5: -0.5 * ln((5/6 + 5/6 + 1) * exp(-48)) = 24 - 0.5 * ln(8 / 3).
    assert run(three_routes(PATH_SIZE_LOGIT), "bike").skims["cost"].tolist() == pytest.approx([24 - 0.5 * math.log(8 / 3)], rel=1e-12)


def test_max_routes_limits_the_set():
    assert len(run(three_routes(), "bike", max_routes=2).routes) == 2


def test_a_route_of_length_zero_has_path_size_one():
    nodes = {"node_id": ["O", "D"], "x_m": [0.0, 0.0], "y_m": [0.0, 0.0]}
    links = {"link_id": ["a", "b"], "upstream": ["O", "O"], "downstream": ["D", "D"], "modes": "walk", "length_m": [0.0, 0.0], "walk_time_min": [1.0, 1.0]}
    assert run(case_of(nodes, links, 10.0, "walk"), "walk", routes="logit").routes["path_size"].tolist() == [1.0, 1.0]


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
    # P(the cheaper) = 1 / (1 + exp(-(13 - 10) / mu)).
    shares = by_links(run(two_routes(), "car", routes="logit", congestion=False, nest_scale=scale).routes, "probability")
    assert shares["one"] == pytest.approx(1 / (1 + math.exp(-3.0 / scale)), rel=1e-12)


def test_one_route_per_pair_is_all_or_nothing():
    # With a set of one route, all 2 000 trips take the cheaper link, 10 min against 13.
    result = run(two_routes(), "car", routes="logit", congestion=False, max_routes=1)
    assert by_links(result.routes, "flow") == {"one": 2000.0}


# The stochastic user equilibrium of two parallel links: free-flow 10 and 12 min, capacities 1 000 and 2 000,
# 2 000 veh/h, time-only, mu = 1. The flow x on link one solves x = 2 000 / (1 + exp(t1(x) - t2(2 000 - x))).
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
    case = two_routes(10.0, 12.0, capacities=(1000.0, 2000.0))
    return run(case, "car", routes="logit", nest_scale=1.0, gap=0.0, max_iterations=iterations, **settings)


def test_the_stochastic_equilibrium_nears_the_fixed_point_with_more_iterations():
    """Two tiers: the difference from the root after 50 iterations, and a smaller one after 2 000 that is under
    0.001 of the root."""
    root = stochastic_root()
    after_50, after_2000 = (abs(by_links(stochastic(n).routes, "flow")["one"] - root) / root for n in (50, 2000))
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
    assert stochastic(4).iterations["step"].tolist()[:3] == [1 / 2, 1 / 3, 1 / 4]


def test_the_step_exponent_bends_the_steps():
    # 1 / (n + 1) ** 2: a quarter, a ninth.
    assert stochastic(3, step_exponent=2.0).iterations["step"].tolist()[:2] == [1 / 4, 1 / 9]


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
    case.network.close("ad2")
    assert len(run(case, "bike").routes) == 3


def test_the_route_set_is_made_at_free_flow_costs_and_kept_through_the_loop():
    """Under congestion the costs change but the set does not: the same three links' routes at every stop."""
    assert sorted(stochastic(1).routes["links"]) == sorted(stochastic(30).routes["links"]) == ["one", "two"]


# omn.routes.

def test_routes_gives_the_k_cheapest_routes_of_a_pair():
    table = omn.routes(three_routes().network, "O", "D", mode="bike", k=3)
    assert sorted(table["links"]) == ["oa;ad1", "oa;ad2", "od"]


def test_routes_gives_each_routes_time():
    # 6 km at 15 km/h: 24 min each.
    assert omn.routes(three_routes().network, "O", "D", mode="bike", k=3)["time_min"].tolist() == pytest.approx([24.0] * 3, rel=1e-12)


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


@pytest.fixture(scope="module")
def sioux_falls():
    return omn.convert.from_tntp(SIOUX_FALLS / "SiouxFalls_net.tntp", SIOUX_FALLS / "SiouxFalls_trips.tntp", SIOUX_FALLS / "SiouxFalls_node.tntp")


@pytest.mark.parametrize("threads", [2, 8])
def test_a_stochastic_equilibrium_is_identical_at_any_number_of_threads(sioux_falls, threads):
    one, other = (run(sioux_falls, "car", routes="logit", max_iterations=20, threads=t) for t in (1, threads))
    assert all(numbers(getattr(one, name)) == numbers(getattr(other, name)) for name in ("links", "link_classes", "routes", "skims", "iterations"))


def test_the_route_flows_of_sioux_falls_add_up_to_its_trips(sioux_falls):
    result = run(sioux_falls, "car", routes="logit", max_iterations=5)
    assert result.routes["flow"].sum() == pytest.approx(360600.0, rel=1e-12)


def test_the_record_of_a_logit_loading_holds_the_settings_of_the_logit():
    settings = run(three_routes(), "bike", threads=1).record["settings"]
    assert settings == {"routes": "logit", "congestion": False, "nest_scale": 0.5, "max_routes": 6, "threads": 1}


def test_the_record_of_a_stochastic_equilibrium_holds_its_settings():
    settings = stochastic(3, threads=1).record["settings"]
    assert settings == {
        "routes": "logit", "congestion": True, "nest_scale": 1.0, "max_routes": 6, "bpr_alpha": 0.15, "bpr_beta": 4.0,
        "max_iterations": 3, "gap": 0.0, "step_exponent": 1.0, "threads": 1,
    }  # fmt: skip
