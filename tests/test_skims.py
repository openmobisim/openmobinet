"""Skims: the least-cost path's cost, the logsum over a pair's routes, a zone to itself, every pair or the pairs with
demand. Every expected value is worked out by hand in its comment."""

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from test_transit import network_of as walk_network_of, transit_of

import openmobinet as omn
from openmobinet.skim import shown_minutes, transit_method

DEMAND_COLUMNS = ["origin", "destination", "class_id", "modes", "trips_per_h"]


def network_of(links, nodes):
    """Zones on the nodes `nodes` (name: metres east), car links `links` (id, from, to, minutes, capacity or None)."""
    table = pd.DataFrame({"node_id": list(nodes), "x_m": list(nodes.values()), "y_m": 0.0})
    rows = [
        {"link_id": i, "upstream": a, "downstream": b, "modes": "car", "car_time_min": t, "capacity_veh_h": np.nan if c is None else c}
        for i, a, b, t, c in links
    ]
    return omn.Network.from_tables(table, pd.DataFrame(rows), pd.DataFrame({"zone_id": list(nodes), "node_id": list(nodes)}))


def demand_of(network, rows):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.Demand.from_table(pd.DataFrame(rows, columns=DEMAND_COLUMNS), network)


# Two links from O to D, 10 and 13 min, no capacity; no link back.
TWO = network_of([("one", "O", "D", 10.0, None), ("two", "O", "D", 13.0, None)], {"O": 0.0, "D": 5000.0})


def test_a_pairs_logsum_is_over_the_routes_of_the_search_at_its_costs():
    # Both links are found (they share nothing): -0.5 ln(exp(-10 / 0.5) + exp(-13 / 0.5)) at nest_scale 0.5.
    skims = omn.skim(TWO, mode="car").set_index(["origin", "destination"])
    assert skims.loc[("O", "D"), "logsum"] == pytest.approx(-0.5 * math.log(math.exp(-20.0) + math.exp(-26.0)), rel=1e-12)


def test_a_pairs_cost_is_its_least_cost_path_beside_its_logsum():
    skims = omn.skim(TWO, mode="car").set_index(["origin", "destination"])
    assert skims.loc[("O", "D"), "cost"] == pytest.approx(10.0, rel=1e-12)


def test_with_one_route_a_pairs_logsum_is_its_least_cost():
    skims = omn.skim(TWO, mode="car", max_routes=1).set_index(["origin", "destination"])
    assert skims.loc[("O", "D"), "logsum"] == pytest.approx(10.0, rel=1e-12)


def test_a_pair_without_a_route_has_an_infinite_logsum():
    skims = omn.skim(TWO, mode="car").set_index(["origin", "destination"])
    assert skims.loc[("D", "O"), "logsum"] == np.inf


def test_a_zones_logsum_to_itself_is_its_cost_to_itself():
    # O's nearest zone is D at 10 min: O to itself 0.5 * 10 = 5, its logsum the same (one notional route).
    skims = omn.skim(TWO, mode="car").set_index(["origin", "destination"])
    assert skims.loc[("O", "O"), "logsum"] == pytest.approx(5.0, rel=1e-12)


def test_a_zone_to_itself_takes_intrazonal_factor_times_its_nearest_zones_cost():
    skims = omn.skim(TWO, mode="car", intrazonal_factor=0.3).set_index(["origin", "destination"])
    assert skims.loc[("O", "O"), "cost"] == pytest.approx(3.0, rel=1e-12)


def test_a_zone_to_itself_takes_half_of_its_nearest_zones_time():
    # A class paying 0.5 per minute: O to D costs 5 for 10 min; O to itself 2.5 for 5 min.
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 0.5}}})
    skims = omn.skim(TWO, classes, mode="car").set_index(["origin", "destination"])
    assert skims.loc[("O", "O"), "time_min"] == pytest.approx(5.0, rel=1e-12)


def test_a_zone_that_reaches_no_other_zone_has_an_infinite_cost_to_itself():
    # No link leaves D.
    skims = omn.skim(TWO, mode="car").set_index(["origin", "destination"])
    assert skims.loc[("D", "D"), "cost"] == np.inf


# A pair without demand is searched at the last costs. 2 000 cars from O to D on link a (10 min, 1 000 veh/h) and
# link b (11 min, no capacity): at the DUE link a takes 11 min too. Q has no demand: to D by O (1 min, then a or b)
# or by its own link c of 11.5 min. At free flow Q's cheapest route is by O and a (11 min); at the final times it
# is c (11.5 min, against 12 by O). The skim's cost is its cheapest route's at the final times: 11.5 from the
# search at the final costs (a car under the DUE has no logsum).
CONGESTED = network_of(
    [("a", "O", "D", 10.0, 1000.0), ("b", "O", "D", 11.0, None), ("qo", "Q", "O", 1.0, None), ("c", "Q", "D", 11.5, None)],
    {"O": 0.0, "D": 5000.0, "Q": -1000.0},
)


def congested(**settings):
    demand = demand_of(CONGESTED, [("O", "D", "everyone", "car", 2000.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign(CONGESTED, demand, mode="car", routes="shortest", gap=1e-9, max_routes=1, **settings)


def test_a_pair_without_demand_is_searched_at_the_last_costs():
    skims = congested(skim_pairs="all").skims.set_index(["origin", "destination"])
    assert skims.loc[("Q", "D"), "cost"] == pytest.approx(11.5, rel=1e-9)


# Under the route-based SUE every pair's set is made at free-flow cost, a pair without demand's too. The same network
# with one route a pair (`route_set_size` 1): O to D keeps link a (10 min at free flow), all 2 000 cars on it: 10 x (1 +
# 0.15 x 2^4) = 34 min. Q's route made at free flow is by O and a (11 min); at the final times it costs 1 + 34 = 35
# min, its logsum (one route), though c costs 11.5 then.
def test_under_the_route_based_sue_a_pair_without_demand_keeps_the_route_made_at_free_flow():
    demand = demand_of(CONGESTED, [("O", "D", "everyone", "car", 2000.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign(CONGESTED, demand, mode="car", routes="logit", route_set="fixed", gap=1e-9, route_set_size=1, skim_pairs="all")
    assert result.skims.set_index(["origin", "destination"]).loc[("Q", "D"), "logsum"] == pytest.approx(35.0, rel=1e-9)


def test_under_the_route_based_sue_every_class_without_demand_keeps_the_route_made_at_free_flow():
    # A second class without any demand: all its pairs are searched, Q to D among them, at its free-flow cost too.
    demand = demand_of(CONGESTED, [("O", "D", "everyone", "car", 2000.0)])
    classes = omn.Classes({"everyone": {}, "others": {}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign(CONGESTED, demand, classes, mode="car", routes="logit", route_set="fixed", gap=1e-9, route_set_size=1, skim_pairs="all")
    skims = result.skims.set_index(["origin", "destination", "class_id"])
    assert skims.loc[("Q", "D", "others"), "logsum"] == pytest.approx(35.0, rel=1e-9)


def test_under_the_link_based_sue_a_pair_without_demand_is_still_searched_at_the_last_costs():
    # The sets of a link-based SUE grow at the iterations' costs, so a pair without demand is searched at the last
    # costs, as after the DUE: O to D's 2 000 cars spread over a and b, a near 11 min; Q's cheapest route at the end
    # is c, 11.5 min (by O and a about 12), its logsum with one route.
    demand = demand_of(CONGESTED, [("O", "D", "everyone", "car", 2000.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign(CONGESTED, demand, mode="car", routes="logit", route_set="grown", gap=1e-9, max_routes=1, skim_pairs="all")
    assert result.skims.set_index(["origin", "destination"]).loc[("Q", "D"), "logsum"] == pytest.approx(11.5, rel=1e-9)


def test_the_skims_of_every_pair_hold_every_pair_of_zones():
    assert len(congested(skim_pairs="all").skims) == 3 * 3


def test_the_skims_hold_only_the_pairs_with_demand_by_default():
    assert congested().skims[["origin", "destination"]].values.tolist() == [["O", "D"]]


# A logsum only where routes are chosen by a logit. Two links side by side, 10 min and 1 000
# veh/h each, 2 000 cars, 0.1 per minute. At the DUE each carries 1 000, 11.5 min: the cars take the cheapest route,
# so the pair has no logsum. At the SUE, by symmetry, each carries 1 000 too: the plain logit (b = 0) over the two
# routes gives 1.15 - 0.5 ln 2.
def two_equal_links(routes):
    network = network_of([("one", "O", "D", 10.0, 1000.0), ("two", "O", "D", 10.0, 1000.0)], {"O": 0.0, "D": 5000.0})
    classes = omn.Classes({"everyone": {"coefficients": {"car_drive_min": 0.1, "car_ln_path_size": 0.0}}})
    demand = demand_of(network, [("O", "D", "everyone", "car", 2000.0)])
    return omn.assign(network, demand, classes, mode="car", routes=routes, gap=1e-10).skims


def test_under_the_due_a_pair_has_no_logsum_in_the_skims():
    assert two_equal_links("shortest")["logsum"].isna().tolist() == [True]


def test_under_the_sue_a_pair_has_the_logsum_of_its_two_equal_routes():
    assert two_equal_links("logit")["logsum"].tolist() == pytest.approx([1.15 - 0.5 * math.log(2.0)], rel=1e-9)


def test_skim_pairs_is_demand_or_all():
    with pytest.raises(ValueError, match="skim_pairs"):
        omn.skim(TWO, mode="car", skim_pairs="some")


def test_intrazonal_factor_is_zero_or_more():
    with pytest.raises(ValueError, match="intrazonal_factor"):
        omn.skim(TWO, mode="car", intrazonal_factor=-0.5)


def run_of_two_equal_links(routes="shortest", **settings):
    network = network_of([("one", "O", "D", 10.0, 1000.0), ("two", "O", "D", 10.0, 1000.0)], {"O": 0.0, "D": 5000.0})
    classes = omn.Classes({"everyone": {"coefficients": {"car_drive_min": 0.1, "car_ln_path_size": 0.0}}})
    demand = demand_of(network, [("O", "D", "everyone", "car", 2000.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.run(network, demand, classes, routes={"car": routes}, gap=1e-10, **settings)


def test_a_runs_car_skims_of_every_pair_hold_every_pair_of_zones():
    assert len(run_of_two_equal_links(skim_pairs="all").skims) == 2 * 2


def test_a_runs_car_skims_of_every_pair_keep_the_logsum_of_the_routes_its_assignment_used():
    # As above: at the SUE each link carries 1 000 cars, 11.5 min; the plain logit over the two: 1.15 - 0.5 ln 2.
    skims = run_of_two_equal_links("logit", skim_pairs="all").skims.set_index(["origin", "destination"])
    assert skims.loc[("O", "D"), "logsum"] == pytest.approx(1.15 - 0.5 * math.log(2.0), rel=1e-9)


def test_a_zone_to_itself_takes_its_nearest_zone_not_another():
    # From O: D in 10 min, E in 20 min. O to itself: 0.5 * 10 = 5.
    network = network_of([("od", "O", "D", 10.0, None), ("oe", "O", "E", 20.0, None)], {"O": 0.0, "D": 5000.0, "E": -5000.0})
    skims = omn.skim(network, mode="car").set_index(["origin", "destination"])
    assert skims.loc[("O", "O"), "cost"] == pytest.approx(5.0, rel=1e-12)


# A zone to itself takes the zone nearest by cost, not by time. From O, D is 10 min away on a link whose column
# `charge` is 100, and E 12 min away on a link whose `charge` is 0; the class pays 1 per minute and 0.1 per unit of
# `charge`. O to D costs 10 + 0.1 x 100 = 20 and O to E 12 + 0 = 12, so E is the nearest by cost (D by time). O to
# itself takes 0.5 x E's 12 min = 6 min (by D it would take 0.5 x 10 = 5 min).
def test_a_zone_to_itself_takes_the_minutes_of_its_nearest_zone_by_cost_not_by_time():
    nodes = pd.DataFrame({"node_id": ["O", "D", "E"], "x_m": [0.0, 5000.0, -5000.0], "y_m": 0.0})
    links = pd.DataFrame({"link_id": ["od", "oe"], "upstream": "O", "downstream": ["D", "E"], "modes": "car", "car_time_min": [10.0, 12.0], "charge": [100.0, 0.0]})
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["O", "D", "E"], "node_id": ["O", "D", "E"]}))
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "car.charge": 0.1}}})
    skims = omn.skim(network, classes, mode="car").set_index(["origin", "destination"])
    assert skims.loc[("O", "O"), "time_min"] == pytest.approx(6.0, rel=1e-12)


def test_a_zone_to_itself_leaves_out_the_modes_asc():
    # O to D 10 min; the car's ASC of 5 is part of no cost: O to itself 5.
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "asc_car": 5.0}}})
    skims = omn.skim(TWO, classes, mode="car").set_index(["origin", "destination"])
    assert skims.loc[("O", "O"), "cost"] == pytest.approx(5.0, rel=1e-12)


def test_a_runs_every_pair_skims_are_at_the_final_times():
    # The congested network above in a run: Q to D costs 11.5 at the final times (by c), 11 at free flow (by O and a).
    demand = demand_of(CONGESTED, [("O", "D", "everyone", "car", 2000.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        skims = omn.run(CONGESTED, demand, routes={"car": "shortest"}, gap=1e-9, skim_pairs="all").skims
    assert skims.set_index(["origin", "destination"]).loc[("Q", "D"), "cost"] == pytest.approx(11.5, rel=1e-9)


# A logit assignment's skims are at its final times. The SUE of two links side by side, 10 and 12 min, 1 000 veh/h
# each, 1 500 cars at 0.1 per minute, nest_scale 0.5: link one carries x = 1 500 / (1 + exp((c1(x) - c2(1 500 - x)) /
# 0.5)), found by bisection; the pair's cost is the cheaper link's cost at those times.
def test_a_logit_equilibriums_skim_is_the_least_cost_at_its_final_times():
    def cost(minutes, flow):
        return 0.1 * minutes * (1.0 + 0.15 * (flow / 1000.0) ** 4)

    low, high = 0.0, 1500.0
    for _ in range(200):
        x = 0.5 * (low + high)
        low, high = (x, high) if x < 1500.0 / (1.0 + math.exp((cost(10.0, x) - cost(12.0, 1500.0 - x)) / 0.5)) else (low, x)
    network = network_of([("ten", "O", "D", 10.0, 1000.0), ("twelve", "O", "D", 12.0, 1000.0)], {"O": 0.0, "D": 5000.0})
    classes = omn.Classes({"everyone": {"coefficients": {"car_drive_min": 0.1}}})
    demand = demand_of(network, [("O", "D", "everyone", "car", 1500.0)])
    skims = omn.assign(network, demand, classes, mode="car", routes="logit", route_set="fixed", gap=1e-12, max_iterations=100000).skims
    assert skims["cost"].tolist() == pytest.approx([min(cost(10.0, x), cost(12.0, 1500.0 - x))], rel=1e-6)


def test_walking_has_no_logsum_in_its_skims():
    # Two walks of 1 000 m side by side: walkers take their shortest path (12.5 min at 4.8 km/h), so there is no
    # logsum (two routes by the logit would give 12.5 - 0.5 ln 2).
    nodes = pd.DataFrame({"node_id": ["O", "D"], "x_m": [0.0, 1000.0], "y_m": 0.0})
    links = pd.DataFrame({"link_id": ["w1", "w2"], "upstream": "O", "downstream": "D", "modes": "walk", "length_m": 1000.0})
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]}))
    skims = omn.skim(network, mode="walk").set_index(["origin", "destination"])
    assert math.isnan(skims.loc[("O", "D"), "logsum"])


def test_a_searched_logsum_holds_the_path_size_term():
    # Three bike routes of 6 km (24 min at 15 km/h): two share their first 2 km (path size 5/6 each), one nothing
    # (1). With b = -1: -0.5 ln((5/6 + 5/6 + 1) exp(-48)) = 24 - 0.5 ln(8/3).
    nodes = pd.DataFrame({"node_id": ["O", "A", "D"], "x_m": [0.0, 2000.0, 6000.0], "y_m": 0.0})
    links = pd.DataFrame({
        "link_id": ["oa", "ad1", "ad2", "od"], "upstream": ["O", "A", "A", "O"], "downstream": ["A", "D", "D", "D"],
        "modes": "bike", "length_m": [2000.0, 4000.0, 4000.0, 6000.0],
    })  # fmt: skip
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]}))
    classes = omn.Classes({"c": {"coefficients": {"bike_ride_min": 1.0, "bike_ln_path_size": -1.0}}})
    skims = omn.skim(network, classes, mode="bike").set_index(["origin", "destination"])
    assert skims.loc[("O", "D"), "logsum"] == pytest.approx(24.0 - 0.5 * math.log(8.0 / 3.0), rel=1e-12)


def test_an_all_or_nothing_car_has_no_logsum_in_its_skims():
    # Links of 10 and 10.5 min, no capacity: all-or-nothing puts every car on link one, the cheapest route, so there
    # is no logsum (the logit over both would give 10 - 0.5 ln(1 + exp(-1))).
    network = network_of([("one", "O", "D", 10.0, None), ("two", "O", "D", 10.5, None)], {"O": 0.0, "D": 5000.0})
    demand = demand_of(network, [("O", "D", "everyone", "car", 100.0)])
    skims = omn.assign(network, demand, mode="car", routes="shortest", congestion=False).skims
    assert skims["logsum"].isna().tolist() == [True]


def test_a_runs_shares_do_not_depend_on_the_pairs_skimmed():
    # Two car links (10 and 10.5 min, so that a logsum over other routes would move the shares) and one bike link.
    nodes = pd.DataFrame({"node_id": ["O", "D"], "x_m": [0.0, 3000.0], "y_m": 0.0})
    links = pd.DataFrame({
        "link_id": ["car1", "car2", "bike"], "upstream": "O", "downstream": "D", "modes": ["car", "car", "bike"], "length_m": 3000.0,
        "car_time_min": [10.0, 10.5, np.nan], "capacity_veh_h": [1000.0, 1000.0, np.nan],
    })  # fmt: skip
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]}))
    demand = demand_of(network, [("O", "D", "everyone", "car;bike", 1500.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        shares = [omn.run(network, demand, skim_pairs=pairs).modes["share"].tolist() for pairs in ("demand", "all")]
    assert shares[0] == shares[1]


def test_every_pair_skims_leave_out_a_class_whose_cost_cannot_be_made():
    # Class b has no trips and pays for a link column the links lack: its skims are left out, with a warning.
    classes = omn.Classes({"everyone": {}, "b": {"coefficients": {"car_drive_min": 1.0, "car.nowhere_m": 0.1}}})
    demand = demand_of(TWO, [("O", "D", "everyone", "car", 100.0)])
    with pytest.warns(omn.TableWarning, match="classes_without_cost"):
        skims = omn.assign(TWO, demand, classes, mode="car", routes="shortest", congestion=False, skim_pairs="all").skims
    assert set(skims["class_id"]) == {"everyone"}


UNMADE = omn.Classes({"everyone": {}, "b": {"coefficients": {"car_drive_min": 1.0, "car.nowhere_m": 0.1}}})


def test_the_record_counts_a_class_left_out_of_the_skims_of_every_pair():
    demand = demand_of(TWO, [("O", "D", "everyone", "car", 100.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign(TWO, demand, UNMADE, mode="car", routes="shortest", congestion=False, skim_pairs="all")
        result.skims  # the skims, and their warnings, are made when read
    assert result.record["warnings"]["classes_without_cost"] == 1


def test_skim_leaves_out_a_class_whose_cost_cannot_be_made():
    with pytest.warns(omn.TableWarning, match="classes_without_cost"):
        skims = omn.skim(TWO, UNMADE, mode="car")
    assert set(skims["class_id"]) == {"everyone"}


def test_a_run_shows_a_class_left_out_of_the_skims_once():
    demand = demand_of(TWO, [("O", "D", "everyone", "car", 100.0)])
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always", omn.TableWarning)
        omn.run(TWO, demand, UNMADE, routes={"car": "shortest"}, congestion=False, skim_pairs="all").skims
    assert sum("classes_without_cost" in str(w.message) for w in shown) == 1


def car_and_bike(rows, coefficients=None, **settings):
    """Zones A and B 3 km apart: a car link of 10 min (cost 1.0 at 0.1 per minute) and a bike link of 3 km (12 min:
    1.2) each way, no congestion."""
    nodes = pd.DataFrame({"node_id": ["A", "B"], "x_m": [0.0, 3000.0], "y_m": 0.0})
    links = pd.DataFrame({
        "link_id": ["ca", "cb", "ba", "bb"], "upstream": ["A", "B", "A", "B"], "downstream": ["B", "A", "B", "A"],
        "modes": ["car", "car", "bike", "bike"], "length_m": 3000.0, "car_time_min": [10.0, 10.0, np.nan, np.nan],
    })  # fmt: skip
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["A", "B"], "node_id": ["A", "B"]}))
    classes = omn.Classes({"c": {"coefficients": coefficients or {"car_drive_min": 0.1, "bike_ride_min": 0.1}}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.run(network, demand_of(network, rows), classes, congestion=False, **settings)


# A model makes its skims only when they are read. A skim, and nothing else, sums the values along each pair's
# cheapest route (`RouteSource.values`): no such call while the model runs, some when the skims are read.
@pytest.fixture
def cheapest_calls(monkeypatch):
    from openmobinet import loads

    calls, real = [], loads.RouteSource.values

    def counted(self, class_id, one):
        calls.append(1)
        return real(self, class_id, one)

    monkeypatch.setattr(loads.RouteSource, "values", counted)
    return calls


def test_a_run_makes_its_skims_only_when_they_are_read(cheapest_calls):
    result = car_and_bike([("A", "B", "c", "car;bike", 100.0)])
    before = len(cheapest_calls)
    result.skims
    assert (before, len(cheapest_calls) > 0) == (0, True)


# A run's choice of mode finds the logsum L_m of each pair with trips of a mode; its skims read it, and compute
# (`RouteSet.probabilities`) only the logsums of the pairs without trips. Zones A and B, trips from A to B by car or
# bike, both of which take a share: with the skims of the pairs with demand no logsum is computed again; with those of
# every pair, per mode the three pairs without trips (A to A, B to A, B to B), 2 x 3.
@pytest.mark.parametrize("skim_pairs, computed", [("demand", 0), ("all", 2 * 3)])
def test_reading_a_runs_skims_computes_the_logsum_of_no_pair_with_trips(monkeypatch, skim_pairs, computed):
    from openmobinet import logit

    result = car_and_bike([("A", "B", "c", "car;bike", 100.0)], skim_pairs=skim_pairs)
    pairs, real = [], logit.RouteSet.probabilities

    def counted(self, *arguments):
        pairs.append(self.n_pairs)
        return real(self, *arguments)

    monkeypatch.setattr(logit.RouteSet, "probabilities", counted)
    result.skims
    assert sum(pairs) == computed


def test_an_assignment_makes_its_skims_only_when_they_are_read(cheapest_calls):
    demand = demand_of(TWO, [("O", "D", "everyone", "car", 100.0)])
    result = omn.assign(TWO, demand, mode="car", routes="shortest", congestion=False)
    before = len(cheapest_calls)
    result.skims
    assert (before, len(cheapest_calls) > 0) == (0, True)


def test_a_pair_with_demand_but_no_route_is_not_searched_again(monkeypatch):
    # D to O has trips and no route (no link leads back): its skim keeps what the assignment found, no route,
    # without a route-set search.
    from openmobinet import logit

    searched, real = [], logit.searched_routes
    monkeypatch.setattr(logit, "searched_routes", lambda *a, **k: searched.append(1) or real(*a, **k))
    demand = demand_of(TWO, [("O", "D", "everyone", "car", 100.0), ("D", "O", "everyone", "car", 100.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        skims = omn.assign(TWO, demand, mode="car", routes="shortest", congestion=False).skims
    assert (len(searched), skims.set_index(["origin", "destination"]).loc[("D", "O"), "cost"]) == (0, np.inf)


# One line A from stop S1 (zone O) to stop S2 (zone D), every 10 min, riding 10 min; the class pays 1 per minute
# waited for the first line and ridden: its one route costs 0.5 x 10 + 10 = 15 (the zones stand on the stops' nodes,
# so nothing is walked). Zone E, 9 km on, is reached by no line.
def one_line(**settings):
    network = walk_network_of({"n1": 0, "n2": 9000, "n3": 18000}, [("n1", "n2", True), ("n2", "n3", True)], {"O": "n1", "D": "n2", "E": "n3"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0])})
    coefficients = {"transit_first_wait_min": 1.0, "transit_in_vehicle_min": 1.0, "asc_transit": 5.0}
    classes = omn.Classes({"everyone": {"coefficients": coefficients}, "other": {"coefficients": coefficients}})
    demand = demand_of(network, [("O", "D", "everyone", "transit", 100.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign_transit(network, transit, demand, classes, **settings)


def test_a_transit_assignment_makes_its_skims_only_when_they_are_read(cheapest_calls):
    result = one_line()
    before = len(cheapest_calls)
    result.skims
    assert (before, len(cheapest_calls) > 0) == (0, True)


def test_transits_logsum_in_the_skims_leaves_out_the_asc():
    # One route of 15: the logsum is 15, without the ASC of 5.
    skims = one_line().skims
    assert skims.loc[skims["class_id"] == "everyone", "logsum"].tolist() == pytest.approx([15.0], rel=1e-12)


def test_a_zone_to_itself_by_transit_takes_half_of_its_nearest_zones_cost():
    # O's nearest zone by transit is D at 15: O to itself 0.5 x 15 = 7.5.
    skims = one_line(skim_pairs="all").skims.set_index(["origin", "destination", "class_id"])
    assert skims.loc[("O", "O", "everyone"), "cost"] == pytest.approx(7.5, rel=1e-12)


# Each column of a zone to itself is `intrazonal_factor` (0.5) times that of its nearest zone by cost, the optimal
# strategy's columns too. By the strategy O reaches D and E alike: a wait of 0.5 x 10 = 5 min for the first line and
# a ride of 10 min, a cost of 15 (the walk on from D to E is not priced). Whichever of the two is the nearest, O to
# itself has a strategy cost of 0.5 x 15 = 7.5, a first wait of 2.5 min and 5 min in vehicles. (The minutes walked
# differ between D and E, so they are not checked here.)
@pytest.mark.parametrize("column, value", [("strategy_cost", 7.5), ("strategy_first_wait_min", 2.5), ("strategy_in_vehicle_min", 5.0)])
def test_a_zone_to_itself_by_transit_takes_half_of_its_nearest_zones_strategy(column, value):
    skims = one_line(skim_pairs="all").skims.set_index(["origin", "destination", "class_id"])
    assert skims.loc[("O", "O", "everyone"), column] == pytest.approx(value, rel=1e-12)


def test_transits_skims_of_every_pair_hold_every_pair_of_zones_for_every_class():
    # Three zones: 3 x 3 pairs for each of the two classes, the class without trips among them.
    assert one_line(skim_pairs="all").skims.groupby("class_id").size().to_dict() == {"everyone": 9, "other": 9}


# The route-based SUE on two links from O to D: link a of 10 min, 4 000 m and 1 000 veh/h, link b of 12 min, 6 000 m
# and without a capacity; 3 000 trips, nest_scale 0.5, a time-only class. Link a is first in the set (the cheaper at
# free flow). At the equilibrium it takes more than 12 min: at 12 or less it would carry at least half the trips (the
# two routes share no link), 1 500, and take 10 x (1 + 0.15 x 1.5^4) = 17.6. So the cheapest route at the final times
# is b, and the skim takes b's values: a cost of 12, 12 min and 6 000 m. (Along a, the first route of the set, they
# would be a's: about 12.27 min, the fixed point's, and 4 000 m.)
def first_route_not_the_cheapest():
    nodes = pd.DataFrame({"node_id": ["O", "D"], "x_m": [0.0, 5000.0], "y_m": 0.0})
    links = pd.DataFrame({
        "link_id": ["a", "b"], "upstream": "O", "downstream": "D", "modes": "car", "length_m": [4000.0, 6000.0],
        "car_time_min": [10.0, 12.0], "capacity_veh_h": [1000.0, np.nan],
    })  # fmt: skip
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]}))
    classes = omn.Classes({"everyone": {"coefficients": {"car_drive_min": 1.0}}})
    demand = demand_of(network, [("O", "D", "everyone", "car", 3000.0)])
    return omn.assign(network, demand, classes, mode="car", routes="logit", route_set="fixed", nest_scale=0.5).skims


def test_a_skims_cost_is_its_cheapest_route_also_when_another_comes_first_in_its_set():
    assert first_route_not_the_cheapest()["cost"].tolist() == pytest.approx([12.0], rel=1e-12)


def test_a_skims_time_is_along_its_cheapest_route_also_when_another_comes_first_in_its_set():
    assert first_route_not_the_cheapest()["time_min"].tolist() == pytest.approx([12.0], rel=1e-12)


def test_a_skims_length_is_along_its_cheapest_route_also_when_another_comes_first_in_its_set():
    assert first_route_not_the_cheapest()["length_m"].tolist() == pytest.approx([6000.0], rel=1e-12)


# A car link from O to D of 10 min, 4 000 m (given, not the 5 000 m between the nodes) and 200 g of a link column
# `emission_g` the class pays 0.01 per gram on: O's nearest zone is D, so O to itself takes half of each.
def emission_skims():
    nodes = pd.DataFrame({"node_id": ["O", "D"], "x_m": [0.0, 5000.0], "y_m": 0.0})
    links = pd.DataFrame({"link_id": ["od"], "upstream": ["O"], "downstream": ["D"], "modes": ["car"], "length_m": [4000.0], "car_time_min": [10.0], "emission_g": [200.0]})
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]}))
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "car.emission_g": 0.01}}})
    return omn.skim(network, classes, mode="car").set_index(["origin", "destination"])


def test_a_zone_to_itself_takes_half_of_its_nearest_zones_length():
    assert emission_skims().loc[("O", "O"), "length_m"] == pytest.approx(2000.0, rel=1e-12)


def test_a_zone_to_itself_takes_half_of_its_nearest_zones_link_attribute():
    assert emission_skims().loc[("O", "O"), "emission_g"] == pytest.approx(100.0, rel=1e-12)


# Zones O, D and E: by car O to D takes 10 min and O to E 20 min. Trips inside O and from O to E: with
# `skim_pairs = "demand_and_inside"` the skims hold O to E and O to itself; O to itself takes half of its nearest zone
# among every zone, D (10 min), though D has no demand: 5.
def demand_and_inside():
    network = network_of([("od", "O", "D", 10.0, None), ("oe", "O", "E", 20.0, None)], {"O": 0.0, "D": 5000.0, "E": -5000.0})
    demand = demand_of(network, [("O", "O", "everyone", "car", 100.0), ("O", "E", "everyone", "car", 10.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign(network, demand, mode="car", routes="shortest", congestion=False, skim_pairs="demand_and_inside").skims


def test_with_demand_and_inside_the_skims_hold_the_pairs_with_demand_and_each_zone_to_itself_with_trips():
    assert sorted(demand_and_inside()[["origin", "destination"]].itertuples(index=False, name=None)) == [("O", "E"), ("O", "O")]


def test_with_demand_and_inside_a_zone_to_itself_takes_its_nearest_zone_among_every_zone():
    assert demand_and_inside().set_index(["origin", "destination"]).loc[("O", "O"), "cost"] == pytest.approx(5.0, rel=1e-12)


def test_with_demand_and_inside_transits_zone_to_itself_takes_half_of_its_nearest_zones_cost():
    # The line of `one_line`, the walk from the last stop priced at 1 per minute; trips inside O and from O to E. O
    # reaches D at 0.5 x 10 + 10 = 15 (a wait and a ride; D stands on the last stop's node) and E at 15 + 112.5 =
    # 127.5 (9 000 m on from D's stop at 4.8 km/h). The nearest zone among every zone is D, though only E has
    # trips: O to itself takes 0.5 x 15 = 7.5 (by E, the nearest among the pairs with demand, 63.75).
    network = walk_network_of({"n1": 0, "n2": 9000, "n3": 18000}, [("n1", "n2", True), ("n2", "n3", True)], {"O": "n1", "D": "n2", "E": "n3"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0])})
    classes = omn.Classes({"everyone": {"coefficients": {"transit_first_wait_min": 1.0, "transit_in_vehicle_min": 1.0, "transit_egress_min": 1.0}}})
    demand = demand_of(network, [("O", "O", "everyone", "transit", 50.0), ("O", "E", "everyone", "transit", 100.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        skims = omn.assign_transit(network, transit, demand, classes, skim_pairs="demand_and_inside").skims
    assert skims.set_index(["origin", "destination"]).loc[("O", "O"), "cost"] == pytest.approx(7.5, rel=1e-12)


def only_inside_one_zone():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.run(TWO, demand_of(TWO, [("O", "O", "everyone", "car", 100.0)]), routes={"car": "shortest"})


def test_a_run_whose_trips_all_stay_inside_one_zone_is_saved(tmp_path):
    only_inside_one_zone().save(tmp_path / "saved")
    assert omn.Result.open(tmp_path / "saved").record["found"]["trips_inside_one_zone_per_h"] == 100.0


# Common lines from O to D: line A every 10 min riding 10, line B every 20 min riding 12 (test_transit_parts.py). Under
# the logit the cheapest route is A: a wait of 5 min and a ride of 10, 15 min. The optimal strategy boards the first of
# the two: a wait of 0.5 / (1/10 + 1/20) = 10/3 min and a ride of (10/10 + 12/20) / (3/20) = 32/3, 14 min.
def test_under_the_logit_transit_is_shown_by_the_minutes_along_its_cheapest_route():
    network = walk_network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S1", "S2"], [12.0])})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign_transit(network, transit, demand_of(network, [("O", "D", "everyone", "transit", 100.0)]), routes="logit")
    assert shown_minutes(result.skims, transit_method(result.record)).tolist() == pytest.approx([15.0], rel=1e-12)


def test_the_route_based_sue_keeps_each_pairs_routes_whatever_the_demand():
    # Its route sets are made once, at free-flow costs (SPEC, "Logit choice of route"), so a pair's car logsum moves
    # only with its routes' costs: on DOTNET the same routes, pair by pair, at its demand and at twice its demand.
    case = omn.case("dotnet")

    def routes(demand):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", omn.TableWarning)
            result = omn.assign(case.network, demand, case.classes, mode="car", route_set="fixed")
        return set(zip(result.routes["origin"], result.routes["destination"], result.routes["class_id"], result.routes["links"].map(str)))

    once = routes(case.demand)
    assert len(once) > 0
    assert routes(case.demand.scale(2.0)) == once


# `route_cost_tolerance`: routes whose costs differ by less than this share of the pair's cheapest count as equal
# when the skims, the choice of mode and the map pick a pair's routes; `gap` has no part in it. Three bike routes from
# O to D, of 0.1 per minute at 15 km/h: two share O to A (2 km) and then take one of two links of 4 km (24 min, 2.4);
# a direct link of 6.1 km (24.4 min, 2.44) is 1.7 % dearer. Under the path-size logit (b = -1) the direct route,
# sharing no link (path size 1 against 5/6), carries more trips than either other: exp(-0.08) = 0.923 against 0.833
# of exp(-4.8). With one route taken (`max_routes` 1) the logsum is the picked route's cost: the cheapest, 2.4, when
# the routes differ by more than the tolerance; the one of more trips, 2.44, when 1.7 % counts as equal.
def nearly_equal_bike_routes(**settings):
    nodes = pd.DataFrame({"node_id": ["O", "A", "D"], "x_m": [0.0, 2000.0, 6000.0], "y_m": 0.0})
    links = pd.DataFrame({
        "link_id": ["oa", "ad1", "ad2", "od"], "upstream": ["O", "A", "A", "O"], "downstream": ["A", "D", "D", "D"], "modes": "bike",
        "length_m": [2000.0, 4000.0, 4000.0, 6100.0],
    })  # fmt: skip
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]}))
    classes = omn.Classes({"c": {"coefficients": {"bike_ride_min": 0.1, "bike_ln_path_size": -1.0}}})
    demand = demand_of(network, [("O", "D", "c", "bike", 100.0)])
    return omn.assign(network, demand, classes, mode="bike", max_routes=1, **settings)


def test_the_route_of_more_trips_carries_more_here():
    flows = nearly_equal_bike_routes().routes.set_index("links")["flow"]
    assert flows["od"] > flows["oa;ad1"] == pytest.approx(flows["oa;ad2"], rel=1e-12)


def test_a_route_dearer_than_route_cost_tolerance_allows_is_not_picked_whatever_the_gap():
    assert nearly_equal_bike_routes(gap=0.05).skims["logsum"].tolist() == pytest.approx([2.4], rel=1e-12)


def test_routes_within_route_cost_tolerance_count_as_equal_and_the_one_of_more_trips_is_picked():
    assert nearly_equal_bike_routes(route_cost_tolerance=0.05).skims["logsum"].tolist() == pytest.approx([2.44], rel=1e-12)


@pytest.mark.parametrize("tolerance", [-0.1, float("inf"), "0.1", True])
def test_route_cost_tolerance_is_a_number_zero_or_more(tolerance):
    with pytest.raises(ValueError, match="route_cost_tolerance"):
        omn.skim(TWO, mode="car", route_cost_tolerance=tolerance)


# `omn.skim` gives the skims of every pair from no assignment: the settings of an assignment it does not read are
# warned of once, by name, and change nothing.
def test_a_setting_that_skim_does_not_read_is_warned_of_by_name():
    with pytest.warns(omn.TableWarning, match="^settings_ignored: 2 .*for example gap$"):
        omn.skim(TWO, mode="car", gap=0.5, method="msa")


def test_a_setting_that_skim_does_not_read_changes_no_skim():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        ignored = omn.skim(TWO, mode="car", gap=0.5, method="msa", routes="shortest", skim_pairs="demand", congestion=False)
    pd.testing.assert_frame_equal(ignored, omn.skim(TWO, mode="car"), check_exact=True)


def test_the_settings_skim_reads_are_not_warned_of():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        omn.skim(TWO, mode="car", route_set_size=2, max_routes=1, route_cost_tolerance=0.0, nest_scale=1.0, link_penalty=0.0, path_size_penalty=0.0, intrazonal_factor=0.3)
    assert [str(one.message) for one in caught if "settings_ignored" in str(one.message)] == []


def test_a_setting_that_the_skims_of_transit_do_not_read_is_warned_of():
    network = walk_network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0])})
    with pytest.warns(omn.TableWarning, match="^settings_ignored: 1 .*for example routes$"):
        omn.skim(network, mode="transit", transit=transit, routes="logit")


def test_a_walkers_skims_warn_of_the_route_set_settings_they_do_not_read():
    # Walkers take their shortest path alone: no set of routes, nothing picked from one.
    nodes = pd.DataFrame({"node_id": ["O", "D"], "x_m": [0.0, 1000.0], "y_m": 0.0})
    links = pd.DataFrame({"link_id": ["w1", "w2"], "upstream": "O", "downstream": "D", "modes": "walk", "length_m": 1000.0})
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]}))
    with pytest.warns(omn.TableWarning, match="^settings_ignored: 2 .*for example max_routes$"):
        omn.skim(network, mode="walk", max_routes=3, route_set_size=4)
