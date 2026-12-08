"""Skims: the least-cost path's cost, the logsum over a pair's routes, a zone to itself, every pair or the pairs with
demand. Every expected value is worked out by hand in its comment."""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn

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


def test_a_zone_to_itself_takes_intrazonal_share_of_its_nearest_zones_cost():
    skims = omn.skim(TWO, mode="car", intrazonal_share=0.3).set_index(["origin", "destination"])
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
# is c (11.5 min, against 12 by O). With one route the logsum is that route's cost at the final times: 11.5 from
# the search at the final costs (12 from a search at free flow).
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
    assert skims.loc[("Q", "D"), "logsum"] == pytest.approx(11.5, rel=1e-9)


def test_the_skims_of_every_pair_hold_every_pair_of_zones():
    assert len(congested(skim_pairs="all").skims) == 3 * 3


def test_the_skims_hold_only_the_pairs_with_demand_by_default():
    assert congested().skims[["origin", "destination"]].values.tolist() == [["O", "D"]]


# A pair with demand takes the routes its assignment used. Two links side by side, 10 min and 1 000 veh/h each,
# 2 000 cars: at the DUE each carries 1 000, 11.5 min. The plain logit (b = 0) over the two used routes at 0.1 per
# minute: 1.15 - 0.5 ln 2.
def test_a_pair_with_demand_has_the_logsum_of_the_routes_its_assignment_used():
    network = network_of([("one", "O", "D", 10.0, 1000.0), ("two", "O", "D", 10.0, 1000.0)], {"O": 0.0, "D": 5000.0})
    classes = omn.Classes({"everyone": {"coefficients": {"car_drive_min": 0.1, "car_ln_path_size": 0.0}}})
    demand = demand_of(network, [("O", "D", "everyone", "car", 2000.0)])
    skims = omn.assign(network, demand, classes, mode="car", routes="shortest", gap=1e-10).skims
    assert skims["logsum"].tolist() == pytest.approx([1.15 - 0.5 * math.log(2.0)], rel=1e-9)


def test_skim_pairs_is_demand_or_all():
    with pytest.raises(ValueError, match="skim_pairs"):
        omn.skim(TWO, mode="car", skim_pairs="some")


def test_intrazonal_share_is_zero_or_more():
    with pytest.raises(ValueError, match="intrazonal_share"):
        omn.skim(TWO, mode="car", intrazonal_share=-0.5)


def run_of_two_equal_links(**settings):
    network = network_of([("one", "O", "D", 10.0, 1000.0), ("two", "O", "D", 10.0, 1000.0)], {"O": 0.0, "D": 5000.0})
    classes = omn.Classes({"everyone": {"coefficients": {"car_drive_min": 0.1, "car_ln_path_size": 0.0}}})
    demand = demand_of(network, [("O", "D", "everyone", "car", 2000.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.run(network, demand, classes, routes={"car": "shortest"}, gap=1e-10, **settings)


def test_a_runs_car_skims_of_every_pair_hold_every_pair_of_zones():
    assert len(run_of_two_equal_links(skim_pairs="all").skims) == 2 * 2


def test_a_runs_car_skims_of_every_pair_keep_the_logsum_of_the_routes_its_assignment_used():
    # As above: at the DUE each link carries 1 000 cars, 11.5 min; the plain logit over the two: 1.15 - 0.5 ln 2.
    skims = run_of_two_equal_links(skim_pairs="all").skims.set_index(["origin", "destination"])
    assert skims.loc[("O", "D"), "logsum"] == pytest.approx(1.15 - 0.5 * math.log(2.0), rel=1e-9)
