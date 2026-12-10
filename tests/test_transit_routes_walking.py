"""Transit routes that walk at least as long as walking straight, on hand networks.

A transit journey holds at least one ride. Between some zones every such journey walks, to, between and from its
stops, at least the minutes of walking straight there. The cheapest of them is still the pair's transit route: it is
kept where it is the pair's only or best transit choice (whether anybody takes it rather than walking is the choice
of mode). It is the pair's cheapest route only where no transit journey costs less. Every expected value is summed by
hand. (The validation tests on the built-in cases are in test_transit_routes_walking_validation.py.)
"""

import pytest
from test_transit import PRICED, network_of, run, transit_of

# Three nodes in a row with walk links both ways: O at 0 m, M at 5000 m, D at 9000 m, a zone on each. Walking
# straight from M to O takes 5000 m at 4.8 km/h: 62.5 min. Stops SM and SD stand on the nodes of M and D; O has no
# stop. Line `east` rides from SM to SD in 5 min, every 10 min. From M to O the one journey with a ride boards at
# SM, rides away to SD and walks the 9000 m back: 112.5 min on foot. By hand, with the prices of PRICED:
#   first wait   0.5 * 10 = 5 min at 1.5            7.5
#   line east    5 min at 1                         5
#   walk         112.5 min at 3 (the egress walk)   337.5    in all 350
# Line `west` every 10 min rides from SM to a stop SO on O's node in 6 min: a wait of 5 min at 1.5 and the ride at
# 1, 13.5 in all, without a walk.
EAST = {"east": (10.0, 0.0, ["SM", "SD"], [5.0])}
WEST = {"west": (10.0, 0.0, ["SM", "SO"], [6.0])}


def from_m_to_o(lines):
    network = network_of({"nO": 0, "nM": 5000, "nD": 9000}, [("nO", "nM", True), ("nM", "nD", True)], {"O": "nO", "M": "nM", "D": "nD"})
    stops = {"SM": 5000, "SD": 9000, **({"SO": 0} if "west" in lines else {})}
    return run(network, transit_of(network, stops, lines), [("M", "O", "everyone", "transit", 100.0)], PRICED, routes="logit")


def cheapest(result):
    """The rides of the pair's cheapest route."""
    return result.routes.loc[result.routes["route"] == 0, "legs"].tolist()


def test_a_ride_away_and_a_walk_back_is_the_route_of_a_pair_that_has_no_other():
    assert from_m_to_o(EAST).routes["legs"].tolist() == ["east:SM>SD"]


def test_the_only_route_costs_its_wait_its_ride_and_its_walk_back():
    assert from_m_to_o(EAST).skims["cost"].tolist() == pytest.approx([350.0], rel=1e-12)


def test_the_only_route_walks_the_112_5_min_back_where_walking_straight_takes_62_5():
    assert from_m_to_o(EAST).skims["egress_walk_min"].tolist() == pytest.approx([112.5], rel=1e-12)


def test_with_a_line_that_rides_there_the_cheapest_route_is_that_ride_and_not_the_walk_back():
    assert cheapest(from_m_to_o({**EAST, **WEST})) == ["west:SM>SO"]


def test_with_a_line_that_rides_there_the_pair_costs_that_rides_wait_and_minutes():
    assert from_m_to_o({**EAST, **WEST}).skims["cost"].tolist() == pytest.approx([13.5], rel=1e-12)


# Round the block. Zones A and E are 1000 m apart on foot (12.5 min) and no line joins them. A bus every 10 min
# rides from SA (on A's node) to SB in 2.5 min; a metro every 4 min from SB to SC in 1 min; SC is 1000 m on foot
# from E (12.5 min); a tram rides from SC to SE (on E's node) in 3 min. SB is far from the others. Walking costs
# 0.165 per minute, waiting 0.145, riding 0.1, a transfer 0.5. By hand:
#   bus     a wait of 5 min, 0.725, and 2.5 min, 0.25                      0.975
#   metro   the transfer, 0.5, a wait of 2 min, 0.29, and 1 min, 0.1       0.89       1.865 so far
#   then on foot    12.5 min at 0.165                                      2.0625     3.9275 in all
#   or by tram      the transfer, 0.5, half its headway at 0.145, 3 min, 0.3
# A tram every 20 min: 0.5 + 1.45 + 0.3 = 2.25, more than the walk; the cheapest route walks the last side, 12.5 min,
# as long as walking straight from A. A tram every 16 min: 0.5 + 1.16 + 0.3 = 1.96, less than the walk; the cheapest
# route rides all the way, 3.825. (The two cost the same at a headway of 17.4 min.)
PRICES = {
    "transit_access_min": 0.165,
    "transit_egress_min": 0.165,
    "transit_transfer_walk_min": 0.165,
    "transit_first_wait_min": 0.145,
    "transit_transfer_wait_min": 0.145,
    "transit_in_vehicle_min": 0.1,
    "transit_transfers": 0.5,
}


def round_the_block(tram_headway):
    points = {"nA": 0, "nE": 1000, "nC": 2000, "nB": 50_000, "xB": 50_010}
    network = network_of(points, [("nA", "nE", True), ("nE", "nC", True), ("nB", "xB", True)], {"A": "nA", "E": "nE"})
    lines = {
        "bus": (10.0, 0.0, ["SA", "SB"], [2.5]),
        "metro": (4.0, 0.0, ["SB", "SC"], [1.0]),
        "tram": (tram_headway, 0.0, ["SC", "SE"], [3.0]),
    }
    transit = transit_of(network, {"SA": 0, "SE": 1000, "SC": 2000, "SB": 50_000}, lines)
    return run(network, transit, [("A", "E", "everyone", "transit", 100.0)], PRICES, routes="logit")


@pytest.mark.parametrize(("tram_headway", "rides"), [(20.0, "bus:SA>SB;metro:SB>SC"), (16.0, "bus:SA>SB;metro:SB>SC;tram:SC>SE")])
def test_the_last_side_of_the_block_is_walked_only_while_the_ride_along_it_costs_more(tram_headway, rides):
    assert cheapest(round_the_block(tram_headway)) == [rides]


@pytest.mark.parametrize(("tram_headway", "cost"), [(20.0, 3.9275), (16.0, 3.825)])
def test_round_the_block_the_pair_costs_the_cheaper_of_the_walk_and_the_ride_along_the_last_side(tram_headway, cost):
    assert round_the_block(tram_headway).skims["cost"].tolist() == pytest.approx([cost], rel=1e-12)
