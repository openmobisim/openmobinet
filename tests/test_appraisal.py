"""Appraisal: hours, kilometres and emissions of a run, the rule of half per market (Rietveld 2013), net present value
and benefit-cost ratio, the weighted score of alternatives and the winners and losers among zones. Every expected
value is worked out by hand in its comment, or by bisection in the test (the two-zone fixed point of car and bike),
or by a closed form written out in the test (the present value of an annuity)."""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn
from openmobinet import appraisal
from openmobinet.result import Result

DEMAND_COLUMNS = ["origin", "destination", "class_id", "modes", "trips_per_h"]
MODES_COLUMNS = ["origin", "destination", "class_id", "modes", "mode", "logsum", "asc", "share", "trips_per_h"]


# --- Hours, kilometres and emissions ---------------------------------------------------------------------------
# Zone A on centroid cA, zone B on centroid cB; a connector of 100 m and 1 min at each end; between them two links in
# series: A to M, 2 km in 2 min (60 km/h), and M to B, 1 km in 3 min (20 km/h). 600 cars/h from A to B on the only
# route, no capacity anywhere (no congestion): 600 on every link.
def line():
    nodes = pd.DataFrame({"node_id": ["cA", "A", "M", "B", "cB"], "x_m": [-100.0, 0.0, 2000.0, 3000.0, 3100.0], "y_m": 0.0})
    links = pd.DataFrame(
        [
            ("cA-A", "cA", "A", "car", 100.0, 1.0, "connector"),
            ("A-M", "A", "M", "car", 2000.0, 2.0, "street"),
            ("M-B", "M", "B", "car", 1000.0, 3.0, "street"),
            ("B-cB", "B", "cB", "car", 100.0, 1.0, "connector"),
        ],
        columns=["link_id", "upstream", "downstream", "modes", "length_m", "car_time_min", "road_class"],
    )
    zones = pd.DataFrame({"zone_id": ["A", "B"], "node_id": ["cA", "cB"]})
    network = omn.Network.from_tables(nodes, links, zones)
    demand = omn.Demand.from_table(pd.DataFrame([("A", "B", "c", "car", 600.0)], columns=DEMAND_COLUMNS), network)
    return network, omn.assign(network, demand, omn.Classes({"c": {}}), mode="car", routes="shortest")


def test_vehicle_hours_are_flow_times_time_over_the_links_without_connectors():
    network, result = line()
    assert appraisal.vehicle_hours(result) == pytest.approx(600 * (2 + 3) / 60)  # 50 h/h


def test_vehicle_hours_with_connectors_add_their_minutes():
    network, result = line()
    assert appraisal.vehicle_hours(result, connectors=True) == pytest.approx(600 * (1 + 2 + 3 + 1) / 60)  # 70 h/h


def test_vehicle_km_are_flow_times_length_over_the_links_without_connectors():
    network, result = line()
    assert appraisal.vehicle_km(result) == pytest.approx(600 * (2 + 1))  # 1 800 km/h


def test_emissions_at_one_factor_are_vehicle_km_times_the_factor():
    network, result = line()
    assert appraisal.emissions(result, 150.0) == pytest.approx(1800 * 150 / 1000)  # 270 kg/h


def test_emissions_by_speed_take_each_links_factor_at_its_speed():
    """f(v) = 100 + 2 v g/km: A to M at 60 km/h, 220 g/km; M to B at 20 km/h, 140 g/km;
    600 (2 x 220 + 1 x 140) / 1 000 = 348 kg/h."""
    network, result = line()
    assert appraisal.emissions(result, lambda v: 100.0 + 2.0 * v) == pytest.approx(348.0)


def test_kilometres_of_a_result_opened_from_a_folder_need_its_network(tmp_path):
    network, result = line()
    result.save(tmp_path / "run")
    with pytest.raises(ValueError, match="network"):
        appraisal.vehicle_km(Result.open(tmp_path / "run"))


def test_kilometres_of_a_result_opened_from_a_folder_come_from_the_network_given(tmp_path):
    network, result = line()
    result.save(tmp_path / "run")
    assert appraisal.vehicle_km(Result.open(tmp_path / "run"), network) == pytest.approx(1800.0)


def test_a_link_the_network_given_lacks_counts_no_kilometres_and_is_warned():
    """Only the link A to M is in the network given: 600 x 2 km = 1 200 km/h, the 1 km of M to B left out."""
    network, result = line()
    with pytest.warns(omn.TableWarning, match="links_not_in_network: 1 "):
        km = appraisal.vehicle_km(result, network.close(["M-B"]))
    assert km == pytest.approx(1200.0)


def test_a_factor_that_is_not_a_number_on_a_used_link_is_warned():
    """f(v) is not a number at 20 km/h (link M to B): only A to M counts, 600 x 2 x 220 / 1 000 = 264 kg/h."""
    network, result = line()
    with pytest.warns(omn.TableWarning, match="missing_factors: 1 "):
        kg = appraisal.emissions(result, lambda v: np.where(v < 30, np.nan, 100.0 + 2.0 * v))
    assert kg == pytest.approx(264.0)


def test_a_mode_the_result_does_not_have_is_refused():
    network, result = line()
    with pytest.raises(ValueError, match="no links of mode 'bike'"):
        appraisal.vehicle_hours(result, mode="bike")


# --- The rule of half on runs made by hand ---------------------------------------------------------------------
# Zones A, B, C inside, X outside. Class c (money 0.5 cost units per euro), class d (0.25). The markets and their
# prices, base and scenario:
#   A to B, c, car      100 -> 120 trips/h, cheapest route 2.0 -> 1.5        benefit 1/2 (220)(0.5)  = 55  ->  110 euros
#   A to B, c, bike      50 ->  40 trips/h, two logit routes:
#                        base p 0.25 at 2.0 and 0.75 at 4.0: mean 3.5; scenario 0.5 at 2.0, 0.5 at 3.0: mean 2.5
#                                                                          benefit 1/2 (90)(1.0)   = 45  ->   90 euros
#   A to B, c, transit   30 ->  20 trips/h, strategy cost 6.0 -> 6.5 (cheapest route 7.0 both)
#                                                                          benefit 1/2 (50)(-0.5)  = -12.5 -> -25 euros
#   B to A, d, car       40 ->  40 trips/h, 1.0 -> 0.8                    benefit 1/2 (80)(0.2)   = 8   ->   32 euros
#   A to A, c, car       10 trips/h (inside one zone) and A to X, c, car 20 trips/h (X outside): left out.
def zones_network():
    nodes = pd.DataFrame({"node_id": ["A", "B", "C", "X"], "x_m": [0.0, 1000.0, 2000.0, 3000.0], "y_m": 0.0})
    links = pd.DataFrame([("A-B", "A", "B", "car;bike;walk", 1000.0)], columns=["link_id", "upstream", "downstream", "modes", "length_m"])
    zones = pd.DataFrame({"zone_id": ["A", "B", "C", "X"], "node_id": ["A", "B", "C", "X"], "kind": ["inside", "inside", "inside", "outside"]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.Network.from_tables(nodes, links, zones)


CLASSES = {"c": {"car_equivalent": 1.0, "coefficients": {"money_eur": 0.5}}, "d": {"car_equivalent": 1.0, "coefficients": {"money_eur": 0.25}}}


def made(markets, routes, classes=CLASSES):
    """A result of omn.run made by hand: `markets` (origin, destination, class, mode, trips, cheapest cost, strategy
    cost) as its modes and skims tables, `routes` (origin, destination, class, mode, probability, cost) as its
    logit routes."""
    modes = pd.DataFrame([(o, d, k, m, m, 0.0, 0.0, 1.0, t) for o, d, k, m, t, _, _ in markets], columns=MODES_COLUMNS)
    skims = pd.DataFrame([(o, d, k, m, c, s) for o, d, k, m, _, c, s in markets],
                         columns=["origin", "destination", "class_id", "mode", "cost", "strategy_cost"])  # fmt: skip
    table = pd.DataFrame(routes, columns=["origin", "destination", "class_id", "mode", "probability", "cost"])
    return Result({"classes": classes}, modes=modes, skims=skims, routes=table)


NAN = float("nan")
BASE = made(
    [
        ("A", "B", "c", "car", 100.0, 2.0, NAN),
        ("A", "B", "c", "bike", 50.0, 2.0, NAN),
        ("A", "B", "c", "transit", 30.0, 7.0, 6.0),
        ("B", "A", "d", "car", 40.0, 1.0, NAN),
        ("A", "A", "c", "car", 10.0, 0.5, NAN),
        ("A", "X", "c", "car", 20.0, 3.0, NAN),
    ],
    [("A", "B", "c", "bike", 0.25, 2.0), ("A", "B", "c", "bike", 0.75, 4.0)],
)
SCENARIO = made(
    [
        ("A", "B", "c", "car", 120.0, 1.5, NAN),
        ("A", "B", "c", "bike", 40.0, 2.0, NAN),
        ("A", "B", "c", "transit", 20.0, 7.0, 6.5),
        ("B", "A", "d", "car", 40.0, 0.8, NAN),
        ("A", "A", "c", "car", 10.0, 0.2, NAN),
        ("A", "X", "c", "car", 25.0, 1.0, NAN),
    ],
    [("A", "B", "c", "bike", 0.5, 2.0), ("A", "B", "c", "bike", 0.5, 3.0)],
)


def market(table, origin, destination, class_id, mode):
    rows = table[(table["origin"] == origin) & (table["destination"] == destination) & (table["class_id"] == class_id) & (table["mode"] == mode)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_a_markets_benefit_is_half_its_trips_before_and_after_times_its_fall_in_price():
    row = market(appraisal.rule_of_half(BASE, SCENARIO, zones_network()), "A", "B", "c", "car")
    assert row["benefit"] == pytest.approx(0.5 * (100 + 120) * (2.0 - 1.5))  # 55 cost units per hour


def test_the_benefit_in_euros_divides_by_the_classs_money_coefficient():
    table = appraisal.rule_of_half(BASE, SCENARIO, zones_network())
    assert market(table, "B", "A", "d", "car")["benefit_eur_h"] == pytest.approx(8.0 / 0.25)  # 32 euros per hour


def test_a_logit_modes_price_is_the_mean_of_its_route_costs_weighted_by_their_probabilities():
    row = market(appraisal.rule_of_half(BASE, SCENARIO, zones_network()), "A", "B", "c", "bike")
    assert (row["cost_base"], row["cost_scenario"]) == (pytest.approx(3.5), pytest.approx(2.5))


def test_transit_by_optimal_strategies_is_priced_by_the_strategys_expected_cost():
    row = market(appraisal.rule_of_half(BASE, SCENARIO, zones_network()), "A", "B", "c", "transit")
    assert (row["cost_base"], row["cost_scenario"]) == (pytest.approx(6.0), pytest.approx(6.5))


def test_a_mode_on_shortest_routes_is_priced_by_its_cheapest_route():
    row = market(appraisal.rule_of_half(BASE, SCENARIO, zones_network()), "A", "B", "c", "car")
    assert (row["cost_base"], row["cost_scenario"]) == (pytest.approx(2.0), pytest.approx(1.5))


def test_a_rise_in_price_is_a_loss_by_the_same_rule():
    row = market(appraisal.rule_of_half(BASE, SCENARIO, zones_network()), "A", "B", "c", "transit")
    assert row["benefit"] == pytest.approx(0.5 * (30 + 20) * (6.0 - 6.5))  # -12.5 cost units per hour


def test_only_pairs_of_two_different_inside_zones_count():
    table = appraisal.rule_of_half(BASE, SCENARIO, zones_network())
    assert sorted(zip(table["origin"], table["destination"])) == [("A", "B")] * 3 + [("B", "A")]


def test_a_market_without_a_route_in_one_run_is_left_out_and_warned():
    lost = made([("A", "C", "c", "bike", 10.0, 1.0, NAN)], [])
    gone = made([("A", "C", "c", "bike", 0.0, math.inf, NAN)], [])
    with pytest.warns(omn.TableWarning, match="markets_without_a_price: 1 "):
        table = appraisal.rule_of_half(lost, gone, zones_network())
    assert len(table) == 0


def test_a_class_without_a_money_coefficient_has_no_benefit_in_euros_and_is_warned():
    classes = {"c": {"car_equivalent": 1.0, "coefficients": {}}}
    one = made([("A", "B", "c", "car", 10.0, 2.0, NAN)], [], classes)
    two = made([("A", "B", "c", "car", 10.0, 1.0, NAN)], [], classes)
    with pytest.warns(omn.TableWarning, match="no_money_coefficient"):
        table = appraisal.rule_of_half(one, two, zones_network())
    assert math.isnan(table["benefit_eur_h"].iloc[0])


def test_without_a_trip_between_two_inside_zones_the_table_is_empty():
    only_outside = made([("A", "X", "c", "car", 20.0, 3.0, NAN)], [])
    assert len(appraisal.rule_of_half(only_outside, only_outside, zones_network())) == 0


def test_a_run_at_the_system_optimum_is_refused():
    """Its routes of one pair cost differently and are not kept, so its trips have no price."""
    optimum = made([("A", "B", "c", "car", 10.0, 1.0, NAN)], [])
    optimum.record["settings"] = {"car": {"objective": "system"}}
    with pytest.raises(ValueError, match="system optimum"):
        appraisal.rule_of_half(BASE, optimum, zones_network())


def test_a_result_that_is_not_of_omn_run_is_refused():
    network, result = line()
    with pytest.raises(ValueError, match="omn.run"):
        appraisal.rule_of_half(result, result, network)


# --- The rule of half on two runs of omn.run, against the fixed points by bisection -----------------------------
# Car against bike on two zones (as in test_run.py): one car link of 10 min, capacity K; one bike link of 3 km,
# 12 min at 15 km/h; 2 000 trips/h; 0.1 per minute by both, money 0.5 per euro. Each mode has one route, so its
# price is that route's cost: car 0.1 t(2 000 s), bike 1.2; at the fixed point the car share s is
#     s = 1 / (1 + exp(0.1 t(2 000 s) - 1.2)),     t(x) = 10 (1 + 0.15 (x / K)^4).
# The base has K = 1 000 veh/h, the scenario K = 1 500. The bike's price does not change, so only the car's market
# gains: 1/2 (2 000 s0 + 2 000 s1)(0.1 t0 - 0.1 t1), divided by 0.5 for euros: 255.06 euros per hour. The mode loop
# comes to it as its iterations grow: off by 0.17 % at 50 iterations, 0.13 % at 60, 0.025 % at 200, 0.0097 % at 400
# and 0.007 % at 500.
def car_or_bike(capacity, mode_iterations=120):
    nodes = pd.DataFrame({"node_id": ["A", "B"], "x_m": [0.0, 3000.0], "y_m": 0.0})
    links = pd.DataFrame(
        [
            {"link_id": "car", "upstream": "A", "downstream": "B", "modes": "car", "length_m": 3000.0, "car_time_min": 10.0, "capacity_veh_h": capacity},
            {"link_id": "bike", "upstream": "A", "downstream": "B", "modes": "bike", "length_m": 3000.0},
        ]
    )
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["A", "B"], "node_id": ["A", "B"]}))
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 0.1, "bike_ride_min": 0.1, "money_eur": 0.5}}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        demand = omn.Demand.from_table(pd.DataFrame([("A", "B", "c", "car;bike", 2000.0)], columns=DEMAND_COLUMNS), network)
        return omn.run(network, demand, classes, routes={"car": "shortest"}, mode_iterations=mode_iterations, mode_gap=0.0)


def car_time(flow, capacity):
    return 10.0 * (1.0 + 0.15 * (flow / capacity) ** 4)


def fixed_point(capacity):
    low, high = 0.0, 1.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        target = 1.0 / (1.0 + math.exp(0.1 * car_time(2000.0 * middle, capacity) - 1.2))
        low, high = (middle, high) if middle < target else (low, middle)
    return 0.5 * (low + high)


def benefit_at_the_fixed_points():
    s0, s1 = fixed_point(1000.0), fixed_point(1500.0)
    c0, c1 = 0.1 * car_time(2000.0 * s0, 1000.0), 0.1 * car_time(2000.0 * s1, 1500.0)
    return 0.5 * (2000.0 * s0 + 2000.0 * s1) * (c0 - c1) / 0.5


@pytest.mark.parametrize(("iterations", "tolerance"), [(60, 3e-3), (200, 6e-4)])
def test_the_benefit_of_more_capacity_comes_to_the_rule_of_half_at_the_two_fixed_points(iterations, tolerance):
    """Two tiers: the error falls as the mode loop's iterations grow (measured: 0.13 % at 60, 0.025 % at 200)."""
    table = appraisal.rule_of_half(car_or_bike(1000.0, iterations), car_or_bike(1500.0, iterations))
    assert table["benefit_eur_h"].sum() == pytest.approx(benefit_at_the_fixed_points(), rel=tolerance)


def test_a_run_against_itself_has_no_benefit():
    result = car_or_bike(1000.0, mode_iterations=10)
    assert appraisal.rule_of_half(result, result)["benefit"].abs().max() == 0.0


# --- The price of a market on a run of omn.run, against hand values ------------------------------------------------
# Zones A and B, 3 km apart, one class (0.1 per minute by car, bike, transit ride and first wait), 100 trips/h that may
# take any mode. Cars: two links without a capacity, 10 and 12 min, on logit routes found at once (`route_set="fixed"`:
# a set that grows, the default, would keep the cheapest alone without congestion);
# bikes: a direct link of 3 km (12 min at 15 km/h) and a route of 1 + 2.5 km through M (14 min); both pairs of routes
# share no link, so their path sizes are 1. At the default nest_scale of 0.5 the cheaper route takes
#     P = 1 / (1 + exp(-(c2 - c1) / 0.5)) = 1 / (1 + exp(-0.4)) = 0.598688,
# so the car's price is 1.0 P + 1.2 (1 - P) = 1.080262 and the bike's 1.2 P + 1.4 (1 - P) = 1.280262.
# Transit: line L every 10 min riding 6 min, line K every 20 min riding 5 min, from a stop at A to a stop at B. The
# optimal strategy boards either (K's 5 min ride is shorter than L alone, 5 + 6 = 11 min): a wait of 0.5 / (0.1 + 0.05)
# = 3.333 min and a ride of (0.1 x 6 + 0.05 x 5) / 0.15 = 5.667 min, 9.0 min in all: a price of 0.9.
def four_modes():
    nodes = pd.DataFrame({"node_id": ["A", "M", "B"], "x_m": [0.0, 1000.0, 3000.0], "y_m": 0.0})
    links = pd.DataFrame(
        [
            {"link_id": "c10", "upstream": "A", "downstream": "B", "modes": "car", "length_m": 3000.0, "car_time_min": 10.0},
            {"link_id": "c12", "upstream": "A", "downstream": "B", "modes": "car", "length_m": 3000.0, "car_time_min": 12.0},
            {"link_id": "direct", "upstream": "A", "downstream": "B", "modes": "bike", "length_m": 3000.0},
            {"link_id": "am", "upstream": "A", "downstream": "M", "modes": "bike", "length_m": 1000.0},
            {"link_id": "mb", "upstream": "M", "downstream": "B", "modes": "bike", "length_m": 2500.0},
            {"link_id": "wab", "upstream": "A", "downstream": "B", "modes": "walk", "length_m": 3000.0},
            {"link_id": "wba", "upstream": "B", "downstream": "A", "modes": "walk", "length_m": 3000.0},
        ]
    )
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["A", "B"], "node_id": ["A", "B"]}))
    stops = pd.DataFrame({"stop_id": ["SA", "SB"], "x_m": [0.0, 3000.0], "y_m": 0.0})
    lines = pd.DataFrame({"line_id": ["L", "K"], "headway_min": [10.0, 20.0]})
    calls = pd.DataFrame({"line_id": ["L", "L", "K", "K"], "sequence": [0, 1, 0, 1], "stop_id": ["SA", "SB", "SA", "SB"], "time_to_next_min": [6.0, np.nan, 5.0, np.nan]})
    coefficients = {"car_drive_min": 0.1, "bike_ride_min": 0.1, "transit_in_vehicle_min": 0.1, "transit_first_wait_min": 0.1, "money_eur": 0.5}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        transit = omn.Transit.from_tables(lines, calls, stops, network)
        demand = omn.Demand.from_table(pd.DataFrame([("A", "B", "c", "car;bike;walk;transit", 100.0)], columns=DEMAND_COLUMNS), network)
        result = omn.run(network, demand, omn.Classes({"c": {"coefficients": coefficients}}), transit, route_set="fixed")
    return appraisal.rule_of_half(result, result).set_index("mode")["cost_base"]


SHARE = 1.0 / (1.0 + math.exp(-0.4))


def test_on_a_run_a_car_on_logit_routes_is_priced_by_its_route_costs_weighted_by_their_probabilities():
    assert four_modes()["car"] == pytest.approx(1.0 * SHARE + 1.2 * (1.0 - SHARE))  # 1.080262


def test_on_a_run_a_bike_on_logit_routes_is_priced_by_its_route_costs_weighted_by_their_probabilities():
    assert four_modes()["bike"] == pytest.approx(1.2 * SHARE + 1.4 * (1.0 - SHARE))  # 1.280262


def test_on_a_run_transit_by_optimal_strategies_is_priced_by_the_strategys_expected_cost():
    assert four_modes()["transit"] == pytest.approx(0.1 * (0.5 / 0.15 + (0.1 * 6.0 + 0.05 * 5.0) / 0.15))  # 0.9


# --- Net present value and benefit-cost ratio ------------------------------------------------------------------
def annuity(rate, years):
    """The present value of 1 a year for years 1 to N: (1 - (1 + r)^-N) / r."""
    return (1.0 - (1.0 + rate) ** -years) / rate


def test_the_net_present_value_of_constant_amounts_is_the_annuity_of_benefits_less_upkeep_less_the_investment():
    npv = appraisal.net_present_value(30.0, 100.0, 0.04, 5, upkeep=5.0)
    assert npv == pytest.approx(-100.0 + 25.0 * annuity(0.04, 5))  # 11.2956


def test_the_residual_value_is_discounted_from_the_last_year():
    with_residual = appraisal.net_present_value(30.0, 100.0, 0.04, 5, upkeep=5.0, residual=50.0)
    assert with_residual == pytest.approx(-100.0 + 25.0 * annuity(0.04, 5) + 50.0 / 1.04**5)


def test_amounts_given_year_by_year_are_discounted_each_from_its_year():
    """-40 + 10 / 1.1 + 20 / 1.21 + 30 / 1.331 = 8.1593."""
    assert appraisal.net_present_value([10.0, 20.0, 30.0], 40.0, 0.1, 3) == pytest.approx(-40 + 10 / 1.1 + 20 / 1.21 + 30 / 1.331)


def test_at_a_rate_of_zero_the_net_present_value_is_the_plain_sum():
    assert appraisal.net_present_value(30.0, 100.0, 0.0, 5, upkeep=5.0) == pytest.approx(-100.0 + 5 * 25.0)


def test_the_benefit_cost_ratio_puts_upkeep_with_the_costs_and_the_residual_with_the_benefits():
    ratio = appraisal.benefit_cost_ratio(30.0, 100.0, 0.04, 5, upkeep=5.0, residual=50.0)
    expected = (30.0 * annuity(0.04, 5) + 50.0 / 1.04**5) / (100.0 + 5.0 * annuity(0.04, 5))
    assert ratio == pytest.approx(expected)


def test_a_project_without_costs_has_no_benefit_cost_ratio_and_is_warned():
    with pytest.warns(omn.TableWarning, match="zero_costs"):
        assert math.isnan(appraisal.benefit_cost_ratio(10.0, 0.0, 0.04, 5))


def test_an_appraisal_period_that_is_not_a_whole_number_of_years_is_refused():
    with pytest.raises(ValueError, match="whole number of years"):
        appraisal.net_present_value(1.0, 0.0, 0.04, 5.9)


def test_a_list_of_amounts_must_cover_the_appraisal_period():
    with pytest.raises(ValueError, match="2 amounts of benefits for an appraisal period of 3 years"):
        appraisal.net_present_value([1.0, 2.0], 0.0, 0.04, 3)


# --- Weighted score ----------------------------------------------------------------------------------------------
# Rietveld's Table 14.4 (p. 344), criteria 1 and 2: reference 100 and 0.70, alternative 1 300 and 0.90, alternative 2
# 250 and 1.30, alternative 3 125 and 0.40; criterion 1 better when more, criterion 2 (here) when less.
# Scaled: criterion 1 (x - 100) / 200: 0, 1, 0.75, 0.125; criterion 2 (1.30 - x) / 0.90: 0.6667, 0.4444, 0, 1.
# Weights 0.6 and 0.4: 0.2667, 0.7778, 0.45, 0.475.
TABLE_14_4 = pd.DataFrame({"one": [100.0, 300.0, 250.0, 125.0], "two": [0.70, 0.90, 1.30, 0.40]}, index=["reference", "alt1", "alt2", "alt3"])


def test_each_criterion_is_scaled_from_its_worst_alternative_to_its_best():
    scores = appraisal.weighted_score(TABLE_14_4, {"one": 0.6, "two": 0.4}, {"one": "more", "two": "less"})
    assert scores["two"].tolist() == pytest.approx([0.6 / 0.9, 0.4 / 0.9, 0.0, 1.0])


def test_the_score_is_the_weighted_sum_of_the_scaled_criteria():
    scores = appraisal.weighted_score(TABLE_14_4, {"one": 0.6, "two": 0.4}, {"one": "more", "two": "less"})
    assert scores["score"].tolist() == pytest.approx([0.4 * 0.6 / 0.9, 0.6 + 0.4 * 0.4 / 0.9, 0.6 * 0.75, 0.6 * 0.125 + 0.4])


def test_a_criterion_equal_for_every_alternative_scales_to_one_half_and_is_warned():
    table = TABLE_14_4.assign(three=1.0)
    with pytest.warns(omn.TableWarning, match="criteria_without_spread"):
        scores = appraisal.weighted_score(table, {"three": 1.0}, {"three": "more"})
    assert scores["three"].tolist() == [0.5] * 4


def test_a_weighted_criterion_without_its_direction_is_refused():
    with pytest.raises(ValueError, match="'more' or 'less'"):
        appraisal.weighted_score(TABLE_14_4, {"one": 1.0}, {})


# --- Winners and losers -------------------------------------------------------------------------------------------
# Values that binary arithmetic holds exactly, against a threshold of 25 %: before 4 and after 6 (+50 %) wins; 4 to 2
# (-50 %) loses; 4 to 5 (+25 % exactly) is unchanged, the threshold must be passed; 0 to 3 is newly reached.
def labels(before, after, threshold=25.0, relative=True):
    table = appraisal.winners_losers(before, after, threshold, relative=relative)
    return dict(zip(table["zone_id"], table["label"]))


def test_a_zone_whose_value_rises_by_more_than_the_threshold_wins():
    assert labels({"A": 4.0}, {"A": 6.0}) == {"A": "winner"}


def test_a_zone_whose_value_falls_by_more_than_the_threshold_loses():
    assert labels({"A": 4.0}, {"A": 2.0}) == {"A": "loser"}


def test_a_change_exactly_at_the_threshold_leaves_a_zone_unchanged():
    assert labels({"A": 4.0}, {"A": 5.0}) == {"A": "unchanged"}


def test_a_zone_at_zero_before_and_above_zero_after_is_newly_reached():
    assert labels({"A": 0.0}, {"A": 3.0}) == {"A": "newly reached"}


def test_the_change_in_per_cent_is_against_the_value_before():
    table = appraisal.winners_losers({"A": 100.0, "B": 50.0}, {"A": 103.0, "B": 49.0}, 1.0)
    assert table["change_pct"].tolist() == pytest.approx([3.0, -2.0])


def test_without_relative_the_threshold_is_in_the_values_unit():
    """Benefits per traveller, 0 before: A +2 wins, B -3 loses, C +0.5 is unchanged at a threshold of 1."""
    assert labels({"A": 0.0, "B": 0.0, "C": 0.0}, {"A": 2.0, "B": -3.0, "C": 0.5}, 1.0, relative=False) == {"A": "winner", "B": "loser", "C": "unchanged"}


def test_a_zone_without_a_value_before_or_after_is_left_out_and_warned():
    with pytest.warns(omn.TableWarning, match="missing_values: 1 "):
        table = appraisal.winners_losers({"A": 1.0, "B": 2.0}, {"A": 1.0}, 1.0)
    assert table["zone_id"].tolist() == ["A"]


def test_a_zone_with_an_infinite_value_is_left_out_and_warned():
    """A logsum accessibility that reaches nothing is minus infinity: no change can be measured from it."""
    with pytest.warns(omn.TableWarning, match="missing_values: 1 "):
        table = appraisal.winners_losers({"A": 1.0, "B": -math.inf}, {"A": 1.0, "B": 5.0}, 1.0)
    assert table["zone_id"].tolist() == ["A"]
