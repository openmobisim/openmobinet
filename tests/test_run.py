"""The choice of mode and the assignment of every mode (`omn.run`): shares at closed form, a fixed point found by
bisection in the test, and the loop's own steps worked out by hand on two zones.
"""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn

DEMAND_COLUMNS = ["origin", "destination", "class_id", "modes", "trips_per_h"]
MODES_COLUMNS = ["origin", "destination", "class_id", "modes", "mode", "cost", "share", "trips_per_h"]
#: Ten minutes cost 1 by car and by bike (openmobisim's coefficients); the others are 0 unless a test gives them.
TENTH = {"car_drive_min": 0.1, "bike_ride_min": 0.1}


def network_of(links, points=None, walk=False):
    """Zones A and B on nodes A and B, 3 km apart (or at `points`: node: metres east), and the links `links` (dicts
    of the links table's columns, `modes` among them). With `walk`, a walk link each way from A to B."""
    points = points or {"A": 0.0, "B": 3000.0}
    nodes = pd.DataFrame({"node_id": list(points), "x_m": list(points.values()), "y_m": 0.0})
    links = list(links)
    if walk:
        links += [{"link_id": f"w{a}{b}", "upstream": a, "downstream": b, "modes": "walk", "length_m": 3000.0} for a, b in (("A", "B"), ("B", "A"))]
    zones = pd.DataFrame({"zone_id": ["A", "B"], "node_id": ["A", "B"]})
    return omn.Network.from_tables(nodes, pd.DataFrame(links), zones)


def car(link_id, minutes, capacity=None, up="A", down="B"):
    link = {"link_id": link_id, "upstream": up, "downstream": down, "modes": "car", "length_m": 3000.0, "car_time_min": minutes}
    return link | ({"capacity_veh_h": capacity} if capacity is not None else {})


def bike(link_id, metres, up="A", down="B"):
    return {"link_id": link_id, "upstream": up, "downstream": down, "modes": "bike", "length_m": metres}


def run(network, rows, coefficients=None, transit=None, **settings):
    """`omn.run` on the demand rows `rows` (origin, destination, class, modes, trips per hour) for one class."""
    classes = omn.Classes({"c": {"coefficients": TENTH if coefficients is None else coefficients}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        demand = omn.Demand.from_table(pd.DataFrame(rows, columns=DEMAND_COLUMNS), network)
        return omn.run(network, demand, classes, transit, **settings)


def share_of(result, mode, origin="A", destination="B"):
    modes = result.modes
    return float(modes[(modes["mode"] == mode) & (modes["origin"] == origin) & (modes["destination"] == destination)]["share"].iloc[0])


def cost_of(result, mode):
    return float(result.modes[result.modes["mode"] == mode]["cost"].iloc[0])


def bpr(minutes, flow, capacity):
    return minutes * (1.0 + 0.15 * (flow / capacity) ** 4)


# Car against bike on two zones. One car link of 10 min with a capacity of 1 000 veh/h; one bike
# link of 3 km, 12 min at 15 km/h; 2 000 trips/h that may take either; 0.1 per minute by both. Each mode has one
# route, so its cost is that route's: car 0.1 * t(2 000 s), bike 1.2. At the fixed point the car share s is
#     s = 1 / (1 + exp(0.1 * t(2 000 s) - 1.2)),     t(x) = 10 * (1 + 0.15 * (x / 1 000)^4).
def car_or_bike(**settings):
    network = network_of([car("car", 10.0, 1000.0), bike("bike", 3000.0)])
    return run(network, [("A", "B", "c", "car;bike", 2000.0)], **settings)


def car_share_at(s):
    return 1.0 / (1.0 + math.exp(0.1 * bpr(10.0, 2000.0 * s, 1000.0) - 1.2))


def fixed_point():
    low, high = 0.0, 1.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if middle < car_share_at(middle) else (low, middle)
    return 0.5 * (low + high)


def test_the_mode_loop_reaches_the_fixed_point_of_car_and_bike():
    assert share_of(car_or_bike(mode_iterations=500, mode_gap=0.0), "car") == pytest.approx(fixed_point(), abs=1e-4)


def test_more_mode_iterations_come_closer_to_the_fixed_point():
    at_10 = abs(share_of(car_or_bike(mode_iterations=10, mode_gap=0.0), "car") - fixed_point())
    at_500 = abs(share_of(car_or_bike(mode_iterations=500, mode_gap=0.0), "car") - fixed_point())
    assert at_500 < at_10


# The loop's first iteration by hand. At free-flow times car costs 1.0 and bike 1.2: the car share s0 is
# 1 / (1 + exp(-0.2)). Car is assigned 2 000 s0 trips/h; at its time the target share is car_share_at(s0). The mode
# gap is |D - target| summed over both modes, over the 2 000 trips: 2 |s0 - target|.
S0 = 1.0 / (1.0 + math.exp(-0.2))


def test_the_mode_gap_is_the_sum_of_the_differences_from_the_target_over_all_trips():
    first = car_or_bike(mode_iterations=1).iterations
    assert first[first["model"] == "modes"]["gap"].tolist() == pytest.approx([2.0 * abs(S0 - car_share_at(S0))], rel=1e-9)


def test_the_first_step_moves_the_mode_demands_half_way_to_the_target():
    # After the first iteration D = D0 + (target - D0) / 2; the second iteration stops and takes no step.
    assert share_of(car_or_bike(mode_iterations=2, mode_gap=0.0), "car") == pytest.approx(0.5 * (S0 + car_share_at(S0)), rel=1e-9)


def test_the_steps_of_the_mode_loop_are_one_over_n_plus_one():
    loop = car_or_bike(mode_iterations=4, mode_gap=0.0).iterations
    assert loop[loop["model"] == "modes"]["step"].tolist()[:3] == pytest.approx([1 / 2, 1 / 3, 1 / 4], rel=1e-15)


# Two modes with one route each, without congestion: the plain logit of their costs, car 1.0 and bike 1.2.
def test_two_modes_of_one_route_each_share_by_the_plain_logit():
    network = network_of([car("car", 10.0), bike("bike", 3000.0)])
    assert share_of(run(network, [("A", "B", "c", "car;bike", 100.0)]), "car") == pytest.approx(1.0 / (1.0 + math.exp(-0.2)), rel=1e-12)


# The nested logit at closed form. Bike has two routes that share no link: 3 km direct (12 min, cost 1.2) and 3.5 km
# by M (14 min, cost 1.4); car one route of 8 min (cost 0.8), without congestion. The bike's cost is its logsum
# L = -mu ln(exp(-1.2 / mu) + exp(-1.4 / mu)), and the car's share exp(-0.8) / (exp(-0.8) + exp(-L)).
@pytest.mark.parametrize("mu", [0.5, 1.0])
def test_the_nested_logit_shares_the_modes_by_the_logsum_of_their_routes(mu):
    network = network_of(
        [car("car", 8.0), bike("direct", 3000.0), bike("am", 1000.0, down="M"), bike("mb", 2500.0, up="M")],
        points={"A": 0.0, "M": 1000.0, "B": 3000.0},
    )
    logsum = -mu * math.log(math.exp(-1.2 / mu) + math.exp(-1.4 / mu))
    expected = math.exp(-0.8) / (math.exp(-0.8) + math.exp(-logsum))
    assert share_of(run(network, [("A", "B", "c", "car;bike", 100.0)], nest_scale=mu), "car") == pytest.approx(expected, rel=1e-12)


# A car pair with two routes of equal cost at equilibrium: two links side by side, 10 min and
# 1 000 veh/h each, 2 000 trips/h by car only. At equilibrium each carries 1 000: 11.5 min, cost 1.15. With the
# plain logit (b = 0) the car's cost is the logsum of two equal routes, 1.15 - mu ln 2.
def test_two_car_routes_of_equal_equilibrium_cost_have_the_logsum_least_cost_minus_mu_ln_2():
    network = network_of([car("one", 10.0, 1000.0), car("two", 10.0, 1000.0)])
    result = run(network, [("A", "B", "c", "car", 2000.0)], {**TENTH, "car_ln_path_size": 0.0})
    assert cost_of(result, "car") == pytest.approx(1.15 - 0.5 * math.log(2.0), rel=1e-9)


# The path-size term in a mode's cost. Three bike routes of 6 km (those of test_logit.py): two share their first 2 km
# (path size 5/6 each), the third shares nothing (1). With b = -1 the logsum is
# -mu ln sum exp(-c / mu + ln PS) = c - mu ln(5/6 + 5/6 + 1) = 2.4 - 0.5 ln(8/3), at 24 min and 0.1 per minute.
def test_a_modes_cost_holds_the_path_size_term():
    network = network_of(
        [bike("ad1", 4000.0, up="M"), bike("ad2", 4000.0, up="M"), bike("am", 2000.0, down="M"), bike("direct", 6000.0)],
        points={"A": 0.0, "M": 2000.0, "B": 6000.0},
    )
    result = run(network, [("A", "B", "c", "bike", 10.0)], {**TENTH, "bike_ln_path_size": -1.0})
    assert cost_of(result, "bike") == pytest.approx(2.4 - 0.5 * math.log(8.0 / 3.0), rel=1e-12)


# One route per mode (`max_routes` 1): every mode's cost is its least cost plus its constant. Car: links of 10 and 12 min (0.1 per minute): 1.0. Bike: 3 and 3.5 km, 12 and 14 min:
# 1.2. Walk: 3 km, 37.5 min at 4.8 km/h, 0.165 per minute and a constant of 0.5: 6.6875. Transit: stops on A and
# B; line L every 10 min in 6 min (a wait of 5 min), line K every 20 min in 5 min (a wait of 10 min), 0.1 per minute
# riding and waiting, a constant of 0.25: L costs 0.5 + 0.6 + 0.25 = 1.35, K 1.0 + 0.5 + 0.25 = 1.75.
def four_modes():
    links = [car("c10", 10.0), car("c12", 12.0), bike("direct", 3000.0), bike("am", 1000.0, down="M"), bike("mb", 2500.0, up="M")]
    network = network_of(links, points={"A": 0.0, "M": 1000.0, "B": 3000.0}, walk=True)
    stops = pd.DataFrame({"stop_id": ["SA", "SB"], "x_m": [0.0, 3000.0], "y_m": 0.0})
    lines = pd.DataFrame({"line_id": ["L", "K"], "headway_min": [10.0, 20.0]})
    calls = pd.DataFrame(
        {"line_id": ["L", "L", "K", "K"], "sequence": [0, 1, 0, 1], "stop_id": ["SA", "SB", "SA", "SB"], "time_to_next_min": [6.0, np.nan, 5.0, np.nan]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        transit = omn.Transit.from_tables(lines, calls, stops, network)
    coefficients = {**TENTH, "walk_min": 0.165, "transit_in_vehicle_min": 0.1, "transit_first_wait_min": 0.1, "is_walk": 0.5, "is_transit": 0.25}
    return network, transit, coefficients


def test_with_one_route_every_modes_cost_is_its_least_cost_and_its_constant():
    network, transit, coefficients = four_modes()
    result = run(network, [("A", "B", "c", "car;bike;walk;transit", 100.0)], coefficients, transit, max_routes=1)
    costs = result.modes.set_index("mode")["cost"].to_dict()
    assert costs == pytest.approx({"car": 1.0, "bike": 1.2, "walk": 37.5 * 0.165 + 0.5, "transit": 1.35}, rel=1e-12)


def test_the_cost_of_transit_is_the_logsum_of_its_routes_when_strategies_assign_it():
    # Under optimal strategies both lines are worth boarding (a combined wait of 1 / (1/10 + 1/20) / 2 = 10/3 min):
    # their expected cost differs from the logsum of the two routes, which is the mode's cost.
    network, transit, coefficients = four_modes()
    result = run(network, [("A", "B", "c", "transit", 100.0)], coefficients, transit)
    logsum = -0.5 * math.log(math.exp(-1.1 / 0.5) + math.exp(-1.5 / 0.5)) + 0.25
    assert cost_of(result, "transit") == pytest.approx(logsum, rel=1e-12)


def test_a_row_naming_one_mode_keeps_all_its_trips_in_it():
    network, transit, coefficients = four_modes()
    result = run(network, [("A", "B", "c", "bike", 70.0), ("A", "B", "c", "car;bike", 30.0)], coefficients, transit)
    one = result.modes[result.modes["modes"] == "bike"]
    assert one[["mode", "share", "trips_per_h"]].values.tolist() == [["bike", 1.0, 70.0]]


def test_every_rows_trips_are_kept_over_its_modes():
    network, transit, coefficients = four_modes()
    rows = [("A", "B", "c", "car;bike;walk;transit", 100.0), ("A", "B", "c", "walk;transit", 40.0), ("A", "B", "c", "car;bike", 25.0)]
    result = run(network, rows, coefficients, transit)
    kept = result.modes.groupby("modes")["trips_per_h"].sum()
    assert kept.to_dict() == pytest.approx({"car;bike;walk;transit": 100.0, "walk;transit": 40.0, "car;bike": 25.0}, rel=1e-12)


def test_trips_inside_one_zone_go_to_no_mode_and_are_counted_once():
    network, transit, coefficients = four_modes()
    result = run(network, [("A", "A", "c", "car;bike;walk;transit", 50.0), ("A", "B", "c", "car;bike", 10.0)], coefficients, transit)
    assert (result.modes["origin"] == result.modes["destination"]).sum() == 0
    assert result.record["found"]["trips_inside_one_zone_per_h"] == 50.0


def test_a_mode_no_line_serves_is_left_out_of_the_choice_and_counted():
    network = network_of([car("car", 10.0), bike("bike", 3000.0)])
    result = run(network, [("A", "B", "c", "car;bike;transit", 100.0)])
    assert set(result.modes["mode"]) == {"car", "bike"}
    assert result.record["warnings"]["modes_removed"] == 1


def test_the_record_holds_the_cars_relative_gap_and_the_mode_gap():
    # One car route: the equilibrium is exact at once (a relative gap of 0); one mode iteration: the gap above.
    found = car_or_bike(mode_iterations=1).record["found"]
    assert (found["gap"], found["mode_gap"]) == (0.0, pytest.approx(2.0 * abs(S0 - car_share_at(S0)), rel=1e-9))


def test_each_mode_iteration_carries_the_cars_last_gap():
    # Two car links side by side, 10 min and 1 000 veh/h each: Frank and Wolfe's second iteration splits the cars
    # evenly to the precision of its line search, so every car equilibrium ends with a gap below 1e-9.
    network = network_of([car("one", 10.0, 1000.0), car("two", 10.0, 1000.0), bike("bike", 3000.0)])
    loop = run(network, [("A", "B", "c", "car;bike", 2000.0)], mode_iterations=3, mode_gap=0.0).iterations
    assert (loop[loop["model"] == "modes"]["car_gap"] < 1e-9).all()


def test_the_summary_shows_the_cars_gap_and_the_mode_gap():
    result = car_or_bike(mode_iterations=1)
    shown = result.summary().set_index("quantity")["value"]
    assert (shown["gap of cars"], shown["mode gap"]) == (0.0, pytest.approx(2.0 * abs(S0 - car_share_at(S0)), rel=1e-9))


def test_the_modes_table_has_its_columns():
    assert list(car_or_bike().modes.columns) == MODES_COLUMNS


def test_routes_for_a_run_is_a_dict_per_mode():
    with pytest.raises(ValueError, match="routes"):
        car_or_bike(routes="logit")


@pytest.fixture(scope="module")
def dotnet():
    return omn.case("dotnet")


def test_a_run_is_the_same_at_one_and_at_eight_threads(dotnet):
    def tables(threads):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", omn.TableWarning)
            result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit, mode_iterations=3, threads=threads)
        return {name: getattr(result, name) for name in ("links", "link_classes", "skims", "routes", "lines", "modes")}

    one, eight = tables(1), tables(8)
    for name in one:
        pd.testing.assert_frame_equal(one[name], eight[name], check_exact=True)
