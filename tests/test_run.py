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
MODES_COLUMNS = ["origin", "destination", "class_id", "modes", "mode", "cost", "logsum", "asc", "share", "trips_per_h"]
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


def logsum_of(result, mode):
    return float(result.modes[result.modes["mode"] == mode]["logsum"].iloc[0])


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


def test_the_mode_gap_is_the_sum_of_the_differences_from_the_target_over_the_trips_that_have_a_choice():
    first = car_or_bike(mode_iterations=1).iterations
    assert first[first["loop"] == "modes"]["gap"].tolist() == pytest.approx([2.0 * abs(S0 - car_share_at(S0))], rel=1e-9)


# A row without a choice of mode (fewer than two of its modes have a route) is not counted in the mode gap: the loop
# of `car_or_bike` is the same with and without it. Zone C stands on a node no link reaches, and a bike link leads
# back from B to A.
WITHOUT_A_CHOICE = {
    "one_mode": ("A", "B", "c", "bike", 500.0),
    "no_route": ("C", "B", "c", "bike", 200_000.0),
    "one_mode_with_a_route": ("B", "A", "c", "car;bike", 500.0),
}


def mode_gaps_with(added=()):
    nodes = pd.DataFrame({"node_id": ["A", "B", "C"], "x_m": [0.0, 3000.0, 6000.0], "y_m": 0.0})
    links = [car("car", 10.0, 1000.0), bike("bike", 3000.0), bike("back", 3000.0, up="B", down="A")]
    network = omn.Network.from_tables(nodes, pd.DataFrame(links), pd.DataFrame({"zone_id": ["A", "B", "C"], "node_id": ["A", "B", "C"]}))
    loop = run(network, [("A", "B", "c", "car;bike", 2000.0), *added]).iterations
    return loop[loop["loop"] == "modes"]["gap"].tolist()


@pytest.mark.parametrize("added", WITHOUT_A_CHOICE.values(), ids=WITHOUT_A_CHOICE)
def test_a_row_without_a_choice_of_mode_leaves_the_mode_iterations_and_gaps_as_they_are(added):
    assert mode_gaps_with([added]) == pytest.approx(mode_gaps_with(), rel=1e-12)


def test_the_first_step_moves_the_mode_demands_half_way_to_the_target():
    # After the first iteration D = D0 + (target - D0) / 2; the second iteration stops and takes no step.
    assert share_of(car_or_bike(mode_iterations=2, mode_gap=0.0), "car") == pytest.approx(0.5 * (S0 + car_share_at(S0)), rel=1e-9)


def test_the_steps_of_the_mode_loop_by_successive_averages_are_one_over_n_plus_one():
    loop = car_or_bike(mode_step="msa", mode_iterations=4, mode_gap=0.0).iterations
    assert loop[loop["loop"] == "modes"]["step"].tolist()[:3] == pytest.approx([1 / 2, 1 / 3, 1 / 4], rel=1e-15)


def hand_loop(iterations, step=None):
    """The car shares and mode gaps of the loop worked out by hand on `car_or_bike`: s(n) = s(n - 1) + a(n) (T(s(n -
    1)) - s(n - 1)) from s0, a(n) = 1 / (n + 1) (successive averages) or the constant `step`, and the gap 2 |s - T(s)|
    of each iteration."""
    share, gaps = S0, []
    for n in range(1, iterations + 1):
        gaps.append(2.0 * abs(share - car_share_at(share)))
        if n < iterations:
            share += (car_share_at(share) - share) * (1.0 / (n + 1) if step is None else step)
    return share, gaps


# The mode loop's step `mode_step`: "msa" (successive averages) or a constant in (0, 1]. Near the fixed point s* the
# error e = s - s* of a constant step s_c follows e(n + 1) = e(n) (1 - s_c (1 - lambda)), lambda = dT/ds at s*: the
# loop settles exactly when |1 - s_c (1 - lambda)| < 1. On `car_or_bike` lambda = -P (1 - P) dc/ds is about -0.32, so
# every step in (0, 1] settles at the fixed point that test 7 finds by bisection (the slowest here, 0.25, by a factor
# of 0.67 an iteration: 60 iterations take its error below 0.0000000001).
@pytest.mark.parametrize("step", [0.25, 0.5, 1.0])
def test_a_constant_mode_step_reaches_the_fixed_point_of_car_and_bike(step):
    assert share_of(car_or_bike(mode_step=step, mode_iterations=60, mode_gap=0.0), "car") == pytest.approx(fixed_point(), abs=1e-9)


def test_the_steps_of_a_constant_mode_step_are_that_step():
    loop = car_or_bike(mode_step=0.5, mode_iterations=4, mode_gap=0.0).iterations
    assert loop[loop["loop"] == "modes"]["step"].tolist()[:3] == [0.5, 0.5, 0.5]


def test_a_constant_mode_step_moves_the_mode_demands_as_by_hand():
    # s(n) = s(n - 1) + 0.75 (T(s(n - 1)) - s(n - 1)) from s0, three iterations.
    share, _ = hand_loop(3, step=0.75)
    assert share_of(car_or_bike(mode_step=0.75, mode_iterations=3, mode_gap=0.0), "car") == pytest.approx(share, rel=1e-9)


# Strong feedback: the same two zones with 4 000 trips/h. The car's cost c(s) = 0.1 * 10 * (1 + 0.15 (4 s)^4) at the
# car share s; at the fixed point (bisection) s* = 0.371 and lambda = -s* (1 - s*) dc/ds = -1.83, below -1: a step of 1
# swings for ever (factor -1.83), a step of 0.5 settles (factor 1 - 0.5 x 2.83 = -0.415).
STRONG = 4000.0


def strong_fixed_point_and_lambda():
    def target(s):
        return 1.0 / (1.0 + math.exp(0.1 * bpr(10.0, STRONG * s, 1000.0) - 1.2))

    low, high = 0.0, 1.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if middle < target(middle) else (low, middle)
    s = 0.5 * (low + high)
    return s, -s * (1.0 - s) * 0.1 * 10.0 * 0.15 * 4.0 * (STRONG / 1000.0) ** 4 * s**3


def strong_feedback(step, iterations=100):
    network = network_of([car("car", 10.0, 1000.0), bike("bike", 3000.0)])
    return run(network, [("A", "B", "c", "car;bike", STRONG)], mode_step=step, mode_iterations=iterations, mode_gap=1e-6)


@pytest.mark.parametrize("step", [1.0, 0.5])
def test_a_constant_mode_step_settles_exactly_when_the_recurrence_shrinks_the_error(step):
    _, lam = strong_fixed_point_and_lambda()
    settles = abs(1.0 - step * (1.0 - lam)) < 1.0
    assert (strong_feedback(step).record["found"]["stopped_by"] == "mode_gap") == settles


def test_near_the_fixed_point_a_constant_mode_step_shrinks_the_mode_gap_by_the_factor_of_the_recurrence():
    _, lam = strong_fixed_point_and_lambda()
    loop = strong_feedback(0.5).iterations
    gaps = loop[loop["loop"] == "modes"]["gap"].to_numpy()
    assert gaps[-1] / gaps[-2] == pytest.approx(abs(1.0 - 0.5 * (1.0 - lam)), rel=1e-3)


def test_the_record_names_the_mode_step():
    assert car_or_bike(mode_step=0.5, mode_iterations=1).record["settings"]["mode_step"] == 0.5


@pytest.mark.parametrize("step", [0, 0.0, 1.5, -0.5, float("nan"), "average", True, None])
def test_mode_step_is_msa_or_a_number_above_0_and_at_most_1(step):
    with pytest.raises(ValueError, match="mode_step"):
        car_or_bike(mode_step=step)


def test_the_loop_stops_at_the_first_mode_gap_at_or_below_mode_gap():
    # By successive averages the second gap by hand is about 0.034 and the third about 0.019: a mode_gap half-way stops
    # at the third.
    _, gaps = hand_loop(3)
    found = car_or_bike(mode_step="msa", mode_gap=0.5 * (gaps[1] + gaps[2])).record["found"]
    assert (found["iterations"], found["stopped_by"]) == (3, "mode_gap")


def test_a_mode_gap_of_exactly_mode_gap_stops_the_loop():
    # Without congestion the first target equals the first demands: the mode gap is exactly 0, which a `mode_gap`
    # of 0 accepts at the first iteration.
    network = network_of([car("car", 10.0), bike("bike", 3000.0)])
    found = run(network, [("A", "B", "c", "car;bike", 100.0)], mode_gap=0.0).record["found"]
    assert (found["iterations"], found["stopped_by"]) == (1, "mode_gap")


def test_the_record_holds_the_last_mode_gap():
    _, gaps = hand_loop(3)
    assert car_or_bike(mode_step="msa", mode_iterations=3, mode_gap=0.0).record["found"]["mode_gap"] == pytest.approx(gaps[-1], rel=1e-9)


def test_a_mode_loop_stopped_above_its_gap_is_counted():
    assert car_or_bike(mode_iterations=1, mode_gap=0.0).record["warnings"]["mode_gap_not_reached"] == 1


def test_bike_is_assigned_the_last_mode_demands():
    # After two mode iterations the car share is (s0 + T(s0)) / 2 (the first step, by hand); the bike link carries
    # the rest of the 2 000 trips.
    share, _ = hand_loop(2)
    links = car_or_bike(mode_iterations=2, mode_gap=0.0).links
    assert float(links[links["link_id"] == "bike"]["flow"].iloc[0]) == pytest.approx(2000.0 * (1.0 - share), rel=1e-9)


@pytest.mark.parametrize("iterations", [2, 3])
def test_every_rows_trips_are_kept_over_its_modes_as_the_loop_moves(iterations):
    # A congested car link moves the shares at every iteration; three rows name different sets of modes.
    network = network_of([car("car", 10.0, 1000.0), bike("bike", 3000.0)], walk=True)
    rows = [("A", "B", "c", "car;bike;walk", 1500.0), ("A", "B", "c", "car;bike", 900.0), ("A", "B", "c", "car;walk", 300.0)]
    result = run(network, rows, {**TENTH, "walk_min": 0.1}, mode_iterations=iterations, mode_gap=0.0)
    kept = result.modes.groupby("modes")["trips_per_h"].sum()
    assert kept.to_dict() == pytest.approx({"car;bike;walk": 1500.0, "car;bike": 900.0, "car;walk": 300.0}, rel=1e-12)


# The record's car gap and each mode iteration's. Two car links of 10 and 12 min, 1 000 veh/h each, 2 000 cars by car
# alone, one iteration of successive averages: the first loading puts every car on the 10 min link, 34 min at 2 000
# veh/h; the least time is then the 12 min link's. Relative gap (2 000 * 34 - 2 000 * 12) / (2 000 * 34) = 22 / 34.
def one_iteration_of_cars():
    network = network_of([car("ten", 10.0, 1000.0), car("twelve", 12.0, 1000.0)])
    return run(network, [("A", "B", "c", "car", 2000.0)], routes={"car": "shortest"}, method="msa", max_iterations=1)


def test_the_record_holds_the_cars_last_relative_gap():
    assert one_iteration_of_cars().record["found"]["car_gap"] == pytest.approx(22.0 / 34.0, rel=1e-12)


def test_the_mode_loops_row_holds_the_cars_last_relative_gap():
    loop = one_iteration_of_cars().iterations
    assert loop[loop["loop"] == "modes"]["car_gap"].tolist() == pytest.approx([22.0 / 34.0], rel=1e-12)


# A car at DUE is costed by the routes its DUE used, at the final costs. Zones A, B, C. From A to B 3 000 cars by
# one link of 10 min and 1 000 veh/h: 10 * (1 + 0.15 * 3^4) = 131.5 min. From C to B 10 cars: by A (1 + 10 = 11
# min at free flow, 132.5 min at the final times) or by two direct links of 15 and 16 min without a capacity. The
# first load puts the 10 on the route by A; at its times the second puts them on the 15 min link, and the line
# search steps all the way there (the slope, 10 * (15 - 1 - t_ab) with t_ab over 131 min, is below zero), so the
# route by A keeps no weight. The DUE uses the 15 min link alone: the car's cost, its least cost (a car under the
# DUE has no logsum), is 0.1 * 15 = 1.5 (at free-flow costs about 1.1).
def test_a_car_at_due_is_costed_by_the_routes_its_due_used_at_the_final_costs():
    points = {"A": 0.0, "B": 3000.0, "C": -500.0}
    links = [car("ab", 10.0, 1000.0), car("ca", 1.0, up="C", down="A"), car("cb15", 15.0, up="C"), car("cb16", 16.0, up="C")]
    nodes = pd.DataFrame({"node_id": list(points), "x_m": list(points.values()), "y_m": 0.0})
    zones = pd.DataFrame({"zone_id": ["A", "B", "C"], "node_id": ["A", "B", "C"]})
    network = omn.Network.from_tables(nodes, pd.DataFrame(links), zones)
    rows = [("A", "B", "c", "car", 3000.0), ("C", "B", "c", "car", 10.0)]
    modes = run(network, rows, {**TENTH, "car_ln_path_size": 0.0}, routes={"car": "shortest"}, max_routes=2).modes
    assert float(modes[modes["origin"] == "C"]["cost"].iloc[0]) == pytest.approx(1.5, rel=1e-12)


# Cars by logit routes in the loop: the stochastic equilibrium of two links side by side, 10 and 12 min, 1 000 veh/h
# each, 1 500 cars. Link 1 carries x = 1 500 / (1 + exp((c1(x) - c2(1 500 - x)) / 0.5)), c = 0.1 t, found by
# bisection; the car's cost is the logsum of the two routes at those times.
def logit_cars_by_hand():
    def cost(minutes, flow):
        return 0.1 * bpr(minutes, flow, 1000.0)

    low, high = 0.0, 1500.0
    for _ in range(200):
        x = 0.5 * (low + high)
        target = 1500.0 / (1.0 + math.exp((cost(10.0, x) - cost(12.0, 1500.0 - x)) / 0.5))
        low, high = (x, high) if x < target else (low, x)
    x = 0.5 * (low + high)
    return -0.5 * math.log(math.exp(-cost(10.0, x) / 0.5) + math.exp(-cost(12.0, 1500.0 - x) / 0.5))


def test_cars_by_logit_routes_are_costed_by_the_logsum_at_their_equilibrium():
    network = network_of([car("ten", 10.0, 1000.0), car("twelve", 12.0, 1000.0)])
    result = run(network, [("A", "B", "c", "car", 1500.0)], {**TENTH, "car_ln_path_size": 0.0}, routes={"car": "logit"}, gap=1e-10, max_iterations=100000)
    assert logsum_of(result, "car") == pytest.approx(logit_cars_by_hand(), rel=1e-6)


# Two modes with one route each, without congestion: the plain logit of their costs, car 1.0 and bike 1.2.
def test_two_modes_of_one_route_each_share_by_the_plain_logit():
    network = network_of([car("car", 10.0), bike("bike", 3000.0)])
    assert share_of(run(network, [("A", "B", "c", "car;bike", 100.0)]), "car") == pytest.approx(1.0 / (1.0 + math.exp(-0.2)), rel=1e-12)


def test_the_record_holds_each_modes_share_of_the_trips():
    network = network_of([car("car", 10.0), bike("bike", 3000.0)])
    found = run(network, [("A", "B", "c", "car;bike", 100.0)]).record["found"]
    assert found["modes"]["car"]["share"] == pytest.approx(1.0 / (1.0 + math.exp(-0.2)), rel=1e-12)


# The nested logit at closed form. Bike has two routes that share no link: 3 km direct (12 min, cost 1.2) and 3.5 km
# by M (14 min, cost 1.4); car one route of 8 min (cost 0.8), without congestion. The bike's cost is its logsum
# L = -nest_scale ln(exp(-1.2 / nest_scale) + exp(-1.4 / nest_scale)), and the car's share
# exp(-0.8) / (exp(-0.8) + exp(-L)).
@pytest.mark.parametrize("nest_scale", [0.5, 1.0])
def test_the_nested_logit_shares_the_modes_by_the_logsum_of_their_routes(nest_scale):
    network = network_of(
        [car("car", 8.0), bike("direct", 3000.0), bike("am", 1000.0, down="M"), bike("mb", 2500.0, up="M")],
        points={"A": 0.0, "M": 1000.0, "B": 3000.0},
    )
    logsum = -nest_scale * math.log(math.exp(-1.2 / nest_scale) + math.exp(-1.4 / nest_scale))
    expected = math.exp(-0.8) / (math.exp(-0.8) + math.exp(-logsum))
    assert share_of(run(network, [("A", "B", "c", "car;bike", 100.0)], nest_scale=nest_scale), "car") == pytest.approx(expected, rel=1e-12)


# A car pair with two routes of equal cost at equilibrium: two links side by side, 10 min and
# 1 000 veh/h each, 2 000 trips/h by car only. At equilibrium each carries 1 000: 11.5 min, cost 1.15. With the
# plain logit (b = 0) the car's cost is the logsum of two equal routes, 1.15 - nest_scale ln 2.
def test_two_car_routes_of_equal_equilibrium_cost_have_the_logsum_least_cost_minus_nest_scale_ln_2():
    network = network_of([car("one", 10.0, 1000.0), car("two", 10.0, 1000.0)])
    result = run(network, [("A", "B", "c", "car", 2000.0)], {**TENTH, "car_ln_path_size": 0.0})
    assert logsum_of(result, "car") == pytest.approx(1.15 - 0.5 * math.log(2.0), rel=1e-9)


# The path-size term in a mode's cost. Three bike routes of 6 km (those of test_logit.py): two share their first 2 km
# (path size 5/6 each), the third shares nothing (1). With b = -1 the logsum is
# -nest_scale ln sum exp(-c / nest_scale + ln PS) = c - nest_scale ln(5/6 + 5/6 + 1) = 2.4 - 0.5 ln(8/3), at 24 min
# and 0.1 per minute.
def test_a_modes_cost_holds_the_path_size_term():
    network = network_of(
        [bike("ad1", 4000.0, up="M"), bike("ad2", 4000.0, up="M"), bike("am", 2000.0, down="M"), bike("direct", 6000.0)],
        points={"A": 0.0, "M": 2000.0, "B": 6000.0},
    )
    result = run(network, [("A", "B", "c", "bike", 10.0)], {**TENTH, "bike_ln_path_size": -1.0})
    assert logsum_of(result, "bike") == pytest.approx(2.4 - 0.5 * math.log(8.0 / 3.0), rel=1e-12)


# One route per mode (`max_routes` 1): the logsum of each mode that has one is its least cost (walking, on its shortest
# path, has none), and its ASC is apart. Car: links of 10 and 12 min (0.1 per minute): 1.0. Bike: 3 and 3.5 km, 12 and 14 min: 1.2. Walk: 3 km,
# 37.5 min at 4.8 km/h, 0.165 per minute: 6.1875, and an ASC of 0.5. Transit: stops on A and B; line L every 10 min
# in 6 min (a wait of 5 min), line K every 20 min in 5 min (a wait of 10 min), 0.1 per minute riding and waiting:
# L costs 0.5 + 0.6 = 1.1, K 1.0 + 0.5 = 1.5, and an ASC of 0.25.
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
    coefficients = {**TENTH, "walk_min": 0.165, "transit_in_vehicle_min": 0.1, "transit_first_wait_min": 0.1, "asc_walk": 0.5, "asc_transit": 0.25}
    return network, transit, coefficients


def test_with_one_route_a_modes_logsum_is_its_least_cost():
    network, transit, coefficients = four_modes()
    result = run(network, [("A", "B", "c", "car;bike;walk;transit", 100.0)], coefficients, transit, max_routes=1)
    logsums = result.modes.set_index("mode")["logsum"].dropna().to_dict()
    assert logsums == pytest.approx({"car": 1.0, "bike": 1.2, "transit": 1.1}, rel=1e-12)


def test_the_modes_table_gives_each_modes_least_cost():
    # Walking's 6.1875 among them: the value its choice took, as it has no logsum.
    network, transit, coefficients = four_modes()
    result = run(network, [("A", "B", "c", "car;bike;walk;transit", 100.0)], coefficients, transit, max_routes=1)
    assert result.modes.set_index("mode")["cost"].to_dict() == pytest.approx({"car": 1.0, "bike": 1.2, "walk": 37.5 * 0.165, "transit": 1.1}, rel=1e-12)


def test_the_modes_table_gives_each_modes_asc_apart():
    network, transit, coefficients = four_modes()
    result = run(network, [("A", "B", "c", "car;bike;walk;transit", 100.0)], coefficients, transit, max_routes=1)
    assert result.modes.set_index("mode")["asc"].to_dict() == {"car": 0.0, "bike": 0.0, "walk": 0.5, "transit": 0.25}


# The ASC enters the choice of mode beside the logsum: U_m = -ASC_m - L_m + e_m. Car and bike
# of one route each, without congestion: car 1.0 with an ASC of 0.5, bike 1.2 with none, so the car's share is
# exp(-1.5) / (exp(-1.5) + exp(-1.2)).
def test_the_asc_enters_the_choice_of_mode_beside_the_logsum():
    network = network_of([car("car", 10.0), bike("bike", 3000.0)])
    result = run(network, [("A", "B", "c", "car;bike", 100.0)], {**TENTH, "asc_car": 0.5})
    assert share_of(result, "car") == pytest.approx(math.exp(-1.5) / (math.exp(-1.5) + math.exp(-1.2)), rel=1e-12)


# Each class adds its own ASCs. Car 1.0 and bike 1.2 for both classes; class one has an ASC of 0.5 by car, class two
# -0.3 by car and 0.1 by bike: the car's shares are 1 / (1 + exp(1.5 - 1.2)) and 1 / (1 + exp(0.7 - 1.3)).
def test_each_class_adds_its_own_ascs_in_the_choice_of_mode():
    network = network_of([car("car", 10.0), bike("bike", 3000.0)])
    classes = omn.Classes({"one": {"coefficients": {**TENTH, "asc_car": 0.5}}, "two": {"coefficients": {**TENTH, "asc_car": -0.3, "asc_bike": 0.1}}})
    rows = [("A", "B", "one", "car;bike", 100.0), ("A", "B", "two", "car;bike", 100.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        demand = omn.Demand.from_table(pd.DataFrame(rows, columns=DEMAND_COLUMNS), network)
        modes = omn.run(network, demand, classes).modes
    shares = modes[modes["mode"] == "car"].set_index("class_id")["share"].to_dict()
    expected = {"one": 1.0 / (1.0 + math.exp(0.3)), "two": 1.0 / (1.0 + math.exp(-0.6))}
    assert shares == pytest.approx(expected, rel=1e-12)


def test_the_cost_of_transit_is_the_logsum_of_its_routes_when_strategies_assign_it():
    # Under optimal strategies both lines are worth boarding (a combined wait of 1 / (1/10 + 1/20) / 2 = 10/3 min):
    # their expected cost differs from the logsum of the two routes, which is the mode's logsum (the ASC apart).
    network, transit, coefficients = four_modes()
    result = run(network, [("A", "B", "c", "transit", 100.0)], coefficients, transit)
    logsum = -0.5 * math.log(math.exp(-1.1 / 0.5) + math.exp(-1.5 / 0.5))
    assert logsum_of(result, "transit") == pytest.approx(logsum, rel=1e-12)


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


def three_zones():
    """Zones A, B and C on nodes A, B (3 km east of A) and C (2 km west of A): car links of 10 min each way between A
    and B and of 15 min between A and C; bike links of 3 km (12 min at 15 km/h) between A and B and of 2 km (8 min)
    between A and C."""
    nodes = pd.DataFrame({"node_id": ["A", "B", "C"], "x_m": [0.0, 3000.0, -2000.0], "y_m": 0.0})
    links = [car("ab", 10.0), car("ba", 10.0, up="B", down="A"), car("ac", 15.0, up="A", down="C"), car("ca", 15.0, up="C", down="A")]
    links += [bike("bab", 3000.0), bike("bba", 3000.0, "B", "A"), bike("bac", 2000.0, "A", "C"), bike("bca", 2000.0, "C", "A")]
    return omn.Network.from_tables(nodes, pd.DataFrame(links), pd.DataFrame({"zone_id": ["A", "B", "C"], "node_id": ["A", "B", "C"]}))


#: 100 trips inside zone A and 50 from A to B, by car or bike.
INSIDE_AND_BETWEEN = [("A", "A", "c", "car;bike", 100.0), ("A", "B", "c", "car;bike", 50.0)]


# With `intrazonal_trips = "chosen"` a trip inside zone A is chosen at `intrazonal_factor` (0.5) times each mode's
# cost to the zone nearest by that mode: the car's nearest is B (10 min, cost 1.0), the bike's C (8 min, 0.8). So the
# car costs 0.5 and the bike 0.4: P_car = exp(-0.5) / (exp(-0.5) + exp(-0.4)).
def test_a_trip_inside_one_zone_takes_the_logit_shares_at_each_modes_nearest_zone():
    result = run(three_zones(), [("A", "A", "c", "car;bike", 100.0)], intrazonal_trips="chosen", skim_pairs="demand_and_inside")
    assert share_of(result, "car", "A", "A") == pytest.approx(math.exp(-0.5) / (math.exp(-0.5) + math.exp(-0.4)), rel=1e-12)


@pytest.mark.parametrize("skim_pairs", ["demand_and_inside", "all"])
def test_with_the_trips_inside_one_zone_chosen_every_trip_of_the_demand_is_in_the_shares(skim_pairs):
    result = run(three_zones(), INSIDE_AND_BETWEEN, intrazonal_trips="chosen", skim_pairs=skim_pairs)
    assert result.modes["trips_per_h"].sum() == pytest.approx(150.0, rel=1e-12)


def test_with_the_trips_inside_one_zone_chosen_the_record_counts_them_among_the_trips_of_the_run():
    assert run(three_zones(), INSIDE_AND_BETWEEN, intrazonal_trips="chosen", skim_pairs="demand_and_inside").record["found"]["trips_per_h"] == pytest.approx(150.0, rel=1e-12)


def test_with_the_trips_inside_one_zone_chosen_the_skims_hold_each_modes_zone_to_itself():
    skims = run(three_zones(), INSIDE_AND_BETWEEN, intrazonal_trips="chosen", skim_pairs="demand_and_inside").skims
    assert sorted(skims.loc[skims["origin"] == skims["destination"], ["origin", "mode"]].itertuples(index=False, name=None)) == [("A", "bike"), ("A", "car")]


def test_no_link_carries_a_trip_inside_one_zone():
    # Each trip from A to B takes one link (by car or by bike): the links carry the 50 of them and nothing more.
    result = run(three_zones(), INSIDE_AND_BETWEEN, intrazonal_trips="chosen", skim_pairs="demand_and_inside")
    assert result.links["flow"].sum() == pytest.approx(50.0, rel=1e-12)


# Under congestion a trip inside zone A takes the car's cost to its nearest zone at the final times. Car against bike
# from A to B as above (one car link of 10 min and 1 000 veh/h), and 100 trips inside A: they load no link, so the
# A to B fixed point is unchanged, the car link then takes t(2 000 s) min (11.618), and the car's logsum of A to
# itself is 0.5 x 0.1 x t(2 000 s) = 0.58090, not the 0.5 of free flow. (Successive averages near it as one over the
# mode iterations: the run is within 7.2e-5 of it after 100, 2.9e-5 after 200 and 8.6e-6 after 500, relatively.)
def test_under_congestion_a_trip_inside_one_zone_takes_the_cars_cost_at_the_final_times():
    network = network_of([car("car", 10.0, 1000.0), bike("bike", 3000.0)])
    rows = [("A", "B", "c", "car;bike", 2000.0), ("A", "A", "c", "car;bike", 100.0)]
    modes = run(network, rows, intrazonal_trips="chosen", skim_pairs="demand_and_inside", mode_iterations=200, mode_gap=0.0).modes
    inside = modes[(modes["origin"] == "A") & (modes["destination"] == "A") & (modes["mode"] == "car")]
    assert float(inside["logsum"].iloc[0]) == pytest.approx(0.5 * 0.1 * bpr(10.0, 2000.0 * fixed_point(), 1000.0), rel=1e-4)


def test_by_default_the_shares_hold_only_the_trips_between_two_zones():
    assert run(three_zones(), INSIDE_AND_BETWEEN).modes["trips_per_h"].sum() == pytest.approx(50.0, rel=1e-12)


# Whether the trips inside one zone enter the choice of mode is `intrazonal_trips` alone; `skim_pairs` says only which
# pairs the skims hold. 100 trips inside A and 50 from A to B, as above.
def test_left_out_the_trips_inside_one_zone_stay_out_of_the_shares_whatever_the_pairs_of_the_skims():
    assert run(three_zones(), INSIDE_AND_BETWEEN, skim_pairs="all").modes["trips_per_h"].sum() == pytest.approx(50.0, rel=1e-12)


def test_chosen_the_trips_inside_one_zone_enter_the_shares_whatever_the_pairs_of_the_skims():
    assert run(three_zones(), INSIDE_AND_BETWEEN, intrazonal_trips="chosen").modes["trips_per_h"].sum() == pytest.approx(150.0, rel=1e-12)


def test_intrazonal_trips_is_left_out_or_chosen():
    with pytest.raises(ValueError, match="intrazonal_trips"):
        run(three_zones(), INSIDE_AND_BETWEEN, intrazonal_trips="assigned")


def test_the_record_holds_intrazonal_trips():
    assert run(three_zones(), INSIDE_AND_BETWEEN, intrazonal_trips="chosen").record["settings"]["intrazonal_trips"] == "chosen"


def test_with_the_trips_inside_one_zone_chosen_every_modes_record_holds_the_factor_they_are_priced_at():
    # The skims of the pairs with demand alone hold no zone to itself, but the choice reads the factor, 1 here.
    settings = run(three_zones(), INSIDE_AND_BETWEEN, intrazonal_trips="chosen", intrazonal_factor=1.0).record["settings"]
    assert [settings[mode].get("intrazonal_factor") for mode in ("car", "bike", "walk", "transit")] == [1.0, 1.0, 1.0, 1.0]


def test_skims_of_each_zone_to_itself_asked_with_its_trips_left_out_are_warned_of():
    # With the trips inside one zone left out no mode has any: the skims hold the pairs with demand alone.
    result = run(three_zones(), INSIDE_AND_BETWEEN, skim_pairs="demand_and_inside")
    assert result.record["warnings"]["settings_ignored"] == 1


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_row_that_no_mode_joins_is_counted_and_not_assigned():
    # The links run from A to B only: from B to A neither car nor bike has a route.
    network = network_of([car("car", 10.0), bike("bike", 3000.0)])
    result = run(network, [("B", "A", "c", "car;bike", 40.0), ("A", "B", "c", "car;bike", 60.0)])
    assert result.record["found"]["trips_without_route_per_h"] == 40.0


def test_a_modes_share_in_the_record_is_of_the_trips_assigned():
    # 40 of the 100 trips per hour have no route; the 60 others share car and bike by the plain logit.
    network = network_of([car("car", 10.0), bike("bike", 3000.0)])
    result = run(network, [("B", "A", "c", "car;bike", 40.0), ("A", "B", "c", "car;bike", 60.0)])
    assert result.record["found"]["modes"]["car"]["share"] == pytest.approx(1.0 / (1.0 + math.exp(-0.2)), rel=1e-12)


def test_a_mode_loop_that_reaches_its_gap_is_not_counted_as_stopped_above_it():
    assert "mode_gap_not_reached" not in car_or_bike().record["warnings"]


def test_a_car_equilibrium_stopped_above_its_gap_is_counted_apart_from_the_mode_loop():
    # One iteration of the cars (their relative gap 22 / 34); the cars alone, so the mode gap is 0 and reached.
    warned = one_iteration_of_cars().record["warnings"]
    assert (warned.get("gap_not_reached"), "mode_gap_not_reached" in warned) == (1, False)


def test_a_rows_mode_without_a_route_is_counted_under_modes_without_route():
    # From B to A neither car nor bike has a route: one row, two of its modes.
    network = network_of([car("car", 10.0), bike("bike", 3000.0)])
    result = run(network, [("B", "A", "c", "car;bike", 40.0), ("A", "B", "c", "car;bike", 60.0)])
    assert result.record["warnings"]["modes_without_route"] == 2


def test_the_record_of_a_run_names_the_cars_gap_car_gap_beside_the_mode_gap():
    found = car_or_bike(routes={"car": "shortest"}, mode_iterations=1).record["found"]
    assert ("car_gap" in found, "gap" in found) == (True, False)


# `mode_seconds` limits the mode loop; `max_seconds` each car equilibrium. At 0 s a loop stops after its first
# iteration, unless its gap is reached first.
def test_mode_seconds_stops_the_mode_loop_and_not_the_cars():
    # Car against bike: the first mode gap is far above 0.001; the car's one route has the gap 0 at once.
    found = car_or_bike(mode_seconds=0.0).record["found"]
    assert (found["iterations"], found["stopped_by"], found["modes"]["car"]["stopped_by"]) == (1, "mode_seconds", "gap")


def test_max_seconds_stops_each_car_equilibrium_and_not_the_mode_loop():
    # Two car links of 10 and 12 min, 500 and 1 000 veh/h, by DUE: the first loading puts all the cars (about 1 100)
    # on the link of 10 min, which then takes far more than 12 min, so the first relative gap is far above 0.0001; the
    # mode loop runs its two iterations.
    network = network_of([car("ten", 10.0, 500.0), car("twelve", 12.0, 1000.0), bike("bike", 3000.0)])
    found = run(network, [("A", "B", "c", "car;bike", 2000.0)], routes={"car": "shortest"}, max_seconds=0.0, mode_iterations=2, mode_gap=0.0).record["found"]
    assert (found["stopped_by"], found["modes"]["car"]["stopped_by"]) == ("mode_iterations", "max_seconds")


def test_the_record_holds_mode_seconds_apart_from_the_cars_max_seconds():
    settings = car_or_bike(mode_seconds=60.0, max_seconds=30.0).record["settings"]
    assert (settings["mode_seconds"], settings["car"]["max_seconds"], "max_seconds" in settings) == (60.0, 30.0, False)


@pytest.mark.parametrize("seconds", [-1.0, float("nan"), "60", None])
def test_mode_seconds_is_a_number_zero_or_more(seconds):
    with pytest.raises(ValueError, match="mode_seconds"):
        car_or_bike(mode_seconds=seconds)


def test_a_class_driving_on_tolled_links_without_car_toll_eur_is_counted_once_in_a_run():
    # Three mode iterations assign the cars three times; the class is counted once.
    network = network_of([car("car", 10.0, 1000.0) | {"toll_eur": 2.0}, bike("bike", 3000.0)])
    result = run(network, [("A", "B", "c", "car;bike", 2000.0)], {**TENTH, "cost_per_eur": 0.6}, mode_iterations=3, mode_gap=0.0)
    assert result.record["warnings"]["tolls_not_priced"] == 1


# The choice of mode prices `max_routes` of a bike's set of `route_set_size` routes: links of 3 and 3.5 km, 12 and
# 14 min, 1.2 and 1.4 at 0.1 per minute; a set of both, one of them priced: the bike's logsum is 1.2.
def test_the_choice_of_mode_prices_max_routes_of_a_bikes_set_of_route_set_size():
    network = network_of([car("car", 10.0), bike("direct", 3000.0), bike("am", 1000.0, down="M"), bike("mb", 2500.0, up="M")], points={"A": 0.0, "M": 1000.0, "B": 3000.0})
    result = run(network, [("A", "B", "c", "car;bike", 100.0)], route_set_size=2, max_routes=1)
    assert logsum_of(result, "bike") == pytest.approx(1.2, rel=1e-12)


def test_a_mode_no_line_serves_is_left_out_of_the_choice_and_counted():
    network = network_of([car("car", 10.0), bike("bike", 3000.0)])
    result = run(network, [("A", "B", "c", "car;bike;transit", 100.0)])
    assert set(result.modes["mode"]) == {"car", "bike"}
    assert result.record["warnings"]["modes_removed"] == 1


def test_the_record_holds_the_cars_relative_gap_and_the_mode_gap():
    # One car route: the equilibrium is exact at once (a relative gap of 0); one mode iteration: the gap above.
    found = car_or_bike(routes={"car": "shortest"}, mode_iterations=1).record["found"]
    assert (found["car_gap"], found["mode_gap"]) == (0.0, pytest.approx(2.0 * abs(S0 - car_share_at(S0)), rel=1e-9))


def test_each_mode_iteration_carries_the_cars_last_gap():
    # Two car links side by side, 10 min and 1 000 veh/h each: Frank and Wolfe's second iteration splits the cars
    # evenly to the precision of its line search, so every car equilibrium ends with a gap below 1e-9.
    network = network_of([car("one", 10.0, 1000.0), car("two", 10.0, 1000.0), bike("bike", 3000.0)])
    loop = run(network, [("A", "B", "c", "car;bike", 2000.0)], routes={"car": "shortest"}, mode_iterations=3, mode_gap=0.0).iterations
    assert (loop[loop["loop"] == "modes"]["car_gap"] < 1e-9).all()


def test_the_summary_shows_the_cars_gap_and_the_mode_gap():
    result = car_or_bike(routes={"car": "shortest"}, mode_iterations=1)
    shown = result.summary().set_index("quantity")["value"]
    assert (shown["gap of cars"], shown["mode gap"]) == (0.0, pytest.approx(2.0 * abs(S0 - car_share_at(S0)), rel=1e-9))


def car_method_recorded(equivalents):
    """The method that `run`'s record names for cars on shortest routes under congestion, `method` asked
    `frank_wolfe`, with one class of 100 car trips per hour for each car equivalent of `equivalents`."""
    network = network_of([car("car", 10.0, 1000.0)])
    classes = omn.Classes({f"c{n}": {"car_equivalent": one, "coefficients": TENTH} for n, one in enumerate(equivalents)})
    rows = [("A", "B", f"c{n}", "car", 100.0) for n in range(len(equivalents))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        demand = omn.Demand.from_table(pd.DataFrame(rows, columns=DEMAND_COLUMNS), network)
        result = omn.run(network, demand, classes, routes={"car": "shortest"}, method="frank_wolfe")
    return result.record["settings"]["car"]["method"]


def test_the_runs_record_names_successive_averages_for_classes_of_different_car_equivalents():
    # Classes that count as 1 and as 2 cars: the car equilibrium is made by successive averages, whatever `method`
    # asks (the specification's rule).
    assert car_method_recorded([1.0, 2.0]) == "msa"


def test_the_runs_record_names_the_method_asked_for_one_class():
    assert car_method_recorded([1.0]) == "frank_wolfe"


def test_the_modes_table_has_its_columns():
    assert list(car_or_bike().modes.columns) == MODES_COLUMNS


def test_routes_for_a_run_is_a_dict_per_mode():
    with pytest.raises(ValueError, match="routes"):
        car_or_bike(routes="logit")


def test_a_run_is_the_same_at_one_and_at_eight_threads():
    def tables(threads):
        dotnet = omn.case("dotnet")  # a case of its own for each run: a network keeps the route sets it made
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", omn.TableWarning)
            result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit, mode_iterations=3, threads=threads)
        tables = {name: getattr(result, name) for name in ("links", "link_classes", "skims", "routes", "lines", "modes")}
        return tables | {"iterations": result.iterations.drop(columns="seconds")}

    one, eight = tables(1), tables(8)
    for name in one:
        pd.testing.assert_frame_equal(one[name], eight[name], check_exact=True)


def test_before_its_first_assignment_a_car_at_due_is_priced_by_its_shortest_route_at_free_flow():
    # Car links of 10 and 12 min (1 000 veh/h each) and a walk of 10.5 min, 2 000 trips that may drive or walk, one
    # iteration of the mode loop: its trips by car are those the first prices give, those of the shortest route at
    # free flow, 10 min against the walk's 10.5 (coefficient 1 a minute): 2 000 / (1 + exp(-0.5)).
    links = [car("ten", 10.0, 1000.0), car("twelve", 12.0, 1000.0)]
    links[0]["modes"] = "car;walk"
    links[0]["walk_time_min"] = 60.0
    links.append({**car("path", 10.0), "modes": "walk", "car_time_min": np.nan, "walk_time_min": 10.5})
    result = run(network_of(links), [("A", "B", "c", "car;walk", 2000.0)], {"car_drive_min": 1.0, "walk_min": 1.0}, routes={"car": "shortest"}, mode_iterations=1)
    assert result.modes.set_index("mode").loc["car", "trips_per_h"] == pytest.approx(2000.0 / (1.0 + math.exp(-0.5)), rel=1e-12)


def test_a_run_by_default_assigns_cars_at_the_link_based_sue():
    network = network_of([car("ten", 10.0, 1000.0), car("twelve", 12.0, 1000.0)])
    settings = run(network, [("A", "B", "c", "car", 2000.0)]).record["settings"]["car"]
    assert (settings["routes"], settings["route_set"]) == ("logit", "grown")


def test_a_run_by_default_starts_the_cars_route_sets_from_3_routes():
    """The user's value of `seed_routes` from version 0.3.0 (PARAMETERS.md): 3."""
    network = network_of([car("ten", 10.0, 1000.0), car("twelve", 12.0, 1000.0)])
    assert run(network, [("A", "B", "c", "car", 2000.0)]).record["settings"]["car"]["seed_routes"] == 3


def test_a_run_by_default_holds_the_cars_route_sets_to_6_routes():
    """The user's value of `cap_routes` from version 0.3.0 (PARAMETERS.md): 6."""
    network = network_of([car("ten", 10.0, 1000.0), car("twelve", 12.0, 1000.0)])
    assert run(network, [("A", "B", "c", "car", 2000.0)]).record["settings"]["car"]["cap_routes"] == 6


def test_a_run_by_default_stops_its_mode_loop_at_a_mode_gap_of_0_001():
    """The user's value of `mode_gap` from version 0.3.0 (PARAMETERS.md): 0.001."""
    network = network_of([car("ten", 10.0, 1000.0), bike("bike", 3000.0)])
    assert run(network, [("A", "B", "c", "car;bike", 2000.0)]).record["settings"]["mode_gap"] == 0.001


# Two equal car routes under the DUE: a mode by shortest routes has no logsum, and
# the choice of mode takes its least cost. Two car links side by side, 10 min and 1 000 veh/h each, and a bike link of
# 3 km (12 min, cost 1.2); 2 000 trips/h by car or bike, 0.1 per minute. At the DUE the car trips 2 000 s split evenly,
# 1 000 s on each link, so both routes cost c(s) = 0.1 * t(1 000 s) and the car's value in the choice is c(s), not
# the logsum of the two routes, c(s) - nest_scale ln 2. The fixed point:
#     s = 1 / (1 + exp(c(s) - 1.2)),     t(x) = 10 * (1 + 0.15 * (x / 1 000)^4),
# found by bisection. (With the logsum the car's share would be about 0.08 higher.) The loop runs 100 mode iterations,
# as test 7's comes within 0.0001 of its fixed point.
def two_equal_car_routes_or_bike():
    network = network_of([car("one", 10.0, 1000.0), car("two", 10.0, 1000.0), bike("bike", 3000.0)])
    return run(network, [("A", "B", "c", "car;bike", 2000.0)], {**TENTH, "car_ln_path_size": 0.0}, routes={"car": "shortest"}, gap=1e-10, max_iterations=10000, mode_iterations=100, mode_gap=0.0)


def equal_routes_fixed_point():
    def share_at(s):
        return 1.0 / (1.0 + math.exp(0.1 * bpr(10.0, 1000.0 * s, 1000.0) - 1.2))

    low, high = 0.0, 1.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if middle < share_at(middle) else (low, middle)
    return 0.5 * (low + high)


@pytest.fixture(scope="module")
def equal_routes_by_due():
    return two_equal_car_routes_or_bike()


def test_under_the_due_the_car_of_two_equal_routes_takes_their_cost_in_the_choice_not_a_logsum(equal_routes_by_due):
    by_hand = 0.1 * bpr(10.0, 1000.0 * equal_routes_fixed_point(), 1000.0)
    assert equal_routes_by_due.modes.set_index("mode").loc["car", "cost"] == pytest.approx(by_hand, rel=1e-5)


def test_under_the_due_two_equal_car_routes_share_the_modes_at_the_fixed_point_of_their_cost(equal_routes_by_due):
    assert share_of(equal_routes_by_due, "car") == pytest.approx(equal_routes_fixed_point(), abs=1e-4)


def test_under_the_due_the_modes_table_holds_no_logsum_for_the_car(equal_routes_by_due):
    assert math.isnan(equal_routes_by_due.modes.set_index("mode").loc["car", "logsum"])


# The `modes` table's least cost is the skims' `cost`, row by row, at the final times. Two car links of 10 and 12 min
# (1 000 veh/h each) and a bike link; 2 500 trips/h by car or bike congest the car links, so that the car's final
# cost lies well above its free-flow cost of 1.0.
@pytest.mark.parametrize("routes", ["shortest", "logit"])
def test_after_a_congested_run_the_modes_tables_cost_is_the_skims_cost_row_by_row(routes):
    network = network_of([car("ten", 10.0, 1000.0), car("twelve", 12.0, 1000.0), bike("bike", 3000.0)])
    result = run(network, [("A", "B", "c", "car;bike", 2500.0)], routes={"car": routes})
    keys = ["origin", "destination", "class_id", "mode"]
    joined = result.modes.merge(result.skims[[*keys, "cost"]], on=keys, how="left", suffixes=("", "_skim"))
    assert joined["cost"].tolist() == joined["cost_skim"].tolist()


# Bikes by `shortest` take their cheapest route: no logsum, and the choice of mode takes its cost. Bike routes of 3 km
# (12 min, cost 1.2) and 3.5 km by M (14 min, 1.4), a car route of 8 min (0.8), no congestion: the car's share is
# exp(-0.8) / (exp(-0.8) + exp(-1.2)), not that against the logsum of the two bike routes (the nested logit above).
def bikes_by_shortest():
    network = network_of(
        [car("car", 8.0), bike("direct", 3000.0), bike("am", 1000.0, down="M"), bike("mb", 2500.0, up="M")],
        points={"A": 0.0, "M": 1000.0, "B": 3000.0},
    )
    return run(network, [("A", "B", "c", "car;bike", 100.0)], routes={"bike": "shortest"})


def test_bikes_by_shortest_routes_have_no_logsum():
    assert math.isnan(logsum_of(bikes_by_shortest(), "bike"))


def test_bikes_by_shortest_routes_enter_the_choice_of_mode_by_their_least_cost():
    expected = math.exp(-0.8) / (math.exp(-0.8) + math.exp(-1.2))
    assert share_of(bikes_by_shortest(), "car") == pytest.approx(expected, rel=1e-12)
