"""Several classes of travellers through every model: tolls valued differently, barred links, car equivalents, a
bike attribute, and the edges of the classes' rules. Every expected value is a hand derivation in the comments, a
root found in the test by bisection, a closed form, or a property that theory gives; none is copied from a run.
"""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn

DEMAND_COLUMNS = ["origin", "destination", "class_id", "modes", "trips_per_h"]


def network_of(links, nodes=("A", "B"), zones=None):
    """A network of `links` (a dict of columns) on `nodes`, 1 km apart on a line, with a zone on each node (or on
    the nodes `zones` only)."""
    nodes = list(nodes)
    table = pd.DataFrame({"node_id": nodes, "x_m": np.arange(len(nodes)) * 1000.0, "y_m": 0.0})
    zones = nodes if zones is None else list(zones)
    return omn.Network.from_tables(table, pd.DataFrame(links), pd.DataFrame({"zone_id": zones, "node_id": zones}))


def parallel(minutes, capacity=1000.0, **columns):
    """Car links `one`, `two`, `three` from A to B, of the given free-flow minutes and capacity (veh/h)."""
    names = ["one", "two", "three"][: len(minutes)]
    links = {"link_id": names, "upstream": "A", "downstream": "B", "modes": "car", "car_time_min": list(minutes)}
    return network_of({**links, "capacity_veh_h": capacity, **columns})


def run(network, rows, classes, mode="car", **settings):
    """`omn.assign` of the demand `rows` (origin, destination, class, modes, trips per hour), warnings quiet."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        demand = omn.Demand.from_table(pd.DataFrame(rows, columns=DEMAND_COLUMNS), network)
        named = {"routes": "shortest", "route_set": "fixed"} if mode == "car" else {}  # cars: DUE, or the route-based SUE
        return omn.assign(network, demand, classes, mode=mode, **{**named, **settings})


def class_flows(result):
    """The flow of each (link, class), veh/h."""
    return result.link_classes.set_index(["link_id", "class_id"])["flow"].to_dict()


def bpr(free_flow, flow, capacity=1000.0):
    """The delay function with alpha 0.15 and beta 4, minutes."""
    return free_flow * (1 + 0.15 * (flow / capacity) ** 4)


def bisect(function, low, high):
    """The root of a rising function between `low` and `high`."""
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if function(middle) > 0 else (middle, high)
    return 0.5 * (low + high)


def route_sets(result):
    """Each class's routes, as the sorted list of their links (ids joined by `;`)."""
    return {c: sorted(part["links"]) for c, part in result.routes.groupby("class_id")}


# 1. Two classes that value a toll differently; the toll enters their costs through the link attribute
# `car.toll_eur`, a `<mode>.<column>` coefficient (not through `money_eur`).
#
# Two parallel links from A to B, both 10 min free-flow, capacity 1 000 veh/h, alpha 0.15, beta 4; link two has
# `toll_eur` 2. Class a pays 1 per minute and 1 per euro of that column, so the toll is 2 of its minutes; class b
# pays 5 per euro, so the toll is 10 of its minutes. 1 000 veh/h each.
#
# The equilibrium. Let x1 be the flow on link one, t1 = t(x1), t2 = t(2 000 - x1). Suppose t1 - t2 = 2: class a is
# indifferent and may use both links, class b pays t1 on link one against t2 + 10 = t1 + 8 on link two, so all of
# b is on link one. Then x1 is the root of t(x1) - t(2 000 - x1) = 2: 1 162.4 veh/h, of which 1 000 are b's and
# 162.4 are a's, both above zero, so the supposition holds. The link flows of an equilibrium are unique (every
# class counts as one car: the objective, the integrals of t plus the tolls paid, is strictly convex in them) and
# b's choice is strict, so the class flows are unique too.
#
# The boundary: class b must leave link two completely. By Frank and Wolfe's method (the default, every class
# counting as one car) it does so exactly at the second step. First loading at free flow: link one costs 10 for
# both classes, link two 12 for a and 20 for b: all 2 000 on link one; then t1 = 34, t2 = 10, and the auxiliary
# flows put both classes on link two. The line search moves the same share s1 of each class to link two and stops
# where the slope 1 000 (t2 + 2 - t1) + 1 000 (t2 + 10 - t1) is zero: t1 - t2 = 6, x1 = 1 423.9, s1 = 0.288. Now a
# goes to link two (t2 + 2 < t1) and b to link one (t1 < t2 + 10): the auxiliary flows put 1 000 on each link, where
# t1 = t2. The slope at the full step is 2 (a's move, 1 000 (1 - s1)) - 10 (b's move, 1 000 s1) = 2 000 - 12 000 s1,
# below zero as s1 > 1/6: the step is 1, b is all on link one, and with t1 - t2 between 0 and 6 from then on it
# never returns. The run then solves a's split as for one class.
TOLLED_CLASSES = omn.Classes(
    {
        "a": {"coefficients": {"car_drive_min": 1.0, "car.toll_eur": 1.0}},
        "b": {"coefficients": {"car_drive_min": 1.0, "car.toll_eur": 5.0}},
    }
)


def tolled(**settings):
    network = parallel([10.0, 10.0], toll_eur=[0.0, 2.0])
    return run(network, [("A", "B", "a", "car", 1000.0), ("A", "B", "b", "car", 1000.0)], TOLLED_CLASSES, **settings)


def tolled_root():
    return bisect(lambda x: bpr(10.0, x) - bpr(10.0, 2000.0 - x) - 2.0, 0.0, 2000.0)


def test_toll_b_is_all_on_the_free_link_and_a_on_both():
    x1 = tolled_root()
    expected = {("one", "a"): x1 - 1000.0, ("two", "a"): 2000.0 - x1, ("one", "b"): 1000.0, ("two", "b"): 0.0}
    assert class_flows(tolled(gap=1e-12)) == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_toll_the_free_link_takes_two_minutes_more_than_the_tolled_one():
    x1 = tolled_root()
    times = tolled(gap=1e-12).links["time_min"].tolist()
    assert times == pytest.approx([bpr(10.0, x1), bpr(10.0, 2000.0 - x1)], rel=1e-9)


def test_toll_every_classs_used_links_are_on_its_shortest_routes():
    """Wardrop's condition per class, from the result's tables: a class's cost of a link is its time plus the
    class's coefficient times 2 euros on link two; a link the class uses (above 1e-6 veh/h) costs at most 1e-6 min
    more than the class's cheapest link."""
    result = tolled(gap=1e-12)
    time = result.links.set_index("link_id")["time_min"]
    flows = class_flows(result)
    excess = {}
    for class_id, per_euro in (("a", 1.0), ("b", 5.0)):
        cost = {"one": time["one"], "two": time["two"] + per_euro * 2.0}
        used = [link for link in cost if flows[(link, class_id)] > 1e-6]
        excess[class_id] = max(cost[link] - min(cost.values()) for link in used)
    assert excess == pytest.approx({"a": 0.0, "b": 0.0}, abs=1e-6)


def test_toll_each_classs_link_cost_is_its_time_plus_its_toll():
    # At the final times: a pays t1 and t2 + 2, b pays t1 and t2 + 10.
    result = tolled(gap=1e-12)
    t1, t2 = result.links.set_index("link_id")["time_min"]
    costs = result.link_classes.set_index(["link_id", "class_id"])["cost"].to_dict()
    expected = {("one", "a"): t1, ("two", "a"): t2 + 2.0, ("one", "b"): t1, ("two", "b"): t2 + 10.0}
    assert costs == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("iterations", [10, 1000])
def test_toll_by_successive_averages_b_leaves_the_tolled_link_as_one_over_the_iterations(iterations):
    """Successive averages (step 1 / (n + 1), no step at the last of N iterations). n = 1: both classes go to link
    two, step 1/2: b has 500 there, x1 = 1 000. From n = 2 on b's auxiliary flow is on link one. x1 rises only from
    below the root 1 162.4 (where a's auxiliary flow is on link one too): at n = 2 a third of the way from 1 000 to
    2 000, to 1 333; later by at most a quarter of the way, to at most 1 162.4 + 837.6 / 4 = 1 372. There t1 - t2 is
    at most 5.1 min, under b's 10, so b's auxiliary flow stays on link one, and b's flow on link two is
    1 000 * 1/2 * 2/3 * ... * (N - 1)/N = 1 000 / N."""
    result = tolled(method="msa", gap=0.0, max_iterations=iterations)
    assert class_flows(result)[("two", "b")] == pytest.approx(1000.0 / iterations, rel=1e-9)


# 2. A link barred to a class. Three parallel links from A to B, capacity 1 000 veh/h each: `fast` 5 min, `mid`
# 8 min and `slow` 10 min; trucks may not use `fast` (the column `no_trucks`). 300 cars and 1 500 trucks per hour.
# For the trucks `fast` is the cheapest link whatever the flows: the cars alone use it, at most 300 veh/h, which make
# it 5 * (1 + 0.15 * 0.3 ** 4) = 5.006 min, below the 8 min `mid` takes even empty.
BARRED_CLASSES = omn.Classes({"car": {}, "truck": {"barred": "no_trucks"}})


def barred(**settings):
    links = {"link_id": ["fast", "mid", "slow"], "upstream": "A", "downstream": "B", "modes": "car"}
    links.update(car_time_min=[5.0, 8.0, 10.0], capacity_veh_h=1000.0, no_trucks=[True, False, False])
    rows = [("A", "B", "car", "car", 300.0), ("A", "B", "truck", "car", 1500.0)]
    return run(network_of(links), rows, BARRED_CLASSES, **settings)


@pytest.mark.parametrize(
    "settings",
    [{"congestion": False}, {"gap": 1e-9}, {"routes": "logit"}, {"routes": "logit", "route_set": "grown"}],
    ids=["all_or_nothing", "user_equilibrium", "stochastic_equilibrium", "stochastic_equilibrium_link_based"],
)
def test_barred_a_link_carries_none_of_the_class_barred_from_it(settings):
    assert class_flows(barred(**settings))[("fast", "truck")] == 0.0


def test_barred_the_link_is_in_no_route_of_the_class_and_in_the_other_classs_set():
    # Under logit routes each class's set is its cheapest routes at its free-flow cost: all three links for cars,
    # `mid` and `slow` only for trucks.
    assert route_sets(barred(routes="logit")) == {"car": ["fast", "mid", "slow"], "truck": ["mid", "slow"]}


def test_barred_a_missing_cell_of_the_barred_column_leaves_the_link_open():
    # `fast` has no value in `no_trucks`: it is not barred, and the trucks take it (5 min against 8 and 10).
    links = {"link_id": ["fast", "mid", "slow"], "upstream": "A", "downstream": "B", "modes": "car"}
    links.update(car_time_min=[5.0, 8.0, 10.0], no_trucks=[None, False, True])
    result = run(network_of(links), [("A", "B", "truck", "car", 100.0)], BARRED_CLASSES, congestion=False)
    assert result.links.set_index("link_id")["flow"].to_dict() == {"fast": 100.0, "mid": 0.0, "slow": 0.0}


# 3. Car equivalents. One link of 10 min and capacity 1 000 veh/h, 500 cars and 500 trucks per hour, a truck
# counting as 2 cars: 1 500 car equivalents, 10 * (1 + 0.15 * 1.5 ** 4) = 17.59375 min, here under logit routes with
# congestion (the stochastic equilibrium), where the route flows of every class, in car equivalents, set the times.
TRUCKS_AS_TWO = omn.Classes({"car": {}, "truck": {"car_equivalent": 2.0}})
CARS_AND_TRUCKS = [("A", "B", "car", "car", 500.0), ("A", "B", "truck", "car", 500.0)]


def test_car_equivalents_set_the_time_of_a_link_under_logit_routes():
    links = {"link_id": ["only"], "upstream": ["A"], "downstream": ["B"], "modes": "car", "car_time_min": 10.0}
    result = run(network_of({**links, "capacity_veh_h": 1000.0}), CARS_AND_TRUCKS, TRUCKS_AS_TWO, routes="logit")
    assert result.links["time_min"].tolist() == pytest.approx([17.59375], rel=1e-12)


def test_car_equivalents_set_the_fixed_point_of_a_stochastic_equilibrium():
    """Two parallel links, 10 and 12 min, capacity 1 000 veh/h each; the 500 cars and 500 trucks above, both
    time-only, nest_scale = 1, so both take link one with the same probability p. Link one carries 1 500 p car
    equivalents and link two 1 500 (1 - p); p solves p = 1 / (1 + exp(t1(1 500 p) - t2(1 500 (1 - p)))), by bisection
    here: 0.6612 (counting vehicles, 1 000 p, would give 0.8002). Successive averages: two tiers, the largest error of a
    class's flow on link one after 10 and after 1 000 iterations, the second smaller and under 1e-8 of the flow
    (measured: 3.3e-4 after 10, 6.0e-11 after 1 000; the bound is this test's)."""
    p = bisect(lambda q: q - 1 / (1 + math.exp(bpr(10.0, 1500.0 * q) - bpr(12.0, 1500.0 * (1 - q)))), 0.0, 1.0)

    def error(iterations):
        settings = {"routes": "logit", "nest_scale": 1.0, "gap": 0.0, "max_iterations": iterations}
        flows = class_flows(run(parallel([10.0, 12.0]), CARS_AND_TRUCKS, TRUCKS_AS_TWO, **settings))
        return max(abs(flows[("one", c)] - 500.0 * p) for c in ("car", "truck")) / (500.0 * p)

    after_10, after_1000 = error(10), error(1000)
    print(f"cars and trucks under logit routes, relative error: {after_10:.2e} after 10, {after_1000:.2e} after 1 000")
    assert after_1000 < after_10 and after_1000 < 1e-8


# 4. A bike attribute. From O to D two bike routes: `main`, one link of 3 000 m of which 2 400 m are stressful (the
# link column `stress_m`), and the calm route by M: `side1`, 2 000 m without stress, and `side2`, 2 500 m with 300 m.
# At the network's bike speed of 15 km/h the main route takes 12 min and the calm one 18 min. A class paying 1 per
# minute and beta per metre of stress (`bike.stress_m`) pays 12 + 2 400 beta for the main route and 18 + 300 beta for
# the calm one: the calm route is the cheaper exactly when beta > 6 / 2 100 = 1 / 350 per metre.
THRESHOLD = 6.0 / 2100.0


def stressed(beta, others=(), **settings):
    links = {"link_id": ["main", "side1", "side2"], "upstream": ["O", "O", "M"], "downstream": ["D", "M", "D"]}
    links.update(modes="bike", length_m=[3000.0, 2000.0, 2500.0], stress_m=[2400.0, 0.0, 300.0])
    classes = omn.Classes({"stressed": {"coefficients": {"bike_ride_min": 1.0, "bike.stress_m": beta}}, "hurried": {}})
    rows = [("O", "D", "stressed", "bike", 100.0), *others]
    return run(network_of(links, nodes=("O", "M", "D"), zones=("O", "D")), rows, classes, mode="bike", **settings)


@pytest.mark.parametrize("factor, on", [(1 - 1e-6, ["main"]), (1 + 1e-6, ["side1", "side2"])], ids=["below", "above"])
def test_bike_stress_moves_the_route_to_the_calm_one_exactly_at_the_threshold(factor, on):
    flows = class_flows(stressed(THRESHOLD * factor, routes="shortest"))
    expected = {(link, "stressed"): (100.0 if link in on else 0.0) for link in ("main", "side1", "side2")}
    assert {key: flows[key] for key in expected} == expected


def test_bike_stress_does_not_move_a_class_without_the_coefficient():
    # The time-only class `hurried` stays on the 12-minute main route at a coefficient of the other class twice the
    # threshold.
    flows = class_flows(stressed(2 * THRESHOLD, [("O", "D", "hurried", "bike", 50.0)], routes="shortest"))
    assert [flows[(link, "hurried")] for link in ("main", "side1", "side2")] == [50.0, 0.0, 0.0]


@pytest.mark.parametrize("beta", [THRESHOLD - 0.0005, THRESHOLD + 0.0005], ids=["below", "above"])
def test_bike_stress_under_logit_routes_gives_the_calm_route_its_binary_logit_share(beta):
    # The two routes share no link (path size 1 each): P(calm) = 1 / (1 + exp((6 - 2 100 beta) / nest_scale)),
    # nest_scale = 0.5; 0.109 below the threshold and 0.891 above it.
    calm = stressed(beta, routes="logit").routes.set_index("links").loc["side1;side2", "probability"]
    assert calm == pytest.approx(1 / (1 + math.exp((6.0 - 2100.0 * beta) / 0.5)), rel=1e-12)


def test_bike_a_missing_attribute_counts_zero():
    # `main` has no value of stress_m: it costs its 12 min alone, against 18 + 300 on the calm route at 1 per metre.
    links = {"link_id": ["main", "side1", "side2"], "upstream": ["O", "O", "M"], "downstream": ["D", "M", "D"]}
    links.update(modes="bike", length_m=[3000.0, 2000.0, 2500.0], stress_m=[np.nan, 0.0, 300.0])
    classes = omn.Classes({"c": {"coefficients": {"bike_ride_min": 1.0, "bike.stress_m": 1.0}}})
    network = network_of(links, nodes=("O", "M", "D"), zones=("O", "D"))
    result = run(network, [("O", "D", "c", "bike", 10.0)], classes, mode="bike", routes="shortest")
    assert result.links.set_index("link_id")["flow"].to_dict() == {"main": 10.0, "side1": 0.0, "side2": 0.0}


# 5. The edges of the classes' rules.

# A class with no trip by the mode: the run goes on and the class carries nothing. Two car links, 10 and 12 min;
# 600 drivers by car, 40 cyclists by bike only (their class pays nothing for car time).
NO_CAR_TRIPS = omn.Classes({"driver": {}, "cyclist": {"coefficients": {"bike_ride_min": 1.0}}})
SETTINGS = [{"congestion": False}, {"gap": 1e-9}, {"routes": "logit"}]
SETTING_IDS = ["all_or_nothing", "user_equilibrium", "stochastic_equilibrium"]


def without_car_trips(**settings):
    network = parallel([10.0, 12.0], modes="car;bike")
    return run(network, [("A", "B", "driver", "car", 600.0), ("A", "B", "cyclist", "bike", 40.0)], NO_CAR_TRIPS, **settings)


@pytest.mark.parametrize("settings", SETTINGS, ids=SETTING_IDS)
def test_a_class_without_trips_by_the_mode_carries_nothing(settings):
    flows = class_flows(without_car_trips(**settings))
    assert [flows[(link, "cyclist")] for link in ("one", "two")] == [0.0, 0.0]


def test_a_class_without_trips_by_the_mode_has_no_route_and_no_skim():
    result = without_car_trips(routes="logit")
    assert ("cyclist" in set(result.routes["class_id"]), "cyclist" in set(result.skims["class_id"])) == (False, False)


# Rows of a class the classes do not hold: left out of the run and counted, one per row.
WITH_A_GHOST = [("A", "B", "driver", "car", 600.0), ("A", "B", "ghost", "car", 250.0), ("A", "B", "ghost", "car;bike", 50.0)]


@pytest.mark.parametrize("settings", SETTINGS, ids=SETTING_IDS)
def test_rows_of_a_class_the_classes_do_not_hold_are_left_out(settings):
    # Each route is one link, so the links' flows add up to the trips assigned: the drivers' 600 alone.
    links = run(parallel([10.0, 12.0]), WITH_A_GHOST, NO_CAR_TRIPS, **settings).links
    assert links["flow"].sum() == pytest.approx(600.0, rel=1e-12)


def test_rows_of_a_class_the_classes_do_not_hold_are_counted_once_each():
    record = run(parallel([10.0, 12.0]), WITH_A_GHOST, NO_CAR_TRIPS, congestion=False).record
    assert record["warnings"]["rows_of_unknown_class"] == 2


# Two classes with the same costs: two parallel links, 10 and 12 min, capacity 1 000 veh/h each; 1 500 veh/h of class
# x and 500 of class y, both time-only.
TWINS = omn.Classes({"x": {}, "y": {}})
TWIN_ROWS = [("A", "B", "x", "car", 1500.0), ("A", "B", "y", "car", 500.0)]


def test_twins_share_one_route_set():
    # A network keeps the route sets it made, one per mode, set size and cost array: equal costs, one set.
    network = parallel([10.0, 12.0])
    run(network, TWIN_ROWS, TWINS, routes="logit", congestion=False)
    assert len(network._route_sets) == 1


def test_twins_under_logit_routes_each_take_their_trips_times_the_binary_logit():
    # No congestion, nest_scale = 0.5: P(one) = 1 / (1 + exp(-(12 - 10) / 0.5)) for both classes.
    p = 1 / (1 + math.exp(-4.0))
    flows = class_flows(run(parallel([10.0, 12.0]), TWIN_ROWS, TWINS, routes="logit", congestion=False))
    expected = {("one", "x"): 1500 * p, ("two", "x"): 1500 * (1 - p), ("one", "y"): 500 * p, ("two", "y"): 500 * (1 - p)}
    assert flows == pytest.approx(expected, rel=1e-12)


def test_twins_at_equilibrium_load_the_links_as_one_class():
    # Together they are 2 000 veh/h of one class: link one carries the root of t1(x) = t2(2 000 - x).
    x1 = bisect(lambda x: bpr(10.0, x) - bpr(12.0, 2000.0 - x), 0.0, 2000.0)
    flows = run(parallel([10.0, 12.0]), TWIN_ROWS, TWINS, gap=1e-12).links.set_index("link_id")["flow"]
    assert flows.tolist() == pytest.approx([x1, 2000.0 - x1], rel=1e-6)


def test_twins_at_equilibrium_each_use_only_links_of_their_shortest_routes():
    # Wardrop's condition per class: a link a class uses (above 1e-6 veh/h) takes at most 1e-6 min more than the
    # quicker link.
    result = run(parallel([10.0, 12.0]), TWIN_ROWS, TWINS, gap=1e-12)
    time = result.links.set_index("link_id")["time_min"]
    used = [(link, c) for (link, c), flow in class_flows(result).items() if flow > 1e-6]
    assert max(time[link] - time.min() for link, _ in used) == pytest.approx(0.0, abs=1e-6)


# Each class's own coefficients in the logit: two links of 10 and 13 min without congestion, nest_scale = 1. A class
# paying 1 per minute takes link one with 1 / (1 + exp(-3)); a class paying 2 per minute sees a difference of 6:
# 1 / (1 + exp(-6)).
def test_each_class_takes_the_logit_of_its_own_costs():
    classes = omn.Classes({"one_per_minute": {}, "two_per_minute": {"coefficients": {"car_drive_min": 2.0}}})
    rows = [("A", "B", "one_per_minute", "car", 100.0), ("A", "B", "two_per_minute", "car", 100.0)]
    routes = run(parallel([10.0, 13.0]), rows, classes, routes="logit", congestion=False, nest_scale=1.0).routes
    shares = routes[routes["links"] == "one"].set_index("class_id")["probability"].to_dict()
    expected = {"one_per_minute": 1 / (1 + math.exp(-3.0)), "two_per_minute": 1 / (1 + math.exp(-6.0))}
    assert shares == pytest.approx(expected, rel=1e-12)


def test_each_class_takes_its_own_path_size_coefficient():
    # Three bike routes of 6 km: O -> A (2 km) then one of two links A -> D (4 km each), or O -> D direct. Path sizes
    # 5/6, 5/6 and 1. The plain logit (b = 0) gives 1/3 each; the path-size logit (b = -1) gives 5/16, 5/16, 6/16.
    links = {"link_id": ["oa", "ad1", "ad2", "od"], "upstream": ["O", "A", "A", "O"], "downstream": ["A", "D", "D", "D"]}
    links.update(modes="bike", length_m=[2000.0, 4000.0, 4000.0, 6000.0])
    network = network_of(links, nodes=("O", "A", "D"), zones=("O", "D"))
    classes = omn.Classes({"plain": {}, "sized": {"coefficients": {"bike_ride_min": 1.0, "bike_ln_path_size": -1.0}}})
    routes = run(network, [("O", "D", "plain", "bike", 1.0), ("O", "D", "sized", "bike", 1.0)], classes, mode="bike").routes
    shares = routes.set_index(["class_id", "links"])["probability"].to_dict()
    expected = {("plain", "oa;ad1"): 1 / 3, ("plain", "oa;ad2"): 1 / 3, ("plain", "od"): 1 / 3}
    expected.update({("sized", "oa;ad1"): 5 / 16, ("sized", "oa;ad2"): 5 / 16, ("sized", "od"): 6 / 16})
    assert shares == pytest.approx(expected, rel=1e-12)


# A class's ASC of the mode, `is_car`, is part of no cost (the user, 2026-12-08): the skims' and the routes' costs
# leave it out, and it changes no choice between routes. Two links of 10 and 13 min, no congestion; the class pays
# 1 per minute and has an ASC of 5.
CONSTANT = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "is_car": 5.0}}})
ONE_CLASS = [("A", "B", "c", "car", 100.0)]


def test_constant_the_skim_of_shortest_routes_leaves_it_out():
    # The least route costs 10; the ASC of 5 is no part of it.
    assert run(parallel([10.0, 13.0]), ONE_CLASS, CONSTANT, congestion=False).skims["cost"].tolist() == [10.0]


def test_constant_each_logit_route_cost_leaves_it_out():
    routes = run(parallel([10.0, 13.0]), ONE_CLASS, CONSTANT, routes="logit", congestion=False).routes
    assert routes.set_index("links")["cost"].to_dict() == pytest.approx({"one": 10.0, "two": 13.0}, rel=1e-12)


def test_constant_the_logsum_skim_leaves_it_out():
    # -nest_scale ln(exp(-10 / nest_scale) + exp(-13 / nest_scale)) at nest_scale = 0.5; the ASC of 5 is no part of it.
    expected = -0.5 * math.log(math.exp(-20.0) + math.exp(-26.0))
    skims = run(parallel([10.0, 13.0]), ONE_CLASS, CONSTANT, routes="logit", congestion=False).skims
    assert skims["cost"].tolist() == pytest.approx([expected], rel=1e-12)


def by_m(capacity=None):
    """Car links from A to B: `direct` (13 min, or 12 min with a capacity) and by M, `am` then `mb` (5 min each:
    10 min), so that one route has two links and the other one: a constant counted per link would not cancel."""
    links = {"link_id": ["am", "mb", "direct"], "upstream": ["A", "M", "A"], "downstream": ["M", "B", "B"], "modes": "car"}
    links["car_time_min"] = [5.0, 5.0, 13.0 if capacity is None else 12.0]
    if capacity is not None:
        links["capacity_veh_h"] = capacity
    return network_of(links, nodes=("A", "M", "B"), zones=("A", "B"))


def test_constant_does_not_change_the_logit_shares():
    # 10 min by M (two links) against 13 min direct, nest_scale = 0.5: P(by M) = 1 / (1 + exp(-(13 - 10) / 0.5)); the
    # constant is in both routes' costs once, however many links a route has, and cancels.
    routes = run(by_m(), ONE_CLASS, CONSTANT, routes="logit", congestion=False).routes
    assert routes.set_index("links")["probability"]["am;mb"] == pytest.approx(1 / (1 + math.exp(-6.0)), rel=1e-12)


def test_constant_does_not_change_the_equilibrium():
    # 2 000 veh/h; by M two links of 5 min in a row (as one of 10 min at the same flow), direct 12 min, capacity
    # 1 000 each: the route by M carries the root of t1(x) = t2(2 000 - x), with t1 a link of 10 min.
    x1 = bisect(lambda x: bpr(10.0, x) - bpr(12.0, 2000.0 - x), 0.0, 2000.0)
    flows = run(by_m(1000.0), [("A", "B", "c", "car", 2000.0)], CONSTANT, gap=1e-12).links.set_index("link_id")["flow"]
    assert [flows["am"], flows["mb"], flows["direct"]] == pytest.approx([x1, x1, 2000.0 - x1], rel=1e-6)


def test_a_negative_cost_at_equilibrium_is_refused_by_the_name_of_its_link():
    # A subsidy of 10 per euro on link two's toll of 2: 12 - 20 = -8 there.
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "car.toll_eur": -10.0}}})
    with pytest.raises(ValueError, match="link 'two'"):
        run(parallel([10.0, 12.0], toll_eur=[0.0, 2.0]), ONE_CLASS, classes)


# Three classes on a small network, for properties that hold whatever the numbers: zones A, B, C; two links from A to
# B, two from B to C and one from A to C; tolls; trucks barred from one link. Cars count as 1, vans as 1.5 and trucks
# as 2 (`equal = True`: all count as 1).
def three_classes(equal=False):
    return {
        "car": {"coefficients": {"car_drive_min": 1.0, "money_eur": 1.0}},
        "van": {"car_equivalent": 1.0 if equal else 1.5, "coefficients": {"car_drive_min": 2.0, "car.toll_eur": 1.0}},
        "truck": {
            "car_equivalent": 1.0 if equal else 2.0,
            "barred": "no_trucks",
            "coefficients": {"car_drive_min": 1.0, "money_eur": 0.5},
        },
    }


CAPACITIES = {"ab1": 800.0, "ab2": 1200.0, "bc1": 900.0, "bc2": 600.0, "ac": 1000.0}


def three_class_run(order=("car", "van", "truck"), equal=False, **settings):
    links = {"link_id": list(CAPACITIES), "upstream": ["A", "A", "B", "B", "A"], "downstream": ["B", "B", "C", "C", "C"]}
    links.update(modes="car", car_time_min=[5.0, 6.0, 4.0, 5.0, 10.0], capacity_veh_h=list(CAPACITIES.values()))
    links.update(toll_eur=[1.0, 0.0, 0.0, 2.0, 0.0], no_trucks=[True, False, False, False, False])
    rows = [("A", "C", c, "car", trips) for c, trips in (("car", 900.0), ("van", 300.0), ("truck", 200.0))]
    rows += [("A", "B", "car", "car", 400.0), ("B", "C", "van", "car", 150.0), ("B", "C", "truck", "car", 100.0)]
    spec = three_classes(equal)
    return run(network_of(links, nodes=("A", "B", "C")), rows, omn.Classes({c: spec[c] for c in order}), **settings)


FIXED = {"gap": 0.0, "max_iterations": 100}
PROPERTY_SETTINGS = [{"congestion": False}, FIXED, {"routes": "logit", **FIXED}]
CAR_EQUIVALENTS = {"car": 1.0, "van": 1.5, "truck": 2.0}


@pytest.mark.parametrize("settings", PROPERTY_SETTINGS, ids=SETTING_IDS)
def test_the_classes_flows_add_up_to_the_links_flow(settings):
    result = three_class_run(**settings)
    summed = result.link_classes.groupby("link_id")["flow"].sum()
    assert summed.to_dict() == pytest.approx(result.links.set_index("link_id")["flow"].to_dict(), rel=1e-12)


@pytest.mark.parametrize("settings", PROPERTY_SETTINGS, ids=SETTING_IDS)
def test_the_flow_in_car_equivalents_is_the_classes_flows_weighted(settings):
    result = three_class_run(**settings)
    table = result.link_classes
    weighted = (table["flow"] * table["class_id"].map(CAR_EQUIVALENTS)).groupby(table["link_id"]).sum()
    expected = result.links.set_index("link_id")["flow_car_equivalent"].to_dict()
    assert weighted.to_dict() == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("settings", PROPERTY_SETTINGS[1:], ids=SETTING_IDS[1:])
def test_the_times_are_the_delay_function_at_the_flows_in_car_equivalents(settings):
    links = three_class_run(**settings).links
    expected = bpr(links["free_flow_min"], links["flow_car_equivalent"], links["link_id"].map(CAPACITIES))
    assert links["time_min"].tolist() == pytest.approx(expected.tolist(), rel=1e-12)


def sorted_table(table):
    keys = [name for name in ("link_id", "origin", "destination", "class_id", "route", "iteration") if name in table]
    return table.drop(columns=["seconds"], errors="ignore").sort_values(keys).reset_index(drop=True)


@pytest.mark.parametrize(
    "settings, equal",
    [({"congestion": False}, False), ({**FIXED, "method": "frank_wolfe"}, True), (FIXED, False), ({"routes": "logit", **FIXED}, False)],
    ids=["all_or_nothing", "frank_wolfe", "successive_averages", "stochastic_equilibrium"],
)
def test_the_order_of_the_classes_changes_no_result(settings, equal):
    """The same tables, up to row order, whatever the order of the classes. Sums over the classes are then added
    in another order, so the numbers may differ in their last digits: 1e-9 relative is allowed."""
    one = three_class_run(("car", "van", "truck"), equal, **settings)
    other = three_class_run(("truck", "car", "van"), equal, **settings)
    for name in ("links", "link_classes", "skims", "iterations", "routes"):
        if getattr(one, name) is not None:
            first, second = sorted_table(getattr(one, name)), sorted_table(getattr(other, name))
            pd.testing.assert_frame_equal(first, second, rtol=1e-9, atol=1e-9)


# The classes in the record of a run.
def test_the_records_classes_make_the_same_classes_table():
    classes = omn.Classes(three_classes())
    result = three_class_run(congestion=False)
    pd.testing.assert_frame_equal(omn.Classes(result.record["classes"]).table(), classes.table())


def test_the_records_classes_are_kept_by_a_saved_result(tmp_path):
    # A coefficient named `<mode>.<column>` holds a dot, which TOML reads as a table unless the key is quoted.
    result = three_class_run(congestion=False)
    result.save(tmp_path / "run")
    assert omn.Result.open(tmp_path / "run").record["classes"] == result.record["classes"]


def test_a_run_leaves_its_classes_unchanged():
    classes = omn.Classes(three_classes())
    before = classes.table()
    links = {"link_id": ["ab1", "ab2"], "upstream": "A", "downstream": "B", "modes": "car", "car_time_min": [5.0, 6.0]}
    network = network_of({**links, "toll_eur": [1.0, 0.0], "no_trucks": [True, False], "capacity_veh_h": 900.0})
    run(network, [("A", "B", c, "car", 300.0) for c in ("car", "van", "truck")], classes, max_iterations=5)
    pd.testing.assert_frame_equal(classes.table(), before)


# Values and columns that cannot be: refused by name, or passed over where the class has no trip.

# A car equivalent below zero would make a link less congested the more trucks use it: 1 500 cars and 500 trucks of -1 car each on links of 10 and 12 min give 2 000 vehicles on link one at
# 1 000 car equivalents and 11.5 min.
def test_a_car_equivalent_below_zero_is_refused():
    with pytest.raises(ValueError, match="car_equivalent"):
        omn.Classes({"truck": {"car_equivalent": -1.0}})


# A coefficient or a car equivalent that is not a finite number would make every link's cost meaningless: it is
# refused where the classes are made, by the class's and the setting's name.
@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_a_coefficient_that_is_not_a_finite_number_is_refused(value):
    with pytest.raises(ValueError, match="car_drive_min"):
        omn.Classes({"c": {"coefficients": {"car_drive_min": value}}})


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_a_car_equivalent_that_is_not_a_finite_number_is_refused(value):
    with pytest.raises(ValueError, match="car_equivalent"):
        omn.Classes({"c": {"car_equivalent": value}})


# Under logit routes too, a negative link cost is refused by the link's name.
def test_a_negative_cost_under_logit_routes_is_refused_by_the_name_of_its_link():
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "car.toll_eur": -10.0}}})
    with pytest.raises(ValueError, match="link 'two'"):
        run(parallel([10.0, 12.0], toll_eur=[0.0, 2.0]), [("A", "B", "c", "car", 100.0)], classes, routes="logit", congestion=False)


# A class with no trip by the mode loads nothing: a column that its barred links or its coefficients name may be
# missing from the links without stopping the run.
def test_a_class_without_trips_barred_by_a_column_the_links_lack_does_not_stop_the_run():
    classes = omn.Classes({"driver": {}, "truck": {"barred": "no_trucks"}})
    result = run(parallel([10.0, 12.0]), [("A", "B", "driver", "car", 100.0)], classes, congestion=False)
    assert result.links["flow"].tolist() == [100.0, 0.0]


def test_a_class_without_trips_whose_attribute_column_the_links_lack_does_not_stop_the_run():
    classes = omn.Classes({"driver": {}, "rider": {"coefficients": {"car_drive_min": 1.0, "car.stress_m": 1.0}}})
    result = run(parallel([10.0, 12.0]), [("A", "B", "driver", "car", 100.0)], classes, congestion=False)
    assert result.links["flow"].tolist() == [100.0, 0.0]


def test_a_class_without_trips_whose_attribute_column_the_links_lack_does_not_stop_a_logit_run():
    classes = omn.Classes({"driver": {}, "rider": {"coefficients": {"car_drive_min": 1.0, "car.stress_m": 1.0}}})
    result = run(parallel([10.0, 12.0]), [("A", "B", "driver", "car", 100.0)], classes, routes="logit", congestion=False)
    assert result.links["flow"].sum() == pytest.approx(100.0, rel=1e-12)

