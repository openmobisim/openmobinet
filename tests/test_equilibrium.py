"""User equilibrium and system optimum of cars: tests of the logic, each against a hand value, a root found in the
test, or a property that theory gives. The validation tests against the benchmark cases (Braess, Sioux Falls) are
in test_equilibrium_validation.py.
"""

import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn
from openmobinet import costs
from openmobinet.assign import conjugate_point, demand_rows, equilibrium, line_search, points_kept, relative_gap, settings_of
from openmobinet.graph import mode_graph
from test_assign import sixty_zones  # noqa: F401 (a fixture: 60 zones, trips that are not round numbers)

SIOUX_FALLS = Path(__file__).parent / "fixtures" / "sioux_falls"
TIME_BUDGETS = os.environ.get("OPENMOBINET_TIME_BUDGETS") == "1"


def case_of(links, trips, classes=None):
    """A case of car links (id, upstream, downstream, free-flow minutes, capacity, alpha, beta) between zones on
    nodes, with `trips` rows (origin, destination, trips per hour) of class `everyone`, or (o, d, class, trips)."""
    names = sorted({name for link in links for name in link[1:3]})
    nodes = pd.DataFrame({"node_id": names, "x_m": np.arange(len(names)) * 1000.0, "y_m": 0.0})
    columns = ["link_id", "upstream", "downstream", "car_time_min", "capacity_veh_h", "bpr_alpha", "bpr_beta"]
    table = pd.DataFrame(links, columns=columns).assign(modes="car")
    network = omn.Network.from_tables(nodes, table, pd.DataFrame({"zone_id": names, "node_id": names}))
    rows = [(row[0], row[1], row[2] if len(row) == 4 else "everyone", "car", row[-1]) for row in trips]
    demand = pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    return omn.Case("hand", network, omn.Demand.from_table(demand, network), classes)


def run(case, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign(case.network, case.demand, case.classes, mode="car", **{"routes": "shortest", **settings})


def flows(result):
    return result.links.set_index("link_id")["flow"]


def bisect(function, low, high):
    """The root of a rising function between `low` and `high`."""
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if function(middle) > 0 else (middle, high)
    return 0.5 * (low + high)


def bpr(free_flow, flow, capacity, alpha=0.15, beta=4.0):
    return free_flow * (1 + alpha * (flow / capacity) ** beta)


# Two parallel links from A to B.

def two_links(first_minutes=10.0, second_minutes=10.0, trips=4000.0, classes=None, class_id="everyone"):
    links = [("one", "A", "B", first_minutes, 1000.0, 0.15, 4.0), ("two", "A", "B", second_minutes, 3000.0, 0.15, 4.0)]
    return case_of(links, [("A", "B", class_id, trips)], classes)


def test_two_equal_links_split_by_their_capacities():
    # Both 10 min, capacities 1 000 and 3 000, 4 000 veh/h: at 1 000 and 3 000 both are at capacity, 11.5 min each.
    result = run(two_links(), gap=1e-12)
    assert flows(result).to_dict() == pytest.approx({"one": 1000.0, "two": 3000.0}, rel=1e-6)


def test_two_equal_links_take_the_time_at_capacity():
    result = run(two_links(), gap=1e-12)
    assert result.links["time_min"].tolist() == pytest.approx([11.5, 11.5], rel=1e-6)


def unequal_root():
    """The flow on link one at which both links take the same time, free-flow 10 and 12 min."""
    return bisect(lambda x: bpr(10.0, x, 1000.0) - bpr(12.0, 4000.0 - x, 3000.0), 0.0, 4000.0)


def test_two_unequal_links_meet_where_their_times_are_equal():
    result = run(two_links(10.0, 12.0), gap=1e-12)
    assert flows(result)["one"] == pytest.approx(unequal_root(), rel=1e-6)


def test_successive_averages_come_nearer_with_more_iterations():
    """Two tiers: the error after 100 iterations, and a smaller one after 10 000 that is under 0.1 %."""
    root = unequal_root()
    case = two_links(10.0, 12.0)
    after_100 = abs(flows(run(case, method="msa", gap=0.0, max_iterations=100))["one"] - root) / root
    after_10000 = abs(flows(run(case, method="msa", gap=0.0, max_iterations=10_000))["one"] - root) / root
    print(f"successive averages, relative error of link one: {after_100:.2e} after 100, {after_10000:.2e} after 10 000 iterations")
    assert after_10000 < after_100 and after_10000 < 1e-3


def test_the_first_gap_is_the_formula_by_hand():
    # Free-flow 10 and 12 min: the first loading puts all 4 000 on link one, whose time is then
    # 10 * (1 + 0.15 * 4 ** 4) = 394 min, while link two takes 12 min. All-or-nothing at these times puts all on
    # link two: gap = (4 000 * 394 - 4 000 * 12) / (4 000 * 394) = 382 / 394.
    result = run(two_links(10.0, 12.0), max_iterations=1)
    assert result.iterations["gap"].iloc[0] == pytest.approx(382 / 394, rel=1e-12)


def test_the_gap_is_in_minutes_whatever_the_class_pays_per_minute():
    # The same network with a class paying 2.5 per minute: its costs divided by 2.5 are the minutes, the gap is the same.
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 2.5}}})
    result = run(two_links(10.0, 12.0, classes=classes, class_id="c"), max_iterations=1)
    assert result.iterations["gap"].iloc[0] == pytest.approx(382 / 394, rel=1e-12)


def test_the_gap_adds_each_classs_cost_in_its_own_minutes():
    # Link two has a toll of 3 euros. Class a (1 000 veh/h) pays 1 per minute and 1 per euro: the toll is 3 of its
    # minutes. Class b (3 000 veh/h) pays 3 per minute and 1 per euro: the toll is 1 of its minutes.
    # First loading: all on link one (10 min against 12 + 3 and 12 + 1), whose time is then 394 min.
    # sum x * m = 4 000 * 394 = 1 576 000; sum y * m = 1 000 * 15 + 3 000 * 13 = 54 000; gap = 1 522 / 1 576.
    classes = omn.Classes(
        {
            "a": {"coefficients": {"car_drive_min": 1.0, "car.toll_eur": 1.0}},
            "b": {"coefficients": {"car_drive_min": 3.0, "car.toll_eur": 1.0}},
        }
    )
    network = two_links(10.0, 12.0).network.with_column("toll_eur", [0.0, 3.0])
    rows = [("A", "B", "a", "car", 1000.0), ("A", "B", "b", "car", 3000.0)]
    demand = omn.Demand.from_table(pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), network)
    result = run(omn.Case("tolled", network, demand, classes), max_iterations=1)
    assert result.iterations["gap"].iloc[0] == pytest.approx(1522 / 1576, rel=1e-12)


def test_a_toll_shifts_the_equilibrium_until_it_is_worth_the_time_saved():
    # Two links of 10 min and capacity 1 000, 2 000 veh/h, a toll of 2 euros on link two; the class pays 1 per
    # minute and 1 per euro, so at equilibrium link one takes 2 min more than link two. The root is found here.
    root = bisect(lambda x: bpr(10.0, x, 1000.0) - bpr(10.0, 2000.0 - x, 1000.0) - 2.0, 0.0, 2000.0)
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "car.toll_eur": 1.0}}})
    links = [("one", "A", "B", 10.0, 1000.0, 0.15, 4.0), ("two", "A", "B", 10.0, 1000.0, 0.15, 4.0)]
    case = case_of(links, [("A", "B", "c", 2000.0)], classes)
    network = case.network.with_column("toll_eur", [0.0, 2.0])
    demand = omn.Demand.from_table(case.demand.table, network)
    result = run(omn.Case("tolled", network, demand, classes), gap=1e-12, max_iterations=50)
    assert flows(result)["one"] == pytest.approx(root, rel=1e-6)


def test_the_objective_holds_the_other_costs_by_hand():
    # The tolled case above at its equilibrium: x on link one and 2 000 - x on link two, where the toll is 2 min.
    # The objective is the two integrals 10 * q * (1 + 0.03 * (q / 1 000) ** 4) plus 2 min for each vehicle on link two.
    root = bisect(lambda x: bpr(10.0, x, 1000.0) - bpr(10.0, 2000.0 - x, 1000.0) - 2.0, 0.0, 2000.0)
    expected = sum(10.0 * q * (1 + 0.03 * (q / 1000.0) ** 4) for q in (root, 2000.0 - root)) + 2.0 * (2000.0 - root)
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "car.toll_eur": 1.0}}})
    links = [("one", "A", "B", 10.0, 1000.0, 0.15, 4.0), ("two", "A", "B", 10.0, 1000.0, 0.15, 4.0)]
    case = case_of(links, [("A", "B", "c", 2000.0)], classes)
    network = case.network.with_column("toll_eur", [0.0, 2.0])
    result = run(omn.Case("tolled", network, omn.Demand.from_table(case.demand.table, network), classes), gap=1e-12, max_iterations=50)
    assert result.iterations["objective"].iloc[-1] == pytest.approx(expected, rel=1e-9)


def test_one_iteration_returns_the_all_or_nothing_flows():
    # Free-flow 10 and 12 min: all 4 000 on link one. The gap of a run of one iteration belongs to these flows.
    assert flows(run(two_links(10.0, 12.0), max_iterations=1)).to_dict() == {"one": 4000.0, "two": 0.0}


def test_the_iteration_that_stops_takes_no_step():
    assert np.isnan(run(two_links(10.0, 12.0), gap=0.5, max_iterations=50).iterations["step"].iloc[-1])


def test_a_run_that_reaches_its_gap_at_its_last_iteration_does_not_warn():
    # The second iteration is the last allowed, and its gap is under the 0.5 asked.
    result = omn.assign(two_links(10.0, 12.0).network, two_links(10.0, 12.0).demand, mode="car", routes="shortest", gap=0.5, max_iterations=2)
    assert "gap_not_reached" not in result.record["warnings"]


def test_the_record_of_an_equilibrium_holds_the_settings_of_the_congestion():
    settings = run(two_links(), max_iterations=7, threads=1).record["settings"]
    assert settings == {
        "routes": "shortest", "congestion": True, "method": "biconjugate_frank_wolfe", "objective": "user", "bpr_alpha": 0.15,
        "bpr_beta": 4.0, "max_iterations": 7, "gap": 1e-4, "max_seconds": 3600.0, "max_routes": 6,
        "route_cost_tolerance": 0.0001, "skim_pairs": "demand", "threads": 1,
    }  # fmt: skip


SEARCH = ("route_set_size", "link_penalty", "path_size_penalty")


@pytest.mark.parametrize("skim_pairs", ["demand", "all"])
def test_the_record_of_an_equilibrium_names_what_its_skims_depend_on(skim_pairs):
    # A pair with demand: the cost of the cheapest of the routes the DUE used, of its max_routes picked at
    # route_cost_tolerance. Every pair (`all`): also the search of a pair without demand, route_set_size routes that
    # differ by link_penalty and path_size_penalty. The DUE has no logsum, so nest_scale is never read. The defaults:
    # 6, 0.0001; 6, 0.2, 0.
    settings = run(two_links(), max_iterations=3, skim_pairs=skim_pairs).record["settings"]
    expected = {"nest_scale": None, "max_routes": 6, "route_cost_tolerance": 0.0001}
    expected |= dict(zip(SEARCH, (6, 0.2, 0.0))) if skim_pairs == "all" else dict.fromkeys(SEARCH)
    assert {name: settings.get(name) for name in expected} == expected


# What stops the loop: the first of the gap reached, the iterations used up, the seconds used up.
def test_a_run_that_reaches_its_gap_says_so():
    assert run(two_links(), gap=1e-2).record["found"]["stopped_by"] == "gap"


def test_a_run_stops_when_its_gap_equals_the_gap_asked():
    # One link from A to B: all trips are on the only route from the start, so the gap is exactly 0 at iteration 1.
    # With 0 asked the run stops there, by its gap.
    result = run(case_of([("only", "A", "B", 10.0, 1000.0, 0.15, 4.0)], [("A", "B", 500.0)]), gap=0.0, max_iterations=5)
    assert result.iterations["gap"].tolist() == [0.0]
    assert result.record["found"]["stopped_by"] == "gap"


def test_a_run_that_uses_up_its_iterations_says_so():
    assert run(two_links(10.0, 12.0), method="msa", gap=0.0, max_iterations=5).record["found"]["stopped_by"] == "max_iterations"


def test_a_run_that_uses_up_its_seconds_says_so():
    # No time at all: the first iteration is the last, whatever the machine.
    assert run(two_links(10.0, 12.0), method="msa", gap=0.0, max_seconds=0.0).record["found"]["stopped_by"] == "max_seconds"


def test_a_run_without_time_stops_after_its_first_iteration():
    assert len(run(two_links(10.0, 12.0), method="msa", gap=0.0, max_seconds=0.0).iterations) == 1


def test_a_run_stopped_by_its_seconds_above_its_gap_is_counted():
    result = run(two_links(10.0, 12.0), method="msa", gap=0.0, max_seconds=0.0)
    assert result.record["warnings"].get("gap_not_reached") == 1


@pytest.mark.parametrize("seconds", [-1.0, float("nan")])
def test_seconds_that_are_not_zero_or_more_are_refused(seconds):
    with pytest.raises(ValueError, match="max_seconds"):
        run(two_links(), max_seconds=seconds)


def test_a_run_stops_at_the_first_iteration_whose_gap_is_small_enough():
    # Free-flow 10 and 12 min: the first gap is 382 / 394, and after one exact step the two links are in
    # equilibrium, so with a gap of 0.5 asked the run ends at its second iteration, well before its 50th.
    result = run(two_links(10.0, 12.0), gap=0.5, max_iterations=50)
    assert len(result.iterations) == 2


# Two classes that count as different numbers of cars, and value a toll differently.
# Link one takes 10 min and link two 9 min, both with capacity 1 000; a toll of 2 euros on link two. Cars: 1 500
# veh/h, 1 per minute and 1 per euro, so the toll is 2 of their minutes. Trucks: 300 veh/h, each counting as 3
# cars, 1 per minute and 0.25 per euro, so the toll is half a minute to them.
# Empty, link two costs the cars 9 + 2 = 11 and the trucks 9.5, against 10 on link one: the first loading puts the
# cars on link one and the trucks on link two. Then link one takes 10 * (1 + 0.15 * 1.5 ** 4) = 17.59375 min and
# link two, with 900 car equivalents, t2 = 9 * (1 + 0.15 * 0.9 ** 4): 7.7 min apart, more than the cars' 2. So the
# cars split until link one takes exactly 2 min more than link two, and the trucks stay on link two throughout,
# since those 2 min are worth more to them than their half minute of toll. The cars on link one, x, solve
# t1(x) - t2(900 + 1 500 - x) = 2.
def cars_and_trucks():
    classes = omn.Classes(
        {
            "car": {"coefficients": {"car_drive_min": 1.0, "car.toll_eur": 1.0}},
            "truck": {"car_equivalent": 3.0, "coefficients": {"car_drive_min": 1.0, "car.toll_eur": 0.25}},
        }
    )
    links = [("one", "A", "B", 10.0, 1000.0, 0.15, 4.0), ("two", "A", "B", 9.0, 1000.0, 0.15, 4.0)]
    case = case_of(links, [("A", "B", "car", 1500.0), ("A", "B", "truck", 300.0)], classes)
    network = case.network.with_column("toll_eur", [0.0, 2.0])
    return omn.Case("cars and trucks", network, omn.Demand.from_table(case.demand.table, network), classes)


def class_flows(result):
    return result.link_classes.set_index(["link_id", "class_id"])["flow"].to_dict()


def test_cars_split_until_the_toll_is_worth_the_time_and_trucks_take_the_tolled_link():
    """Classes that count as different numbers of cars are assigned by successive averages, which near the answer
    slowly: two tiers, the largest difference from the hand flows after 100 and after 10 000 iterations."""
    root = bisect(lambda x: bpr(10.0, x, 1000.0) - bpr(9.0, 2400.0 - x, 1000.0) - 2.0, 0.0, 1500.0)
    expected = {("one", "car"): root, ("two", "car"): 1500.0 - root, ("one", "truck"): 0.0, ("two", "truck"): 300.0}

    def error(iterations):
        found = class_flows(run(cars_and_trucks(), gap=0.0, max_iterations=iterations))
        return max(abs(found[key] - expected[key]) for key in expected)

    after_100, after_10000 = error(100), error(10_000)
    print(f"cars and trucks, largest flow error: {after_100:.2e} veh/h after 100 iterations, {after_10000:.2e} after 10 000")
    assert after_10000 < after_100 and after_10000 < 1.0


def test_classes_that_count_as_different_numbers_of_cars_are_assigned_by_successive_averages():
    """Frank and Wolfe's method is asked (the default); the costs are not symmetric, so the run steps by 1 / (n + 1)
    and its record names the method it used."""
    result = run(cars_and_trucks(), gap=0.0, max_iterations=4)
    assert result.record["settings"]["method"] == "msa"
    assert result.iterations["step"].tolist()[:3] == [1 / 2, 1 / 3, 1 / 4]


def test_the_objective_is_not_given_when_classes_count_as_different_numbers_of_cars():
    assert run(cars_and_trucks(), max_iterations=3).iterations["objective"].isna().all()


def test_classes_that_all_count_the_same_keep_frank_and_wolfes_method():
    # One class whose vehicles each count as 2 cars: 2 000 veh/h are 4 000 car equivalents on two equal links of
    # capacity 1 000 and 3 000, which split 1 000 and 3 000 car equivalents: 500 and 1 500 vehicles.
    classes = omn.Classes({"van": {"car_equivalent": 2.0}})
    result = run(two_links(trips=2000.0, classes=classes, class_id="van"), method="frank_wolfe", gap=1e-12)
    assert result.record["settings"]["method"] == "frank_wolfe"
    assert flows(result).to_dict() == pytest.approx({"one": 500.0, "two": 1500.0}, rel=1e-6)


def test_classes_that_all_count_as_two_cars_split_by_frank_and_wolfe_where_the_toll_is_worth_the_time():
    # The cars and trucks above, each vehicle of both classes counting as 2 cars: with x cars on link one, link one
    # carries 2 x car equivalents and link two 2 * (1 800 - x); the cars split where link one takes 2 min more.
    classes = omn.Classes(
        {
            "car": {"car_equivalent": 2.0, "coefficients": {"car_drive_min": 1.0, "car.toll_eur": 1.0}},
            "truck": {"car_equivalent": 2.0, "coefficients": {"car_drive_min": 1.0, "car.toll_eur": 0.25}},
        }
    )
    base = cars_and_trucks()
    root = bisect(lambda x: bpr(10.0, 2 * x, 1000.0) - bpr(9.0, 2 * (1800.0 - x), 1000.0) - 2.0, 0.0, 1500.0)
    result = run(omn.Case("twos", base.network, base.demand, classes), method="frank_wolfe", gap=1e-12)
    assert result.record["settings"]["method"] == "frank_wolfe"
    assert class_flows(result)[("one", "car")] == pytest.approx(root, rel=1e-6)


def test_a_class_without_car_trips_does_not_decide_the_method():
    # Trucks count as 3 cars but have no car trip here: the run keeps Frank and Wolfe's method.
    classes = omn.Classes({"everyone": {}, "truck": {"car_equivalent": 3.0}})
    assert run(two_links(classes=classes), method="frank_wolfe", max_iterations=2).record["settings"]["method"] == "frank_wolfe"


def test_the_gap_counts_vehicles_not_car_equivalents():
    # After the first loading (above) all-or-nothing puts the cars on link two as well, at t2 + 2 against 17.59375,
    # and leaves the trucks there at t2 + 0.5. In vehicle minutes:
    # sum x * m = 1 500 * 17.59375 + 300 * (t2 + 0.5); sum y * m = 1 500 * (t2 + 2) + 300 * (t2 + 0.5).
    t2 = 9.0 * (1 + 0.15 * 0.9**4)
    of_flows, of_least = 1500 * 17.59375 + 300 * (t2 + 0.5), 1500 * (t2 + 2.0) + 300 * (t2 + 0.5)
    result = run(cars_and_trucks(), max_iterations=1)
    assert result.iterations["gap"].iloc[0] == pytest.approx((of_flows - of_least) / of_flows, rel=1e-12)


# A network on which Frank and Wolfe's line search does not converge when classes count as different numbers of
# cars: three zones A, M, B; two links from A to M, two from M to B and one from A to B, with tolls;
# cars and trucks from A to B and from A to M; a truck counts as 10 cars.
def heavy_trucks(car_equivalent=10.0):
    classes = omn.Classes(
        {
            "car": {"coefficients": {"car_drive_min": 2.5, "car.toll_eur": 1.0}},
            "truck": {"car_equivalent": car_equivalent, "coefficients": {"car_drive_min": 0.25, "car.toll_eur": 1.0}},
        }
    )
    links = [
        ("am0", "A", "M", 12.0, 1300.0, 0.15, 4.0),
        ("am1", "A", "M", 11.0, 350.0, 0.15, 4.0),
        ("mb0", "M", "B", 5.0, 1000.0, 0.15, 4.0),
        ("mb1", "M", "B", 6.0, 800.0, 0.15, 4.0),
        ("ab", "A", "B", 13.0, 1500.0, 0.15, 4.0),
    ]
    trips = [("A", "B", "car", 1700.0), ("A", "B", "truck", 300.0), ("A", "M", "car", 2000.0), ("A", "M", "truck", 270.0)]
    case = case_of(links, trips, classes)
    network = case.network.with_column("toll_eur", [10.0, 0.0, 5.0, 0.0, 0.0])
    return omn.Case("heavy trucks", network, omn.Demand.from_table(case.demand.table, network), classes)


def test_the_equilibrium_is_neared_when_a_truck_counts_as_ten_cars():
    """Two tiers: the gap after 1 000 iterations is smaller than after 100, and under 0.01. (With Frank and
    Wolfe's line search on these asymmetric costs the gap stays at 0.95.)"""
    after_100, after_1000 = (run(heavy_trucks(), gap=0.0, max_iterations=n).iterations["gap"].iloc[-1] for n in (100, 1000))
    print(f"a truck of 10 cars: gap {after_100:.2e} after 100 iterations, {after_1000:.2e} after 1 000")
    assert after_1000 < after_100 and after_1000 < 0.01


def test_the_relative_gap_of_two_sums_by_hand():
    # 100 vehicle minutes travelled, 90 on the shortest routes: a tenth could be saved.
    assert relative_gap(100.0, 90.0) == pytest.approx(0.1, rel=1e-12)


def test_a_gap_below_zero_by_rounding_is_zero():
    assert relative_gap(100.0, 100.00000000000003) == 0.0


def test_a_gap_well_below_zero_is_left_to_be_seen():
    # Shortest routes cannot cost more than the routes travelled: 1 % more would be a fault, not rounding.
    assert relative_gap(100.0, 101.0) == pytest.approx(-0.01, rel=1e-12)


def test_the_gap_of_no_travel_is_zero():
    assert relative_gap(0.0, 0.0) == 0.0


def test_a_whole_number_of_iterations_written_as_a_real_is_taken():
    assert settings_of("car", {"max_iterations": 10.0})["max_iterations"] == 10


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_gap_that_is_not_a_number_counts_as_not_reached():
    # Capacities of 1e-80 make the times overflow at the first loading: the gap is then not a number.
    links = [("one", "A", "B", 10.0, 1e-80, 0.15, 4.0), ("two", "A", "B", 12.0, 1e-80, 0.15, 4.0)]
    case = case_of(links, [("A", "B", 4000.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = omn.assign(case.network, case.demand, mode="car", routes="shortest", max_iterations=5)
    assert result.record["warnings"].get("gap_not_reached") == 1


# A class barred from a link under congestion.
def test_a_class_barred_from_a_link_carries_none_on_it_at_equilibrium():
    # Trucks (500 veh/h) may not use link one, so all are on link two. The 1 500 cars split so that both links
    # take the same time: x on link one solves t(x) = t(500 + 1 500 - x), which is x = 1 000.
    classes = omn.Classes({"car": {}, "truck": {"barred": "no_trucks"}})
    links = [("one", "A", "B", 10.0, 1000.0, 0.15, 4.0), ("two", "A", "B", 10.0, 1000.0, 0.15, 4.0)]
    case = case_of(links, [("A", "B", "car", 1500.0), ("A", "B", "truck", 500.0)], classes)
    network = case.network.with_column("no_trucks", [True, False])
    result = run(omn.Case("barred", network, omn.Demand.from_table(case.demand.table, network), classes), gap=1e-12)
    expected = {("one", "car"): 1000.0, ("two", "car"): 500.0, ("one", "truck"): 0.0, ("two", "truck"): 500.0}
    assert class_flows(result) == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_a_class_without_car_trips_needs_no_coefficient_on_car_time():
    classes = omn.Classes({"everyone": {}, "cyclist": {"coefficients": {"bike_ride_min": 1.0}}})
    result = run(two_links(classes=classes), gap=1e-12)
    assert flows(result).to_dict() == pytest.approx({"one": 1000.0, "two": 3000.0}, rel=1e-6)


def test_a_links_time_counts_each_class_in_car_equivalents():
    # One link of 10 min and capacity 1 000: 500 cars and 500 trucks that each count as 2 cars are 1 500 car
    # equivalents: 10 * (1 + 0.15 * 1.5 ** 4) = 17.59375 min.
    classes = omn.Classes({"car": {}, "truck": {"car_equivalent": 2.0}})
    links = [("only", "A", "B", 10.0, 1000.0, 0.15, 4.0)]
    case = case_of(links, [("A", "B", "car", 500.0), ("A", "B", "truck", 500.0)], classes)
    assert run(case).links["time_min"].tolist() == pytest.approx([17.59375], rel=1e-12)


def test_successive_averages_step_by_one_over_n_plus_one():
    result = run(two_links(10.0, 12.0), method="msa", gap=0.0, max_iterations=4)
    assert result.iterations["step"].tolist()[:3] == [1 / 2, 1 / 3, 1 / 4]


def test_one_exact_step_solves_two_links():
    """From all on link one towards all on link two, the best step on the line is the equilibrium itself."""
    result = run(two_links(10.0, 12.0), gap=0.0, max_iterations=2)
    assert result.iterations["gap"].iloc[1] < 1e-9


def test_the_objective_at_equilibrium_is_the_integral_of_the_times_by_hand():
    # Both links at capacity: 10 * x * (1 + 0.15 / 5 * 1) for x = 1 000 and 3 000: 10 300 + 30 900 = 41 200.
    result = run(two_links(), gap=1e-12)
    assert result.iterations["objective"].iloc[-1] == pytest.approx(41200.0, rel=1e-9)


def test_a_link_without_a_capacity_keeps_its_free_flow_time():
    # Link two has no capacity and takes 12 min at any flow; link one fills until it takes 12 min too:
    # 10 * (1 + 0.15 * (x / 1 000) ** 4) = 12 gives x = 1 000 * (4 / 3) ** 0.25.
    links = [("one", "A", "B", 10.0, 1000.0, 0.15, 4.0), ("two", "A", "B", 12.0, np.nan, 0.15, 4.0)]
    result = run(case_of(links, [("A", "B", 4000.0)]), gap=1e-12)
    assert flows(result)["one"] == pytest.approx(1000.0 * (4 / 3) ** 0.25, rel=1e-6)


def test_the_runs_parameters_serve_the_links_without_their_own():
    # One link of 10 min and capacity 1 000 without bpr_alpha and bpr_beta, 2 000 veh/h; the run gives alpha 0.5 and
    # beta 2: t = 10 * (1 + 0.5 * 2 ** 2) = 30 min. (Alpha and beta swapped: 38.28 min; the default beta 4: 90 min;
    # the default alpha 0.15: 16 min.)
    links = [("only", "A", "B", 10.0, 1000.0, np.nan, np.nan)]
    result = run(case_of(links, [("A", "B", 2000.0)]), bpr_alpha=0.5, bpr_beta=2.0, max_iterations=1)
    assert result.links["time_min"].tolist() == pytest.approx([30.0], rel=1e-12)


# The line search.

def test_the_line_search_finds_the_zero_of_the_slope():
    assert line_search(lambda s: s - 0.3) == pytest.approx(0.3, abs=1e-12)


def test_the_line_search_steps_fully_when_the_slope_is_still_negative_at_one():
    assert line_search(lambda s: s - 2.0) == 1.0


def test_the_line_search_does_not_move_when_the_slope_is_positive_at_zero():
    assert line_search(lambda s: s + 0.1) == 0.0


# The conjugate point of the biconjugate method of Frank and Wolfe (Mitradjieva and Lindberg 2013). For two moves a
# and b, "conjugate" means that the sum over the links of a * t' * b is zero, t' the slope of the links' times.
# The expected property is the method's definition, not a run. The arrays are small and without pattern, but they
# must be a state the method can be in: the flows x were reached by the step 0.4 towards `previous`, and the last
# two moves, seen from x, previous - x and 0.4 * previous + 0.6 * before - x, are conjugate to each other. `before`
# is built here to make them so: before - x = v + shift * (previous - x), with the shift solved from that condition.
STEP = 0.4
X = np.array([10.0, 4.0, 7.0, 1.0, 6.0])
PREVIOUS = np.array([12.0, 2.0, 9.0, 0.0, 5.0])
CURVATURE = np.array([0.5, 2.0, 1.0, 0.25, 3.0])


def conjugate(a, b):
    return float(np.sum(a * CURVATURE * b))


LAST = PREVIOUS - X
_V = np.array([-7.0, 7.0, -5.0, 8.0, -3.0])
BEFORE = X + _V + (-STEP / (1 - STEP) - conjugate(LAST, _V) / conjugate(LAST, LAST)) * LAST
BEFORE_LAST = STEP * PREVIOUS + (1 - STEP) * BEFORE - X
# The all-or-nothing flows lie "against" both earlier moves, as they do when those moves overshot.
Y = X - 0.5 * LAST - 0.8 * BEFORE_LAST + np.array([0.3, -0.2, 0.1, 0.4, -0.1])


def test_the_state_of_the_conjugate_tests_is_one_the_method_can_be_in():
    assert conjugate(LAST, BEFORE_LAST) == pytest.approx(0.0, abs=1e-9)


def test_the_first_move_is_plain_frank_and_wolfe():
    # No point before, and a last step of 0.4 (neither 1 nor 0): the move is plain for want of a point before alone.
    assert conjugate_point(X, Y, None, None, STEP, CURVATURE) == (1.0, 0.0, 0.0)


def test_the_move_after_a_full_step_is_plain_frank_and_wolfe():
    # After a step of 1 the flows are the point before itself and the mix has no meaning. The point before that is
    # put where the formula, were it used, would give it a share (its move from `previous` along the last move).
    assert conjugate_point(X, Y, PREVIOUS, PREVIOUS + LAST, 1.0, CURVATURE) == (1.0, 0.0, 0.0)


def test_the_shares_of_a_conjugate_point_add_up_to_one():
    assert sum(conjugate_point(X, Y, PREVIOUS, BEFORE, STEP, CURVATURE)) == pytest.approx(1.0, rel=1e-12)


def test_the_conjugate_move_is_conjugate_to_the_move_before():
    of_y, of_previous, _ = conjugate_point(X, Y, PREVIOUS, None, STEP, CURVATURE)
    assert 0.0 < of_previous < 0.99  # the share was not cut, so the property must hold
    assert conjugate(of_y * Y + of_previous * PREVIOUS - X, LAST) == pytest.approx(0.0, abs=1e-9)


def biconjugate_move():
    of_y, of_previous, of_before = conjugate_point(X, Y, PREVIOUS, BEFORE, STEP, CURVATURE)
    assert of_previous > 0.0 and of_before > 0.0  # neither share was cut, so both properties must hold
    return of_y * Y + of_previous * PREVIOUS + of_before * BEFORE - X


def test_the_biconjugate_move_is_conjugate_to_the_move_before():
    assert conjugate(biconjugate_move(), LAST) == pytest.approx(0.0, abs=1e-9)


def test_the_biconjugate_move_is_conjugate_to_the_move_before_that():
    assert conjugate(biconjugate_move(), BEFORE_LAST) == pytest.approx(0.0, abs=1e-9)


def test_the_move_after_a_step_of_zero_is_plain_frank_and_wolfe():
    assert conjugate_point(X, Y, PREVIOUS, BEFORE, 0.0, CURVATURE) == (1.0, 0.0, 0.0)


def test_a_share_that_would_be_below_zero_is_zero_and_the_move_stays_conjugate_to_the_last():
    # With the all-or-nothing flows on the side of the move before the last, that point's share would come out
    # below zero: it is left out, and the mix of the two points left is conjugate to the last move.
    y = X - 0.5 * LAST + 0.8 * BEFORE_LAST
    of_y, of_previous, of_before = conjugate_point(X, y, PREVIOUS, BEFORE, STEP, CURVATURE)
    assert of_before == 0.0 and of_previous > 0.0
    assert conjugate(of_y * y + of_previous * PREVIOUS - X, LAST) == pytest.approx(0.0, abs=1e-9)


def test_no_share_of_a_conjugate_point_is_below_zero():
    # The all-or-nothing flows on the side of both earlier moves: both shares would be below zero.
    assert conjugate_point(X, X + 0.5 * LAST + 0.8 * BEFORE_LAST, PREVIOUS, BEFORE, STEP, CURVATURE) == (1.0, 0.0, 0.0)


def test_the_share_of_the_point_before_is_at_most_99_hundredths():
    # y almost on the far side of `previous`: the conjugate share would be near 1 or above; it is held at 0.99.
    y = PREVIOUS + 0.001 * (PREVIOUS - X)
    assert conjugate_point(X, y, PREVIOUS, None, STEP, CURVATURE) == pytest.approx((0.01, 0.99, 0.0), rel=1e-12)


def test_after_a_mixed_move_the_point_before_is_kept():
    assert points_kept("the new point", False, "the point before") == ("the new point", "the point before")


def test_after_a_plain_move_the_point_before_is_forgotten():
    assert points_kept("the all-or-nothing flows", True, "the point before") == ("the all-or-nothing flows", None)


def test_the_slope_of_the_time_a_vehicle_adds_to_all_by_hand():
    # t + x t' = 10 * (1 + 0.15 * 5 * (x / 1 000) ** 4): its slope at x = 500 is 10 * 0.75 * 4 * 0.125 / 1 000.
    assert costs.marginal_time_slope(10.0, np.array([500.0]), np.array([1000.0]), 0.15, 4.0) == pytest.approx([0.00375], rel=1e-12)


# A network with a link that stays empty at equilibrium: from A to M two links (14 min with
# capacity 1 200; 10 min with 800), from M to B two equal links (7 min, 600 each), from A to B one link (18 min,
# 900); 1 300 veh/h from A to B, 400 from A to M, 1 200 from M to B. At equilibrium the 14-minute link stays empty
# (the other takes less with all of A to M's flow and more), the two links from M to B share their flow equally,
# and the flow x on the direct link solves t_ab(x) = t_am1(1 700 - x) + t_mb((2 500 - x) / 2).
def test_the_biconjugate_method_finds_the_equilibrium_of_five_links_with_one_left_empty():
    links = [
        ("am0", "A", "M", 14.0, 1200.0, 0.15, 4.0),
        ("am1", "A", "M", 10.0, 800.0, 0.15, 4.0),
        ("mb0", "M", "B", 7.0, 600.0, 0.15, 4.0),
        ("mb1", "M", "B", 7.0, 600.0, 0.15, 4.0),
        ("ab", "A", "B", 18.0, 900.0, 0.15, 4.0),
    ]
    case = case_of(links, [("A", "B", 1300.0), ("A", "M", 400.0), ("M", "B", 1200.0)])
    root = bisect(lambda x: bpr(18.0, x, 900.0) - bpr(10.0, 1700.0 - x, 800.0) - bpr(7.0, (2500.0 - x) / 2, 600.0), 0.0, 1300.0)
    result = run(case, method="biconjugate_frank_wolfe", gap=1e-12, max_iterations=500)
    assert flows(result)["ab"] == pytest.approx(root, rel=1e-6)


def test_the_slope_of_the_delay_function_by_hand():
    # t = 10 * (1 + 0.15 * (x / 1 000) ** 4): t' = 10 * 0.15 * 4 * (x / 1 000) ** 3 / 1 000 = 0.00075 min per veh/h
    # at x = 500. With beta = 2 on a capacity of 500 at x = 250: 10 * 0.15 * 2 * 0.5 / 500 = 0.003.
    slope = costs.link_time_slope(10.0, np.array([500.0, 250.0]), np.array([1000.0, 500.0]), 0.15, np.array([4.0, 2.0]))
    assert slope == pytest.approx([0.00075, 0.003], rel=1e-12)


def test_the_time_of_a_link_without_a_capacity_has_no_slope():
    assert costs.link_time_slope(10.0, np.array([500.0]), np.array([np.nan]), 0.15, 4.0).tolist() == [0.0]


def test_the_biconjugate_method_finds_the_same_two_link_equilibrium():
    result = run(two_links(10.0, 12.0), method="biconjugate_frank_wolfe", gap=1e-12)
    assert flows(result)["one"] == pytest.approx(unequal_root(), rel=1e-6)


def total_minutes(result):
    return float((result.links["flow"] * result.links["time_min"]).sum())


# The system optimum of two links: 10 and 12 min, capacities 1 000 and 3 000, 4 000 veh/h. The total time
# x * t1(x) + (4 000 - x) * t2(4 000 - x) is least where one more vehicle adds the same on both links:
# t1 + x * t1' = 10 * (1 + 0.75 * (x / 1 000) ** 4) on link one, 12 * (1 + 0.75 * (q / 3 000) ** 4) on link two.
def two_link_optimum():
    return bisect(lambda x: 10.0 * (1 + 0.75 * (x / 1000.0) ** 4) - 12.0 * (1 + 0.75 * ((4000.0 - x) / 3000.0) ** 4), 0.0, 4000.0)


def test_the_system_optimum_of_two_links_equalises_the_time_a_vehicle_adds():
    result = run(two_links(10.0, 12.0), objective="system", gap=1e-12)
    assert flows(result)["one"] == pytest.approx(two_link_optimum(), rel=1e-6)


def test_the_objective_of_a_system_optimum_is_the_total_time():
    x = two_link_optimum()
    total = x * bpr(10.0, x, 1000.0) + (4000.0 - x) * bpr(12.0, 4000.0 - x, 3000.0)
    result = run(two_links(10.0, 12.0), objective="system", gap=1e-12)
    assert result.iterations["objective"].iloc[-1] == pytest.approx(total, rel=1e-9)


def test_the_system_optimum_takes_less_total_time_than_the_equilibrium():
    equilibrium_total = total_minutes(run(two_links(10.0, 12.0), gap=1e-12))
    assert total_minutes(run(two_links(10.0, 12.0), objective="system", gap=1e-12)) < equilibrium_total


# Sioux Falls: the case of the next three tests and of the validation tests (in test_equilibrium_validation.py).

@pytest.fixture(scope="module")
def sioux_falls():
    return omn.convert.from_tntp(
        SIOUX_FALLS / "SiouxFalls_net.tntp",
        SIOUX_FALLS / "SiouxFalls_trips.tntp",
        SIOUX_FALLS / "SiouxFalls_node.tntp",
        SIOUX_FALLS / "SiouxFalls_flow.tntp",
    )


def watched(case, iterations, method="frank_wolfe"):  # noqa: the flows of every iteration are kept
    """A run of a fixed number of iterations (gap 0), with what each iteration saw: its flows and numbers."""
    graph = mode_graph(case.network, "car")
    rows, _, _ = demand_rows(case.demand, case.classes, "car", graph, {})
    seen = []
    started = time.perf_counter()

    def watch(n, x, numbers):
        seen.append({"iteration": n, "flow": x["everyone"].copy(), "seconds": time.perf_counter() - started, **numbers})

    equilibrium(case.network, case.classes, graph, rows, settings_of("car", {"routes": "shortest", "gap": 0.0, "max_iterations": iterations, "method": method}), watch)
    return seen


def test_a_biconjugate_runs_moves_are_nearly_conjugate_to_the_move_before_the_last(sioux_falls):
    """The moves of a run, x(k+1) - x(k), on Sioux Falls: the cosine between a move and the move two before it,
    weighted by the slope of the links' times at the flows the move starts from, is near zero. (It is not exactly
    zero: the two earlier moves were conjugate at the slopes of the iteration before. Measured: a median of 0.0006
    over 117 moves; with the point before the last left out, 0.37.)"""
    links = sioux_falls.network.links
    x = [one["flow"] for one in watched(sioux_falls, 120, method="biconjugate_frank_wolfe")]
    cosines = []
    for k in range(2, len(x) - 1):
        slope = costs.link_time_slope(links["car_time_min"], x[k], links["capacity_veh_h"], links["bpr_alpha"], links["bpr_beta"])
        move, before = x[k + 1] - x[k], x[k - 1] - x[k - 2]
        cosines.append(abs(np.sum(move * slope * before)) / np.sqrt(np.sum(move * slope * move) * np.sum(before * slope * before)))
    assert np.median(cosines) < 0.05


def test_a_run_stopped_above_its_gap_warns_once(sioux_falls):
    with pytest.warns(omn.TableWarning, match="^gap_not_reached: 1 ") as caught:
        result = omn.assign(sioux_falls.network, sioux_falls.demand, mode="car", routes="shortest", max_iterations=3)
    assert len(caught) == 1 and result.record["warnings"]["gap_not_reached"] == 1


def test_the_record_holds_the_final_gap(sioux_falls):
    result = run(sioux_falls, max_iterations=3)
    assert result.record["found"]["gap"] == result.iterations["gap"].iloc[-1]


def numbers(table):
    """A table's numeric columns as bytes, without the run time, and its other columns as lists."""
    table = table.drop(columns=["seconds"], errors="ignore")
    numeric = table.select_dtypes("number")
    return numeric.to_numpy(dtype=float).tobytes(), table.drop(columns=numeric.columns).to_numpy().tolist()


# Determinism, on the 60 zones of test_assign.py: their trips are not round numbers, so that sums added in another
# order would differ in their last bits (Sioux Falls's trips are whole hundreds, whose sums are the same in any order).

@pytest.mark.parametrize("method", ["frank_wolfe", "biconjugate_frank_wolfe", "msa"])
@pytest.mark.parametrize("threads", [2, 8])
def test_an_equilibrium_is_identical_at_any_number_of_threads(sixty_zones, method, threads):
    one = run(sixty_zones, method=method, max_iterations=50, threads=1)
    other = run(sixty_zones, method=method, max_iterations=50, threads=threads)
    assert all(numbers(getattr(one, name)) == numbers(getattr(other, name)) for name in ("links", "link_classes", "skims", "iterations"))


def test_an_equilibrium_is_identical_over_two_runs(sixty_zones):
    one, other = run(sixty_zones, max_iterations=50), run(sixty_zones, max_iterations=50)
    assert all(numbers(getattr(one, name)) == numbers(getattr(other, name)) for name in ("links", "link_classes", "skims", "iterations"))


# Refusals.

def test_a_class_that_does_not_pay_for_time_is_refused_under_congestion():
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 0.0, "cost_per_eur": 1.0}}})
    with pytest.raises(ValueError, match="car time"):
        run(two_links(classes=classes, class_id="c"))


@pytest.mark.parametrize("column", ["bpr_alpha", "bpr_beta"])
def test_a_links_own_delay_parameter_below_zero_is_refused_by_the_links_name(column):
    values = {"bpr_alpha": 0.15, "bpr_beta": 4.0, column: -1.0}
    links = [("one", "A", "B", 10.0, 1000.0, 0.15, 4.0), ("two", "A", "B", 10.0, 3000.0, values["bpr_alpha"], values["bpr_beta"])]
    with pytest.raises(ValueError, match=f"{column} of link 'two'"):
        run(case_of(links, [("A", "B", 4000.0)]))


@pytest.mark.parametrize("setting", [{"method": "newton"}, {"objective": "selfish"}, {"max_iterations": 0}, {"gap": -1.0}, {"bpr_beta": -4.0}])
def test_a_setting_out_of_its_range_is_refused(setting):
    with pytest.raises(ValueError, match=next(iter(setting))):
        run(two_links(), **setting)
