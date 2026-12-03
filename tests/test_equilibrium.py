"""User equilibrium and system optimum of cars: every expected value is a hand value, a root found in the test, or
a published result (Sioux Falls: Transportation Networks for Research, best-known flows and objective).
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
from openmobinet.assign import demand_rows, equilibrium, line_search, relative_gap, settings_of
from openmobinet.graph import mode_graph

SIOUX_FALLS = Path(__file__).parent / "fixtures" / "sioux_falls"
#: The published objective of Sioux Falls's user equilibrium, times in minutes, in 100 000 vehicle minutes.
PUBLISHED_OBJECTIVE = 42.31335287107440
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
        return omn.assign(case.network, case.demand, case.classes, mode="car", **settings)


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
            "a": {"coefficients": {"car_drive_min": 1.0, "money_eur": 1.0}},
            "b": {"coefficients": {"car_drive_min": 3.0, "money_eur": 1.0}},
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
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "money_eur": 1.0}}})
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
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 1.0, "money_eur": 1.0}}})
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
    result = omn.assign(two_links(10.0, 12.0).network, two_links(10.0, 12.0).demand, mode="car", gap=0.5, max_iterations=2)
    assert "gap_not_reached" not in result.record["warnings"]


def test_the_record_of_an_equilibrium_holds_the_settings_of_the_congestion():
    settings = run(two_links(), max_iterations=7, threads=1).record["settings"]
    assert settings == {
        "routes": "least_cost", "congestion": True, "method": "frank_wolfe", "objective": "user", "bpr_alpha": 0.15,
        "bpr_beta": 4.0, "max_iterations": 7, "gap": 1e-4, "threads": 1,
    }  # fmt: skip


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
            "car": {"coefficients": {"car_drive_min": 1.0, "money_eur": 1.0}},
            "truck": {"car_equivalent": 3.0, "coefficients": {"car_drive_min": 1.0, "money_eur": 0.25}},
        }
    )
    links = [("one", "A", "B", 10.0, 1000.0, 0.15, 4.0), ("two", "A", "B", 9.0, 1000.0, 0.15, 4.0)]
    case = case_of(links, [("A", "B", "car", 1500.0), ("A", "B", "truck", 300.0)], classes)
    network = case.network.with_column("toll_eur", [0.0, 2.0])
    return omn.Case("cars and trucks", network, omn.Demand.from_table(case.demand.table, network), classes)


def class_flows(result):
    return result.link_classes.set_index(["link_id", "class_id"])["flow"].to_dict()


def test_cars_split_until_the_toll_is_worth_the_time_and_trucks_take_the_tolled_link():
    root = bisect(lambda x: bpr(10.0, x, 1000.0) - bpr(9.0, 2400.0 - x, 1000.0) - 2.0, 0.0, 1500.0)
    result = run(cars_and_trucks(), gap=1e-12)
    expected = {("one", "car"): root, ("two", "car"): 1500.0 - root, ("one", "truck"): 0.0, ("two", "truck"): 300.0}
    assert class_flows(result) == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_the_objective_weighs_each_classs_other_costs_by_its_car_equivalent():
    # At the equilibrium above, with x cars on link one: the two integrals 10 * q * (1 + 0.03 * (q / 1 000) ** 4)
    # at q = x and 9 * q * (1 + 0.03 * (q / 1 000) ** 4) at q = 2 400 - x car equivalents, plus the toll in each
    # class's minutes times its car equivalent: 2 * (1 500 - x) * 1 for the cars and 0.5 * 300 * 3 for the trucks.
    x = bisect(lambda x: bpr(10.0, x, 1000.0) - bpr(9.0, 2400.0 - x, 1000.0) - 2.0, 0.0, 1500.0)
    on_links = 10.0 * x * (1 + 0.03 * (x / 1000.0) ** 4) + 9.0 * (2400.0 - x) * (1 + 0.03 * ((2400.0 - x) / 1000.0) ** 4)
    expected = on_links + 2.0 * (1500.0 - x) + 0.5 * 300.0 * 3.0
    result = run(cars_and_trucks(), gap=1e-12)
    assert result.iterations["objective"].iloc[-1] == pytest.approx(expected, rel=1e-9)


def test_the_gap_counts_vehicles_not_car_equivalents():
    # After the first loading (above) all-or-nothing puts the cars on link two as well, at t2 + 2 against 17.59375,
    # and leaves the trucks there at t2 + 0.5. In vehicle minutes:
    # sum x * m = 1 500 * 17.59375 + 300 * (t2 + 0.5); sum y * m = 1 500 * (t2 + 2) + 300 * (t2 + 0.5).
    t2 = 9.0 * (1 + 0.15 * 0.9**4)
    of_flows, of_least = 1500 * 17.59375 + 300 * (t2 + 0.5), 1500 * (t2 + 2.0) + 300 * (t2 + 0.5)
    result = run(cars_and_trucks(), max_iterations=1)
    assert result.iterations["gap"].iloc[0] == pytest.approx((of_flows - of_least) / of_flows, rel=1e-12)


# A network on which the line search fails to converge when its slope counts vehicles where the objective counts
# car equivalents: three zones A, M, B; two links from A to M, two from M to B and one from A to B, with tolls;
# cars and trucks from A to B and from A to M; a truck counts as 10 cars.
def heavy_trucks(car_equivalent=10.0):
    classes = omn.Classes(
        {
            "car": {"coefficients": {"car_drive_min": 2.5, "money_eur": 1.0}},
            "truck": {"car_equivalent": car_equivalent, "coefficients": {"car_drive_min": 0.25, "money_eur": 1.0}},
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


def test_frank_wolfe_converges_when_a_truck_counts_as_ten_cars():
    """Two tiers: the gap after 1 000 iterations is smaller than after 100, and under 0.01. (Measured: 0.008 and
    0.001; a slope that counts vehicles outside the delay function leaves it at 0.95.)"""
    after_100, after_1000 = (run(heavy_trucks(), gap=0.0, max_iterations=n).iterations["gap"].iloc[-1] for n in (100, 1000))
    print(f"a truck of 10 cars, Frank-Wolfe: gap {after_100:.2e} after 100 iterations, {after_1000:.2e} after 1 000")
    assert after_1000 < after_100 and after_1000 < 0.01


def test_the_objective_falls_at_every_step_when_car_equivalents_differ():
    objective = run(heavy_trucks(), gap=0.0, max_iterations=200).iterations["objective"].to_numpy()
    assert (np.diff(objective) <= 1e-9 * objective[:-1]).all()


def test_the_relative_gap_of_two_sums_by_hand():
    # 100 vehicle minutes travelled, 90 on the least-cost routes: a tenth could be saved.
    assert relative_gap(100.0, 90.0) == pytest.approx(0.1, rel=1e-12)


def test_a_gap_below_zero_by_rounding_is_zero():
    assert relative_gap(100.0, 100.00000000000003) == 0.0


def test_a_gap_well_below_zero_is_left_to_be_seen():
    # Least-cost routes cannot cost more than the routes travelled: 1 % more would be a fault, not rounding.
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
        result = omn.assign(case.network, case.demand, mode="car", max_iterations=5)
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
    # No bpr_alpha and bpr_beta on the links; the run gives alpha 1 and beta 1: t = t0 * (1 + x / c).
    # 10 * (1 + x / 1 000) = 10 * (1 + (4 000 - x) / 3 000) gives x = 1 000.
    links = [("one", "A", "B", 10.0, 1000.0, np.nan, np.nan), ("two", "A", "B", 10.0, 3000.0, np.nan, np.nan)]
    result = run(case_of(links, [("A", "B", 4000.0)]), gap=1e-12, bpr_alpha=1.0, bpr_beta=1.0)
    assert result.links["time_min"].tolist() == pytest.approx([20.0, 20.0], rel=1e-6)


# The line search.

def test_the_line_search_finds_the_zero_of_the_slope():
    assert line_search(lambda s: s - 0.3) == pytest.approx(0.3, abs=1e-12)


def test_the_line_search_steps_fully_when_the_slope_is_still_negative_at_one():
    assert line_search(lambda s: s - 2.0) == 1.0


def test_the_line_search_does_not_move_when_the_slope_is_positive_at_zero():
    assert line_search(lambda s: s + 0.1) == 0.0


# The network of Braess (1968) with affine costs, through the delay function with alpha = 1, beta = 1 and
# capacity = free-flow time / slope: s -> a and b -> t cost 1 + 10 x, a -> t and s -> b cost 50 + x, the bridge
# a -> b costs 10 + x; 6 vehicles per hour from s to t.
#
# Without the bridge: 3 on each route, each costing 1 + 30 + 50 + 3 = 84.
# With the bridge, routes s-a-t and s-b-t carry f each and s-a-b-t carries g = 6 - 2 f. Their costs are
# 51 + 11 f + 10 g and 12 + 20 f + 21 g; equal when 39 = 9 f + 11 g = 66 - 13 f: f = 27 / 13, g = 24 / 13, and the
# cost is 51 + (297 + 240) / 13 = 1 200 / 13 = 92.31, worse for everyone than 84.
# System optimum with the bridge: at f = 3, g = 0 a vehicle more on an outer route adds (1 + 20 * 3) + (50 + 2 * 3)
# = 117 and one on the bridge route adds 61 + 10 + 61 = 132, so the bridge stays unused and the total is 6 * 84 = 504.
BRAESS = [
    ("s-a", "s", "a", 1.0, 0.1, 1.0, 1.0),
    ("a-t", "a", "t", 50.0, 50.0, 1.0, 1.0),
    ("s-b", "s", "b", 50.0, 50.0, 1.0, 1.0),
    ("b-t", "b", "t", 1.0, 0.1, 1.0, 1.0),
    ("bridge", "a", "b", 10.0, 10.0, 1.0, 1.0),
]


def braess(bridge=True, **settings):
    case = case_of(BRAESS, [("s", "t", 6.0)])
    network = case.network if bridge else case.network.close("bridge")
    settings = {"gap": 1e-12, "max_iterations": 5000, **settings}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign(network, omn.Demand.from_table(case.demand.table, network), mode="car", **settings)


def total_minutes(result):
    return float((result.links["flow"] * result.links["time_min"]).sum())


def test_braess_without_the_bridge_splits_in_two():
    assert flows(braess(bridge=False)).to_dict() == pytest.approx({"s-a": 3.0, "a-t": 3.0, "s-b": 3.0, "b-t": 3.0}, rel=1e-6)


def test_braess_without_the_bridge_costs_84():
    assert braess(bridge=False).skims["cost"].tolist() == pytest.approx([84.0], rel=1e-6)


def test_braess_with_the_bridge_puts_24_thirteenths_on_it():
    expected = {"s-a": 51 / 13, "a-t": 27 / 13, "s-b": 27 / 13, "b-t": 51 / 13, "bridge": 24 / 13}
    assert flows(braess()).to_dict() == pytest.approx(expected, rel=1e-6)


def test_braess_with_the_bridge_costs_1200_thirteenths():
    assert braess().skims["cost"].tolist() == pytest.approx([1200 / 13], rel=1e-6)


# At the system optimum the bridge ends unused, but the first loading (at the times a vehicle adds on empty links:
# 1 + 10 + 1 = 12 by the bridge) puts everything on it, and neither method ever takes a flow fully off a link: a
# step s leaves (1 - s) of it. The bridge's flow falls as one over the number of iterations (measured with Frank
# and Wolfe's method: 0.10 veh/h after 100, 0.0013 after 10 000; with successive averages it is 6 / n exactly).
# So these tests have two tiers: nearer after 10 000 iterations than after 100, and near enough.
@pytest.fixture(scope="module")
def system_optimum():
    return {n: braess(objective="system", gap=0.0, max_iterations=n) for n in (100, 10_000)}


def test_the_system_optimum_of_braess_empties_the_bridge_with_more_iterations(system_optimum):
    after_100, after_10000 = (flows(system_optimum[n])["bridge"] for n in (100, 10_000))
    print(f"Braess, system optimum, flow on the bridge: {after_100:.2e} after 100, {after_10000:.2e} after 10 000 iterations (of 6 veh/h)")
    assert after_10000 < after_100 and after_10000 < 0.005


def test_the_system_optimum_of_braess_nears_504_vehicle_minutes(system_optimum):
    after_100, after_10000 = (abs(total_minutes(system_optimum[n]) - 504.0) / 504.0 for n in (100, 10_000))
    print(f"Braess, system optimum, total time above 504 vehicle minutes: {after_100:.2e} after 100, {after_10000:.2e} after 10 000 iterations")
    assert after_10000 < after_100 and after_10000 < 1e-4


def test_the_system_optimum_reports_the_real_times_not_the_marginal_ones(system_optimum):
    # At 3 vehicles per hour s -> a takes 1 + 10 * 3 = 31 min; its marginal time would be 1 + 20 * 3 = 61.
    times = system_optimum[10_000].links.set_index("link_id")["time_min"]
    assert times["s-a"] == pytest.approx(31.0, rel=1e-3)


def test_the_equilibrium_of_braess_costs_1_0989_times_its_system_optimum(system_optimum):
    # 6 * 1 200 / 13 = 553.85 against 504: the ratio is 100 / 91.
    assert total_minutes(braess()) / total_minutes(system_optimum[10_000]) == pytest.approx(100 / 91, rel=1e-4)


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


# Sioux Falls.

@pytest.fixture(scope="module")
def sioux_falls():
    return omn.convert.from_tntp(
        SIOUX_FALLS / "SiouxFalls_net.tntp",
        SIOUX_FALLS / "SiouxFalls_trips.tntp",
        SIOUX_FALLS / "SiouxFalls_node.tntp",
        SIOUX_FALLS / "SiouxFalls_flow.tntp",
    )


def watched(case, iterations, method="frank_wolfe"):
    """A run of a fixed number of iterations (gap 0), with what each iteration saw: its flows and numbers."""
    graph = mode_graph(case.network, "car")
    rows, _, _ = demand_rows(case.demand, case.classes, "car", graph, {})
    seen = []
    started = time.perf_counter()

    def watch(n, x, numbers):
        seen.append({"iteration": n, "flow": x["everyone"].copy(), "seconds": time.perf_counter() - started, **numbers})

    equilibrium(case.network, case.classes, graph, rows, settings_of("car", {"gap": 0.0, "max_iterations": iterations, "method": method}), watch)
    return seen


def test_the_objective_at_the_published_flows_is_the_published_objective(sioux_falls):
    """This fixes the units: times in minutes, flows in vehicles per hour, the objective in 100 000 vehicle minutes."""
    links = sioux_falls.network.links
    integral = costs.time_integral(links["car_time_min"], links["reference_flow"], links["capacity_veh_h"], links["bpr_alpha"], links["bpr_beta"])
    assert integral.sum() / 1e5 == pytest.approx(PUBLISHED_OBJECTIVE, rel=1e-9)


@pytest.fixture(scope="module")
def first_200(sioux_falls):
    return watched(sioux_falls, 200)


def test_the_objective_never_falls_below_the_published_optimum(first_200):
    assert all(one["objective"] / 1e5 >= PUBLISHED_OBJECTIVE - 1e-9 for one in first_200)


def test_the_objective_less_the_gap_never_rises_above_the_published_optimum(first_200):
    """The objective at the flows less (sum x * m - sum y * m) is a lower bound of the optimum at every iteration."""
    bounds = [(one["objective"] - (one["cost_of_flows"] - one["cost_of_least"])) / 1e5 for one in first_200]
    assert all(bound <= PUBLISHED_OBJECTIVE + 1e-9 for bound in bounds)


@pytest.fixture(scope="module")
def link_errors(sioux_falls):
    """Frank and Wolfe's method for 30 000 iterations: the largest error of a link's flow against its published
    flow, |flow - published| / published over the 76 links, at 100, 1 000, 10 000 and 30 000 iterations."""
    published = sioux_falls.network.links["reference_flow"].to_numpy()
    errors = {}
    for one in watched(sioux_falls, 30_000):
        if one["iteration"] in (100, 1_000, 10_000, 30_000):
            error = np.abs(one["flow"] - published) / published
            errors[one["iteration"]] = float(error.max())
            print(
                f"Sioux Falls, Frank-Wolfe, iteration {one['iteration']:6d}: gap {one['gap']:.2e}, largest link error "
                f"{100 * error.max():.4f} %, mean {100 * error.mean():.4f} %, {one['seconds']:.1f} s"
            )
    return errors


def test_every_link_is_within_a_quarter_percent_of_its_published_flow_after_1000_iterations(link_errors):
    assert link_errors[1_000] < 0.0025


def test_every_link_is_within_a_hundredth_of_a_percent_of_its_published_flow_after_30000_iterations(link_errors):
    assert link_errors[30_000] < 0.0001


def test_frank_wolfe_reaches_a_gap_of_one_in_ten_thousand_within_5000_iterations(sioux_falls):
    started = time.perf_counter()
    result = run(sioux_falls, method="frank_wolfe", gap=1e-4, max_iterations=5000)
    seconds = time.perf_counter() - started
    print(f"Sioux Falls, Frank-Wolfe to a gap of 1e-4: {len(result.iterations)} iterations, {seconds:.2f} s")
    assert result.iterations["gap"].iloc[-1] <= 1e-4
    if TIME_BUDGETS:
        assert seconds < 2.0


def test_the_gap_of_successive_averages_falls_over_5000_iterations(sioux_falls):
    gaps = run(sioux_falls, method="msa", gap=1e-4, max_iterations=5000).iterations["gap"]
    print(f"Sioux Falls, successive averages: gap {gaps.iloc[0]:.2e} at iteration 1, {gaps.iloc[-1]:.2e} at iteration {len(gaps)}")
    assert gaps.iloc[-1] < gaps.iloc[0]


def test_a_run_stopped_above_its_gap_warns_once(sioux_falls):
    with pytest.warns(omn.TableWarning, match="^gap_not_reached: 1 ") as caught:
        result = omn.assign(sioux_falls.network, sioux_falls.demand, mode="car", max_iterations=3)
    assert len(caught) == 1 and result.record["warnings"]["gap_not_reached"] == 1


def test_the_record_holds_the_final_gap(sioux_falls):
    result = run(sioux_falls, max_iterations=3)
    assert result.record["found"]["gap"] == result.iterations["gap"].iloc[-1]


def numbers(table):
    """A table's numeric columns as bytes, without the run time, and its other columns as lists."""
    table = table.drop(columns=["seconds"], errors="ignore")
    numeric = table.select_dtypes("number")
    return numeric.to_numpy(dtype=float).tobytes(), table.drop(columns=numeric.columns).to_numpy().tolist()


@pytest.mark.parametrize("method", ["frank_wolfe", "msa"])
@pytest.mark.parametrize("threads", [2, 8])
def test_an_equilibrium_is_identical_at_any_number_of_threads(sioux_falls, method, threads):
    one = run(sioux_falls, method=method, max_iterations=50, threads=1)
    other = run(sioux_falls, method=method, max_iterations=50, threads=threads)
    assert all(numbers(getattr(one, name)) == numbers(getattr(other, name)) for name in ("links", "link_classes", "skims", "iterations"))


def test_an_equilibrium_is_identical_over_two_runs(sioux_falls):
    one, other = run(sioux_falls, max_iterations=50), run(sioux_falls, max_iterations=50)
    assert all(numbers(getattr(one, name)) == numbers(getattr(other, name)) for name in ("links", "link_classes", "skims", "iterations"))


# Refusals.

def test_a_class_that_does_not_pay_for_time_is_refused_under_congestion():
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 0.0, "money_eur": 1.0}}})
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
