"""Link times and class costs: every expected value is worked out by hand from the rule it tests."""

import math

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn
from openmobinet import costs

NODES = pd.DataFrame({"node_id": ["a", "b"], "x_m": [0.0, 1000.0], "y_m": [0.0, 0.0]})


def network(links, **parameters):
    """A network of two nodes 1 000 m apart with the given links from a to b (their length is 1 000 m unless given)."""
    rows = [{"link_id": str(i), "upstream": "a", "downstream": "b", **link} for i, link in enumerate(links)]
    return omn.Network.from_tables(NODES, pd.DataFrame(rows), **parameters)


def test_a_car_link_takes_its_length_over_its_speed():
    # 1 000 m at 30 km/h: 1 / 30 h = 2 min.
    assert costs.free_flow_min(network([{"modes": "car", "car_speed_km_h": 30.0}]), "car")[0] == pytest.approx(2.0, rel=1e-12)


def test_a_given_time_wins_over_length_and_speed():
    link = {"modes": "car", "car_speed_km_h": 30.0, "car_time_min": 7.0}
    assert costs.free_flow_min(network([link]), "car")[0] == 7.0


def test_a_bike_link_takes_the_networks_bike_speed():
    # 1 000 m at the default bike_speed of 15 km/h: 4 min; at bike_speed = 30 km/h: 2 min.
    assert costs.free_flow_min(network([{"modes": "bike"}]), "bike")[0] == pytest.approx(4.0, rel=1e-12)
    assert costs.free_flow_min(network([{"modes": "bike"}], bike_speed=30.0), "bike")[0] == pytest.approx(2.0, rel=1e-12)


def test_a_links_own_bike_speed_wins_over_the_networks():
    # 1 000 m at 20 km/h: 3 min.
    link = {"modes": "bike", "bike_speed_km_h": 20.0}
    assert costs.free_flow_min(network([link]), "bike")[0] == pytest.approx(3.0, rel=1e-12)


def test_a_walk_link_takes_the_networks_walk_speed():
    # 1 000 m at the default walk_speed of 4.8 km/h: 12.5 min; at walk_speed = 6 km/h: 10 min.
    assert costs.free_flow_min(network([{"modes": "walk"}]), "walk")[0] == pytest.approx(12.5, rel=1e-12)
    assert costs.free_flow_min(network([{"modes": "walk"}], walk_speed=6.0), "walk")[0] == pytest.approx(10.0, rel=1e-12)


def test_a_link_has_no_time_for_a_mode_it_does_not_serve():
    assert math.isnan(costs.free_flow_min(network([{"modes": "bike"}]), "walk")[0])


def test_the_delay_function_at_capacity_adds_alpha_times_the_free_flow_time():
    # t = 10 * (1 + 0.15 * (1000 / 1000) ** 4) = 11.5 min; at twice the capacity 10 * (1 + 0.15 * 16) = 34 min.
    time = costs.link_time(np.array([10.0, 10.0]), np.array([1000.0, 2000.0]), np.array([1000.0, 1000.0]), 0.15, 4.0)
    assert time == pytest.approx([11.5, 34.0], rel=1e-12)


def test_a_link_without_a_capacity_has_no_congestion():
    time = costs.link_time(np.array([10.0]), np.array([5000.0]), np.array([np.nan]), 0.15, 4.0)
    assert time[0] == 10.0


def test_a_link_with_a_capacity_of_zero_has_no_congestion():
    time = costs.link_time(np.array([10.0, 10.0]), np.array([0.0, 500.0]), np.array([0.0, 0.0]), 0.15, 4.0)
    assert time.tolist() == [10.0, 10.0]


def test_the_delay_function_takes_plain_numbers():
    # 10 * (1 + 0.15 * (500 / 1000) ** 4) = 10 * 1.009375 = 10.09375 min; and a capacity of 0 gives the free-flow time.
    assert float(costs.link_time(10.0, 500.0, 1000.0, 0.15, 4.0)) == pytest.approx(10.09375, rel=1e-12)
    assert float(costs.link_time(10.0, 500.0, 0.0, 0.15, 4.0)) == 10.0


def test_a_time_only_class_costs_the_time_in_minutes():
    net = network([{"modes": "car", "car_time_min": 7.0}])
    assert costs.class_cost(net, omn.Classes(), "everyone", "car", costs.free_flow_min(net, "car"))[0] == 7.0


def test_a_cost_is_the_sum_of_coefficient_times_attribute():
    # 0.1 per minute * 4 min (1 000 m by bike at 15 km/h) + 0.002 per metre of stress * 500 m = 0.4 + 1.0 = 1.4.
    net = network([{"modes": "bike", "stress_m": 500.0}])
    classes = omn.Classes({"c": {"coefficients": {"bike_ride_min": 0.1, "bike.stress_m": 0.002}}})
    assert costs.class_cost(net, classes, "c", "bike", costs.free_flow_min(net, "bike"))[0] == pytest.approx(1.4, rel=1e-12)


def test_an_attribute_of_another_mode_does_not_enter_the_cost():
    # The class's car coefficient on stress_m is not paid by its bikes: 0.1 * 4 min = 0.4.
    net = network([{"modes": "bike", "stress_m": 500.0}])
    classes = omn.Classes({"c": {"coefficients": {"bike_ride_min": 0.1, "car.stress_m": 0.002}}})
    assert costs.class_cost(net, classes, "c", "bike", costs.free_flow_min(net, "bike"))[0] == pytest.approx(0.4, rel=1e-12)


def test_money_is_paid_on_the_toll_column():
    # 0.1 per minute * 10 min + 0.6 per euro * 2.5 euros = 1.0 + 1.5 = 2.5.
    net = network([{"modes": "car", "car_time_min": 10.0, "toll_eur": 2.5}])
    classes = omn.Classes({"c": {"coefficients": {"car_drive_min": 0.1, "money_eur": 0.6}}})
    assert costs.class_cost(net, classes, "c", "car", costs.free_flow_min(net, "car"))[0] == pytest.approx(2.5, rel=1e-12)


def test_a_barred_link_costs_infinity_for_its_class_only():
    net = network([{"modes": "car", "car_time_min": 10.0, "no_trucks": True}, {"modes": "car", "car_time_min": 10.0, "no_trucks": False}])
    classes = omn.Classes({"truck": {"barred": "no_trucks"}, "car": {}})
    time = costs.free_flow_min(net, "car")
    assert costs.class_cost(net, classes, "truck", "car", time).tolist() == [math.inf, 10.0]
    assert costs.class_cost(net, classes, "car", "car", time).tolist() == [10.0, 10.0]


def test_a_coefficient_on_a_column_the_links_do_not_have_is_refused():
    net = network([{"modes": "bike"}])
    classes = omn.Classes({"c": {"coefficients": {"bike_ride_min": 1.0, "bike.stress_m": 0.002}}})
    with pytest.raises(ValueError, match="stress_m"):
        costs.class_cost(net, classes, "c", "bike", costs.free_flow_min(net, "bike"))
