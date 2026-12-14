"""`Classes`: the default class, time-only coefficients, missing coefficients, reading TOML, the table."""

import pytest

import openmobinet as omn
from openmobinet.classes import COEFFICIENTS

# openmobisim's sixteen coefficients, in its order (its loop crate's README, the paragraph on choosing), under the
# names of openmobinet: its one coefficient on euros is two here (`transit_fare_eur`, `cost_per_eur`), and its
# alternative-specific constants are named `asc_<mode>`.
OPENMOBISIM_ORDER = [
    "car_drive_min",
    "bike_ride_min",
    "walk_min",
    "transit_in_vehicle_min",
    "transit_access_min",
    "transit_egress_min",
    "transit_first_wait_min",
    "transit_transfer_wait_min",
    "transit_transfer_walk_min",
    "transit_transfers",
    "transit_fare_eur",
    "cost_per_eur",
    "car_ln_path_size",
    "asc_car",
    "asc_bike",
    "asc_walk",
    "asc_transit",
]
# The times in minutes that a time-only class weighs by 1: drive, ride, walk, in-vehicle, and the transit walks and
# waits.
TIMES = [
    "car_drive_min",
    "bike_ride_min",
    "walk_min",
    "transit_in_vehicle_min",
    "transit_access_min",
    "transit_egress_min",
    "transit_first_wait_min",
    "transit_transfer_wait_min",
    "transit_transfer_walk_min",
]


def test_the_names_are_in_openmobisims_order_then_the_bike_walk_and_transit_path_sizes():
    assert list(COEFFICIENTS) == [*OPENMOBISIM_ORDER, "bike_ln_path_size", "walk_ln_path_size", "transit_ln_path_size"]


def test_the_default_is_one_class_everyone():
    assert omn.Classes().ids == ["everyone"]


def test_a_class_without_coefficients_is_time_only():
    coefficients = omn.Classes({"everyone": {}})["everyone"]["coefficients"]
    assert {name for name, value in coefficients.items() if value == 1.0} == set(TIMES)
    assert {name for name, value in coefficients.items() if value != 1.0} == set(COEFFICIENTS) - set(TIMES)
    assert all(coefficients[name] == 0.0 for name in set(COEFFICIENTS) - set(TIMES))


def test_a_coefficient_not_given_is_zero():
    coefficients = omn.Classes({"rich": {"coefficients": {"cost_per_eur": 0.2}}})["rich"]["coefficients"]
    assert coefficients["cost_per_eur"] == 0.2
    assert all(coefficients[name] == 0.0 for name in COEFFICIENTS if name != "cost_per_eur")


def test_a_class_can_switch_the_path_size_of_transit_routes_on():
    coefficients = omn.Classes({"one": {"coefficients": {"transit_ln_path_size": -1.0}}})["one"]["coefficients"]
    assert coefficients["transit_ln_path_size"] == -1.0


def test_a_link_column_can_be_a_coefficient():
    coefficients = omn.Classes({"cyclist": {"coefficients": {"bike.stress_m": 0.01}}})["cyclist"]["coefficients"]
    assert coefficients["bike.stress_m"] == 0.01


def test_an_unknown_coefficient_stops_the_work():
    with pytest.raises(ValueError, match="'car_drive_mins'"):
        omn.Classes({"everyone": {"coefficients": {"car_drive_mins": 1.0}}})


def test_an_unknown_key_of_a_class_stops_the_work():
    # A misspelt `coefficients` would otherwise make the class time-only without a word.
    with pytest.raises(ValueError, match="'coeficients'"):
        omn.Classes({"everyone": {"coeficients": {"cost_per_eur": 0.2}}})


def test_the_car_equivalent_is_1_and_nothing_is_barred_by_default():
    one = omn.Classes()["everyone"]
    assert (one["car_equivalent"], one["barred"]) == (1.0, None)


def test_from_toml_reads_the_classes_table(tmp_path):
    path = tmp_path / "classes.toml"
    path.write_text(
        '[classes."truck"]\ncar_equivalent = 2.5\nbarred = "no_trucks"\n'
        '[classes."truck".coefficients]\ncar_drive_min = 1.2\ncost_per_eur = 0.1\n'
    )
    truck = omn.Classes.from_toml(path)["truck"]
    assert (truck["car_equivalent"], truck["barred"]) == (2.5, "no_trucks")
    assert (truck["coefficients"]["car_drive_min"], truck["coefficients"]["cost_per_eur"]) == (1.2, 0.1)


def test_the_table_has_one_row_per_class_and_a_column_per_coefficient():
    table = omn.Classes({"a": {}, "b": {"coefficients": {"bike.stress_m": 0.5}}}).table()
    assert table["class_id"].tolist() == ["a", "b"]
    assert set(COEFFICIENTS) | {"bike.stress_m", "car_equivalent", "barred", "class_id"} == set(table.columns)
    assert table["bike.stress_m"].tolist() == [0.0, 0.5]
