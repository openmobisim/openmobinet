"""Each warning raised while reading tables, from a hand-made table: counted under its name, shown once.

The network: three nodes a, b, c in metres on a line 100 m apart, car links both ways between neighbours, zones
A on a and B on b. Each test changes one thing and counts by hand the cases it makes.
"""

import warnings

import pandas as pd
import pytest

import openmobinet as omn


def nodes():
    return pd.DataFrame({"node_id": ["a", "b", "c"], "x_m": [0.0, 100.0, 200.0], "y_m": [0.0, 0.0, 0.0]})


def links():
    return pd.DataFrame(
        {
            "link_id": ["ab", "ba", "bc", "cb"],
            "upstream": ["a", "b", "b", "c"],
            "downstream": ["b", "a", "c", "b"],
            "modes": ["car"] * 4,
            "car_speed_km_h": [50.0] * 4,
        }
    )


def zones():
    return pd.DataFrame({"zone_id": ["A", "B"], "node_id": ["a", "b"]})


def demand(rows):
    return pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"])


def network():
    return omn.Network.from_tables(nodes(), links(), zones())


def shown(name, record):
    """The messages shown for the warning `name`."""
    return [str(one.message) for one in record if str(one.message).startswith(f"{name}:")]


def read(make):
    """Run `make()` and return what it made and the TableWarnings it showed."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        made = make()
    return made, [one for one in record if issubclass(one.category, omn.TableWarning)]


def test_links_without_time():
    # Two car links lose their speed and give no time: 2 cases.
    table = links()
    table.loc[[0, 1], "car_speed_km_h"] = None
    made, record = read(lambda: omn.Network.from_tables(nodes(), table, zones()))
    assert made.warnings["links_without_time"] == 2
    assert len(shown("links_without_time", record)) == 1
    assert shown("links_without_time", record)[0].startswith("links_without_time: 2 ")


def test_links_of_unknown_node():
    # One more link, from c to a node x that the nodes table does not have: 1 case.
    extra = pd.DataFrame(
        {"link_id": ["cx"], "upstream": ["c"], "downstream": ["x"], "modes": ["car"], "car_speed_km_h": [50.0]}
    )
    made, record = read(lambda: omn.Network.from_tables(nodes(), pd.concat([links(), extra]), zones()))
    assert made.warnings["links_of_unknown_node"] == 1
    assert len(shown("links_of_unknown_node", record)) == 1
    assert "cx" in shown("links_of_unknown_node", record)[0]


def test_rows_of_unknown_zone():
    # Rows to a zone Q and from a zone R that the network does not have: 2 cases, left out; 1 row kept.
    table = demand(
        [("A", "B", "everyone", "car", 10.0), ("A", "Q", "everyone", "car", 5.0), ("R", "B", "everyone", "car", 1.0)]
    )
    made, record = read(lambda: omn.Demand.from_table(table, network()))
    assert made.warnings["rows_of_unknown_zone"] == 2
    assert len(shown("rows_of_unknown_zone", record)) == 1
    assert len(made.table) == 1


def test_rows_with_invalid_trips():
    # Rows of +100 and -40 trips per hour: 1 case, left out; the row of 100 kept.
    table = demand([("A", "B", "everyone", "car", 100.0), ("A", "B", "everyone", "car", -40.0)])
    made, record = read(lambda: omn.Demand.from_table(table, network()))
    assert made.warnings["rows_with_invalid_trips"] == 1
    assert len(shown("rows_with_invalid_trips", record)) == 1


def test_rows_with_invalid_trips_names_the_rows_origin_destination_and_value():
    table = demand([("A", "B", "everyone", "car", 100.0), ("B", "A", "everyone", "car", -40.0)])
    _, record = read(lambda: omn.Demand.from_table(table, network()))
    assert "B to A (-40 trips/h)" in shown("rows_with_invalid_trips", record)[0]


def test_rows_of_unknown_class():
    # The case's classes are the default, one class `everyone`; two rows are of the class `freight`: 2 cases.
    table = demand(
        [("A", "B", "everyone", "car", 10.0), ("A", "B", "freight", "car", 5.0), ("B", "A", "freight", "car", 5.0)]
    )
    the_network = network()
    the_demand = omn.Demand.from_table(table, the_network)
    made, record = read(lambda: omn.Case("hand", the_network, the_demand))
    assert made.warnings["rows_of_unknown_class"] == 2
    assert len(shown("rows_of_unknown_class", record)) == 1


def test_rows_inside_one_zone():
    # Rows from A to A (3 trips per hour) and from B to B (2): 2 cases, kept; a row A to A of 0 trips is no trip.
    table = demand(
        [
            ("A", "A", "everyone", "car", 3.0),
            ("B", "B", "everyone", "car", 2.0),
            ("A", "A", "other", "car", 0.0),
            ("A", "B", "everyone", "car", 1.0),
        ]
    )
    made, record = read(lambda: omn.Demand.from_table(table, network()))
    assert made.warnings["rows_inside_one_zone"] == 2
    assert len(shown("rows_inside_one_zone", record)) == 1
    assert len(made.table) == 4


def test_a_scaled_demand_shows_no_warning_again_and_keeps_the_count():
    # Rows from A to A (3 trips per hour) and from A to B (1): reading them warns of 1 row inside one zone. The demand
    # scaled by 2 has the same rows: nothing is shown again, and the count stays 1.
    table = demand([("A", "A", "everyone", "car", 3.0), ("A", "B", "everyone", "car", 1.0)])
    original, _ = read(lambda: omn.Demand.from_table(table, network()))
    made, record = read(lambda: original.scale(2.0))
    assert [str(one.message) for one in record] == [] and made.warnings == {"rows_inside_one_zone": 1}


def test_zones_without_node():
    # Zone C names no node, zone D names a node z that is not in the nodes table: 2 cases.
    table = pd.concat([zones(), pd.DataFrame({"zone_id": ["C", "D"], "node_id": [None, "z"]})])
    made, record = read(lambda: omn.Network.from_tables(nodes(), links(), table))
    assert made.warnings["zones_without_node"] == 2
    assert len(shown("zones_without_node", record)) == 1


def test_long_connectors():
    # Zone E at (100, 400) names no node; the nearest node, b, is 400 m away, beyond the largest length of 250 m:
    # it is taken anyway, 1 case.
    table = pd.concat([zones(), pd.DataFrame({"zone_id": ["E"], "x_m": [100.0], "y_m": [400.0]})])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        before = omn.Network.from_tables(nodes(), links(), table)
    made, record = read(lambda: before.connect())
    assert made.warnings["long_connectors"] == 1
    assert len(shown("long_connectors", record)) == 1
    assert made.connectors["length_m"].tolist() == [400.0, 400.0]  # hand: from (100, 400) to (100, 0)


@pytest.mark.parametrize(
    "table, misspelt",
    [("nodes", "Node_ID"), ("links", "capcity_veh_h"), ("zones", "nodeid"), ("demand", "trips_per_hour")],
)
def test_columns_unread(table, misspelt):
    # One extra column per table, a known column misspelt: 1 case.
    frames = {"nodes": nodes(), "links": links(), "zones": zones()}
    rows = demand([("A", "B", "everyone", "car", 10.0)])
    if table == "demand":
        rows[misspelt] = 1.0
    else:
        frames[table][misspelt] = frames[table].iloc[:, 0]
    made, record = read(
        lambda: omn.Demand.from_table(rows, omn.Network.from_tables(frames["nodes"], frames["links"], frames["zones"]))
    )
    counts = made.network.warnings if table != "demand" else made.warnings
    assert counts["columns_unread"] == 1
    assert len(shown("columns_unread", record)) == 1
    assert misspelt in shown("columns_unread", record)[0]


def test_a_warning_names_the_line_of_the_callers_own_code():
    # Built here through a converter-free path several calls deep: the warning is attributed to this file.
    table = pd.concat([zones(), pd.DataFrame({"zone_id": ["C"], "node_id": [None]})])
    _, record = read(lambda: omn.Network.from_tables(nodes(), links(), table))
    assert [one.filename for one in record] == [__file__]


def test_extra_columns_that_are_not_misspelt_are_carried_without_warning():
    # Columns of the GMNS Plus links and analysis columns: none is like a known column misspelt.
    table = links()
    for column in ("link_type", "toll", "dir_flag", "vdf_length_mi", "ref_volume", "stress_m", "reference_flow"):
        table[column] = 1.0
    made, record = read(lambda: omn.Network.from_tables(nodes(), table, zones()))
    assert made.warnings == {}
    assert "stress_m" in made.links.columns
