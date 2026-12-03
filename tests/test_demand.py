"""`Demand`: its required columns, its matrix, its summary and its changes, on a hand-made table of three zones."""

import pandas as pd
import pytest

import openmobinet as omn

pytestmark = pytest.mark.filterwarnings("ignore::openmobinet.TableWarning")  # tested in test_warnings.py


def network():
    nodes = pd.DataFrame({"node_id": ["a", "b", "c"], "x_m": [0.0, 100.0, 200.0], "y_m": [0.0, 0.0, 0.0]})
    links = pd.DataFrame(
        {"link_id": ["ab", "bc"], "upstream": ["a", "b"], "downstream": ["b", "c"], "modes": ["car;walk"] * 2}
    )
    zones = pd.DataFrame({"zone_id": ["A", "B", "C"], "node_id": ["a", "b", "c"]})
    return omn.Network.from_tables(nodes, links, zones)


def table():
    """Commuters by car: A to B 10, A to C 5, B to B 2 (inside one zone); commuters by car or walk: A to B 4;
    shoppers by walk: B to C 3. In all 24 trips per hour."""
    return pd.DataFrame(
        [
            ("A", "B", "commuter", "car", 10.0),
            ("A", "C", "commuter", "car", 5.0),
            ("B", "B", "commuter", "car", 2.0),
            ("A", "B", "commuter", "car;walk", 4.0),
            ("B", "C", "shopper", "walk", 3.0),
        ],
        columns=["origin", "destination", "class_id", "modes", "trips_per_h"],
    )


def demand():
    return omn.Demand.from_table(table(), network())


def test_a_missing_column_names_the_table_and_the_column():
    with pytest.raises(ValueError, match="demand: the column 'class_id' is missing"):
        omn.Demand.from_table(table().drop(columns="class_id"), network())


def test_the_matrix_sums_the_rows_of_each_pair():
    # A to B: 10 + 4 = 14; A to C: 5; B to B: 2; B to C: 3; every other pair 0.
    expected = pd.DataFrame(
        [[0.0, 14.0, 5.0], [0.0, 2.0, 3.0], [0.0, 0.0, 0.0]],
        index=pd.Index(["A", "B", "C"], name="origin"),
        columns=pd.Index(["A", "B", "C"], name="destination"),
    )
    pd.testing.assert_frame_equal(demand().matrix(), expected)


def test_the_matrix_of_one_class():
    # Shoppers: only B to C, 3 trips per hour.
    matrix = demand().matrix(class_id="shopper")
    assert matrix.loc["B", "C"] == 3.0 and matrix.to_numpy().sum() == 3.0


def test_the_summary_by_class_and_set_of_modes():
    # commuter car: 3 rows, 17 trips, zones A, B, C, 2 inside B; commuter car;walk: 1 row, 4 trips, zones A, B;
    # shopper walk: 1 row, 3 trips, zones B, C; all: 5 rows, 24 trips, 3 zones, 2 inside one zone.
    summary = demand().summary()
    assert [tuple(row) for row in summary.itertuples(index=False)] == [
        ("commuter", "car", 3, 17.0, 3, 2.0),
        ("commuter", "car;walk", 1, 4.0, 2, 0.0),
        ("shopper", "walk", 1, 3.0, 2, 0.0),
        ("all", "all", 5, 24.0, 3, 2.0),
    ]


def test_scale_multiplies_every_row_and_leaves_the_original():
    before = demand()
    after = before.scale(1.5)
    assert after.table["trips_per_h"].tolist() == [15.0, 7.5, 3.0, 6.0, 4.5]
    assert before.table["trips_per_h"].sum() == 24.0


def test_replace_reads_another_table_on_the_same_network():
    after = demand().replace(table().iloc[:1])
    assert after.table["trips_per_h"].tolist() == [10.0] and after.network is not None


def test_the_table_returned_is_a_copy():
    held = demand()
    the_table = held.table
    the_table.loc[0, "trips_per_h"] = 0.0
    assert held.table.loc[0, "trips_per_h"] == 10.0
