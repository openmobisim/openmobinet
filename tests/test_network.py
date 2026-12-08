"""`Network`: reading its tables, the errors that stop it, its copies, its changes, its summary and its check."""

import math

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn
from openmobinet.network import distance_m

# The warnings these tables raise are tested in test_warnings.py.
pytestmark = pytest.mark.filterwarnings("ignore::openmobinet.TableWarning")


def nodes():
    return pd.DataFrame({"node_id": ["a", "b", "c"], "x_m": [0.0, 300.0, 300.0], "y_m": [0.0, 0.0, 400.0]})


def links():
    return pd.DataFrame(
        {
            "link_id": ["ab", "ba", "bc", "cb"],
            "upstream": ["a", "b", "b", "c"],
            "downstream": ["b", "a", "c", "b"],
            "modes": ["car;bike"] * 4,
            "length_m": [300.0, 300.0, 400.0, 400.0],
            "car_speed_km_h": [50.0] * 4,
            "capacity_veh_h": [1800.0, 1800.0, 600.0, 600.0],
        }
    )


def zones():
    return pd.DataFrame({"zone_id": ["A", "C"], "node_id": ["a", "c"]})


def network(the_nodes=None, the_links=None, the_zones=None):
    return omn.Network.from_tables(
        nodes() if the_nodes is None else the_nodes,
        links() if the_links is None else the_links,
        zones() if the_zones is None else the_zones,
    )


# What stops the work: a ValueError naming the table and the column.


def test_a_missing_required_column_names_its_table_and_column():
    with pytest.raises(ValueError, match="links: the column 'modes' is missing"):
        omn.Network.from_tables(nodes(), links().drop(columns="modes"))


def test_a_repeated_identifier_names_its_table_and_column():
    with pytest.raises(ValueError, match="nodes: the identifier 'a' of the column 'node_id' is repeated"):
        omn.Network.from_tables(pd.concat([nodes(), nodes().iloc[:1]]), links())


def test_both_kinds_of_coordinates_stop_the_work():
    both = nodes().assign(lon_deg=4.0, lat_deg=52.0)
    with pytest.raises(ValueError, match="nodes: the columns lon_deg, lat_deg and x_m, y_m are both given"):
        omn.Network.from_tables(both, links())


def test_no_coordinates_stop_the_work():
    with pytest.raises(ValueError, match="nodes: the columns 'lon_deg' and 'lat_deg'"):
        omn.Network.from_tables(nodes().drop(columns=["x_m", "y_m"]), links())


# Two zones never share a node (the specification's zones row): zones A and A2 both on node a.
SHARED = pd.DataFrame({"zone_id": ["A", "C", "A2"], "node_id": ["a", "c", "a"]})


def test_two_zones_on_one_node_are_refused_naming_the_node_and_the_zones():
    with pytest.raises(ValueError, match="node 'a' has the zones 'A', 'A2'"):
        network(the_zones=SHARED)


def test_two_zones_on_one_node_are_refused_when_a_network_replaces_its_zones():
    with pytest.raises(ValueError, match="two zones never share a node"):
        network().replace(zones=SHARED)


def test_two_zones_naming_one_node_the_network_does_not_have_are_read():
    # Neither zone has a node yet: `connect` gives each a centroid of its own.
    apart = pd.DataFrame({"zone_id": ["A", "P", "Q"], "node_id": ["a", "x", "x"]})
    assert network(the_zones=apart).zones["zone_id"].tolist() == ["A", "P", "Q"]


# Reading.


def test_a_blank_identifier_in_a_text_column_is_refused():
    table = nodes().astype({"node_id": "str"})
    table.loc[0, "node_id"] = " "
    with pytest.raises(ValueError, match="nodes: the column 'node_id' has an empty identifier"):
        network(the_nodes=table)


def test_a_link_whose_modes_cell_is_missing_serves_no_mode():
    # Two walk links in a row, a to b and b to c, in a text column; the second's cell is missing: c is not reached.
    table = pd.DataFrame({"link_id": ["ab", "bc"], "upstream": ["a", "b"], "downstream": ["b", "c"], "modes": pd.Series(["walk", None], dtype="str")})
    points = pd.DataFrame({"node_id": ["a", "b", "c"], "x_m": [0.0, 100.0, 200.0], "y_m": 0.0})
    two = omn.Network.from_tables(points, table, pd.DataFrame({"zone_id": ["A", "C"], "node_id": ["a", "c"]}))
    skims = omn.skim(two, mode="walk").set_index(["origin", "destination"])
    assert np.isinf(skims.loc[("A", "C"), "cost"])


def test_identifiers_become_text():
    numbered = pd.DataFrame({"node_id": [1, 2], "x_m": [0.0, 1.0], "y_m": [0.0, 0.0]})
    numbered_links = pd.DataFrame({"link_id": [7], "upstream": [1], "downstream": [2], "modes": ["walk"]})
    built = omn.Network.from_tables(numbered, numbered_links)
    assert built.nodes["node_id"].tolist() == ["1", "2"]
    assert (built.links["link_id"].iloc[0], built.links["upstream"].iloc[0]) == ("7", "1")


def test_a_csv_files_identifiers_keep_their_spelling(tmp_path):
    (tmp_path / "nodes.csv").write_text("node_id,x_m,y_m\n007,0,0\n8,1,0\n")
    (tmp_path / "links.csv").write_text("link_id,upstream,downstream,modes\n01,007,8,walk\n")
    built = omn.Network.from_tables(tmp_path / "nodes.csv", tmp_path / "links.csv")
    assert built.nodes["node_id"].tolist() == ["007", "8"]
    assert built.links["link_id"].tolist() == ["01"]


def test_a_missing_length_in_metres_is_the_straight_line():
    # From a (0, 0) to c (300, 400): sqrt(300^2 + 400^2) = 500 m.
    extra = pd.DataFrame({"link_id": ["ac"], "upstream": ["a"], "downstream": ["c"], "modes": ["walk"]})
    built = network(the_links=pd.concat([links(), extra]))
    assert built.links.set_index("link_id").loc["ac", "length_m"] == 500.0


def test_a_missing_length_in_degrees_is_the_great_circle():
    # One degree of latitude along a meridian: 6 371 008.8 m * pi / 180 = 111 195.08 m.
    degrees = pd.DataFrame({"node_id": ["p", "q"], "lon_deg": [4.0, 4.0], "lat_deg": [52.0, 53.0]})
    line = pd.DataFrame({"link_id": ["pq"], "upstream": ["p"], "downstream": ["q"], "modes": ["walk"]})
    built = omn.Network.from_tables(degrees, line)
    assert built.links["length_m"].iloc[0] == pytest.approx(6_371_008.8 * math.pi / 180, rel=1e-12)


def test_the_distance_on_a_plane_is_euclids():
    assert distance_m(0.0, 0.0, 3.0, 4.0, degrees=False) == 5.0


def test_through_is_true_where_it_is_not_given():
    assert network().nodes["through"].tolist() == [True, True, True]


def test_through_is_true_where_its_cell_is_empty():
    # TABLES: `through` is optional and true by default; an empty cell is a value not given.
    given = nodes().assign(through=[True, None, False])
    assert network(the_nodes=given).nodes["through"].tolist() == [True, True, False]


def test_the_parameters_default_to_the_network_speeds():
    built = network()
    assert built.parameters == {"bike_speed": 15.0, "walk_speed": 4.8}


def test_the_tables_returned_are_copies():
    built = network()
    the_links, the_nodes = built.links, built.nodes
    the_links.loc[0, "capacity_veh_h"] = 1.0
    the_nodes.loc[0, "x_m"] = 99.0
    assert built.links.loc[0, "capacity_veh_h"] == 1800.0 and built.nodes.loc[0, "x_m"] == 0.0


def test_the_input_tables_are_not_changed():
    # Whole numbers as identifiers and as capacities: reading makes the first text and the second real numbers, so
    # a reader that worked on the caller's tables would change them. Each is compared with a copy taken before.
    given_nodes = pd.DataFrame({"node_id": [1, 2], "x_m": [0, 300], "y_m": [0, 0]})
    given_links = pd.DataFrame(
        {"link_id": [7, 8], "upstream": [1, 2], "downstream": [2, 1], "modes": ["car", "car"], "car_speed_km_h": [50, 50], "capacity_veh_h": [1800, 600]}
    )
    given_zones = pd.DataFrame({"zone_id": [10, 20], "node_id": [1, 2]})
    before = [table.copy() for table in (given_nodes, given_links, given_zones)]
    omn.Network.from_tables(given_nodes, given_links, given_zones)
    for table, kept in zip((given_nodes, given_links, given_zones), before):
        pd.testing.assert_frame_equal(table, kept)


# Changes: each returns a new network and leaves the old one as it was.


def test_close_removes_the_links():
    before = network()
    after = before.close(["bc", "cb"])
    assert after.links["link_id"].tolist() == ["ab", "ba"]
    assert len(before.links) == 4


def test_close_of_a_link_that_does_not_exist_stops():
    with pytest.raises(ValueError, match="links: 'zz' is not a link_id"):
        network().close(["zz"])


def test_update_sets_the_columns_on_those_links_only():
    after = network().update(["ab", "ba"], capacity_veh_h=900.0)
    assert after.links["capacity_veh_h"].tolist() == [900.0, 900.0, 600.0, 600.0]


def test_update_takes_one_value_per_link_and_adds_a_new_column():
    after = network().update(["bc", "ab"], toll_eur=[2.0, 1.0])
    assert after.links.set_index("link_id")["toll_eur"].to_dict() == pytest.approx(
        {"ab": 1.0, "ba": np.nan, "bc": 2.0, "cb": np.nan}, nan_ok=True
    )


def test_add_links_appends_the_rows():
    extra = pd.DataFrame({"link_id": ["ac"], "upstream": ["a"], "downstream": ["c"], "modes": ["walk"]})
    after = network().add_links(extra)
    assert after.links["link_id"].tolist() == ["ab", "ba", "bc", "cb", "ac"]


def test_with_column_takes_a_list_in_table_order():
    after = network().with_column("stress_m", [1.0, 2.0, 3.0, 4.0])
    assert after.links["stress_m"].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_with_column_aligns_a_series_on_link_id():
    after = network().with_column("stress_m", pd.Series({"cb": 4.0, "ab": 1.0}))
    assert after.links.set_index("link_id")["stress_m"].to_dict() == pytest.approx(
        {"ab": 1.0, "ba": np.nan, "bc": np.nan, "cb": 4.0}, nan_ok=True
    )


def test_a_network_holds_the_credit_it_is_given():
    assert omn.Network.from_tables(nodes(), links(), zones(), credit="© the makers").credit == "© the makers"


def test_a_network_without_a_credit_has_none():
    assert network().credit is None


def test_every_changed_copy_of_a_network_keeps_its_credit():
    net = omn.Network.from_tables(nodes(), links(), zones().assign(node_id=[None, "c"], x_m=[10.0, 300.0], y_m=[20.0, 400.0]), credit="© the makers")
    copies = [net.close(["ab"]), net.update(["ab"], lanes=2), net.add_links(links().assign(link_id=lambda t: t["link_id"] + "2")),
              net.with_column("toll_eur", [0.0] * 4), net.replace(), net.connect()]  # fmt: skip
    assert [copy.credit for copy in copies] == ["© the makers"] * 6


def test_replace_swaps_one_table():
    after = network().replace(zones=pd.DataFrame({"zone_id": ["B"], "node_id": ["b"]}))
    assert after.zones["zone_id"].tolist() == ["B"] and len(after.links) == 4


# Connectors, centroids, summary.


def hand_network():
    """Nodes a (0, 0), b (1000, 0), c (1000, 500) and a centroid z (0, 100) of zone Z; zone Y on b.
    Links: a-b car and bike 1 000 m (1 800 veh/h), b-c car 500 m (600 veh/h), c-a walk 300 m, and a connector
    z-a both ways for all three modes, 100 m (99 999 veh/h)."""
    the_nodes = pd.DataFrame(
        {
            "node_id": ["a", "b", "c", "z"],
            "x_m": [0.0, 1000.0, 1000.0, 0.0],
            "y_m": [0.0, 0.0, 500.0, 100.0],
            "through": [True, True, True, False],
        }
    )
    the_links = pd.DataFrame(
        {
            "link_id": ["ab", "bc", "ca", "za", "az"],
            "upstream": ["a", "b", "c", "z", "a"],
            "downstream": ["b", "c", "a", "a", "z"],
            "modes": ["car;bike", "car", "walk", "car;bike;walk", "car;bike;walk"],
            "length_m": [1000.0, 500.0, 300.0, 100.0, 100.0],
            "car_speed_km_h": [50.0, 50.0, None, 30.0, 30.0],
            "capacity_veh_h": [1800.0, 600.0, None, 99_999.0, 99_999.0],
            "road_class": ["primary", "primary", "footway", "connector", "connector"],
        }
    )
    the_zones = pd.DataFrame({"zone_id": ["Z", "Y"], "node_id": ["z", "b"]})
    return network(the_nodes, the_links, the_zones)


def test_connectors_are_the_links_of_road_class_connector():
    assert hand_network().connectors["link_id"].tolist() == ["za", "az"]


def test_centroids_are_zone_nodes_no_route_passes_through():
    assert hand_network().centroids["node_id"].tolist() == ["z"]


def test_summary_counts_by_hand():
    # car: ab and bc, 1.5 km, capacities 600 to 1 800 veh/h (connectors apart); bike: ab, 1 km; walk: ca, 0.3 km;
    # each mode has the two connector links. Nodes a, b, c; one centroid z; zones Z and Y, Y on a network node.
    summary = hand_network().summary()
    values = {(row.quantity, row.mode): row.value for row in summary.itertuples()}
    assert values == {
        ("links", "car"): 2,
        ("length", "car"): 1.5,
        ("connectors", "car"): 2,
        ("least capacity", "car"): 600.0,
        ("largest capacity", "car"): 1800.0,
        ("links", "bike"): 1,
        ("length", "bike"): 1.0,
        ("connectors", "bike"): 2,
        ("links", "walk"): 1,
        ("length", "walk"): 0.3,
        ("connectors", "walk"): 2,
        ("nodes", ""): 3,
        ("centroids", ""): 1,
        ("zones", ""): 2,
        ("zones drawn as areas", ""): 0,
        ("zones on a network node", ""): 1,
    }


# check(): one row per problem.


def line_network(through_b):
    """a - b - c on a line, car links both ways; zones A, B, C on a, b, c; b's `through` as given."""
    the_nodes = pd.DataFrame(
        {"node_id": ["a", "b", "c"], "x_m": [0.0, 100.0, 200.0], "y_m": [0.0] * 3, "through": [True, through_b, True]}
    )
    the_links = pd.DataFrame(
        {
            "link_id": ["ab", "ba", "bc", "cb"],
            "upstream": ["a", "b", "b", "c"],
            "downstream": ["b", "a", "c", "b"],
            "modes": ["car"] * 4,
            "car_speed_km_h": [50.0] * 4,
        }
    )
    the_zones = pd.DataFrame({"zone_id": ["A", "B", "C"], "node_id": ["a", "b", "c"]})
    return network(the_nodes, the_links, the_zones)


def rows_of(problems, kind):
    return problems[problems["kind"] == kind]


def test_check_finds_zones_not_reached_through_a_node_no_route_passes():
    # b has through = false: A reaches B (ends at b) but not C (would pass b); C likewise misses A; B starts at b
    # and reaches both. One row per zone and mode, with the count of zones missed.
    found = rows_of(line_network(through_b=False).check(), "zones not reached")
    assert list(zip(found["id"], found["mode"])) == [("A", "car"), ("C", "car")]
    assert all("cannot reach 1 of the other 2 zones" in what for what in found["what"])


def test_check_finds_a_dead_end():
    # c can be reached from b but has no link leaving it.
    found = rows_of(line_network(True).replace(links=links_without("cb")).check(), "dead end")
    assert list(zip(found["id"], found["mode"], found["what"])) == [("c", "car", "no car link leaves it")]


def links_without(link_id):
    the_links = line_network(True).links
    return the_links[the_links["link_id"] != link_id]


def test_check_finds_a_zone_whose_node_no_link_of_a_mode_reaches():
    # A walk link from a to b only: no walk link reaches a or c.
    walk = pd.DataFrame({"link_id": ["ab_walk"], "upstream": ["a"], "downstream": ["b"], "modes": ["walk"]})
    built = line_network(True).add_links(walk)
    found = rows_of(built.check(), "zone off mode")
    assert list(zip(found["id"], found["mode"])) == [("A", "walk"), ("C", "walk")]


def test_check_finds_a_zone_without_a_node():
    built = line_network(True).replace(zones=pd.DataFrame({"zone_id": ["A", "D"], "node_id": ["a", None]}))
    found = rows_of(built.check(), "zone without node")
    assert found["id"].tolist() == ["D"]


def test_check_finds_a_link_with_a_missing_value():
    # The car link ab gives neither a time nor a speed.
    the_links = line_network(True).links
    the_links.loc[the_links["link_id"] == "ab", "car_speed_km_h"] = None
    found = rows_of(line_network(True).replace(links=the_links).check(), "missing value")
    assert list(zip(found["id"], found["mode"])) == [("ab", "car")]


def test_check_finds_a_connector_longer_than_500_m():
    connectors = pd.DataFrame(
        {
            "link_id": ["long", "short"],
            "upstream": ["a", "a"],
            "downstream": ["c", "c"],
            "modes": ["walk", "walk"],
            "length_m": [600.0, 400.0],
            "road_class": ["connector", "connector"],
        }
    )
    found = rows_of(line_network(True).add_links(connectors).check(), "long connector")
    assert found["id"].tolist() == ["long"]


def test_check_finds_a_centroid_on_a_node_once_per_connector_pair():
    # The centroid z of zone Z stands at (0, 0), where node a is: its connectors to a are 0 m long both ways, those
    # to b (100, 0) 100 m. One row, for the pair z-a, naming the connector that leaves the centroid.
    the_nodes = pd.DataFrame(
        {"node_id": ["a", "b", "z"], "x_m": [0.0, 100.0, 0.0], "y_m": [0.0] * 3, "through": [True, True, False]}
    )
    the_links = pd.DataFrame(
        {
            "link_id": ["ab", "ba", "za", "az", "zb", "bz"],
            "upstream": ["a", "b", "z", "a", "z", "b"],
            "downstream": ["b", "a", "a", "z", "b", "z"],
            "modes": ["car"] * 6,
            "length_m": [100.0, 100.0, 0.0, 0.0, 100.0, 100.0],
            "car_speed_km_h": [50.0] * 6,
            "road_class": ["primary", "primary"] + ["connector"] * 4,
        }
    )
    the_zones = pd.DataFrame({"zone_id": ["Z", "B"], "node_id": ["z", "b"]})
    found = rows_of(network(the_nodes, the_links, the_zones).check(), "centroid on a node")
    assert found["id"].tolist() == ["za"]


def test_check_finds_nothing_on_a_sound_network():
    assert len(line_network(True).check()) == 0


# A capacity is above zero: a closed link is taken out of the network, not given a capacity of zero.

def capacity_links(capacity):
    nodes = pd.DataFrame({"node_id": ["a", "b"], "x_m": [0.0, 1000.0], "y_m": [0.0, 0.0]})
    links = pd.DataFrame(
        {"link_id": ["ab", "ba"], "upstream": ["a", "b"], "downstream": ["b", "a"], "modes": "car", "car_speed_km_h": 50.0, "capacity_veh_h": [1800.0, capacity]}
    )
    return nodes, links


@pytest.mark.parametrize("capacity", [0.0, -1.0])
def test_a_capacity_of_zero_or_less_is_refused_when_the_network_is_read(capacity):
    with pytest.raises(ValueError, match="capacity_veh_h of link 'ba'"):
        omn.Network.from_tables(*capacity_links(capacity))


def test_a_very_small_capacity_is_taken():
    network = omn.Network.from_tables(*capacity_links(1e-6))
    assert network.links["capacity_veh_h"].tolist() == [1800.0, 1e-6]


def test_a_missing_capacity_is_taken():
    network = omn.Network.from_tables(*capacity_links(float("nan")))
    assert network.links["capacity_veh_h"].isna().tolist() == [False, True]


def test_a_capacity_cannot_be_updated_to_zero():
    network = omn.Network.from_tables(*capacity_links(900.0))
    with pytest.raises(ValueError, match="capacity_veh_h of link 'ab'"):
        network.update(["ab"], capacity_veh_h=0.0)
