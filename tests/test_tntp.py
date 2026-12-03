"""`convert.from_tntp` on Sioux Falls (tests/fixtures/sioux_falls) and on small hand-made TNTP files.

The expected counts are read from the files' own headers (`<NUMBER OF NODES>` and the like); single values are
quoted from the files' lines.
"""

import math
import re
from pathlib import Path

import numpy as np
import pytest

import openmobinet as omn

FOLDER = Path(__file__).parent / "fixtures" / "sioux_falls"
NET, TRIPS = FOLDER / "SiouxFalls_net.tntp", FOLDER / "SiouxFalls_trips.tntp"
NODE, FLOW = FOLDER / "SiouxFalls_node.tntp", FOLDER / "SiouxFalls_flow.tntp"


def header(path, tag):
    """The number after `<tag>` in a TNTP file's metadata."""
    match = re.search(rf"<{tag}>\s*([0-9.]+)", path.read_text())
    return float(match.group(1))


@pytest.fixture(scope="module")
def case():
    return omn.convert.from_tntp(NET, TRIPS, node=NODE, flow=FLOW)


def test_the_nodes_are_the_headers_number_of_nodes(case):
    assert len(case.network.nodes) == header(NET, "NUMBER OF NODES") == 24


def test_the_links_are_the_headers_number_of_links(case):
    assert len(case.network.links) == header(NET, "NUMBER OF LINKS") == 76


def test_each_of_the_headers_zones_is_on_the_node_of_the_same_number(case):
    zones = case.network.zones
    assert len(zones) == header(NET, "NUMBER OF ZONES") == 24
    assert (zones["zone_id"] == zones["node_id"]).all()
    assert set(zones["node_id"]) <= set(case.network.nodes["node_id"])


def test_there_is_no_connector_and_no_centroid(case):
    assert len(case.network.connectors) == 0
    assert len(case.network.centroids) == 0


def test_the_trips_add_up_to_the_headers_total(case):
    assert case.demand.table["trips_per_h"].sum() == header(TRIPS, "TOTAL OD FLOW") == 360_600


def test_the_demand_is_class_everyone_by_car(case):
    table = case.demand.table
    assert set(table["class_id"]) == {"everyone"} and set(table["modes"]) == {"car"}


def test_a_trips_entry_is_the_demand_of_its_pair(case):
    # The file's block `Origin 1` holds `10 :   1300.0;`.
    assert case.demand.matrix().loc["1", "10"] == 1300.0


def test_the_first_links_columns_are_its_line_in_the_file(case):
    # The file's first link line: `1 2 25900.20064 6 6 0.15 4 0 0 1 ;` (init, term, capacity, length in miles,
    # free-flow time in minutes, b, power, speed, toll, type). A mile is 1 609.344 m: 6 mi = 9 656.064 m.
    link = case.network.links.iloc[0]
    assert (link["upstream"], link["downstream"]) == ("1", "2")
    assert link["capacity_veh_h"] == 25900.20064
    assert link["car_time_min"] == 6.0
    assert (link["bpr_alpha"], link["bpr_beta"]) == (0.15, 4.0)
    assert link["length_m"] == pytest.approx(9656.064, rel=1e-12)
    assert (link["toll"], link["link_type"]) == (0, 1)


def test_the_flow_files_volume_is_the_reference_flow(case):
    # The flow file's line for the link from 3 to 4: `3 	4 	14006.371019862527 	4.2694018322732905`.
    links = case.network.links
    link = links[(links["upstream"] == "3") & (links["downstream"] == "4")].iloc[0]
    assert link["reference_flow"] == 14006.371019862527


def test_the_node_files_positions_are_longitude_and_latitude(case):
    # The node file's line for node 1: `1	-96.77041974	43.61282792	;`.
    node = case.network.nodes.set_index("node_id").loc["1"]
    assert (node["lon_deg"], node["lat_deg"]) == (-96.77041974, 43.61282792)


def test_check_reports_nothing_on_sioux_falls(case):
    assert len(case.network.check()) == 0


def test_the_case_holds_no_warning(case):
    assert case.warnings == {}


# Small hand-made files.

SMALL_NET = """<NUMBER OF ZONES> 2
<NUMBER OF NODES> 4
<FIRST THRU NODE> 3
<NUMBER OF LINKS> 4
<END OF METADATA>

~ init_node term_node capacity length free_flow_time b power speed toll link_type ;
1 3 1000 2 0.1 0.15 4 0 0 1 ;
3 4 1000 2 0.1 0.15 4 0 0 1 ;
4 2 1000 2 0.1 0.15 4 0 0 1 ;
2 1 1000 2 0.1 0.15 4 0 0 1 ;
"""
SMALL_TRIPS = """<NUMBER OF ZONES> 2
<TOTAL OD FLOW> 30.0
<END OF METADATA>

Origin 1
    1 :      0.0;     2 :     30.0;
"""


@pytest.fixture()
def small(tmp_path):
    (tmp_path / "small_net.tntp").write_text(SMALL_NET)
    (tmp_path / "small_trips.tntp").write_text(SMALL_TRIPS)
    return tmp_path / "small_net.tntp", tmp_path / "small_trips.tntp"


def test_nodes_below_the_first_through_node_are_not_through(small):
    # <FIRST THRU NODE> 3: nodes 1 and 2 are zones no route passes through; 3 and 4 are through nodes.
    nodes = omn.convert.from_tntp(*small).network.nodes.set_index("node_id")
    assert nodes["through"].to_dict() == {"1": False, "2": False, "3": True, "4": True}


def test_the_time_and_length_units_are_converted(small):
    # The file's 0.1 h is 6 min; its 2 km are 2 000 m.
    links = omn.convert.from_tntp(*small, time_unit="h", length_unit="km").network.links
    assert links["car_time_min"].tolist() == pytest.approx([6.0] * 4, rel=1e-12)
    assert links["length_m"].tolist() == [2000.0] * 4


def test_without_a_node_file_the_nodes_lie_on_one_circle_in_metres(small):
    nodes = omn.convert.from_tntp(*small).network.nodes
    radii = np.hypot(nodes["x_m"], nodes["y_m"])
    assert radii.min() > 0 and radii.max() == pytest.approx(radii.min(), rel=1e-12)
    # four nodes a quarter turn apart: neighbours on the circle are radius * sqrt(2) apart
    first, second = nodes.iloc[0], nodes.iloc[1]
    gap = math.hypot(first["x_m"] - second["x_m"], first["y_m"] - second["y_m"])
    assert gap == pytest.approx(radii.min() * math.sqrt(2), rel=1e-12)


def test_node_positions_that_cannot_be_degrees_are_kept_as_plane_coordinates(small, tmp_path):
    # 680 000 and 4 820 000 cannot be a longitude or a latitude: the file's values are kept as they stand.
    node = tmp_path / "small_node.tntp"
    node.write_text("Node X Y ;\n1 680000 4820000 ;\n2 680500 4820000 ;\n3 680000 4820400 ;\n4 680500 4820400 ;\n")
    nodes = omn.convert.from_tntp(*small, node=node).network.nodes.set_index("node_id")
    assert nodes["x_m"].to_dict() == {"1": 680000.0, "2": 680500.0, "3": 680000.0, "4": 680500.0}
    assert nodes["y_m"].to_dict() == {"1": 4820000.0, "2": 4820000.0, "3": 4820400.0, "4": 4820400.0}
