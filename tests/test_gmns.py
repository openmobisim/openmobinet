"""`convert.from_gmns` on Sioux Falls in GMNS Plus (tests/fixtures/sioux_falls_gmns), against the other converter:
the TNTP files of the same network give the same links, capacities, free-flow times and demand, link by link."""

from pathlib import Path

import pandas as pd
import pytest

import openmobinet as omn

FIXTURES = Path(__file__).parent / "fixtures"
TNTP = FIXTURES / "sioux_falls" / "SiouxFalls_"


@pytest.fixture(scope="module")
def both():
    gmns = omn.convert.from_gmns(FIXTURES / "sioux_falls_gmns")
    tntp = omn.convert.from_tntp(f"{TNTP}net.tntp", f"{TNTP}trips.tntp", node=f"{TNTP}node.tntp")
    return gmns, tntp


def by_pair(case):
    """The links indexed by their two ends (Sioux Falls has no parallel links)."""
    return case.network.links.set_index(["upstream", "downstream"]).sort_index()


def test_the_same_links_join_the_same_nodes(both):
    gmns, tntp = both
    assert list(by_pair(gmns).index) == list(by_pair(tntp).index)


def test_the_same_capacities_link_by_link(both):
    gmns, tntp = both
    pd.testing.assert_series_equal(by_pair(gmns)["capacity_veh_h"], by_pair(tntp)["capacity_veh_h"])


def test_the_same_free_flow_times_link_by_link(both):
    gmns, tntp = both
    difference = (by_pair(gmns)["car_time_min"] - by_pair(tntp)["car_time_min"]).abs()
    assert difference.max() <= 1e-9


def test_the_same_demand_matrix(both):
    gmns, tntp = both
    pd.testing.assert_frame_equal(gmns.demand.matrix(), tntp.demand.matrix(), check_like=True)


def test_each_node_with_a_zone_id_is_that_zones_node(both):
    # node.csv: every one of the 24 nodes has a zone_id equal to its node_id.
    zones = both[0].network.zones
    assert len(zones) == 24 and (zones["zone_id"] == zones["node_id"]).all()


def test_the_gmns_columns_take_the_tables_names_and_the_others_are_carried(both):
    links = both[0].network.links
    for column in ("upstream", "downstream", "length_m", "capacity_veh_h", "car_speed_km_h", "car_time_min"):
        assert column in links.columns
    for column in ("lanes", "link_type", "dir_flag", "ref_volume", "obs_volume"):
        assert column in links.columns
    for column in ("from_node_id", "to_node_id", "free_speed", "vdf_fftt", "geometry"):
        assert column not in links.columns


def test_the_second_links_columns_are_its_line_in_the_file(both):
    # Sioux Falls has every link in both directions with the same capacity and time, alpha 0.15 and beta 4 on every
    # link, and the two publishers round the lengths differently, so the comparison with TNTP cannot see a link's
    # direction, its length or which of alpha and beta is which. link.csv, its line for link 2: from node 1 to node
    # 3, length 6436 (m), capacity 23403.47319, free_speed 96.54 (km/h), vdf_alpha 0.15, vdf_beta 4, vdf_fftt 4 (min).
    link = both[0].network.links.set_index("link_id").loc["2"]
    assert (link["upstream"], link["downstream"]) == ("1", "3")
    assert link["length_m"] == 6436.0
    assert link["capacity_veh_h"] == 23403.47319
    assert link["car_speed_km_h"] == 96.54
    assert (link["bpr_alpha"], link["bpr_beta"]) == (0.15, 4.0)
    assert link["car_time_min"] == 4.0


def test_a_linestrings_inner_points_become_the_shape(tmp_path):
    (tmp_path / "node.csv").write_text("node_id,zone_id,x_coord,y_coord\n1,1,4.0,52.0\n2,2,4.1,52.0\n")
    (tmp_path / "link.csv").write_text(
        "link_id,from_node_id,to_node_id,length,capacity,free_speed,geometry\n"
        '1,1,2,7000,1000,50,"LINESTRING (4.0 52.0, 4.05 52.01, 4.1 52.0)"\n'
        '2,2,1,7000,1000,50,"LINESTRING (4.1 52.0, 4.0 52.0)"\n'
    )
    (tmp_path / "demand.csv").write_text("o_zone_id,d_zone_id,volume\n1,2,10\n")
    shapes = omn.convert.from_gmns(tmp_path).network.links.set_index("link_id")["shape"]
    assert shapes["1"] == "4.05 52.01"
    assert pd.isna(shapes["2"])  # a straight line: no point between the two ends
