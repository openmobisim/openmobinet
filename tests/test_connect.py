"""`Network.connect`: a centroid and connectors for each zone that names no node, on a hand-made grid.

The grid: 7 by 7 nodes in metres, 60 m apart, x and y in 0, 60, ..., 360, in table order row by row (y rising, then
x rising), each named "<x>_<y>". Neighbours are joined both ways by links serving car, bike and walk. Every distance
below is worked out by hand from the coordinates; the defaults are k = 3, min_gap_m = 100, max_length_m = 250.
"""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn

COORDINATES = range(0, 361, 60)


def grid_nodes():
    return pd.DataFrame(
        [{"node_id": f"{x}_{y}", "x_m": float(x), "y_m": float(y)} for y in COORDINATES for x in COORDINATES]
    )


def grid_links():
    rows = []
    for y in COORDINATES:
        for x in COORDINATES:
            for nx_, ny_ in ((x + 60, y), (x, y + 60)):
                if nx_ <= 360 and ny_ <= 360:
                    for up, down in (((x, y), (nx_, ny_)), ((nx_, ny_), (x, y))):
                        rows.append(
                            {
                                "link_id": f"{up[0]}_{up[1]}-{down[0]}_{down[1]}",
                                "upstream": f"{up[0]}_{up[1]}",
                                "downstream": f"{down[0]}_{down[1]}",
                                "modes": "car;bike;walk",
                                "car_speed_km_h": 50.0,
                                "road_class": "residential",
                            }
                        )
    return pd.DataFrame(rows)


def zone_at(x, y, zone_id="Z"):
    return pd.DataFrame({"zone_id": [zone_id], "x_m": [float(x)], "y_m": [float(y)]})


def connected(nodes, links, zones, **arguments):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)  # zones_without_node before connecting
        network = omn.Network.from_tables(nodes, links, zones)
    return network.connect(**arguments)


def ends(network, zone_id="Z"):
    """The node each `_out` connector of the zone leads to, by connector number."""
    out = network.connectors
    out = out[out["link_id"].str.startswith(f"connector_{zone_id}_") & out["link_id"].str.endswith("_out")]
    return dict(zip(out["link_id"], out["downstream"]))


def test_k3_takes_the_nearest_node_and_two_more_derived_by_hand():
    # Zone point P = (100, 130). Grid nodes by distance from P, as far as the third node taken:
    #   120_120  sqrt(20^2 + 10^2)  = sqrt(500)   = 22.4 m: the nearest, taken.
    #   60_120   sqrt(40^2 + 10^2)  = sqrt(1700)  = 41.2 m: 60 m from 120_120, under 100 m: skipped.
    #   120_180  sqrt(20^2 + 50^2)  = sqrt(2900)  = 53.9 m: 60 m from 120_120: skipped.
    #   60_180   sqrt(40^2 + 50^2)  = sqrt(4100)  = 64.0 m: sqrt(7200) = 84.9 m from 120_120: skipped.
    #   120_60   sqrt(20^2 + 70^2)  = sqrt(5300)  = 72.8 m: 60 m from 120_120: skipped.
    #   60_60    sqrt(40^2 + 70^2)  = sqrt(6500)  = 80.6 m: 84.9 m from 120_120: skipped.
    #   180_120  sqrt(80^2 + 10^2)  = sqrt(6500)  = 80.6 m: 60 m from 120_120: skipped.
    #   180_180  sqrt(80^2 + 50^2)  = sqrt(8900)  = 94.3 m: 84.9 m from 120_120: skipped.
    #   0_120    sqrt(100^2 + 10^2) = sqrt(10100) = 100.5 m: 120 m from 120_120, within 250 m of P: taken.
    #   180_60   sqrt(80^2 + 70^2)  = sqrt(11300) = 106.3 m: 84.9 m from 120_120: skipped.
    #   0_180    sqrt(100^2 + 50^2) = sqrt(12500) = 111.8 m: 134.2 m from 120_120 but 60 m from 0_120: skipped.
    #   120_240  sqrt(20^2 + 110^2) = sqrt(12500) = 111.8 m: 120 m from 120_120, sqrt(28800) = 169.7 m from 0_120:
    #            taken; three are taken.
    # (No other grid node is within sqrt(12500) m of P: x = 0 or 180 needs |y - 130| <= 50 or 70 as listed, x = 60
    # or 120 is listed up to |y - 130| = 110, and x >= 240 is at least 140 m away.)
    network = connected(grid_nodes(), grid_links(), zone_at(100, 130))
    assert ends(network) == {
        "connector_Z_1_out": "120_120",
        "connector_Z_2_out": "0_120",
        "connector_Z_3_out": "120_240",
    }


def test_k1_makes_one_connector_to_the_nearest_node():
    # From P = (100, 130) the nearest node is 120_120 at sqrt(500) = 22.4 m (see the test above).
    network = connected(grid_nodes(), grid_links(), zone_at(100, 130), k=1)
    assert ends(network) == {"connector_Z_1_out": "120_120"}


def test_a_connector_is_two_links_with_the_columns_of_the_rule():
    network = connected(grid_nodes(), grid_links(), zone_at(100, 130), k=1)
    rows = network.connectors.set_index("link_id")
    out, back = rows.loc["connector_Z_1_out"], rows.loc["connector_Z_1_in"]
    assert (out["upstream"], out["downstream"]) == ("centroid_Z", "120_120")
    assert (back["upstream"], back["downstream"]) == ("120_120", "centroid_Z")
    for row in (out, back):
        assert row["length_m"] == pytest.approx(math.sqrt(500), rel=1e-12)  # hand: sqrt(20^2 + 10^2) m
        assert row["lanes"] == 1
        assert row["road_class"] == "connector"
        assert row["modes"] == "car;bike;walk"
        assert row["car_speed_km_h"] == 30
        assert row["capacity_veh_h"] == 99_999


def test_the_centroid_is_a_node_at_the_zone_point_that_no_route_passes_through():
    network = connected(grid_nodes(), grid_links(), zone_at(100, 130), k=1)
    centroid = network.nodes.set_index("node_id").loc["centroid_Z"]
    assert (centroid["x_m"], centroid["y_m"], centroid["through"]) == (100.0, 130.0, False)
    assert network.zones.set_index("zone_id").loc["Z", "node_id"] == "centroid_Z"


def test_ties_go_to_the_node_earlier_in_the_table():
    # P = (90, 120) is 30 m from both 60_120 and 120_120; 60_120 comes first in the table (same row, smaller x).
    network = connected(grid_nodes(), grid_links(), zone_at(90, 120), k=1)
    assert ends(network) == {"connector_Z_1_out": "60_120"}


def test_no_node_beyond_max_length_is_taken_after_the_nearest():
    # P = (-230, 130). Only the column x = 0 can be within 250 m (x = 60 is 290 m away or more):
    #   0_120  sqrt(230^2 + 10^2)  = sqrt(53000) = 230.2 m: the nearest, taken.
    #   0_180  sqrt(230^2 + 50^2)  = sqrt(55400) = 235.4 m: 60 m from 0_120: skipped.
    #   0_60   sqrt(230^2 + 70^2)  = sqrt(57800) = 240.4 m: 60 m from 0_120: skipped.
    #   0_240  sqrt(230^2 + 110^2) = sqrt(65000) = 254.95 m: beyond 250 m: not taken (nor anything farther).
    network = connected(grid_nodes(), grid_links(), zone_at(-230, 130))
    assert ends(network) == {"connector_Z_1_out": "0_120"}


def test_a_zone_that_names_a_node_is_left_alone():
    # W names the node 240_240 and has a point of its own, (250, 250): without the rule it would get a centroid there.
    named = pd.DataFrame({"zone_id": ["W"], "node_id": ["240_240"], "x_m": [250.0], "y_m": [250.0]})
    network = connected(grid_nodes(), grid_links(), pd.concat([zone_at(100, 130), named]))
    assert network.zones.set_index("zone_id").loc["W", "node_id"] == "240_240"
    assert "centroid_W" not in set(network.nodes["node_id"])
    assert ends(network, "W") == {}


def test_a_motorway_node_is_never_taken_for_cars():
    # Node M at (100, 128), 2 m from P = (100, 130), nearer than any grid node, is joined to 120_120 only by
    # motorway links for cars. Without the rule it would be the nearest node for cars.
    nodes = pd.concat([grid_nodes(), pd.DataFrame({"node_id": ["M"], "x_m": [100.0], "y_m": [128.0]})])
    motorway = pd.DataFrame(
        {
            "link_id": ["M-120_120", "120_120-M"],
            "upstream": ["M", "120_120"],
            "downstream": ["120_120", "M"],
            "modes": ["car", "car"],
            "car_speed_km_h": [100.0, 100.0],
            "road_class": ["motorway", "motorway"],
        }
    )
    network = connected(nodes, pd.concat([grid_links(), motorway]), zone_at(100, 130))
    taken = set(network.connectors["upstream"]) | set(network.connectors["downstream"])
    assert "M" not in taken


def test_with_no_road_class_refused_the_motorway_node_is_taken_for_cars():
    # The network of the test above with not_on empty: M, 2 m from P, is the nearest node for cars and is taken.
    nodes = pd.concat([grid_nodes(), pd.DataFrame({"node_id": ["M"], "x_m": [100.0], "y_m": [128.0]})])
    motorway = pd.DataFrame(
        {
            "link_id": ["M-120_120", "120_120-M"],
            "upstream": ["M", "120_120"],
            "downstream": ["120_120", "M"],
            "modes": ["car", "car"],
            "car_speed_km_h": [100.0, 100.0],
            "road_class": ["motorway", "motorway"],
        }
    )
    network = connected(nodes, pd.concat([grid_links(), motorway]), zone_at(100, 130), not_on=())
    taken = set(network.connectors["upstream"]) | set(network.connectors["downstream"])
    assert "M" in taken


def test_a_node_taken_for_several_modes_makes_one_connector_serving_them():
    # A footpath node W at (100, 135), 5 m from P = (100, 130), joined to 120_120 by walk links only.
    # Car and bike (no change from the first test): 120_120 (22.4 m), 0_120 (100.5 m), 120_240 (111.8 m).
    # Walk: W (5 m) is the nearest. Then outwards, distance from P / from W:
    #   120_120 22.4 / sqrt(20^2 + 15^2) = 25 m;   60_120 41.2 / sqrt(40^2 + 15^2) = 42.7;
    #   120_180 53.9 / sqrt(20^2 + 45^2) = 49.2;   60_180 64.0 / sqrt(40^2 + 45^2) = 60.2;
    #   120_60  72.8 / sqrt(20^2 + 75^2) = 77.6;   60_60  80.6 / sqrt(40^2 + 75^2) = 85.0;
    #   180_120 80.6 / sqrt(80^2 + 15^2) = 81.4;   180_180 94.3 / sqrt(80^2 + 45^2) = 91.8: all skipped (< 100 m).
    #   0_120  100.5 / sqrt(100^2 + 15^2) = 101.1 m: taken.
    #   180_60 106.3 / sqrt(80^2 + 75^2) = 109.7 m, and sqrt(180^2 + 60^2) = 189.7 m from 0_120: taken.
    # So 0_120 serves all three modes, 120_120 and 120_240 car and bike, W and 180_60 walk: five connectors,
    # numbered by length: W 5 m, 120_120 22.4 m, 0_120 100.5 m, 180_60 106.3 m, 120_240 111.8 m.
    nodes = pd.concat([grid_nodes(), pd.DataFrame({"node_id": ["W"], "x_m": [100.0], "y_m": [135.0]})])
    footpath = pd.DataFrame(
        {
            "link_id": ["W-120_120", "120_120-W"],
            "upstream": ["W", "120_120"],
            "downstream": ["120_120", "W"],
            "modes": ["walk", "walk"],
            "road_class": ["footway", "footway"],
        }
    )
    network = connected(nodes, pd.concat([grid_links(), footpath]), zone_at(100, 130))
    out = network.connectors.set_index("link_id")
    served = {link_id: (row["downstream"], row["modes"]) for link_id, row in out.iterrows() if link_id.endswith("_out")}
    assert served == {
        "connector_Z_1_out": ("W", "walk"),
        "connector_Z_2_out": ("120_120", "car;bike"),
        "connector_Z_3_out": ("0_120", "car;bike;walk"),
        "connector_Z_4_out": ("180_60", "walk"),
        "connector_Z_5_out": ("120_240", "car;bike"),
    }


def test_a_connector_without_cars_has_no_car_speed_or_capacity():
    network = connected(grid_nodes(), grid_links(), zone_at(100, 130), k=1, modes=("bike", "walk"))
    rows = network.connectors
    assert set(rows["modes"]) == {"bike;walk"}
    assert np.isnan(rows["car_speed_km_h"]).all() and np.isnan(rows["capacity_veh_h"]).all()
