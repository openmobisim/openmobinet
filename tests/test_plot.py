"""The figures: each returns its axes and draws as many things as the tables hold (counts known by hand)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import openmobinet as omn

# Four street nodes on a square of 1 000 m, joined in a ring both ways (8 links); zone S is the square's outline
# with a centroid joined to n1 and n3 (4 connector rows); zone T sits on node n2 and has no outline.
NODES = pd.DataFrame(
    {
        "node_id": ["n1", "n2", "n3", "n4", "centroid_S"],
        "x_m": [0.0, 1000.0, 1000.0, 0.0, 500.0],
        "y_m": [0.0, 0.0, 1000.0, 1000.0, 500.0],
        "through": [True, True, True, True, False],
    }
)
RING = [("n1", "n2"), ("n2", "n3"), ("n3", "n4"), ("n4", "n1")]


def case():
    links = []
    for a, b in RING:
        for up, down in ((a, b), (b, a)):
            links.append({"link_id": f"{up}-{down}", "upstream": up, "downstream": down, "modes": "car", "car_speed_km_h": 30.0, "road_class": "street"})
    for end in ("n1", "n3"):
        for up, down in (("centroid_S", end), (end, "centroid_S")):
            links.append({"link_id": f"{up}-{down}", "upstream": up, "downstream": down, "modes": "car", "car_speed_km_h": 30.0, "road_class": "connector"})
    zones = pd.DataFrame(
        {
            "zone_id": ["S", "T"],
            "node_id": ["centroid_S", "n2"],
            "shape": ["0 0;1000 0;1000 1000;0 1000", None],
            "jobs": [120.0, 30.0],
        }
    )
    network = omn.Network.from_tables(NODES, pd.DataFrame(links), zones)
    rows = [("S", "T", "everyone", "car", 60.0), ("T", "S", "everyone", "car", 40.0)]
    demand = omn.Demand.from_table(pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), network)
    return network, demand


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def paths_in(ax):
    return [len(collection.get_paths()) for collection in ax.collections]


def test_the_network_is_drawn_link_by_link_with_its_connectors_apart():
    network, _ = case()
    ax = omn.plot.network(network)
    assert isinstance(ax, matplotlib.axes.Axes)
    assert paths_in(ax) == [8, 4]  # the 8 street links, then the 4 connector rows


def test_connectors_can_be_left_out():
    network, _ = case()
    assert paths_in(omn.plot.network(network, connectors=False)) == [8]


def test_only_the_links_of_the_mode_asked_are_drawn():
    network, _ = case()
    walk = network.update(["n1-n2", "n2-n1"], modes="car;walk")
    assert paths_in(omn.plot.network(walk, mode="walk", connectors=False)) == [2]


def test_zones_are_drawn_as_an_area_a_star_and_a_square():
    network, _ = case()
    ax = omn.plot.network(network, zones=True)
    assert paths_in(ax) == [8, 4, 1]  # links, connectors, the one outline
    markers = {line.get_marker(): len(line.get_xdata()) for line in ax.lines}
    assert markers == {"*": 1, "s": 1}  # zone S on its centroid, zone T on a network node


def test_the_link_with_the_largest_value_takes_the_top_colour_of_the_map():
    network, _ = case()
    values = pd.Series({"n1-n2": 5.0, "n2-n3": 20.0, "n3-n4": 10.0})
    ax = omn.plot.network(network, color=values, connectors=False, cmap="viridis")
    colors = ax.collections[0].get_colors()
    row = list(network.links["link_id"]).index("n2-n3")
    assert tuple(colors[row]) == pytest.approx(matplotlib.colormaps["viridis"](1.0))
    row = list(network.links["link_id"]).index("n1-n2")
    assert tuple(colors[row]) == pytest.approx(matplotlib.colormaps["viridis"](0.0))


def test_a_band_is_as_wide_as_its_value_against_the_largest():
    """Flows 100 and 50 on two links of the same length: the first band's area is twice the second's."""
    network, _ = case()
    values = pd.Series({"n1-n2": 100.0, "n3-n4": 50.0})
    ax = omn.plot.network(network, width=values, connectors=False)
    bands = ax.collections[0].get_paths()
    links = list(network.links["link_id"])

    def area(path):
        x, y = path.vertices[:-1, 0], path.vertices[:-1, 1]  # the path repeats its first point to close
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

    assert area(bands[links.index("n1-n2")]) == pytest.approx(2 * area(bands[links.index("n3-n4")]), rel=1e-9)
    # The widest band is max_width of the map's size: 0.012 * 1 000 m * the link's 1 000 m.
    assert area(bands[links.index("n1-n2")]) == pytest.approx(12.0 * 1000.0, rel=1e-9)


def test_the_two_directions_of_a_street_lie_side_by_side():
    """n1 to n2 runs east, so it is drawn south of its centre line (its right), and n2 to n1 north of it."""
    network, _ = case()
    lines = omn.plot.network(network, connectors=False).collections[0].get_paths()
    links = list(network.links["link_id"])
    assert (lines[links.index("n1-n2")].vertices[:, 1] < 0).all()
    assert (lines[links.index("n2-n1")].vertices[:, 1] > 0).all()


def test_zones_by_value_fills_the_outline_and_marks_the_zone_without_one():
    network, _ = case()
    ax = omn.plot.zones(network, "jobs")
    assert len(ax.collections[0].get_paths()) == 1  # zone S, its outline filled
    assert len(ax.collections[1].get_offsets()) == 1  # zone T, a square at its point
    assert tuple(ax.collections[0].get_facecolor()[0]) == pytest.approx(matplotlib.colormaps["viridis"](1.0))  # 120 jobs: the most


def test_desire_lines_add_the_two_directions_of_a_pair():
    network, demand = case()
    ax = omn.plot.desire_lines(demand, network, max_width=8.0)
    lines = ax.collections[0]
    assert len(lines.get_paths()) == 1  # S to T and T to S are one line
    assert lines.get_linewidths().tolist() == [8.0]  # the only pair is the widest


def test_a_route_is_drawn_over_the_network():
    network, _ = case()
    route = omn.shortest_route(network, "S", "T", mode="car")
    ax = omn.plot.routes(network, route)
    assert paths_in(ax) == [8, len(route["links"][0].split(";"))]


def test_convergence_draws_one_line_per_model():
    network, demand = case()
    result = omn.assign(network, demand, mode="car", congestion=False)
    ax = omn.plot.convergence(result)
    assert [line.get_label() for line in ax.lines] == ["car"]


def test_volume_over_capacity_counts_the_car_links_that_have_a_capacity_without_connectors():
    network, demand = case()
    capacity = network.update(["n1-n2", "n2-n3", "centroid_S-n1"], capacity_veh_h=100.0)
    result = omn.assign(capacity, demand, mode="car", congestion=False)
    ax = omn.plot.volume_capacity(result)
    assert sum(patch.get_height() for patch in ax.patches) == 2  # the two street links; the connector is left out
