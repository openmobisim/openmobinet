"""The figures: each returns its axes and draws as many things as the tables hold (counts known by hand), in the
colours of openmobisim's light theme (its values typed here)."""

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

# openmobisim's light theme ("paper"): the volume's and the delay's ramps from the least to the most, the colours of
# kinds in their order, the modes' colours, the network's grey, the muted text, the ink and the surface.
RAMP_VOLUME = ["#0eb5f1", "#099acf", "#057da9", "#055a7a"]
RAMP_DELAY = ["#04938e", "#ce9c0f", "#ef4b53", "#6b0014"]
KINDS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MODES = {"car": "#ef4b53", "bike": "#04938e", "walk": "#ce9c0f", "transit": "#099acf"}
BASE, MUTED, INK, SURFACE = "#c5cfda", "#55657a", "#0a1626", "#fbfcfd"


def rgba(hex_color):
    return pytest.approx(matplotlib.colors.to_rgba(hex_color))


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
    markers = {line.get_marker(): list(zip(line.get_xdata(), line.get_ydata())) for line in ax.lines}
    assert markers == {"*": [(500.0, 500.0)], "s": [(1000.0, 0.0)]}  # zone S on its centroid, zone T on node n2


def test_the_link_with_the_largest_value_takes_the_top_colour_of_the_map():
    network, _ = case()
    values = pd.Series({"n1-n2": 5.0, "n2-n3": 20.0, "n3-n4": 10.0})
    ax = omn.plot.network(network, color=values, connectors=False, cmap="viridis")
    colors = ax.collections[0].get_colors()
    row = list(network.links["link_id"]).index("n2-n3")
    assert tuple(colors[row]) == pytest.approx(matplotlib.colormaps["viridis"](1.0))
    row = list(network.links["link_id"]).index("n1-n2")
    assert tuple(colors[row]) == pytest.approx(matplotlib.colormaps["viridis"](0.0))


def band_areas(values):
    """The area of each link's band, by link id, when the links are drawn with `values` as their width."""
    network, _ = case()
    bands = omn.plot.network(network, width=pd.Series(values), connectors=False).collections[0].get_paths()

    def area(path):
        x, y = path.vertices[:-1, 0], path.vertices[:-1, 1]  # the path repeats its first point to close
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

    return {link: area(band) for link, band in zip(network.links["link_id"], bands)}


def test_a_band_is_as_wide_as_its_value_against_another():
    """Flows 100 and 50 on two links of the same length: the first band's area is twice the second's."""
    areas = band_areas({"n1-n2": 100.0, "n3-n4": 50.0})
    assert areas["n1-n2"] == pytest.approx(2 * areas["n3-n4"], rel=1e-9)


def test_the_widest_band_is_max_width_of_the_maps_size():
    """The map is 1 000 m across and max_width 0.012: a band of 12 m along a link of 1 000 m."""
    assert band_areas({"n1-n2": 100.0, "n3-n4": 50.0})["n1-n2"] == pytest.approx(12.0 * 1000.0, rel=1e-9)


def test_positions_in_degrees_are_drawn_with_the_aspect_of_their_latitude():
    """Around 60 degrees north a degree of longitude is half a degree of latitude long: the aspect is 1 / cos(60) = 2."""
    nodes = pd.DataFrame({"node_id": ["a", "b"], "lon_deg": [10.0, 10.1], "lat_deg": [59.9, 60.1]})
    links = pd.DataFrame({"link_id": ["ab"], "upstream": ["a"], "downstream": ["b"], "modes": ["car"], "car_speed_km_h": [50.0]})
    ax = omn.plot.network(omn.Network.from_tables(nodes, links))
    assert ax.get_aspect() == pytest.approx(2.0, rel=1e-12)


# --- The scale bar of a map ------------------------------------------------------------------------------------------
def square(side_m=10_000.0):
    """Four nodes on a square of `side_m` metres, joined in a ring."""
    return rectangle(side_m, side_m)


def rectangle(width_m, height_m):
    """Four nodes on a rectangle of `width_m` by `height_m` metres, joined in a ring."""
    nodes = pd.DataFrame({"node_id": ["a", "b", "c", "d"], "x_m": [0.0, width_m, width_m, 0.0], "y_m": [0.0, 0.0, height_m, height_m]})
    ring = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")]
    links = pd.DataFrame({"link_id": [f"{u}{v}" for u, v in ring], "upstream": [u for u, _ in ring],
                          "downstream": [v for _, v in ring], "modes": "car", "car_speed_km_h": 50.0})  # fmt: skip
    return omn.Network.from_tables(nodes, links)


def scale_bar(ax):
    """The map's one scale bar: its length in the unit of x, and its label in metres."""
    bars = [artist for artist in ax.artists if artist.get_gid() == "openmobinet scale bar"]
    assert len(bars) == 1
    number, unit = bars[0].txt_label.get_text().split()
    return bars[0].size_bar.get_children()[0].get_width(), float(number) * (1000.0 if unit == "km" else 1.0)


def test_a_scale_bar_in_metres_is_as_long_as_its_label():
    length, label = scale_bar(omn.plot.network(square()))
    assert length == pytest.approx(label, rel=1e-12)


def test_a_scale_bar_in_degrees_is_as_long_as_its_label_by_the_haversine_distance():
    # Around 52 degrees north: the bar's length in degrees of longitude, measured as a great-circle distance along the
    # map's mean latitude (radius 6 371 008.8 m, the network's), equals its label.
    nodes = pd.DataFrame({"node_id": ["a", "b"], "lon_deg": [4.30, 4.45], "lat_deg": [51.95, 52.05]})
    links = pd.DataFrame({"link_id": ["ab"], "upstream": ["a"], "downstream": ["b"], "modes": ["car"], "car_speed_km_h": [50.0]})
    degrees, label = scale_bar(omn.plot.network(omn.Network.from_tables(nodes, links)))
    lat, half = np.radians(52.0), np.radians(degrees) / 2
    metres = 2 * 6_371_008.8 * np.arcsin(np.cos(lat) * np.sin(half))
    assert metres == pytest.approx(label, rel=1e-4)


def test_a_scale_bar_is_a_round_length_of_at_most_a_fifth_of_the_map():
    # A length of 1, 2 or 5 times a power of ten, at most a fifth of the map's longer side and more than a fifth of
    # the next smaller round length's share (round lengths are at most 2.5 times apart). A square of 17 km: a fifth of
    # its side with margins is about 3.9 km, so 3 km or 5 km would be found here if the rule were other.
    ax = omn.plot.network(square(17_000.0))
    _, label = scale_bar(ax)
    longer = max(np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim()))
    leading = label / 10 ** np.floor(np.log10(label))
    assert leading in (1.0, 2.0, 5.0) and longer / 12.5 < label <= longer / 5


def test_a_scale_bar_takes_a_fifth_of_the_maps_longer_side_not_a_quarter():
    # A square of 20 km: with its margins the map's longer side lies between 20 and 25 km (checked), so a fifth of it
    # lies between 4 and 5 km and the longest round length within it is 2 km; a quarter, from 5 to 6.25 km, would
    # give 5 km. Nine tenths of the width, above 18 km, do not limit it.
    ax = omn.plot.network(square(20_000.0))
    assert 20_000.0 < max(np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim())) < 25_000.0
    assert scale_bar(ax)[1] == 2_000.0


def test_a_scale_bar_is_at_most_nine_tenths_of_a_narrow_maps_width():
    # A map 800 m wide and 20 km tall: nine tenths of its width with the margins lie between 500 m and 1 km (checked),
    # so the bar is 500 m; a fifth of its longer side, above 4 km, would give 2 km.
    ax = omn.plot.network(rectangle(800.0, 20_000.0))
    assert 500.0 <= 0.9 * np.ptp(ax.get_xlim()) < 1_000.0 and max(np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim())) / 5 > 2_000.0
    assert scale_bar(ax)[1] == 500.0


def test_a_map_drawn_in_layers_keeps_one_scale_bar():
    network = square()
    ax = omn.plot.network(network)
    omn.plot.routes(network, pd.DataFrame({"links": ["ab;bc"]}), ax=ax)
    assert len([a for a in ax.artists if a.get_gid() == "openmobinet scale bar"]) == 1


def test_a_zoom_draws_the_scale_bar_again_for_the_new_width():
    ax = omn.plot.network(square())
    ax.set_xlim(0.0, 1_000.0)
    ax.set_ylim(0.0, 1_000.0)
    _, label = scale_bar(ax)
    assert label <= 1_000.0 / 5


def test_the_scale_bar_lies_below_the_map():
    # A small map (3 inches), where the margin matplotlib leaves round the data is thinner than the bar.
    ax = omn.plot.network(square(), ax=plt.subplots(figsize=(3, 3))[1])
    ax.figure.canvas.draw()
    bar = [a for a in ax.artists if a.get_gid() == "openmobinet scale bar"][0].get_window_extent()
    assert bar.y1 < ax.transData.transform((0.0, 0.0))[1]


def test_a_tight_layout_keeps_the_scale_bar_in_the_figure():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax in axes:
        omn.plot.network(square(), ax=ax)
    fig.tight_layout()
    fig.canvas.draw()
    assert min(a.get_window_extent().y0 for ax in axes for a in ax.artists) >= 0


def test_the_two_directions_of_a_street_lie_side_by_side():
    """n1 to n2 runs east, so it is drawn south of its centre line (its right), and n2 to n1 north of it."""
    network, _ = case()
    lines = omn.plot.network(network, connectors=False).collections[0].get_paths()
    links = list(network.links["link_id"])
    assert (lines[links.index("n1-n2")].vertices[:, 1] < 0).all()
    assert (lines[links.index("n2-n1")].vertices[:, 1] > 0).all()


def test_zones_by_value_fills_each_outline():
    """Zone S's outline is the square of 1 000 m: the one area drawn has its four corners."""
    network, _ = case()
    areas = omn.plot.zones(network, "jobs").collections[0]
    assert isinstance(areas, matplotlib.collections.PolyCollection)
    assert [path.vertices[:4].tolist() for path in areas.get_paths()] == [[[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0], [0.0, 1000.0]]]


def test_zones_by_value_marks_a_zone_without_an_outline_at_its_point():
    network, _ = case()
    assert omn.plot.zones(network, "jobs").collections[1].get_offsets().tolist() == [[1000.0, 0.0]]  # zone T, on n2


def test_the_zone_with_the_largest_value_takes_the_top_colour_of_the_map():
    network, _ = case()
    color = omn.plot.zones(network, "jobs").collections[0].get_facecolor()[0]
    assert tuple(color) == rgba(RAMP_VOLUME[-1])  # zone S has the most jobs, 120; the default map is the volume's


def test_with_center_a_zone_at_the_center_takes_the_middle_colour_of_the_change_ramp():
    """Zone S at 0, zone T at 5, centred on 0: the scale runs from -5 to 5, so S sits in its middle."""
    network, _ = case()
    ax = omn.plot.zones(network, pd.Series({"S": 0.0, "T": 5.0}), cmap="openmobinet_change", center=0.0)
    assert tuple(ax.collections[0].get_facecolor()[0]) == rgba("#eef1f4")  # the change ramp: red, pale, blue


def test_with_center_the_scale_reaches_as_far_below_the_center_as_above():
    """Zone S at 2, zone T at -4, centred on 0: the scale runs from -4 to 4, so S, at (2 + 4) / 8 = 3/4 of it, takes
    the fourth of the change ramp's five colours, at 0, 1/4, 1/2, 3/4 and 1 (without the centre S would be the top of
    a scale from -4 to 2, the ramp's last colour, #033f55)."""
    network, _ = case()
    ax = omn.plot.zones(network, pd.Series({"S": 2.0, "T": -4.0}), cmap="openmobinet_change", center=0.0)
    assert tuple(ax.collections[0].get_facecolor()[0]) == rgba("#099acf")  # the change ramp: red, pale, blue


def test_with_center_the_scale_reaches_as_far_above_the_center_as_below():
    """Zone S at -2, zone T at 4, centred on 0: the scale runs from -4 to 4, so S, at (-2 + 4) / 8 = 1/4 of it, takes
    the second of the change ramp's five colours (without the centre S would be the bottom of a scale from -2 to 4,
    the ramp's first colour)."""
    network, _ = case()
    ax = omn.plot.zones(network, pd.Series({"S": -2.0, "T": 4.0}), cmap="openmobinet_change", center=0.0)
    assert tuple(ax.collections[0].get_facecolor()[0]) == rgba("#ef4b53")  # the change ramp: red, pale, blue


def test_desire_lines_add_the_two_directions_of_a_pair():
    """S to T 60 and T to S 40 trips per hour are one line of 100; S to U 80 is a line of 80: widths 8 and 6.4 points
    (were the larger direction taken, 60 against 80: 6 and 8)."""
    network, _ = case()
    zones = pd.concat([network.zones, pd.DataFrame({"zone_id": ["U"], "node_id": ["n4"], "shape": [None], "jobs": [10.0]})], ignore_index=True)
    network = network.replace(zones=zones)
    rows = [("S", "T", "everyone", "car", 60.0), ("T", "S", "everyone", "car", 40.0), ("S", "U", "everyone", "car", 80.0)]
    demand = omn.Demand.from_table(pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), network)
    lines = omn.plot.desire_lines(demand, network, max_width=8.0).collections[0]
    assert sorted(np.asarray(lines.get_linewidths()).tolist()) == pytest.approx([6.4, 8.0])


def test_a_route_is_drawn_over_the_network():
    network, _ = case()
    route = omn.shortest_route(network, "S", "T", mode="car")
    ax = omn.plot.routes(network, route)
    assert paths_in(ax) == [8, 2]  # from the centroid a connector and one street link to n2, by n1 or by n3


def test_convergence_draws_one_line_per_model():
    network, demand = case()
    result = omn.assign(network, demand, mode="car", routes="shortest", congestion=False)
    ax = omn.plot.convergence(result)
    assert [line.get_label() for line in ax.lines] == ["car"]


def test_volume_over_capacity_counts_the_car_links_that_have_a_capacity_without_connectors():
    network, demand = case()
    capacity = network.update(["n1-n2", "n2-n3", "centroid_S-n1"], capacity_veh_h=100.0)
    result = omn.assign(capacity, demand, mode="car", routes="shortest", congestion=False)
    ax = omn.plot.volume_capacity(result)
    assert sum(patch.get_height() for patch in ax.patches) == 2  # the two street links; the connector is left out


def link_colors(ax, network):
    """The colour of each street link by its id: the first collection holds the street links in table order."""
    return dict(zip(network.links["link_id"], map(tuple, ax.collections[0].get_colors())))


def test_the_default_map_of_a_network_steps_through_openmobisims_volume_ramp():
    """Values 0, 10, 20 and 30 sit at 0, 1/3, 2/3 and 1 of the map: openmobisim's four volume colours."""
    network, _ = case()
    values = pd.Series({"n1-n2": 0.0, "n2-n3": 10.0, "n3-n4": 20.0, "n4-n1": 30.0})
    colors = link_colors(omn.plot.network(network, color=values, connectors=False), network)
    assert [colors[link] for link in values.index] == [rgba(hex_color) for hex_color in RAMP_VOLUME]


def test_volume_over_capacity_takes_openmobisims_delay_ramp_by_default():
    network, _ = case()
    values = pd.DataFrame({"link_id": ["n1-n2", "n2-n3", "n3-n4", "n4-n1"], "volume_capacity": [0.0, 1.0, 2.0, 3.0]})
    colors = link_colors(omn.plot.network(network, color="volume_capacity", values=values, connectors=False), network)
    assert [colors[link] for link in values["link_id"]] == [rgba(hex_color) for hex_color in RAMP_DELAY]


def test_the_delay_ramp_is_asked_for_by_its_name():
    network, _ = case()
    values = pd.Series({"n1-n2": 5.0, "n2-n3": 20.0})
    colors = link_colors(omn.plot.network(network, color=values, connectors=False, cmap="openmobinet_delay"), network)
    assert colors["n2-n3"] == rgba(RAMP_DELAY[-1])


def test_links_without_a_colour_are_drawn_in_the_networks_grey():
    network, _ = case()
    assert link_colors(omn.plot.network(network, connectors=False), network)["n1-n2"] == rgba(BASE)


@pytest.mark.parametrize("given", [{"n1-n2": 5.0, "n2-n3": 20.0}, {"n1-n2": "a", "n2-n3": "b"}], ids=["numbers", "words"])
def test_a_link_without_a_value_is_drawn_in_the_networks_grey(given):
    network, _ = case()
    colors = link_colors(omn.plot.network(network, color=pd.Series(given), connectors=False), network)
    assert colors["n3-n4"] == rgba(BASE)


def test_the_first_three_words_take_openmobisims_first_three_colours_of_kinds():
    network, _ = case()
    values = pd.Series({"n1-n2": "a", "n2-n3": "b", "n3-n4": "c"})
    colors = link_colors(omn.plot.network(network, color=values, connectors=False), network)
    assert [colors[link] for link in values.index] == [rgba(hex_color) for hex_color in KINDS[:3]]


def test_a_word_that_names_a_mode_takes_its_mode_colour():
    network, _ = case()
    values = pd.Series({"n1-n2": "car", "n2-n3": "bike", "n3-n4": "walk", "n4-n1": "transit"})
    colors = link_colors(omn.plot.network(network, color=values, connectors=False), network)
    assert [colors[link] for link in values.index] == [rgba(MODES[mode]) for mode in values]


def test_connectors_are_drawn_in_openmobisims_muted_colour():
    network, _ = case()
    connectors = omn.plot.network(network).collections[1]
    assert tuple(connectors.get_colors()[0]) == rgba(MUTED)


def test_a_zones_outline_is_drawn_in_openmobisims_muted_colour():
    network, _ = case()
    outline = omn.plot.network(network, zones=True).collections[2]
    assert tuple(outline.get_edgecolor()[0]) == rgba(MUTED)


def test_centroids_and_zones_on_a_node_are_drawn_in_openmobisims_ink():
    network, _ = case()
    ax = omn.plot.network(network, zones=True)
    assert [matplotlib.colors.to_rgba(line.get_color()) for line in ax.lines] == [rgba(INK), rgba(INK)]


def test_desire_lines_are_drawn_in_openmobisims_third_colour_of_volume():
    network, demand = case()
    lines = omn.plot.desire_lines(demand, network).collections[0]
    assert tuple(lines.get_colors()[0][:3]) == pytest.approx(matplotlib.colors.to_rgb(RAMP_VOLUME[2]))  # alpha aside


def test_routes_take_openmobisims_colours_of_kinds_in_order():
    network, _ = case()
    routes = pd.concat([omn.shortest_route(network, "S", "T"), omn.shortest_route(network, "T", "S")])
    ax = omn.plot.routes(network, routes)
    colors = [tuple(lines.get_colors()[0][:3]) for lines in ax.collections[1:]]  # the colour, its transparency aside
    assert colors == [pytest.approx(matplotlib.colors.to_rgb(hex_color)) for hex_color in KINDS[:2]]


def test_the_convergence_line_of_a_mode_takes_its_mode_colour():
    network, demand = case()
    ax = omn.plot.convergence(omn.assign(network, demand, mode="car", routes="shortest", congestion=False))
    assert matplotlib.colors.to_rgba(ax.lines[0].get_color()) == rgba(MODES["car"])


def test_a_new_figure_is_drawn_on_openmobisims_surface():
    network, _ = case()
    assert omn.plot.network(network).figure.get_facecolor() == rgba(SURFACE)


def test_the_theme_gives_matplotlibs_figures_the_papers_surface_and_colours():
    # The paper theme's surface #fbfcfd and its first colour #2a78d6 (openmobisim's light theme).
    with matplotlib.rc_context():
        omn.plot.theme()
        figure, ax = plt.subplots()
        line = ax.plot([0, 1], [0, 1])[0]
        assert (matplotlib.colors.to_hex(figure.get_facecolor()), matplotlib.colors.to_hex(line.get_color())) == ("#fbfcfd", "#2a78d6")
        plt.close(figure)


# The theme's other settings (openmobisim's paper theme: ink #0a1626, softer ink #3d4c5f, muted #55657a, base #c5cfda).
INK2 = "#3d4c5f"


def themed_axes():
    """A figure drawn by matplotlib after `theme()`, with a title, a label and a line; to be closed by the caller."""
    omn.plot.theme()
    figure, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.set_title("a title")
    ax.set_xlabel("a label")
    figure.canvas.draw()
    return figure, ax


def test_the_theme_writes_titles_and_text_in_the_papers_ink():
    with matplotlib.rc_context():
        figure, ax = themed_axes()
        colors = [ax.title.get_color(), figure.text(0.5, 0.5, "a note").get_color()]
        assert [matplotlib.colors.to_hex(c) for c in colors] == [INK, INK]
        plt.close(figure)


def test_the_theme_writes_axis_labels_in_the_softer_ink():
    with matplotlib.rc_context():
        figure, ax = themed_axes()
        assert matplotlib.colors.to_hex(ax.xaxis.label.get_color()) == INK2
        plt.close(figure)


def test_the_theme_draws_the_axis_lines_in_the_networks_grey_and_the_ticks_muted():
    with matplotlib.rc_context():
        figure, ax = themed_axes()
        tick = ax.xaxis.get_major_ticks()[0]
        colors = [ax.spines["left"].get_edgecolor(), tick.tick1line.get_color(), tick.label1.get_color()]
        assert [matplotlib.colors.to_hex(c) for c in colors] == [BASE, MUTED, MUTED]
        plt.close(figure)


def test_the_theme_hides_the_top_and_right_axis_lines():
    with matplotlib.rc_context():
        figure, ax = themed_axes()
        assert {side: spine.get_visible() for side, spine in ax.spines.items()} == {"left": True, "right": False, "bottom": True, "top": False}
        plt.close(figure)
