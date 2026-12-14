"""The figures of a run: each draws the table it is given, so each expected value is read from that table or set by
hand; and every figure can be saved where it is asked to be."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import openmobinet as omn
from test_plot import case as plot_case  # the figures' network with a zone's outline, and its demand

NODES = pd.DataFrame({"node_id": ["n1", "n2", "n3", "n4"], "x_m": [0.0, 1000.0, 1000.0, 0.0], "y_m": [0.0, 0.0, 1000.0, 1000.0]})
RING = [("n1", "n2"), ("n2", "n3"), ("n3", "n4"), ("n4", "n1")]
FIGURES = ("network", "zones", "desire_lines", "routes", "convergence", "volume_capacity", "flows", "transit_lines", "od_matrix", "mode_shares", "choice_tree", "run_convergence", "lorenz")  # fmt: skip


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def network():
    links = [
        {"link_id": f"{u}-{d}", "upstream": u, "downstream": d, "modes": "car;walk", "car_speed_km_h": 30.0, "capacity_veh_h": 500.0}
        for a, b in RING
        for u, d in ((a, b), (b, a))
    ]
    zones = pd.DataFrame({"zone_id": ["A", "B", "C"], "node_id": ["n1", "n2", "n3"]})
    return omn.Network.from_tables(NODES, pd.DataFrame(links), zones)


def links_result():
    """Car flows by hand on two links of the same length: 400 and 100 veh/h; volume over capacity 0.8 and 0.5 (by
    hand, as with capacities of 500 and 200 veh/h), so that the flows' ratio, 4, is not the ratios' own, 1.6."""
    links = pd.DataFrame({"link_id": ["n1-n2", "n3-n4"], "mode": ["car", "car"], "road_class": [None, None], "flow": [400.0, 100.0],
                          "free_flow_min": [2.0, 2.0], "time_min": [2.1, 2.0], "volume_capacity": [0.8, 0.5]})  # fmt: skip
    return omn.Result({}, links=links)


def band_areas(ax, net):
    """Each band's area by link id: the bands are the last collection, in the links' table order of those drawn."""
    def area(path):
        x, y = path.vertices[:-1, 0], path.vertices[:-1, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

    return dict(zip(net.links["link_id"], map(area, ax.collections[-1].get_paths())))


def test_with_width_flow_a_band_is_as_wide_as_its_flow_against_another():
    """400 and 100 veh/h on two links of 1 000 m: the first band is four times the second's area."""
    net = network()
    areas = band_areas(omn.plot.flows(links_result(), net, width="flow"), net)
    assert areas["n1-n2"] == pytest.approx(4 * areas["n3-n4"], rel=1e-9)


def test_a_car_band_is_as_wide_as_its_capacity_by_default():
    """Capacities 500 and 200 veh/h on two links of 1 000 m: the first band is 2.5 times the second's area."""
    net = network().update(["n3-n4"], capacity_veh_h=[200.0])
    areas = band_areas(omn.plot.flows(links_result(), net), net)
    assert areas["n1-n2"] == pytest.approx(2.5 * areas["n3-n4"], rel=1e-9)


def test_a_car_band_is_at_least_three_tenths_of_the_widest_by_default():
    """Capacities 500 and 100 veh/h on two links of 1 000 m: the narrower band is drawn as 0.3 x 500 = 150 veh/h, so
    the first band is 500 / 150 = 10/3 times the second's area (not 5)."""
    net = network().update(["n3-n4"], capacity_veh_h=[100.0])
    areas = band_areas(omn.plot.flows(links_result(), net), net)
    assert areas["n1-n2"] == pytest.approx(10 / 3 * areas["n3-n4"], rel=1e-9)


def test_the_two_directions_of_a_street_stand_apart():
    """n1 (0, 0) to n2 (1 000, 0) and back: each direction's band lies wholly on its own side of the street's centre
    line, y = 0, with a gap: east-bound below it, west-bound above it."""
    net = network()
    ax = omn.plot.flows(links_result(), net)
    paths = dict(zip(net.links["link_id"], ax.collections[-1].get_paths()))
    assert paths["n1-n2"].vertices[:, 1].max() < 0 < paths["n2-n1"].vertices[:, 1].min()


def test_cars_are_coloured_by_volume_over_capacity_by_default():
    """Of the two links with a flow, the larger ratio (0.8) takes the top of openmobisim's delay ramp."""
    net = network()
    ax = omn.plot.flows(links_result(), net)
    colors = dict(zip(net.links["link_id"], map(tuple, ax.collections[-1].get_facecolors())))
    assert colors["n1-n2"] == pytest.approx(matplotlib.colors.to_rgba("#6b0014"))


def test_a_mode_without_links_in_the_result_is_refused():
    with pytest.raises(ValueError, match="bike"):
        omn.plot.flows(links_result(), network(), mode="bike")


def transit_case():
    """Line A (tram) from s1 by s2 to s3 every 10 min, line B (bus) back every 20 min."""
    net = network()
    stops = pd.DataFrame({"stop_id": ["s1", "s2", "s3"], "x_m": [0.0, 1000.0, 1000.0], "y_m": [0.0, 0.0, 1000.0]})
    lines = pd.DataFrame({"line_id": ["A", "B"], "kind": ["tram", "bus"], "headway_min": [10.0, 20.0]})
    calls = pd.DataFrame({"line_id": ["A"] * 3 + ["B"] * 3, "sequence": [0, 1, 2] * 2, "stop_id": ["s1", "s2", "s3", "s3", "s2", "s1"], "time_to_next_min": [2.0, 2.0, None] * 2})
    return net, omn.Transit.from_tables(lines, calls, stops, net)


def polygon_area(path):
    x, y = path.vertices[:-1, 0], path.vertices[:-1, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def transit_bands(ax):
    """Each kind's bands (in the order of its stop pairs, sorted) as their areas, and its collection."""
    return {c.get_label(): c for c in ax.collections if isinstance(c, matplotlib.collections.PolyCollection) and c.get_label() in ("tram", "bus")}


RIDERS = pd.DataFrame({"line_id": ["A"] * 3 + ["B"] * 3, "sequence": [0, 1, 2] * 2, "stop_id": ["s1", "s2", "s3", "s3", "s2", "s1"],
                       "boardings": [100.0, 0.0, 0.0, 40.0, 0.0, 0.0], "alightings": [0.0] * 6, "flow": [100.0, 90.0, 0.0, 40.0, 35.0, 0.0]})  # fmt: skip


def test_a_transit_band_is_as_wide_as_its_kind_of_service_by_default():
    """Each segment is 1 000 m long: a tram band (0.65 of the widest) is 0.65 / 0.4 = 1.625 times a bus band's area."""
    _, transit = transit_case()
    bands = transit_bands(omn.plot.transit_lines(transit))
    assert polygon_area(bands["tram"].get_paths()[0]) == pytest.approx(1.625 * polygon_area(bands["bus"].get_paths()[0]), rel=1e-9)


def test_with_width_riders_a_transit_band_is_as_wide_as_its_riders():
    """Riders 100 and 90 per hour on line A's two segments, 40 and 35 on line B's: band areas in those ratios."""
    _, transit = transit_case()
    bands = transit_bands(omn.plot.transit_lines(transit, omn.Result({}, lines=RIDERS), width="riders"))
    tram = sorted(polygon_area(p) for p in bands["tram"].get_paths())
    bus = sorted(polygon_area(p) for p in bands["bus"].get_paths())
    assert [a / tram[-1] for a in tram + bus] == pytest.approx([0.9, 1.0, 0.35, 0.4], rel=1e-9)


def test_before_a_run_with_width_riders_a_transit_band_is_as_wide_as_its_vehicles_per_hour():
    """Line A (tram) runs 6 vehicles per hour, line B (bus) 3: a tram band is twice a bus band's area."""
    _, transit = transit_case()
    bands = transit_bands(omn.plot.transit_lines(transit, width="riders"))
    assert polygon_area(bands["tram"].get_paths()[0]) == pytest.approx(2 * polygon_area(bands["bus"].get_paths()[0]), rel=1e-9)


def test_each_kind_of_service_takes_openmobisims_colour_of_its_kind():
    _, transit = transit_case()
    bands = transit_bands(omn.plot.transit_lines(transit))
    colors = {kind: tuple(c.get_facecolors()[0]) for kind, c in bands.items()}
    assert colors == {"tram": pytest.approx(matplotlib.colors.to_rgba("#1baf7a")), "bus": pytest.approx(matplotlib.colors.to_rgba("#eda100"))}


def test_the_line_through_two_stops_separates_the_two_directions():
    """s1 (0, 0) to s2 (1 000, 0): line A runs east (its band below y = 0), line B west (above): the stops' line
    passes between them, so the lines go through the stops' centres."""
    _, transit = transit_case()
    bands = transit_bands(omn.plot.transit_lines(transit))
    east = [p for p in bands["tram"].get_paths() if np.ptp(p.vertices[:, 1]) < 100][0]  # the segment s1 to s2
    west = [p for p in bands["bus"].get_paths() if np.ptp(p.vertices[:, 1]) < 100][0]  # the segment s2 to s1
    assert east.vertices[:, 1].max() < 0 < west.vertices[:, 1].min()


def demand():
    rows = [("A", "B", "x", "car", 30.0), ("A", "B", "y", "car;walk", 10.0), ("B", "C", "x", "walk", 5.0), ("C", "A", "x", "car", 7.0)]
    return omn.Demand.from_table(pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), network())


def test_a_matrix_cell_holds_the_trips_of_its_pair():
    """A to B: 30 + 10 trips per hour over two rows; row A, column B of the grid (zones in the network's order)."""
    grid = omn.plot.od_matrix(demand()).images[0].get_array()
    assert grid[0, 1] == 40.0


def test_a_pair_without_trips_holds_zero_trips():
    assert omn.plot.od_matrix(demand()).images[0].get_array()[1, 0] == 0.0


def test_a_skims_value_is_its_mean_over_the_classes_and_a_missing_pair_is_blank():
    skims = pd.DataFrame({"origin": ["A", "A"], "destination": ["B", "B"], "class_id": ["x", "y"], "mode": ["car", "car"], "time_min": [4.0, 6.0]})
    grid = omn.plot.od_matrix(skims, zones=["A", "B"]).images[0].get_array()
    assert grid[0, 1] == 5.0 and bool(grid.mask[1, 0])


def test_the_matrix_colour_bar_says_its_unit():
    ax = omn.plot.od_matrix(demand())
    assert ax.figure.axes[-1].get_ylabel() == "trips per hour"


def modes_result():
    """Two classes, 100 trips per hour in all: car 50 + 10, bike 20 + 10, walk 10 (shares 60, 30 and 10 %)."""
    modes = pd.DataFrame(
        {
            "origin": ["A"] * 5, "destination": ["B"] * 5, "class_id": ["x", "x", "x", "y", "y"], "modes": ["car;bike;walk"] * 3 + ["car;bike"] * 2,
            "mode": ["car", "bike", "walk", "car", "bike"], "logsum": [1.0, 2.0, 3.0, 1.0, 2.0], "asc": [0.0] * 5, "share": [0.625, 0.25, 0.125, 0.5, 0.5],
            "trips_per_h": [50.0, 20.0, 10.0, 10.0, 10.0],
        }
    )  # fmt: skip
    routes = pd.DataFrame(
        {
            "origin": ["A"] * 4, "destination": ["B"] * 4, "class_id": ["x", "x", "y", "y"], "mode": ["bike"] * 4, "route": [0, 1, 0, 1],
            "links": ["n1-n2", "n1-n4;n4-n3;n3-n2"] * 2, "length_m": [1000.0, 3000.0] * 2, "time_min": [4.0, 12.0] * 2, "cost": [0.4, 1.2] * 2,
            "path_size": [1.0] * 4, "probability": [0.75, 0.25, 0.9, 0.1], "flow": [15.0, 5.0, 9.0, 1.0],
        }
    )  # fmt: skip
    return omn.Result({}, modes=modes, routes=routes)


def test_the_mode_shares_are_the_trips_of_each_mode_over_all_trips():
    ax = omn.plot.mode_shares(modes_result())
    widths = {bars.get_label(): bars[0].get_width() for bars in ax.containers}  # one bar container per mode
    assert widths == pytest.approx({"car": 60.0, "bike": 30.0, "walk": 10.0})


def test_the_mode_shares_per_class_are_each_classes_own():
    """Class y: car 10 and bike 10 of its 20 trips per hour, 50 % each."""
    ax = omn.plot.mode_shares(modes_result(), by="class_id")
    bars = [(c.get_label(), p.get_y(), p.get_width()) for c in ax.containers for p in c]  # one container per mode
    lowest = min(y for _, y, _ in bars)  # the second class, y, is the lower bar
    assert {name: w for name, y, w in bars if y == lowest and w > 0} == pytest.approx({"car": 50.0, "bike": 50.0})


def test_the_choice_tree_shows_each_modes_share_and_each_routes_probability():
    """Bike: 30 of 100 trips; its routes carry 15 + 9 = 24 and 5 + 1 = 6 of them, 80 % and 20 % of the bike's (class x
    splits 75 to 25, class y 90 to 10)."""
    texts = [t.get_text() for t in omn.plot.choice_tree(modes_result(), "A", "B").texts]
    assert "bike: 30.0% · logsum 2.00" in texts
    assert [t.split(" · ")[0] for t in texts if t.startswith("route")] == ["route 1: 80.0%", "route 2: 20.0%"]


def test_the_choice_tree_shows_the_least_cost_of_a_mode_without_a_logsum():
    """Walking takes its shortest path: no logsum, its least cost of 3 in the choice, which its box gives."""
    result = modes_result()
    result.modes["cost"] = result.modes["logsum"]
    result.modes.loc[result.modes["mode"] == "walk", "logsum"] = np.nan
    texts = [t.get_text() for t in omn.plot.choice_tree(result, "A", "B").texts]
    assert "walk: 10.0% · least cost 3.00" in texts


def test_the_choice_tree_shows_a_modes_asc_apart_from_its_logsum():
    """An ASC of 0.5 on the bike in both classes: the bike's box gives it beside its logsum."""
    result = modes_result()
    result.modes["asc"] = np.where(result.modes["mode"] == "bike", 0.5, 0.0)
    texts = [t.get_text() for t in omn.plot.choice_tree(result, "A", "B").texts]
    assert "bike: 30.0% · logsum 2.00 · ASC 0.50" in texts


def test_the_choice_tree_says_the_asc_differs_when_the_classes_added_differ():
    """Bike ASC 0.5 in class x and 0 in class y: no one ASC explains the bike's share of both, so the bike's box says
    that the ASC differs by class instead of giving a number."""
    result = modes_result()
    result.modes["asc"] = np.where((result.modes["mode"] == "bike") & (result.modes["class_id"] == "x"), 0.5, 0.0)
    texts = [t.get_text() for t in omn.plot.choice_tree(result, "A", "B").texts]
    assert "bike: 30.0% · logsum 2.00 · ASC differs by class" in texts


def test_a_pair_without_trips_has_no_choice_tree():
    with pytest.raises(ValueError, match="no trips"):
        omn.plot.choice_tree(modes_result(), "B", "A")


def test_the_convergence_of_a_run_draws_the_mode_loop_beside_the_cars_equilibrium():
    iterations = pd.DataFrame(
        {
            "loop": ["modes", "modes", "car", "car", "car"], "iteration": [1, 2, 1, 2, 3], "gap": [0.1, 0.002, 0.5, 0.01, 0.0001],
            "step": [0.5, np.nan, 1.0, 0.5, 0.3], "objective": np.nan, "seconds": [1.0, 2.0, 0.1, 0.2, 0.3], "car_gap": [0.0002, 0.0001, np.nan, np.nan, np.nan],
        }
    )  # fmt: skip
    left, right = omn.plot.run_convergence(omn.Result({"settings": {"mode_gap": 0.005, "car": {"gap": 1e-4}}}, iterations=iterations))
    assert list(left.lines[0].get_ydata()) == [0.1, 0.002] and list(right.lines[0].get_ydata()) == [0.5, 0.01, 0.0001]


# An SUE is the logit under congestion; the logit without it is the stochastic assignment, one loading (the
# manual's table of assignments).
def test_the_convergence_of_a_run_without_congestion_names_the_cars_logit_a_stochastic_assignment():
    iterations = pd.DataFrame({"loop": ["modes"], "iteration": [1], "gap": [0.001], "step": [np.nan], "objective": np.nan, "seconds": [1.0], "car_gap": [np.nan]})  # fmt: skip
    settings = {"mode_gap": 0.005, "car": {"routes": "logit", "congestion": False}}
    _, right = omn.plot.run_convergence(omn.Result({"settings": settings}, iterations=iterations))
    assert right.get_title(loc="left") == "the cars: stochastic assignment (logit)"


def figure_calls():
    """Each figure, called with a path, on the smallest inputs of this file and of test_plot.py."""
    zoned, trips = plot_case()  # zones with an outline and a value, and their demand
    assigned = omn.assign(zoned, trips, mode="car", routes="shortest", congestion=False)
    _, transit = transit_case()
    iterations = pd.DataFrame({"loop": ["modes", "car"], "iteration": [1, 1], "gap": [0.1, 0.5], "step": [np.nan, 1.0], "objective": np.nan, "seconds": [1.0, 0.1], "car_gap": [0.0002, np.nan]})  # fmt: skip
    return {
        "network": lambda path: omn.plot.network(zoned, path=path),
        "zones": lambda path: omn.plot.zones(zoned, "jobs", path=path),
        "desire_lines": lambda path: omn.plot.desire_lines(trips, zoned, path=path),
        "routes": lambda path: omn.plot.routes(zoned, omn.shortest_route(zoned, "S", "T", mode="car"), path=path),
        "convergence": lambda path: omn.plot.convergence(assigned, path=path),
        "volume_capacity": lambda path: omn.plot.volume_capacity(assigned, path=path),
        "flows": lambda path: omn.plot.flows(links_result(), network(), path=path),
        "transit_lines": lambda path: omn.plot.transit_lines(transit, path=path),
        "od_matrix": lambda path: omn.plot.od_matrix(demand(), path=path),
        "mode_shares": lambda path: omn.plot.mode_shares(modes_result(), path=path),
        "choice_tree": lambda path: omn.plot.choice_tree(modes_result(), "A", "B", path=path),
        "run_convergence": lambda path: omn.plot.run_convergence(omn.Result({"settings": {}}, iterations=iterations), path=path),
        "lorenz": lambda path: omn.plot.lorenz([1.0, 2.0, 4.0], path=path),
    }


@pytest.mark.parametrize("name", FIGURES)
def test_every_figure_is_saved_where_it_is_asked(name, tmp_path):
    figure_calls()[name](tmp_path / f"{name}.png")
    assert (tmp_path / f"{name}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_figure_saved_is_written_and_its_address_printed(tmp_path, capsys):
    path = tmp_path / "shares.png"
    omn.plot.mode_shares(modes_result(), path=path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.resolve().as_uri() in capsys.readouterr().out
