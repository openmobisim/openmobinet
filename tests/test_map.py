"""The interactive map: one self-contained page whose data block holds the tables it was drawn from. Each expected
value is the table the page was written from, or a hand value; the page's data are read back as the page reads
them (`openmobinet.map.read_blob`: base64, zlib, little-endian arrays at the offsets its table of contents gives).
The page's behaviour in a browser (the clicks, the panels, the exports) is not tested here."""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn
from openmobinet.map import read_blob

# Four street nodes on a square of 1 000 m, joined in a ring both ways (8 car links with a capacity); zone S is the
# square's outline with a centroid joined to n1 and n3 (4 connector rows); zone T sits on node n2.
NODES = pd.DataFrame(
    {
        "node_id": ["n1", "n2", "n3", "n4", "centroid_S"],
        "x_m": [0.0, 1000.0, 1000.0, 0.0, 500.0],
        "y_m": [0.0, 0.0, 1000.0, 1000.0, 500.0],
        "through": [True, True, True, True, False],
    }
)
RING = [("n1", "n2"), ("n2", "n3"), ("n3", "n4"), ("n4", "n1")]


def network():
    links = []
    for a, b in RING:
        for up, down in ((a, b), (b, a)):
            links.append({"link_id": f"{up}-{down}", "upstream": up, "downstream": down, "modes": "car", "car_speed_km_h": 30.0, "capacity_veh_h": 600.0, "road_class": "secondary"})
    for end in ("n1", "n3"):
        for up, down in (("centroid_S", end), (end, "centroid_S")):
            links.append({"link_id": f"{up}-{down}", "upstream": up, "downstream": down, "modes": "car", "car_speed_km_h": 30.0, "road_class": "connector"})
    zones = pd.DataFrame({"zone_id": ["S", "T"], "node_id": ["centroid_S", "n2"], "shape": ["0 0;1000 0;1000 1000;0 1000", None], "jobs": [120.0, 30.0]})
    return omn.Network.from_tables(NODES, pd.DataFrame(links), zones)


def demand(net, trips=(300.0, 200.0)):
    rows = [("S", "T", "everyone", "car", trips[0]), ("T", "S", "everyone", "car", trips[1])]
    return omn.Demand.from_table(pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), net)


def read(path):
    return read_blob(path.read_text(encoding="utf-8"))


def texts(array):
    return bytes(array).decode("utf-8").split("\0")[:-1]


def test_the_page_is_one_file(tmp_path):
    net = network()
    written = net.map(tmp_path / "net.html")
    assert written == tmp_path / "net.html"
    assert [p.name for p in tmp_path.iterdir()] == ["net.html"]  # no partial sibling left


def test_writing_a_page_prints_its_address_as_a_file_link(tmp_path, capsys):
    network().map(tmp_path / "net.html")
    assert (tmp_path / "net.html").resolve().as_uri() in capsys.readouterr().out


def test_the_page_names_no_file_and_no_address(tmp_path):
    """Nothing in the page points outside it: no address (`://`), no element that loads a file, no folder of the
    machine that wrote it."""
    folder = tmp_path / "a folder"
    folder.mkdir()
    net = network()
    result = omn.assign(net, demand(net), mode="car", routes="shortest", congestion=False)
    text = result.map(folder / "run.html", net).read_text(encoding="utf-8")
    assert "://" not in text
    for loads in ("<link", "<img", "<iframe", " src=", "@import", "url(", "fetch(", "XMLHttpRequest", "import("):
        assert loads not in text
    assert str(tmp_path) not in text and str(tmp_path.resolve()) not in text


def test_a_result_is_drawn_on_the_network_it_was_run_on_when_none_is_given(tmp_path):
    net = network()
    result = omn.assign(net, demand(net), mode="car", routes="shortest", congestion=False)
    (tmp_path / "given").mkdir(), (tmp_path / "kept").mkdir()
    given = result.map(tmp_path / "given" / "run.html", net).read_bytes()
    assert result.map(tmp_path / "kept" / "run.html").read_bytes() == given


def test_a_result_opened_from_a_folder_is_drawn_only_on_a_network_given(tmp_path):
    net = network()
    omn.assign(net, demand(net), mode="car", routes="shortest", congestion=False).save(tmp_path / "saved")
    with pytest.raises(ValueError, match="network"):
        omn.Result.open(tmp_path / "saved").map(tmp_path / "run.html")


def test_the_flows_read_back_from_the_page_equal_the_result_table(tmp_path):
    net = network()
    result = omn.assign(net, demand(net), mode="car", routes="shortest", congestion=False)
    _, arrays = read(result.map(tmp_path / "run.html", net))
    ids = texts(arrays["lid"])
    read_back = pd.Series(arrays["Mcar.flow"], index=[ids[i] for i in arrays["Mcar"]])
    table = result.links[result.links["mode"] == "car"].set_index("link_id")["flow"]
    assert read_back.to_dict() == table.to_dict()


def test_volume_over_capacity_read_back_equals_the_result_table(tmp_path):
    net = network()
    result = omn.assign(net, demand(net), mode="car", routes="shortest", congestion=False)
    _, arrays = read(result.map(tmp_path / "run.html", net))
    ids = texts(arrays["lid"])
    read_back = pd.Series(arrays["Mcar.volume_capacity"], index=[ids[i] for i in arrays["Mcar"]])
    table = result.links[result.links["mode"] == "car"].set_index("link_id")["volume_capacity"]
    assert read_back.dropna().to_dict() == table.dropna().to_dict()
    assert read_back.isna().to_dict() == table.isna().to_dict()  # the connectors, without a capacity


def test_a_link_column_read_back_equals_the_links_table(tmp_path):
    meta, arrays = read(network().map(tmp_path / "net.html"))
    column = next(c for c in meta["link_columns"] if c["name"] == "capacity_veh_h")
    read_back = pd.Series(arrays[column["arr"]], index=texts(arrays["lid"]))
    table = network().links.set_index("link_id")["capacity_veh_h"]
    assert read_back.dropna().to_dict() == table.dropna().to_dict()


def test_a_word_column_is_held_as_its_words(tmp_path):
    meta, arrays = read(network().map(tmp_path / "net.html"))
    column = next(c for c in meta["link_columns"] if c["name"] == "road_class")
    words = [column["names"][i] for i in arrays[column["arr"]]]
    assert words == list(network().links["road_class"])


def test_positions_in_metres_are_held_in_decimetres_from_the_least_x_and_y(tmp_path):
    """The nodes lie from 0 m to 1 000 m: n3 at (1 000 m, 1 000 m) is (10 000 dm, 10 000 dm) from the corner."""
    _, arrays = read(network().map(tmp_path / "net.html"))
    n3 = texts(arrays["nid"]).index("n3")
    assert (arrays["nx"][n3], arrays["ny"][n3]) == (10_000, 10_000)


def test_positions_in_degrees_are_put_on_a_plane_in_metres(tmp_path):
    """Two nodes 0.01 degree of latitude apart are R x 0.01 x pi / 180 = 1 111.95 m apart (R = 6 371 008.8 m)."""
    nodes = pd.DataFrame({"node_id": ["a", "b"], "lon_deg": [4.0, 4.0], "lat_deg": [52.0, 52.01]})
    links = pd.DataFrame({"link_id": ["ab"], "upstream": ["a"], "downstream": ["b"], "modes": ["car"], "car_speed_km_h": [50.0]})
    _, arrays = read(omn.Network.from_tables(nodes, links).map(tmp_path / "net.html"))
    metres = 6_371_008.8 * 0.01 * math.pi / 180
    assert (arrays["ny"][1] - arrays["ny"][0]) / 10 == pytest.approx(metres, abs=0.05)  # to the decimetre


def test_positions_in_degrees_are_narrowed_east_west_by_the_cosine_of_the_latitude(tmp_path):
    """Two nodes 0.01 degree of longitude apart at 60 degrees north are R x 0.01 x pi / 180 x cos(60) = 555.98 m
    apart (R = 6 371 008.8 m; cos(60 degrees) = 1 / 2)."""
    nodes = pd.DataFrame({"node_id": ["a", "b"], "lon_deg": [4.0, 4.01], "lat_deg": [60.0, 60.0]})
    links = pd.DataFrame({"link_id": ["ab"], "upstream": ["a"], "downstream": ["b"], "modes": ["car"], "car_speed_km_h": [50.0]})
    _, arrays = read(omn.Network.from_tables(nodes, links).map(tmp_path / "net.html"))
    metres = 6_371_008.8 * 0.01 * math.pi / 180 * 0.5
    assert (arrays["nx"][1] - arrays["nx"][0]) / 10 == pytest.approx(metres, abs=0.05)  # to the decimetre


def test_each_zones_outline_is_held_point_by_point(tmp_path):
    """Zone S's outline has 4 points, at the square's corners (in dm); zone T has none."""
    _, arrays = read(network().map(tmp_path / "net.html"))
    starts = arrays["zs"]
    assert list(starts) == [0, 4, 4]
    assert list(zip(arrays["zpx"], arrays["zpy"])) == [(0, 0), (10_000, 0), (10_000, 10_000), (0, 10_000)]


def test_a_centroid_and_a_zone_on_a_network_node_are_told_apart(tmp_path):
    _, arrays = read(network().map(tmp_path / "net.html"))
    assert list(arrays["zk"]) == [1, 0]  # S on its centroid, T on node n2


def test_connectors_are_marked(tmp_path):
    _, arrays = read(network().map(tmp_path / "net.html"))
    marked = {link for link, flag in zip(texts(arrays["lid"]), arrays["con"]) if flag}
    assert marked == {"centroid_S-n1", "n1-centroid_S", "centroid_S-n3", "n3-centroid_S"}


def transit_case():
    """Three stops on the ring's nodes n1, n2, n3; line A calls at n1, n2, n3 every 10 min, line B back every 20."""
    net = network().update([f"{a}-{b}" for a, b in RING] + [f"{b}-{a}" for a, b in RING], modes="car;walk")
    stops = pd.DataFrame({"stop_id": ["s1", "s2", "s3"], "x_m": [0.0, 1000.0, 1000.0], "y_m": [0.0, 0.0, 1000.0]})
    lines = pd.DataFrame({"line_id": ["A", "B"], "kind": ["tram", "bus"], "headway_min": [10.0, 20.0]})
    calls = pd.DataFrame({"line_id": ["A"] * 3 + ["B"] * 3, "sequence": [0, 1, 2] * 2, "stop_id": ["s1", "s2", "s3", "s3", "s2", "s1"], "time_to_next_min": [2.0, 2.0, None] * 2})
    return net, omn.Transit.from_tables(lines, calls, stops, net)


def test_the_riders_of_each_hop_read_back_equal_the_lines_table(tmp_path):
    net, transit = transit_case()
    riders = pd.DataFrame({"line_id": ["A"] * 3 + ["B"] * 3, "sequence": [0, 1, 2] * 2, "stop_id": ["s1", "s2", "s3", "s3", "s2", "s1"],
                           "boardings": [100.0, 20.0, 0.0, 40.0, 5.0, 0.0], "alightings": [0.0, 30.0, 90.0, 0.0, 10.0, 35.0], "flow": [100.0, 90.0, 0.0, 40.0, 35.0, 0.0]})  # fmt: skip
    _, arrays = read(omn.Result({}, lines=riders).map(tmp_path / "run.html", net, transit))
    stops = texts(arrays["sid"])
    hops = {(stops[a], stops[b]): flow for a, b, flow in zip(arrays["ta"], arrays["tb"], arrays["tl"])}
    assert hops == {("s1", "s2"): 100.0, ("s2", "s3"): 90.0, ("s3", "s2"): 40.0, ("s2", "s1"): 35.0}


def test_the_vehicles_of_each_hop_are_60_over_the_headway(tmp_path):
    net, transit = transit_case()
    _, arrays = read(net.map(tmp_path / "net.html", transit=transit))
    stops = texts(arrays["sid"])
    vehicles = {(stops[a], stops[b]): v for a, b, v in zip(arrays["ta"], arrays["tb"], arrays["tv"])}
    assert vehicles == {("s1", "s2"): 6.0, ("s2", "s3"): 6.0, ("s3", "s2"): 3.0, ("s2", "s1"): 3.0}


def pairs_result(car_trips=(60.0, 20.0), named=("car;bike", "car;bike")):
    """Two classes from S to T: 60 + 20 trips by car (or `car_trips`), 15 + 5 by bike on two routes (9 + 3 and 6 + 2
    trips); each class's demand row names `named`."""
    modes = pd.DataFrame(
        {
            "origin": ["S"] * 4, "destination": ["T"] * 4, "class_id": ["a", "a", "b", "b"], "modes": [named[0], named[0], named[1], named[1]],
            "mode": ["car", "bike", "car", "bike"], "logsum": [1.0, 2.0, 1.0, 2.0], "asc": [0.0] * 4, "share": [0.8, 0.2, 0.8, 0.2], "trips_per_h": [car_trips[0], 15.0, car_trips[1], 5.0],
        }
    )  # fmt: skip
    routes = pd.DataFrame(
        {
            "origin": ["S"] * 4, "destination": ["T"] * 4, "class_id": ["a", "a", "b", "b"], "mode": ["bike"] * 4, "route": [0, 1, 0, 1],
            "links": ["centroid_S-n1;n1-n2", "centroid_S-n3;n3-n2"] * 2, "length_m": [1500.0, 1500.0] * 2, "time_min": [6.0, 6.0] * 2,
            "cost": [0.6] * 4, "path_size": [1.0] * 4, "probability": [0.6, 0.4] * 2, "flow": [9.0, 6.0, 3.0, 2.0],
        }
    )  # fmt: skip
    return omn.Result({}, modes=modes, routes=routes)


@pytest.mark.parametrize(
    ("car", "names"),
    [
        ({"routes": "shortest", "congestion": True, "objective": "user"}, {"car": "DUE", "bike": "logit", "walk": "AON", "transit": "strategies"}),
        ({"routes": "logit", "congestion": True, "objective": "user"}, {"car": "SUE route-based", "bike": "logit", "walk": "AON", "transit": "strategies"}),
    ],
)
def test_the_page_names_each_modes_assignment_as_it_is_usually_named(tmp_path, car, names):
    # A run's record of how it assigned each mode, named as the assignments are usually named.
    settings = {"car": car, "bike": {"routes": "logit", "congestion": False}, "walk": {"routes": "shortest", "congestion": False}, "transit": {"routes": "strategies"}}
    result = omn.Result({"model": "run", "settings": settings}, modes=pairs_result().modes, routes=pairs_result().routes)
    meta, _ = read(result.map(tmp_path / "run.html", network()))
    assert {mode: name[0] for mode, name in meta["assignments"].items()} == names


def test_the_page_names_a_link_based_sue_apart(tmp_path):
    # Cars at an SUE on route sets that grow (`route_set` "grown"): the link-based SUE.
    settings = {"car": {"routes": "logit", "congestion": True, "objective": "user", "route_set": "grown"}, "bike": {"routes": "logit", "congestion": False},
                "walk": {"routes": "shortest", "congestion": False}, "transit": {"routes": "strategies"}}  # fmt: skip
    result = omn.Result({"model": "run", "settings": settings}, modes=pairs_result().modes, routes=pairs_result().routes)
    meta, _ = read(result.map(tmp_path / "run.html", network()))
    assert meta["assignments"]["car"][0] == "SUE link-based"


def test_the_page_names_a_grown_set_without_congestion_all_or_nothing(tmp_path):
    # A set grows only under congestion: without it every pair keeps its cheapest route.
    settings = {"car": {"routes": "logit", "congestion": False, "route_set": "grown"}, "bike": {"routes": "logit", "congestion": False},
                "walk": {"routes": "shortest", "congestion": False}, "transit": {"routes": "strategies"}}  # fmt: skip
    result = omn.Result({"model": "run", "settings": settings}, modes=pairs_result().modes, routes=pairs_result().routes)
    meta, _ = read(result.map(tmp_path / "run.html", network()))
    assert meta["assignments"]["car"][0] == "AON"


def test_the_page_names_only_the_modes_a_run_assigned(tmp_path):
    # A run's record holds the settings of all four modes, but it found trips only for car and bike.
    settings = {"car": {"routes": "shortest", "congestion": True, "objective": "user"}, "bike": {"routes": "logit", "congestion": False},
                "walk": {"routes": "shortest", "congestion": False}, "transit": {"routes": "strategies"}}  # fmt: skip
    record = {"model": "run", "settings": settings, "found": {"modes": {"car": {}, "bike": {}}}}
    result = omn.Result(record, modes=pairs_result().modes, routes=pairs_result().routes)
    meta, _ = read(result.map(tmp_path / "run.html", network()))
    assert sorted(meta["assignments"]) == ["bike", "car"]


def test_a_pairs_trips_are_its_rows_added_over_the_classes(tmp_path):
    _, arrays = read(pairs_result().map(tmp_path / "run.html", network()))
    assert list(arrays["qn"]) == [100.0]


def test_a_pairs_journeys_are_its_routes_and_its_modes_without_routes_the_classes_added(tmp_path):
    """Car (80 trips, no routes table), the bike's two routes (12 and 8 trips), the most trips first."""
    _, arrays = read(pairs_result().map(tmp_path / "run.html", network()))
    assert list(zip(arrays["om"], arrays["on"])) == [(0, 80.0), (1, 12.0), (1, 8.0)]


def test_a_pairs_journeys_are_grouped_by_mode_the_mode_with_the_most_trips_first(tmp_path):
    """Car 10 + 5 = 15 trips (no routes table), the bike 20 on two routes (12 and 8): the bike's routes come first,
    though the car carries more trips than either of them."""
    _, arrays = read(pairs_result(car_trips=(10.0, 5.0)).map(tmp_path / "run.html", network()))
    assert list(zip(arrays["om"], arrays["on"])) == [(1, 12.0), (1, 8.0), (0, 15.0)]


def test_a_pair_holds_the_modes_its_demand_rows_name(tmp_path):
    """Class a's row names car and bike, class b's bike and walk: the pair's modes are car, bike and walk, 1 + 2 + 4."""
    _, arrays = read(pairs_result(named=("car;bike", "bike;walk")).map(tmp_path / "run.html", network()))
    assert list(arrays["qm"]) == [7]


def test_a_pairs_modes_are_read_as_the_run_reads_them_spaces_aside(tmp_path):
    """The rows name "car; bike" and "bike ; walk": the modes are still car, bike and walk, 1 + 2 + 4."""
    _, arrays = read(pairs_result(named=("car; bike", "bike ; walk")).map(tmp_path / "run.html", network()))
    assert list(arrays["qm"]) == [7]


def test_a_route_is_held_with_its_links_in_order(tmp_path):
    _, arrays = read(pairs_result().map(tmp_path / "run.html", network()))
    ids, start = texts(arrays["lid"]), arrays["ol"]
    assert [ids[i] for i in arrays["pl"][start[1] : start[2]]] == ["centroid_S-n1", "n1-n2"]


def test_a_text_that_would_end_a_script_is_held_as_given(tmp_path):
    """A road class `</script>` stays in the data, and the page keeps its three script elements."""
    net = network()
    odd = net.update(["n1-n2"], road_class="</script><b>")
    path = odd.map(tmp_path / "odd.html", title="a <title> & more")
    text = path.read_text(encoding="utf-8")
    assert text.count("</script>") == 3
    meta, _ = read_blob(text)
    assert "</script><b>" in next(c for c in meta["link_columns"] if c["name"] == "road_class")["names"]
    assert meta["title"] == "a <title> & more"


def test_two_writes_give_the_same_bytes(tmp_path):
    net = network()
    result = omn.assign(net, demand(net), mode="car", routes="shortest", congestion=False)
    first = result.map(tmp_path / "one.html", net, title="run").read_bytes()
    assert result.map(tmp_path / "two.html", net, title="run").read_bytes() == first


def test_a_folder_is_not_a_page(tmp_path):
    with pytest.raises(IsADirectoryError):
        network().map(tmp_path)


def test_a_mode_the_map_does_not_know_is_refused(tmp_path):
    with pytest.raises(ValueError, match="mode"):
        network().map(tmp_path / "net.html", mode="boat")
    assert not (tmp_path / "net.html").exists()


def test_what_the_page_opens_on_is_the_writers_choice(tmp_path):
    meta, _ = read(network().map(tmp_path / "net.html", color="capacity_veh_h", mode="car"))
    assert meta["show"] == {"mode": "car", "colour": "capacity_veh_h", "width": None}


# Every mode's routes of a pair, read back from the page as the page reads them: per pair its journeys (`qs`), each
# with its mode (`om`), trips (`on`), time (`ot`), links (`ol`, `pl`) or transit points (`os`, `xs`, `xr`, `xl`).
def journeys(arrays, origin, destination):
    """The journeys of one pair: (mode, trips, time, link ids, stops and how each was reached)."""
    zones, links, stops = texts(arrays["zid"]), texts(arrays["lid"]), texts(arrays["sid"])
    out = []
    for p in range(len(arrays["qo"])):
        if (zones[arrays["qo"][p]], zones[arrays["qd"][p]]) != (origin, destination):
            continue
        for o in range(arrays["qs"][p], arrays["qs"][p + 1]):
            path = [links[i] for i in arrays["pl"][arrays["ol"][o] : arrays["ol"][o + 1]]]
            points = [(stops[s], int(r)) for s, r in zip(arrays["xs"][arrays["os"][o] : arrays["os"][o + 1]], arrays["xr"][arrays["os"][o] : arrays["os"][o + 1]])]
            out.append((int(arrays["om"][o]), float(arrays["on"][o]), float(arrays["ot"][o]), path, points))
    return out


def car_run(net):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.run(net, demand(net), routes={"car": "shortest"})


def test_the_car_routes_of_the_equilibrium_are_read_back_from_the_page(tmp_path):
    """From S the two ways to T, by n1 and by n3, are alike link for link: at equilibrium each carries half of the
    300 trips (symmetry)."""
    _, arrays = read(car_run(network()).map(tmp_path / "run.html"))
    routes = {tuple(path): trips for mode, trips, _, path, _ in journeys(arrays, "S", "T") if mode == 0}
    assert routes == pytest.approx({("centroid_S-n1", "n1-n2"): 150.0, ("centroid_S-n3", "n3-n2"): 150.0}, rel=1e-6)


def test_a_result_opened_from_a_folder_draws_no_car_route(tmp_path):
    net = network()
    car_run(net).save(tmp_path / "saved")
    _, arrays = read(omn.Result.open(tmp_path / "saved").map(tmp_path / "run.html", net))
    assert [path for mode, _, _, path, _ in journeys(arrays, "S", "T") if mode == 0] == [[]]


def test_a_result_opened_from_a_folder_says_its_car_routes_are_not_kept(tmp_path):
    net = network()
    car_run(net).save(tmp_path / "saved")
    meta, _ = read(omn.Result.open(tmp_path / "saved").map(tmp_path / "run.html", net))
    assert "not kept" in meta["route_notes"]["car"]


# The map of an assignment (`omn.assign`, `omn.assign_transit`), which has no `modes` table: its pairs and their
# trips come from the demand rows it assigned. The car DUE of the ring above: 300 trips from S to T, 200 from T to S
# (or `trips`).
def car_assignment(net, trips=(300.0, 200.0)):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign(net, demand(net, trips), routes="shortest")


def held_pairs(arrays):
    """The pairs the page holds, in its order: (origin, destination, trips per hour)."""
    zones = texts(arrays["zid"])
    return [(zones[o], zones[d], float(n)) for o, d, n in zip(arrays["qo"], arrays["qd"], arrays["qn"])]


def test_the_map_of_an_assignment_holds_its_pairs_the_busiest_first_with_their_trips(tmp_path):
    # 200 trips from S to T and 300 from T to S: the busiest pair, T to S, first, though S comes before T.
    _, arrays = read(car_assignment(network(), trips=(200.0, 300.0)).map(tmp_path / "due.html"))
    assert held_pairs(arrays) == [("T", "S", 300.0), ("S", "T", 200.0)]


def test_the_page_of_a_car_assignment_names_it_a_due(tmp_path):
    # `omn.assign` of cars on shortest routes, with congestion by default for cars: the deterministic user equilibrium.
    meta, _ = read(car_assignment(network()).map(tmp_path / "due.html"))
    assert meta["assignments"]["car"][0] == "DUE"


def test_the_map_of_an_assignment_holds_only_the_rows_it_routed(tmp_path):
    # Zone U sits on node n5, which a car link leaves (n5 to n2) but none enters: the 50 trips from S to U have no
    # route and are not assigned, so the page holds the pairs S to T and T to S only.
    net = network()
    nodes = pd.concat([net.nodes, pd.DataFrame({"node_id": ["n5"], "x_m": [2000.0], "y_m": [0.0], "through": [True]})], ignore_index=True)
    links = pd.concat([net.links, pd.DataFrame([{"link_id": "n5-n2", "upstream": "n5", "downstream": "n2", "modes": "car", "car_speed_km_h": 30.0, "capacity_veh_h": 600.0, "road_class": "secondary"}])], ignore_index=True)
    zones = pd.concat([net.zones, pd.DataFrame({"zone_id": ["U"], "node_id": ["n5"]})], ignore_index=True)
    with_u = omn.Network.from_tables(nodes, links, zones)
    rows = [("S", "T", "everyone", "car", 300.0), ("T", "S", "everyone", "car", 200.0), ("S", "U", "everyone", "car", 50.0)]
    trips = omn.Demand.from_table(pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), with_u)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign(with_u, trips, routes="shortest")
    _, arrays = read(result.map(tmp_path / "due.html"))
    assert sorted((o, d) for o, d, _ in held_pairs(arrays)) == [("S", "T"), ("T", "S")]


def test_on_the_map_of_an_assignment_a_journey_holds_its_least_cost(tmp_path):
    # All or nothing at free flow, the connector from S's centroid to n3 slowed to 15 km/h: from S to T the one route
    # is by n1, 707.1 m (from (500, 500) to (0, 0)) and 1 000 m at 30 km/h (500 m/min), 3.414 min. Time-only, so its
    # cost is its time; all-or-nothing has no logsum, so the journey holds that least cost.
    net = network().update(["centroid_S-n3"], car_speed_km_h=15.0)
    result = omn.assign(net, demand(net), mode="car", routes="shortest", congestion=False)
    _, arrays = read(result.map(tmp_path / "aon.html"))
    zones = texts(arrays["zid"])
    pair = next(p for p in range(len(arrays["qo"])) if (zones[arrays["qo"][p]], zones[arrays["qd"][p]]) == ("S", "T"))
    values = [float(arrays["oc"][o]) for o in range(arrays["qs"][pair], arrays["qs"][pair + 1])]
    assert values == pytest.approx([(math.hypot(500.0, 500.0) + 1000.0) / 500.0], rel=1e-9)


@pytest.mark.parametrize(("routes", "named"), [("shortest", ["car"]), ("logit", [])])
def test_the_page_names_the_modes_valued_by_their_least_cost(tmp_path, routes, named):
    # Cars by all-or-nothing take the cheapest route and have no logsum: the page calls their value a least cost; by
    # the logit, a logsum.
    net = network()
    result = omn.assign(net, demand(net), mode="car", routes=routes, congestion=False)
    meta, _ = read(result.map(tmp_path / f"{routes}.html"))
    assert meta["least_cost_modes"] == named


def test_on_the_map_of_an_assignment_a_link_shows_the_pairs_whose_routes_use_it(tmp_path):
    """Link n1-n2 leads to T's node: S to T takes it by n1, T to S leaves T by n2-n1 or n2-n3 and never takes it. The
    pairs of a link are those of the journeys whose links (`pl`) hold it, as the page finds them."""
    _, arrays = read(car_assignment(network()).map(tmp_path / "due.html"))
    zones, links = texts(arrays["zid"]), texts(arrays["lid"])
    using = set()
    for p in range(len(arrays["qo"])):
        for o in range(arrays["qs"][p], arrays["qs"][p + 1]):
            if "n1-n2" in [links[i] for i in arrays["pl"][arrays["ol"][o] : arrays["ol"][o + 1]]]:
                using.add((zones[arrays["qo"][p]], zones[arrays["qd"][p]]))
    assert using == {("S", "T")}


def line_case():
    """Four nodes 1 km apart on a line, a walk link each way between neighbours; zones A on node a and D on node d;
    a stop on each node; line L calls at them from a to d every 10 min, 2 min apart, line M back."""
    nodes = pd.DataFrame({"node_id": list("abcd"), "x_m": [0.0, 1000.0, 2000.0, 3000.0], "y_m": 0.0})
    links = [{"link_id": f"{u}{v}", "upstream": u, "downstream": v, "modes": "walk"} for a, b in ("ab", "bc", "cd") for u, v in ((a, b), (b, a))]
    net = omn.Network.from_tables(nodes, pd.DataFrame(links), pd.DataFrame({"zone_id": ["A", "D"], "node_id": ["a", "d"]}))
    stops = pd.DataFrame({"stop_id": [f"s{n}" for n in "abcd"], "x_m": [0.0, 1000.0, 2000.0, 3000.0], "y_m": 0.0})
    lines = pd.DataFrame({"line_id": ["L", "M"], "kind": ["tram", "tram"], "headway_min": [10.0, 10.0]})
    calls = pd.DataFrame({"line_id": ["L"] * 4 + ["M"] * 4, "sequence": [0, 1, 2, 3] * 2, "stop_id": ["sa", "sb", "sc", "sd", "sd", "sc", "sb", "sa"], "time_to_next_min": [2.0, 2.0, 2.0, None] * 2})
    table = pd.DataFrame({"origin": ["A"], "destination": ["D"], "class_id": ["everyone"], "modes": ["transit"], "trips_per_h": [100.0]})
    return net, omn.Transit.from_tables(lines, calls, stops, net), omn.Demand.from_table(table, net)


def transit_run(**settings):
    net, transit, trips = line_case()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return net, transit, omn.run(net, trips, transit=transit, **settings)


# From A to D the cheapest transit route boards L at stop sa and rides it to sd: a wait of 0.5 x 10 min and three
# rides of 2 min, 11 min; any other walks at least 1 km (12.5 min at 4.8 km/h) more. Its points: sa walked to (from
# A's point, 0 m away), then sb, sc and sd ridden to.
def test_a_transit_route_is_drawn_along_its_lines_stops(tmp_path):
    _, _, result = transit_run()
    _, arrays = read(result.map(tmp_path / "run.html"))
    busiest = max((j for j in journeys(arrays, "A", "D") if j[0] == 3), key=lambda j: j[1])
    assert busiest[4] == [("sa", 0), ("sb", 1), ("sc", 1), ("sd", 1)]


def test_a_transit_routes_time_is_its_waits_and_rides_by_hand(tmp_path):
    _, _, result = transit_run()
    _, arrays = read(result.map(tmp_path / "run.html"))
    busiest = max((j for j in journeys(arrays, "A", "D") if j[0] == 3), key=lambda j: j[1])
    assert busiest[2] == pytest.approx(11.0, rel=1e-12)


def test_the_map_of_a_transit_assignment_holds_its_pairs_with_their_trips(tmp_path):
    """The line case's demand: 100 trips from A to D, assigned by optimal strategies."""
    net, transit, trips = line_case()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign_transit(net, transit, trips)
    _, arrays = read(result.map(tmp_path / "strategies.html"))
    assert held_pairs(arrays) == [("A", "D", 100.0)]


def test_the_map_of_a_transit_assignment_by_optimal_strategies_says_why_it_draws_no_route(tmp_path):
    net, transit, trips = line_case()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign_transit(net, transit, trips)
    meta, _ = read(result.map(tmp_path / "strategies.html"))
    assert "not one route" in meta["route_notes"]["transit"]


def test_the_page_of_a_transit_assignment_names_it_optimal_strategies(tmp_path):
    # `omn.assign_transit` assigns by optimal strategies by default.
    net, transit, trips = line_case()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign_transit(net, transit, trips)
    meta, _ = read(result.map(tmp_path / "strategies.html"))
    assert meta["assignments"]["transit"][0] == "strategies"


def test_a_transit_result_opened_from_a_folder_says_its_routes_are_not_kept(tmp_path):
    # A run by optimal strategies saved and opened again is no assignment by optimal strategies in memory: its
    # transit routes are not kept (not "not one route", the note of an assignment's strategies).
    net, transit, result = transit_run()
    result.save(tmp_path / "saved")
    meta, _ = read(omn.Result.open(tmp_path / "saved").map(tmp_path / "run.html", net, transit))
    assert "not kept" in meta["route_notes"]["transit"]


def test_a_transit_route_of_a_saved_routes_table_is_drawn_along_its_lines_stops(tmp_path):
    """Under logit routes the routes table holds each route's rides as text (`L:sa>sd`); a result opened from a
    folder is drawn from it."""
    net, transit, result = transit_run(routes={"transit": "logit"})
    result.save(tmp_path / "saved")
    _, arrays = read(omn.Result.open(tmp_path / "saved").map(tmp_path / "run.html", net, transit))
    busiest = max((j for j in journeys(arrays, "A", "D") if j[0] == 3), key=lambda j: j[1])
    assert busiest[4] == [("sa", 0), ("sb", 1), ("sc", 1), ("sd", 1)]


def test_an_outside_zone_on_a_network_node_is_told_apart(tmp_path):
    """Zone T, on node n2, made an outside zone (a gateway or station at the study area's edge): kind 2."""
    net = network()
    zones = net.zones.assign(kind=["inside", "outside"])
    _, arrays = read(net.replace(zones=zones).map(tmp_path / "net.html"))
    assert list(arrays["zk"]) == [1, 2]


def test_the_page_has_no_zone_filter(tmp_path):
    assert 'id="zonefill"' not in network().map(tmp_path / "net.html").read_text(encoding="utf-8")


def with_credit(net):
    return omn.Network.from_tables(net.nodes, net.links, net.zones, credit="© the makers of the ring")


def test_the_page_shows_the_networks_credit(tmp_path):
    meta, _ = read(with_credit(network()).map(tmp_path / "net.html"))
    assert meta["source"] == "© the makers of the ring"


def test_a_source_given_replaces_the_networks_credit(tmp_path):
    meta, _ = read(with_credit(network()).map(tmp_path / "net.html", source="drawn for a study"))
    assert meta["source"] == "drawn for a study"


def test_a_result_page_shows_the_credit_of_the_network_it_was_run_on(tmp_path):
    net = with_credit(network())
    meta, _ = read(car_run(net).map(tmp_path / "run.html"))
    assert meta["source"] == "© the makers of the ring"


def test_the_map_draws_the_max_routes_cheapest_of_a_pairs_transit_routes_under_the_logit(tmp_path):
    # The logit loads A to D's three cheapest transit routes (`route_set_size` 3); the map draws the cheapest alone
    # (`max_routes` 1): L from sa to sd, 11 min (each other route walks at least 1 km more).
    _, _, result = transit_run(routes={"transit": "logit"}, route_set_size=3, max_routes=1)
    _, arrays = read(result.map(tmp_path / "run.html"))
    assert [j[2] for j in journeys(arrays, "A", "D") if j[0] == 3] == [pytest.approx(11.0, rel=1e-12)]
