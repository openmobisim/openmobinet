"""The interactive map: one self-contained page whose data block holds the tables it was drawn from. Each expected
value is the table the page was written from, or a hand value; the page's data are read back as the page reads
them (`openmobinet.map.read_blob`: base64, zlib, little-endian arrays at the offsets its table of contents gives).
The page's behaviour in a browser (the clicks, the panels, the exports) is not tested here."""

import math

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


def demand(net):
    rows = [("S", "T", "everyone", "car", 300.0), ("T", "S", "everyone", "car", 200.0)]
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
    result = omn.assign(net, demand(net), mode="car", congestion=False)
    text = result.map(folder / "run.html", net).read_text(encoding="utf-8")
    assert "://" not in text
    for loads in ("<link", "<img", "<iframe", " src=", "@import", "url(", "fetch(", "XMLHttpRequest", "import("):
        assert loads not in text
    assert str(tmp_path) not in text and str(tmp_path.resolve()) not in text


def test_a_result_is_drawn_on_the_network_it_was_run_on_when_none_is_given(tmp_path):
    net = network()
    result = omn.assign(net, demand(net), mode="car", congestion=False)
    (tmp_path / "given").mkdir(), (tmp_path / "kept").mkdir()
    given = result.map(tmp_path / "given" / "run.html", net).read_bytes()
    assert result.map(tmp_path / "kept" / "run.html").read_bytes() == given


def test_a_result_opened_from_a_folder_is_drawn_only_on_a_network_given(tmp_path):
    net = network()
    omn.assign(net, demand(net), mode="car", congestion=False).save(tmp_path / "saved")
    with pytest.raises(ValueError, match="network"):
        omn.Result.open(tmp_path / "saved").map(tmp_path / "run.html")


def test_the_flows_read_back_from_the_page_equal_the_result_table(tmp_path):
    net = network()
    result = omn.assign(net, demand(net), mode="car", congestion=False)
    _, arrays = read(result.map(tmp_path / "run.html", net))
    ids = texts(arrays["lid"])
    read_back = pd.Series(arrays["Mcar.flow"], index=[ids[i] for i in arrays["Mcar"]])
    table = result.links[result.links["mode"] == "car"].set_index("link_id")["flow"]
    assert read_back.to_dict() == table.to_dict()


def test_volume_over_capacity_read_back_equals_the_result_table(tmp_path):
    net = network()
    result = omn.assign(net, demand(net), mode="car", congestion=False)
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


def pairs_result():
    """Two classes from S to T: 60 + 20 trips by car, 15 + 5 by bike on two routes (9 + 3 and 6 + 2 trips)."""
    modes = pd.DataFrame(
        {
            "origin": ["S"] * 4, "destination": ["T"] * 4, "class_id": ["a", "a", "b", "b"], "modes": ["car;bike"] * 4,
            "mode": ["car", "bike", "car", "bike"], "cost": [1.0, 2.0, 1.0, 2.0], "share": [0.8, 0.2, 0.8, 0.2], "trips_per_h": [60.0, 15.0, 20.0, 5.0],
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


def test_a_pairs_trips_are_its_rows_added_over_the_classes(tmp_path):
    _, arrays = read(pairs_result().map(tmp_path / "run.html", network()))
    assert list(arrays["qn"]) == [100.0]


def test_a_pairs_journeys_are_its_routes_and_its_modes_without_routes_the_classes_added(tmp_path):
    """Car (80 trips, no routes table), the bike's two routes (12 and 8 trips), the most trips first."""
    _, arrays = read(pairs_result().map(tmp_path / "run.html", network()))
    assert list(zip(arrays["om"], arrays["on"])) == [(0, 80.0), (1, 12.0), (1, 8.0)]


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
    result = omn.assign(net, demand(net), mode="car", congestion=False)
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
