"""The two built-in cases, DOTNET and Delft, against the published trips and network they are made from.

The published trips are the fixtures `dotnet_trips.parquet` and `delft_trips.parquet` (openmobisim example cases,
version 2, doi:10.5281/zenodo.24585967). Every expected value comes from them, from the SHA-256 of the published
network computed from that record, from geometry written here (a point in a polygon, a polygon's area), or from the
rule that names the cases' classes by their modes (`CLASS_OF_PUBLISHED` gives each published class its name). The
case files are read with pandas, apart from the tests of `omn.case` itself.

Run times are printed; they are asserted only when the environment variable OPENMOBINET_TIME_BUDGETS is 1 (the
budgets hold on the machine they were set on).
"""

import csv
import functools
import hashlib
import io
import math
import os
import time
import warnings
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn

FIXTURES = Path(__file__).parent / "fixtures"
CASES = Path(omn.__file__).parent / "data" / "cases"
NAMES = ("dotnet", "delft")
EARTH_M = 6_371_008.8  # the mean radius of the Earth, metres
#: The rows of each published trips.parquet.
PUBLISHED_TRIPS = {"dotnet": 39_919, "delft": 37_649}
#: SHA-256 of DOTNET's published nodes.parquet and links.parquet (`shasum -a 256` on the record's files).
DOTNET_FILES = {
    "nodes.parquet": "3aae52e0e3ad2062ed90d5fde0403d30c4254d5686245bc34c0ca0631acf7640",
    "links.parquet": "0825320df52ce16ec06b25f2f2a843e6577a8d6a9f5ebea9f7df1b2c9011d63c",
}
#: SHA-256 of Delft's published nodes and links written as CSV text: pandas.read_parquet(file).to_csv(index=False,
#: lineterminator="\n"), encoded as UTF-8, on the record's files.
DELFT_ROWS = {
    "nodes": "1294c2a49164d46f8e81fc2c50e3e47a640514184d49c009846d35c22ef1ae1b",
    "links": "ebb7b5119b74570a250ee9ae38973378bd980b2721fbb6db9c27ab93614bff61",
}
NOT_FOR_CONNECTORS = ("motorway", "motorway_link", "trunk", "trunk_link")
#: The case's name of each class of the published trips. A class is named by every mode its trips may use other than
#: walking, in the order car, bike, transit, joined by hyphens; walking is open to every class but the three that come
#: from outside the area or carry goods, which cannot walk and are named by where they come from or what they carry,
#: then their mode.
CLASS_OF_PUBLISHED = {
    "bike_only": "bike-transit",
    "car_and_bike": "car-bike-transit",
    "car_only": "car-transit",
    "no_vehicle": "transit",
    "from_outside_car": "outside-car",
    "from_outside_transit": "outside-transit",
    "goods": "goods-car",
}
#: The modes a class's name lists, in their order.
MODES_IN_NAMES = ("car", "bike", "transit")
#: The classes of travellers from outside the area and of goods vehicles: the only demand a zone on a network node may
#: have (the classes bike-transit, car-bike-transit, car-transit and transit live inside the area). They cannot walk.
FROM_OUTSIDE_AND_GOODS = {"outside-car", "outside-transit", "goods-car"}


@functools.cache
def table(name, file):
    """A table of a built-in case's folder, read with pandas."""
    return pd.read_parquet(CASES / name / f"{file}.parquet")


@functools.cache
def trips(name):
    return pd.read_parquet(FIXTURES / f"{name}_trips.parquet")


def outline(shape):
    """A zone's outline as a list of (longitude, latitude) corners."""
    return [tuple(float(v) for v in corner.split()) for corner in shape.split(";")]


def is_inside(x, y, polygon):
    """Whether (x, y) lies inside the polygon: a ray from it to the east crosses the polygon's edges an odd number of
    times (the crossing number)."""
    crossings = 0
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            crossings += 1
    return crossings % 2 == 1


def great_circle_m(lon1, lat1, lon2, lat2):
    """The distance in metres between two points given in degrees (haversine)."""
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_M * math.asin(min(1.0, math.sqrt(h)))


def great_circles_m(lon, lat, lons, lats):
    """The distances in metres from one point to each of many, all given in degrees (haversine)."""
    p1, p2, dl = np.radians(lat), np.radians(lats), np.radians(np.asarray(lons) - lon)
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_M * np.arcsin(np.minimum(1.0, np.sqrt(h)))


def modes_of(name):
    """Zone -> the network modes its demand may use; a transit trip reaches its stops on foot."""
    demand, uses = table(name, "demand"), {}
    for origin, destination, modes in zip(demand["origin"], demand["destination"], demand["modes"]):
        network_modes = {"walk" if mode == "transit" else mode for mode in modes.split(";")}
        uses.setdefault(origin, set()).update(network_modes)
        uses.setdefault(destination, set()).update(network_modes)
    return uses


def links_of_mode(links, mode):
    return links[links["modes"].str.split(";").apply(lambda modes: mode in modes)]


# The zones and their points.


@pytest.mark.parametrize("name", NAMES)
def test_every_published_trip_end_is_a_row_of_zone_points(name):
    t = trips(name)
    ends = set(zip(t["origin_lon_deg"], t["origin_lat_deg"]))
    ends |= set(zip(t["destination_lon_deg"], t["destination_lat_deg"]))
    points = table(name, "zone_points")
    assert ends <= set(zip(points["lon_deg"], points["lat_deg"]))


@pytest.mark.parametrize("name", NAMES)
def test_at_most_50_zones(name):
    assert len(table(name, "zones")) <= 50


@pytest.mark.parametrize("name", NAMES)
def test_every_inside_point_lies_inside_its_own_zones_outline(name):
    zones = table(name, "zones").set_index("zone_id")
    points = table(name, "zone_points")
    inside = points[points["zone_id"].map(zones["kind"]) == "inside"]
    assert len(inside) > 0
    outside_own = [
        (lon, lat, zone)
        for lon, lat, zone in zip(inside["lon_deg"], inside["lat_deg"], inside["zone_id"])
        if not is_inside(lon, lat, outline(zones.loc[zone, "shape"]))
    ]
    assert outside_own == []


@pytest.mark.parametrize("name", NAMES)
def test_every_inside_zones_node_lies_inside_its_own_outline(name):
    # Delft's inside zones each name a centroid; DOTNET's name the network node at their one point.
    zones = table(name, "zones")
    zones = zones[zones["kind"] == "inside"]
    position = table(name, "nodes").set_index("node_id")
    outside_own = [
        zone
        for zone, node, shape in zip(zones["zone_id"], zones["node_id"], zones["shape"])
        if not is_inside(position.loc[node, "lon_deg"], position.loc[node, "lat_deg"], outline(shape))
    ]
    assert outside_own == []


@pytest.mark.parametrize("name", NAMES)
def test_the_outlines_fill_their_box_without_gap_or_overlap(name):
    # Areas on a plane of metres east and north (the outlines' corners are in degrees): the sum of the outlines'
    # areas equals the area of the box around all their corners within 1 m2.
    shapes = [outline(shape) for shape in table(name, "zones")["shape"].dropna()]
    corners = np.array([corner for shape in shapes for corner in shape])
    lon0, lat0 = corners[:, 0].min(), corners[:, 1].min()
    k = math.pi / 180 * EARTH_M
    east = math.cos(math.radians(corners[:, 1].mean())) * k

    def area_m2(shape):
        x = (np.array([c[0] for c in shape]) - lon0) * east
        y = (np.array([c[1] for c in shape]) - lat0) * k
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    box_m2 = (corners[:, 0].max() - lon0) * east * (corners[:, 1].max() - lat0) * k
    assert abs(sum(area_m2(shape) for shape in shapes) - box_m2) < 1.0


@pytest.mark.parametrize("name", NAMES)
def test_every_zones_node_is_reached_by_each_mode_its_demand_may_use(name):
    zones, links = table(name, "zones"), table(name, "links")
    reached = {mode: set(links_of_mode(links, mode)["downstream"]) for mode in ("car", "bike", "walk")}
    uses = modes_of(name)
    missed = [
        (zone, mode)
        for zone, node in zip(zones["zone_id"], zones["node_id"])
        for mode in sorted(uses.get(zone, ()))
        if node not in reached[mode]
    ]
    assert missed == []


# The demand, recounted from the published trips.


@pytest.mark.parametrize("name", NAMES)
def test_the_published_trips_counted_through_zone_points_give_the_demand_row_for_row(name):
    points = table(name, "zone_points")
    zone_at = {(lon, lat): zone for lon, lat, zone in zip(points["lon_deg"], points["lat_deg"], points["zone_id"])}
    t = trips(name)
    counted = Counter(
        (zone_at[(olon, olat)], zone_at[(dlon, dlat)], class_id, modes)
        for olon, olat, dlon, dlat, class_id, modes in zip(
            t["origin_lon_deg"], t["origin_lat_deg"], t["destination_lon_deg"], t["destination_lat_deg"],
            t["class_id"].map(CLASS_OF_PUBLISHED), t["modes"],
        )
    )  # fmt: skip
    expected = [(*key, float(count)) for key, count in sorted(counted.items())]
    demand = table(name, "demand")
    columns = ("origin", "destination", "class_id", "modes", "trips_per_h")
    assert list(zip(*(demand[column] for column in columns))) == expected


@pytest.mark.parametrize("name", NAMES)
def test_the_demand_sums_to_the_published_trips(name):
    assert table(name, "demand")["trips_per_h"].sum() == len(trips(name)) == PUBLISHED_TRIPS[name]


@pytest.mark.parametrize("name", NAMES)
def test_the_demand_of_each_class_is_its_published_count(name):
    published = trips(name)["class_id"].map(CLASS_OF_PUBLISHED).value_counts().sort_index().astype(float)
    demand = table(name, "demand").groupby("class_id")["trips_per_h"].sum().sort_index()
    pd.testing.assert_series_equal(demand, published, check_names=False)


# The classes' names: a class is named by the modes its trips may use other than walking.


def walks_by_class(name):
    """Class -> per demand row of the class, whether the row's modes include walking."""
    demand = table(name, "demand")
    walks = demand["modes"].str.split(";").apply(lambda modes: "walk" in modes)
    return {class_id: set(its) for class_id, its in walks.groupby(demand["class_id"])}


@pytest.mark.parametrize("name", NAMES)
def test_every_class_whose_rows_may_all_walk_is_named_by_their_other_modes_in_the_order_car_bike_transit(name):
    demand = table(name, "demand")
    walking = [class_id for class_id, walks in walks_by_class(name).items() if walks == {True}]
    named = {}
    for class_id in walking:
        modes = set(";".join(demand["modes"][demand["class_id"] == class_id]).split(";")) - {"walk"}
        named[class_id] = "-".join(sorted(modes, key=MODES_IN_NAMES.index))
    assert len(named) > 0
    assert named == {class_id: class_id for class_id in named}


def test_delfts_classes_that_cannot_walk_are_outside_car_outside_transit_and_goods_car():
    walks = walks_by_class("delft")
    no_row_walks = {class_id for class_id, its in walks.items() if True not in its}
    some_row_does_not_walk = {class_id for class_id, its in walks.items() if False in its}
    assert no_row_walks == some_row_does_not_walk == {"outside-car", "outside-transit", "goods-car"}


# The network: the published rows, the centroids and the connectors.


def test_dotnet_has_no_centroid_and_no_connector():
    nodes, links, zones = table("dotnet", "nodes"), table("dotnet", "links"), table("dotnet", "zones")
    assert "through" not in nodes.columns or nodes["through"].all()
    assert not (links["road_class"] == "connector").any()
    assert zones["node_id"].isin(nodes["node_id"]).all()


@pytest.mark.parametrize("file", sorted(DOTNET_FILES))
def test_dotnet_network_is_the_published_file(file):
    assert hashlib.sha256((CASES / "dotnet" / file).read_bytes()).hexdigest() == DOTNET_FILES[file]


@pytest.mark.parametrize("file", sorted(DELFT_ROWS))
def test_delft_rows_other_than_centroids_and_connectors_are_the_published_rows(file):
    rows = table("delft", file)
    if file == "nodes":
        rows = rows[rows["through"]].drop(columns="through")
    else:
        rows = rows[rows["road_class"] != "connector"].drop(columns="car_time_min")
    text = rows.to_csv(index=False, lineterminator="\n")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == DELFT_ROWS[file]


def delft_centroids():
    """The node of each Delft zone of several trip-end points, the zones that have a centroid."""
    zones = table("delft", "zones")
    return dict(zip(zones["zone_id"][zones["points"] > 1], zones["node_id"][zones["points"] > 1]))


def test_every_delft_centroid_has_through_false():
    nodes = table("delft", "nodes").set_index("node_id")
    centroids = delft_centroids()
    assert len(centroids) > 0
    assert not nodes.loc[list(centroids.values()), "through"].any()


def test_every_delft_centroid_has_no_link_but_its_connectors():
    links = table("delft", "links")
    foreign = []
    for zone, centroid in delft_centroids().items():
        touching = links[(links["upstream"] == centroid) | (links["downstream"] == centroid)]
        own = touching["link_id"].str.startswith(f"connector_{zone}_") & (touching["road_class"] == "connector")
        foreign += list(touching["link_id"][~own])
        assert len(touching) > 0
    assert foreign == []


def test_no_delft_connector_is_longer_than_250_m():
    links, nodes = table("delft", "links"), table("delft", "nodes").set_index("node_id")
    connectors = links[links["road_class"] == "connector"]
    assert len(connectors) > 0
    straight = [
        great_circle_m(*nodes.loc[up, ["lon_deg", "lat_deg"]], *nodes.loc[down, ["lon_deg", "lat_deg"]])
        for up, down in zip(connectors["upstream"], connectors["downstream"])
    ]
    assert max(straight) <= 250.0
    assert connectors["length_m"].max() <= 250.0


def test_no_delft_connector_ends_on_a_motorway_or_trunk_node():
    # A motorway or trunk node: an end of a link of a motorway, a trunk road or one of their ramps.
    links = table("delft", "links")
    roads = links[links["road_class"].isin(NOT_FOR_CONNECTORS)]
    fast = set(roads["upstream"]) | set(roads["downstream"])
    connectors = links[links["road_class"] == "connector"]
    ends = set(connectors["upstream"]) | set(connectors["downstream"])
    assert ends & fast == set()


# A centroid never stands on a network node; a zone on a network node is for demand from outside or goods only.


def zones_on_network_nodes(name):
    """The zones whose node is a network node (`through` true), not a centroid."""
    zones, through = table(name, "zones"), table(name, "nodes").set_index("node_id")["through"]
    return zones[zones["node_id"].map(through).eq(True)]


def test_every_delft_connector_serving_cars_takes_5_min_by_car():
    # The time to park and to walk between the car and the trip's end: 5 min at each end of a car trip.
    links = table("delft", "links")
    by_car = (links["road_class"] == "connector") & links["modes"].str.split(";").apply(lambda modes: "car" in modes)
    assert by_car.sum() > 0
    assert (links.loc[by_car, "car_time_min"] == 5.0).all()


def test_no_delft_link_but_a_car_connector_has_a_car_time():
    links = table("delft", "links")
    by_car = (links["road_class"] == "connector") & links["modes"].str.split(";").apply(lambda modes: "car" in modes)
    assert links.loc[~by_car, "car_time_min"].isna().all()


def test_no_delft_connector_has_length_0():
    links = table("delft", "links")
    connectors = links[links["road_class"] == "connector"]
    assert len(connectors) > 0
    assert (connectors["length_m"] > 0).all()


def test_no_delft_centroid_is_within_1_m_of_a_network_node():
    nodes = table("delft", "nodes")
    centroids, network = nodes[~nodes["through"]], nodes[nodes["through"]]
    assert len(centroids) > 0
    near = [
        (centroid, float(least))
        for centroid, lon, lat in zip(centroids["node_id"], centroids["lon_deg"], centroids["lat_deg"])
        if (least := great_circles_m(lon, lat, network["lon_deg"], network["lat_deg"]).min()) < 1.0
    ]
    assert near == []


def test_every_delft_inside_zone_has_a_centroid():
    # A centroid: a node through which no route passes (`through` false).
    zones, through = table("delft", "zones"), table("delft", "nodes").set_index("node_id")["through"]
    inside = zones[zones["kind"] == "inside"]
    assert len(inside) > 0
    assert list(inside["zone_id"][~inside["node_id"].map(through).eq(False)]) == []


def test_every_delft_zone_on_a_network_node_is_an_outside_zone():
    on_node = zones_on_network_nodes("delft")
    assert len(on_node) > 0
    assert set(on_node["kind"]) == {"outside"}


def test_the_demand_of_delfts_zones_on_network_nodes_is_from_outside_or_goods_only():
    on_node = set(zones_on_network_nodes("delft")["zone_id"])
    demand = table("delft", "demand")
    theirs = demand[demand["origin"].isin(on_node) | demand["destination"].isin(on_node)]
    assert len(theirs) > 0
    assert set(theirs["class_id"]) <= FROM_OUTSIDE_AND_GOODS


# The transit lines, recounted from the published timetable. The recount below reads the timetable itself and
# shares nothing with the script that made the cases. A line is one route with one sequence of stops; its departures
# are those from its first stop from 07:30 up to, not including, 09:30 (27 000 to 34 200 s).

WINDOW_S = (27_000, 34_200)
KIND_OF_ROUTE_TYPE = {"0": "tram", "1": "metro", "2": "rail", "3": "bus"}


def clock(text):
    hours, minutes, seconds = (int(part) for part in text.split(":"))
    return 3600 * hours + 60 * minutes + seconds


@functools.cache
def timetable(name):
    """The published timetable's tables by name, each a list of rows."""
    with zipfile.ZipFile(FIXTURES / f"{name}_gtfs.zip") as feed:
        return {n[:-4]: list(csv.DictReader(io.TextIOWrapper(feed.open(n), "utf-8-sig"))) for n in feed.namelist()}


@functools.cache
def recounted(name):
    """(route's short name, the stops in order) -> the runs of that route over those stops that leave their first
    stop in the window, each run its calls in order as (arrival, departure) in seconds."""
    feed = timetable(name)
    short_name = {row["route_id"]: row["route_short_name"] or row["route_id"] for row in feed["routes"]}
    route = {row["trip_id"]: row["route_id"] for row in feed["trips"]}
    calls = {}
    for row in feed["stop_times"]:
        calls.setdefault(row["trip_id"], {})[int(row["stop_sequence"])] = (row["stop_id"], clock(row["arrival_time"]), clock(row["departure_time"]))
    runs = {}
    for trip, by_sequence in calls.items():
        in_order = [by_sequence[sequence] for sequence in sorted(by_sequence)]
        if WINDOW_S[0] <= in_order[0][2] < WINDOW_S[1]:
            key = (short_name[route[trip]], route[trip], tuple(stop for stop, _, _ in in_order))
            runs.setdefault(key, []).append([(arrival, departure) for _, arrival, departure in in_order])
    return runs


@functools.cache
def transit_tables(name):
    """The case's three transit tables as its folder holds them (every stop, also those far from the network)."""
    return {file: table(name, file) for file in ("lines", "line_stops", "stops")}


def stops_of_lines(name):
    """line_id -> the line's stops in order, from the case's line_stops table."""
    calls = transit_tables(name)["line_stops"].sort_values(["line_id", "sequence"])
    return {line: tuple(its["stop_id"]) for line, its in calls.groupby("line_id")}


@pytest.mark.parametrize("name", NAMES)
def test_the_lines_are_the_routes_and_stop_sequences_with_a_departure_in_the_window(name):
    made = sorted((line.rsplit(":", 1)[0], stops) for line, stops in stops_of_lines(name).items())
    assert made == sorted((short_name, stops) for short_name, _, stops in recounted(name))


@pytest.mark.parametrize("name", NAMES)
def test_a_lines_headway_is_the_windows_120_minutes_over_its_departures(name):
    lines = transit_tables(name)["lines"].set_index("line_id")["headway_min"]
    made = sorted((line.rsplit(":", 1)[0], stops, lines[line]) for line, stops in stops_of_lines(name).items())
    expected = sorted((short_name, stops, 120.0 / len(runs)) for (short_name, _, stops), runs in recounted(name).items())
    assert [row[:2] for row in made] == [row[:2] for row in expected]
    assert [row[2] for row in made] == pytest.approx([row[2] for row in expected], rel=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_a_lines_riding_times_are_the_means_over_its_departures(name):
    """From the departure at a stop to the departure at the next; on the last segment to the arrival. Minutes."""
    calls = transit_tables(name)["line_stops"].sort_values(["line_id", "sequence"])
    times = {line: its["time_to_next_min"].tolist()[:-1] for line, its in calls.groupby("line_id")}
    made = sorted((line.rsplit(":", 1)[0], stops, times[line]) for line, stops in stops_of_lines(name).items())
    expected = []
    for (short_name, _, stops), runs in recounted(name).items():
        last = len(stops) - 1
        seconds = [[run[i + 1][0 if i + 1 == last else 1] - run[i][1] for run in runs] for i in range(last)]
        expected.append((short_name, stops, [sum(values) / len(values) / 60.0 for values in seconds]))
    expected.sort()
    assert [value for row in made for value in row[2]] == pytest.approx([value for row in expected for value in row[2]], rel=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_the_last_stop_of_every_line_has_no_riding_time(name):
    calls = transit_tables(name)["line_stops"].sort_values(["line_id", "sequence"])
    assert calls.groupby("line_id")["time_to_next_min"].last(skipna=False).isna().all()


@pytest.mark.parametrize("name", NAMES)
def test_lines_of_one_name_are_numbered_from_1_in_order_of_first_departure(name):
    """Among equal first departures (both directions of every DOTNET line leave at the same second) the order is
    that of the route's id, then of the stops' ids."""
    expected = {}
    for (short_name, route, stops), runs in recounted(name).items():
        expected.setdefault(short_name, []).append((min(run[0][1] for run in runs), route, stops))
    numbered = {}
    for line, stops in stops_of_lines(name).items():
        short_name, number = line.rsplit(":", 1)
        numbered.setdefault(short_name, {})[int(number)] = stops
    made = {short_name: [its[number] for number in range(1, len(its) + 1)] for short_name, its in numbered.items()}
    assert made == {short_name: [stops for _, _, stops in sorted(its)] for short_name, its in expected.items()}


@pytest.mark.parametrize("name", NAMES)
def test_a_lines_kind_follows_its_routes_type(name):
    feed = timetable(name)
    kind = {row["route_short_name"] or row["route_id"]: KIND_OF_ROUTE_TYPE.get(row["route_type"], "other") for row in feed["routes"]}
    lines = transit_tables(name)["lines"]
    assert lines["kind"].tolist() == [kind[line.rsplit(":", 1)[0]] for line in lines["line_id"]]


@pytest.mark.parametrize("name", NAMES)
def test_the_stops_are_those_the_lines_call_at_where_the_timetable_puts_them(name):
    stops = transit_tables(name)["stops"].set_index("stop_id")[["lon_deg", "lat_deg"]]
    used = {stop for line in stops_of_lines(name).values() for stop in line}
    published = {row["stop_id"]: (float(row["stop_lon"]), float(row["stop_lat"])) for row in timetable(name)["stops"]}
    assert {stop: tuple(place) for stop, place in zip(stops.index, stops.to_numpy().tolist())} == {stop: published[stop] for stop in used}


@pytest.mark.parametrize("name", NAMES)
def test_every_timetable_names_one_service_day(name):
    feed = timetable(name)
    days = {row["date"] for row in feed.get("calendar_dates", [])} | {row[key] for row in feed.get("calendar", []) for key in ("start_date", "end_date")}
    assert len(days) == 1


@pytest.mark.parametrize("name", NAMES)
def test_case_joins_the_stops_within_1500_m_of_a_walk_node(name):
    """Counted here from the stops' and the walk nodes' places, by the great circle: a stop is joined when a node at
    an end of a walk link, other than a centroid, is within 1 500 m."""
    nodes, links = table(name, "nodes"), table(name, "links")
    walk = links_of_mode(links, "walk")
    ends = nodes[nodes["node_id"].isin(set(walk["upstream"]) | set(walk["downstream"]))]
    if "through" in ends.columns:
        ends = ends[ends["through"]]
    stops = transit_tables(name)["stops"]
    lons, lats = ends["lon_deg"].to_numpy(), ends["lat_deg"].to_numpy()
    near = [stop for stop, lon, lat in zip(stops["stop_id"], stops["lon_deg"], stops["lat_deg"]) if great_circles_m(lon, lat, lons, lats).min() <= 1500.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        case = omn.case(name)
    print(f"{name}: {len(near)} of {len(stops)} stops within 1 500 m of a walk node")
    assert case.transit.stops["stop_id"].tolist() == near


def test_write_case_then_read_case_gives_the_lines_back(tmp_path):
    case = omn.case("dotnet")
    omn.write_case(case, tmp_path / "dotnet")
    again = omn.read_case(tmp_path / "dotnet").transit
    pd.testing.assert_frame_equal(again.line_stops, case.transit.line_stops)
    pd.testing.assert_frame_equal(again.lines, case.transit.lines)
    pd.testing.assert_frame_equal(again.stops, case.transit.stops)


def test_the_limit_on_a_stops_distance_is_written_with_a_case_and_read_back(tmp_path):
    case = omn.case("dotnet")
    tables_of = (case.transit.lines, case.transit.line_stops, case.transit.stops.drop(columns=["node_id", "gap_m"]))
    case.transit = omn.Transit.from_tables(*tables_of, case.network, stop_gap_max=300.0)
    omn.write_case(case, tmp_path / "dotnet")
    assert omn.read_case(tmp_path / "dotnet").transit.stop_gap_max == 300.0


def test_the_limit_on_a_stops_distance_is_not_among_a_read_cases_run_settings(tmp_path):
    omn.write_case(omn.case("dotnet"), tmp_path / "dotnet")
    assert "stop_gap_max" not in omn.read_case(tmp_path / "dotnet").settings


#: The credit each case's network licence asks of a map: Delft's network is OpenStreetMap data (ODbL 1.0, its
#: LICENCE.md), DOTNET's a synthetic city under CC BY 4.0.
CREDITS = {"delft": "© OpenStreetMap contributors", "dotnet": "DOTNET, a synthetic city, CC BY 4.0"}


@pytest.mark.parametrize("name", NAMES)
def test_a_built_in_cases_network_carries_the_credit_its_licence_asks(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        assert omn.case(name).network.credit == CREDITS[name]


@pytest.mark.parametrize("name", NAMES)
def test_every_file_of_a_case_has_the_sha_256_its_folder_lists(name):
    listed = dict(reversed(line.split("  ")) for line in (CASES / name / "SHA256SUMS").read_text().splitlines())
    files = sorted(path.name for path in (CASES / name).iterdir() if path.name not in ("SHA256SUMS", "__pycache__"))
    assert {file: hashlib.sha256((CASES / name / file).read_bytes()).hexdigest() for file in files} == listed


# Reading the built-in cases.


@pytest.mark.parametrize("name", NAMES)
def test_case_gives_the_zone_points_of_its_folder(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)  # Delft's trips inside one zone, counted
        case = omn.case(name)
    pd.testing.assert_frame_equal(case.zone_points, table(name, "zone_points"))


@pytest.mark.parametrize("name", NAMES)
def test_case_has_a_class_for_every_published_class(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        case = omn.case(name)
    assert sorted(case.classes.ids) == sorted(trips(name)["class_id"].map(CLASS_OF_PUBLISHED).unique())


def test_write_case_then_read_case_gives_the_zone_points_back(tmp_path):
    case = omn.case("dotnet")
    omn.write_case(case, tmp_path / "dotnet")
    pd.testing.assert_frame_equal(omn.read_case(tmp_path / "dotnet").zone_points, case.zone_points)


def test_an_unknown_case_is_refused():
    with pytest.raises(ValueError, match="dotnet"):
        omn.case("nowhere")


def budget(what, seconds, most):
    print(f"{what}: {seconds:.3f} s (budget {most} s)")
    if os.environ.get("OPENMOBINET_TIME_BUDGETS") == "1":
        assert seconds < most


def test_delft_loads_within_its_time_budget():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        started = time.perf_counter()
        omn.case("delft")
        seconds = time.perf_counter() - started
    budget("omn.case('delft')", seconds, 1.0)


@pytest.mark.parametrize("name, most", [("dotnet", 2.0), ("delft", 10.0)])
def test_transit_on_a_case_within_its_time_budget(name, most):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        case = omn.case(name)
        started = time.perf_counter()
        omn.assign_transit(case.network, case.transit, case.demand, case.classes)
        seconds = time.perf_counter() - started
    budget(f"transit by optimal strategies on {name}", seconds, most)


@pytest.mark.parametrize("name, most", [("dotnet", 2.0), ("delft", 10.0)])
def test_transit_by_routes_on_a_case_within_its_time_budget(name, most):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        case = omn.case(name)
        started = time.perf_counter()
        omn.assign_transit(case.network, case.transit, case.demand, case.classes, routes="logit")
        seconds = time.perf_counter() - started
    budget(f"transit by the logit among routes on {name}", seconds, most)


def test_all_or_nothing_car_on_delft_within_its_time_budget():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        case = omn.case("delft")
        started = time.perf_counter()
        omn.assign(case.network, case.demand, case.classes, mode="car", routes="shortest", congestion=False)
        seconds = time.perf_counter() - started
    budget("all-or-nothing car on Delft", seconds, 5.0)
