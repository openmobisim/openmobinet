"""Make a built-in case of openmobinet from a published openmobisim case.

Usage: python from_openmobisim.py IN_FOLDER OUT_FOLDER

IN_FOLDER is one case of "openmobisim example cases", version 2 (Zenodo, doi:10.5281/zenodo.24585967), unzipped:
it holds `nodes.parquet`, `links.parquet`, `trips.parquet`, `gtfs.zip`, `run.toml` and `LICENCE.md`. OUT_FOLDER
receives the case: `nodes.parquet`, `links.parquet`, `zones.parquet`, `zone_points.parquet`, `demand.parquet`,
`stops.parquet`, `lines.parquet`, `line_stops.parquet`, `case.toml`, `LICENCE.md` and `SHA256SUMS`. Needs numpy, pandas, pyarrow, scipy and openmobinet. It prints what it made.

The classes: each published class takes its name in `CLASS_NAMES` as the trips and `run.toml` are read. A class is
named by every mode its trips may use other than walking, in the order car, bike, transit, joined by hyphens
(`car-bike-transit`); walking is open to every class, which is why it is not in the name. The three classes that
come from outside the area or carry goods cannot walk: they are named by where they come from or what they carry,
then their mode (`outside-car`, `outside-transit`, `goods-car`). A published class without a name stops the script.
The coefficients take the names of openmobinet as `run.toml` is read (`COEFFICIENT_NAMES`): the record's one
coefficient on euros, `money_eur`, becomes two of the same value, `transit_fare_eur` (a transit fare) and
`cost_per_eur` (the cost units a euro is worth, for the appraisal), and each `is_<mode>` becomes `asc_<mode>`.

How the published trips become zones and a demand table:
1. The trip-end points are the distinct (longitude, latitude) of the trips' origins and destinations.
2. A point is outside when no trip of the resident classes (bike-transit, car-bike-transit, car-transit, transit)
   ends there and at least 100 trips of other classes do (a road's gateway, a railway station). Each outside point is a zone of its own, without an outline.
3. The other points are inside. They are grouped into min(50 - outside points, inside points) zones by k-means on a
   local plane, each point weighted by its trip ends, from a fixed start. A zone's outline is its k-means centre's
   Voronoi cell among the inside centres, cut to the inside points' bounding box widened by 500 m.
4. The zones are named z001, z002, ...: the inside zones by their centre's longitude then latitude, then the
   outside zones the same way.
5. A zone of one point sits on the nearest node that is an end of a link of every mode its demand may use
   (transit counts as walk): no centroid, no connector.
6. A zone of several points gets a centroid, a node `centroid_<zone_id>` through which no route passes, and the
   connectors of `Network.connect` with its defaults. The centroid stands at the zone's k-means centre; where no
   street node (an end of a car link that is not a motorway, a trunk road or one of their ramps, of a bike link and
   of a walk link) lies within 250 m of the centre, it stands on the straight line from the nearest street node to
   the centre, 100 m from that node. A centroid never stands on a node: one within 1 m of a node stops the script.
   A connector that serves cars takes `CAR_CONNECTOR_MIN` (5 min) by car, in the column `car_time_min`: the time to
   park and to walk between the car and the trip's end, which a network without junctions and parking does not
   otherwise hold (its length and its speeds stay as `connect` gives them; bikes and walkers take its length).
7. The published nodes and links stay unchanged and in their order; the centroids and connectors follow them.
8. The demand counts the trips (one trip each, all departing within one hour) per origin zone, destination zone,
   class and set of modes.
9. `case.toml` takes the speeds and the classes' coefficients from `run.toml` (the coefficients under the names of
   openmobinet), its sources from `LICENCE.md`, and the credit the network's licence asks of a map (`CREDITS`).

How the published timetable (`gtfs.zip`, one service day) becomes transit lines by frequency:
10. A line is one route with one sequence of stops. Its departures are those from its first stop inside the
    window of `run.toml` (`window_start_s` up to, not including, `window_end_s`); a sequence without one is left
    out. `headway_min` is the window's minutes divided by the departures. `time_to_next_min` is the mean over
    those departures of the time from the departure at a stop to the departure at the next, and on the last
    segment to the arrival. `line_id` is the route's short name (else its id), a colon and the sequence's number
    among those of that name, in order of first departure (among equal first departures in the order of the
    route's id, then of the stops' ids). `kind` follows the route's type. `stops.parquet` holds the stops the
    lines call at, in the feed's order. Every trip of the feed is taken as running on its one service day, and
    every call as open to boarding and alighting: the feed's calendar exceptions and its `pickup_type` and
    `drop_off_type` are not read.
"""


import hashlib
import re
import shutil
import sys
import time
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import Voronoi

import openmobinet as omn
from timetable import make_lines, read_timetable
from openmobinet.cases import to_toml
from openmobinet.network import distance_m

#: The case's name of each class of the published record (see the module's description).
CLASS_NAMES = {
    "bike_only": "bike-transit",
    "car_and_bike": "car-bike-transit",
    "car_only": "car-transit",
    "no_vehicle": "transit",
    "from_outside_car": "outside-car",
    "from_outside_transit": "outside-transit",
    "goods": "goods-car",
}
#: The names of openmobinet of each coefficient of the published record whose name differs, in their order.
COEFFICIENT_NAMES = {
    "money_eur": ("transit_fare_eur", "cost_per_eur"),
    "is_car": ("asc_car",),
    "is_bike": ("asc_bike",),
    "is_walk": ("asc_walk",),
    "is_transit": ("asc_transit",),
}
RESIDENT = ("bike-transit", "car-bike-transit", "car-transit", "transit")  # the classes living inside the study area
EARTH_M = 6_371_008.8  # the radius of the Earth, metres
MAX_ZONES = 50  # zones per case, at most
OUTSIDE_MIN_ENDS = 100  # an outside point (a gateway or a station) has at least this many trip ends
MARGIN_M = 500.0  # the zones' outlines fill the inside points' bounding box widened by this, metres
MODES = ("car", "bike", "walk")
# A street node, the nearest of which a centroid stays close to, is an end of a car link of a road class other than
# these (and of a bike link and of a walk link).
NOT_FOR_CENTROIDS = ("motorway", "motorway_link", "trunk", "trunk_link")
STREET_WITHIN_M = 250.0  # a centroid has a street node within this, metres (the longest connector of `connect`)
CAR_CONNECTOR_MIN = 5.0  # minutes a car connector takes: parking, and walking between the car and the trip's end
FROM_STREET_M = 100.0  # else it stands this far from the nearest street node, towards its zone's centre, metres
OFF_NODES_M = 1.0  # a centroid nearer than this to any node stops the script, metres
HOUR_S = (27_000, 30_600)  # every departure is in [07:30, 08:30), seconds after midnight
SOURCE = "openmobisim example cases, version 2 (Zenodo, doi:10.5281/zenodo.24585967)"
#: The credit each case's network licence asks of a map drawn from it: Delft's network is OpenStreetMap data (ODbL
#: 1.0), DOTNET's a synthetic city (CC BY 4.0).
CREDITS = {"dotnet": "DOTNET, a synthetic city, CC BY 4.0", "delft": "© OpenStreetMap contributors"}
METHOD = (
    "The trip-end points of the published trips are grouped into at most 50 zones: a point where only travellers "
    "from outside the area start or end (at least 100 of them) is a zone of its own; the others are grouped by "
    "k-means on a local plane, each point weighted by its trip ends, and each such zone's outline is its centre's "
    "Voronoi cell cut to the points' bounding box widened by 500 m. A zone of one point sits on the nearest node "
    "serving its modes, without a centroid or connector. A zone of several points has a centroid, an artificial "
    "node off the network, at its centre, or, where no street node (an end of a car link other than a motorway, a "
    "trunk road or their ramps, of a bike link and of a walk link) lies within 250 m of the centre, 100 m from the "
    "nearest street node on the straight line to the centre; it is joined to the network by the connectors of "
    "Network.connect (per mode the nearest node, then at most 2 more, each at least 100 m from those taken and at "
    "most 250 m from the centroid)."
)


# Positions on a local plane.


def to_plane(lon, lat, lon0, lat0):
    """Metres east and north of (lon0, lat0) on a local plane."""
    k = np.pi / 180 * EARTH_M
    return (np.asarray(lon) - lon0) * np.cos(np.radians(lat0)) * k, (np.asarray(lat) - lat0) * k


def to_degrees(x, y, lon0, lat0):
    """Longitude and latitude of points given in metres on the local plane of (lon0, lat0)."""
    k = np.pi / 180 * EARTH_M
    return lon0 + np.asarray(x) / (np.cos(np.radians(lat0)) * k), lat0 + np.asarray(y) / k


def area_m2(cell):
    """The area of a polygon given by its corners in order (the shoelace formula)."""
    return 0.5 * abs(np.dot(cell[:, 0], np.roll(cell[:, 1], -1)) - np.dot(cell[:, 1], np.roll(cell[:, 0], -1)))


# The classes' names.


def named_classes(trips, run):
    """The trips and run.toml with each published class under its name of CLASS_NAMES and each coefficient under its
    names of COEFFICIENT_NAMES, in the same order."""
    published = set(trips["class_id"]) | set(run["parameters"]["coefficients"])
    assert published <= set(CLASS_NAMES), f"a published class has no name: {sorted(published - set(CLASS_NAMES))}"
    coefficients = {
        CLASS_NAMES[c]: {new: value for name, value in v.items() for new in COEFFICIENT_NAMES.get(name, (name,))}
        for c, v in run["parameters"]["coefficients"].items()
    }
    run = {**run, "parameters": {**run["parameters"], "coefficients": coefficients}}
    return trips.assign(class_id=trips["class_id"].map(CLASS_NAMES)), run


# Steps 1 to 4: points and zones.


def trip_end_points(trips):
    """One row per distinct trip-end point, sorted by longitude then latitude, with its trip ends and whether it is
    outside (no resident's trip ends there, and at least OUTSIDE_MIN_ENDS other trips do)."""
    columns = ["lon_deg", "lat_deg", "class_id"]
    origins = trips[["origin_lon_deg", "origin_lat_deg", "class_id"]].set_axis(columns, axis=1)
    destinations = trips[["destination_lon_deg", "destination_lat_deg", "class_id"]].set_axis(columns, axis=1)
    ends = pd.concat([origins, destinations])
    ends["resident"] = ends["class_id"].isin(RESIDENT)
    points = ends.groupby(["lon_deg", "lat_deg"]).agg(trip_ends=("resident", "size"), resident_ends=("resident", "sum"))
    points = points.reset_index()
    points["outside"] = (points["resident_ends"] == 0) & (points["trip_ends"] >= OUTSIDE_MIN_ENDS)
    return points.sort_values(["lon_deg", "lat_deg"]).reset_index(drop=True)


def weighted_k_means(xy, weight, k):
    """Lloyd's method from a fixed start: the heaviest point, then each time the point farthest from those chosen;
    repeated until no point changes its group. Returns the centres and each point's group."""
    chosen = [int(np.argmax(weight))]
    while len(chosen) < k:
        d2 = ((xy[:, None, :] - xy[chosen][None, :, :]) ** 2).sum(axis=2).min(axis=1)
        chosen.append(int(np.argmax(d2)))
    centres, label = xy[chosen].copy(), None
    while True:
        new = ((xy[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        if label is not None and np.array_equal(new, label):
            return centres, label
        label = new
        for c in range(k):
            mine = label == c
            centres[c] = (xy[mine] * weight[mine, None]).sum(axis=0) / weight[mine].sum()


def cells_in_box(centres, box):
    """Each centre's Voronoi cell cut to the box: with the centres mirrored in the box's four sides every cell is
    finite and ends at the box. Each cell's corners are in order around its centre."""
    x0, y0, x1, y1 = box
    mirrored = [centres]
    for axis, value in ((0, x0), (0, x1), (1, y0), (1, y1)):
        mirror = centres.copy()
        mirror[:, axis] = 2 * value - mirror[:, axis]
        mirrored.append(mirror)
    voronoi = Voronoi(np.vstack(mirrored))
    cells = []
    for i in range(len(centres)):
        corners = voronoi.vertices[voronoi.regions[voronoi.point_region[i]]]
        around = np.arctan2(corners[:, 1] - centres[i, 1], corners[:, 0] - centres[i, 0])
        cells.append(corners[np.argsort(around)])
    return cells


def group_points(trips):
    """The trip-end points with their zone, and one row per zone: its kind, k-means centre and outline (on the
    plane), points and trip ends. Also the plane's origin (the mean point)."""
    p = trip_end_points(trips)
    lon0, lat0 = p["lon_deg"].mean(), p["lat_deg"].mean()
    p["x"], p["y"] = to_plane(p["lon_deg"], p["lat_deg"], lon0, lat0)
    inside, outside = p[~p["outside"]].reset_index(drop=True), p[p["outside"]].reset_index(drop=True)
    k = min(MAX_ZONES - len(outside), len(inside))
    xy = inside[["x", "y"]].to_numpy()
    centres, label = weighted_k_means(xy, inside["trip_ends"].to_numpy(float), k)
    box = (xy[:, 0].min() - MARGIN_M, xy[:, 1].min() - MARGIN_M, xy[:, 0].max() + MARGIN_M, xy[:, 1].max() + MARGIN_M)
    cells = cells_in_box(centres, box)
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    assert abs(sum(area_m2(cell) for cell in cells) - box_area) < 1.0, "the outlines do not fill their box"
    order = np.lexsort((centres[:, 1], centres[:, 0]))  # inside zones by longitude, then latitude
    rank = np.empty(k, int)
    rank[order] = np.arange(k)
    ids = [f"z{i + 1:03d}" for i in range(k + len(outside))]  # the outside points are in order already
    inside["zone_id"] = np.array(ids)[rank[label]]
    outside["zone_id"] = ids[k:]
    rows = [
        {"zone_id": ids[rank[c]], "kind": "inside", "x": centres[c, 0], "y": centres[c, 1], "cell": cells[c],
         "points": int((label == c).sum()), "trip_ends": int(inside["trip_ends"][label == c].sum())}
        for c in order
    ]  # fmt: skip
    rows += [
        {"zone_id": r.zone_id, "kind": "outside", "x": r.x, "y": r.y, "cell": None, "points": 1,
         "trip_ends": int(r.trip_ends)}
        for r in outside.itertuples()
    ]  # fmt: skip
    zone_points = pd.concat([inside, outside])[["lon_deg", "lat_deg", "zone_id", "trip_ends"]]
    zone_points = zone_points.sort_values(["lon_deg", "lat_deg"]).reset_index(drop=True)
    return pd.DataFrame(rows), zone_points, (lon0, lat0)


# Step 8: the demand.


def make_demand(trips, zone_points):
    """Trips per hour by origin zone, destination zone, class and set of modes (trips inside one zone are kept)."""
    start, end = HOUR_S
    assert ((trips["departure_s"] >= start) & (trips["departure_s"] < end)).all(), "a departure is outside the hour"
    zone_of = zone_points.set_index(["lon_deg", "lat_deg"])["zone_id"]
    at = {}
    for end_name in ("origin", "destination"):
        where = pd.MultiIndex.from_frame(trips[[f"{end_name}_lon_deg", f"{end_name}_lat_deg"]])
        at[end_name] = zone_of.reindex(where).to_numpy()
    table = pd.DataFrame({**at, "class_id": trips["class_id"].to_numpy(), "modes": trips["modes"].to_numpy()})
    assert table.notna().all().all(), "a trip end is not a trip-end point"
    demand = table.groupby(["origin", "destination", "class_id", "modes"]).size().rename("trips_per_h").reset_index()
    return demand.astype({"trips_per_h": float})


def modes_of_zones(demand):
    """Zone -> the network modes its trips may use; transit reaches its stops on foot."""
    uses = {}
    for column in ("origin", "destination"):
        for zone, modes in zip(demand[column], demand["modes"]):
            uses.setdefault(zone, set()).update("walk" if m == "transit" else m for m in modes.split(";"))
    return uses


# Steps 5 and 6: each zone's node.


def nodes_of_mode(links, mode, street):
    """The node ids that are an end of a link of the mode (with `street`, for car: not of a motorway or trunk)."""
    has = links[links["modes"].str.split(";").apply(lambda modes: mode in modes)]
    if street and mode == "car":
        has = has[~has["road_class"].isin(NOT_FOR_CENTROIDS)]
    return set(has["upstream"]) | set(has["downstream"])


def in_cell(x, y, cell):
    """Whether (x, y) lies in a convex cell whose corners go counter-clockwise (as `cells_in_box` orders them)."""
    edge, to_point = np.roll(cell, -1, axis=0) - cell, np.array([x, y]) - cell
    return bool((edge[:, 0] * to_point[:, 1] - edge[:, 1] * to_point[:, 0] >= 0).all())


def place_zones(groups, uses, nodes, links, origin):
    """The zones table. A zone of one point sits on the nearest node serving all its modes, at that node's position.
    A zone of several points names no node yet; its position, where `connect` puts its centroid, is its k-means
    centre, or, when no street node lies within STREET_WITHIN_M of the centre, the point FROM_STREET_M from the
    nearest street node on the straight line to the centre. Distances to nodes are great circles, the move is made on
    the plane. Kept for the report: `moved_m` (how far the point or the centre moved), `street_m` (from the centre to
    the nearest street node), the centre (`centre_lon`, `centre_lat`) and the node nearest the centroid (`off_m`)."""
    lon0, lat0 = origin
    lon, lat, node_id = nodes["lon_deg"].to_numpy(), nodes["lat_deg"].to_numpy(), nodes["node_id"].to_numpy()
    nx, ny = to_plane(lon, lat, lon0, lat0)
    served = {m: np.isin(node_id, list(nodes_of_mode(links, m, street=False))) for m in MODES}
    local = {m: np.isin(node_id, list(nodes_of_mode(links, m, street=True))) for m in MODES}
    street = np.flatnonzero(local["car"] & local["bike"] & local["walk"])  # a node of a street for all three modes
    zones = []
    for g in groups.itertuples():
        modes = [m for m in MODES if m in uses[g.zone_id]]
        shape, area = None, np.nan
        if g.kind == "inside":
            slon, slat = to_degrees(g.cell[:, 0], g.cell[:, 1], lon0, lat0)
            shape, area = ";".join(f"{a:.6f} {b:.6f}" for a, b in zip(slon, slat)), area_m2(g.cell) / 1e6
        centre = dict(zip(("centre_lon", "centre_lat"), (float(v) for v in to_degrees(g.x, g.y, lon0, lat0))))
        if g.points == 1:
            ok = np.flatnonzero(np.logical_and.reduce([served[m] for m in modes]))
            j = ok[np.hypot(nx[ok] - g.x, ny[ok] - g.y).argmin()]
            node, x, y, at, street_m, off = node_id[j], nx[j], ny[j], (lon[j], lat[j]), np.nan, (np.nan, None)
        else:
            to_street = distance_m(centre["centre_lon"], centre["centre_lat"], lon[street], lat[street], degrees=True)
            j, street_m = street[to_street.argmin()], float(to_street.min())
            node, x, y = None, g.x, g.y
            if street_m > STREET_WITHIN_M:  # no street near the centre: towards it from the nearest street node
                share = FROM_STREET_M / np.hypot(g.x - nx[j], g.y - ny[j])
                x, y = nx[j] + share * (g.x - nx[j]), ny[j] + share * (g.y - ny[j])
            at = tuple(float(v) for v in to_degrees(x, y, lon0, lat0))
            assert in_cell(x, y, g.cell), f"the centroid of {g.zone_id} is outside its outline"
            to_node = distance_m(at[0], at[1], lon, lat, degrees=True)
            off = (float(to_node.min()), node_id[to_node.argmin()])
            assert off[0] >= OFF_NODES_M, f"the centroid of {g.zone_id} is {off[0]:.2f} m from the node {off[1]}"
        zones.append(
            {"zone_id": g.zone_id, "node_id": node, "lon_deg": at[0], "lat_deg": at[1], "kind": g.kind,
             "shape": shape, "points": g.points, "trip_ends": g.trip_ends, "area_km2": area,
             "moved_m": float(np.hypot(x - g.x, y - g.y)), "street_m": street_m, **centre, "off_m": off[0],
             "off_node": off[1], "modes": modes}
        )  # fmt: skip
    return pd.DataFrame(zones)


def connect(zones, nodes, links):
    """The centroids and connectors of `Network.connect` with its defaults for the zones without a node: the new
    rows of the nodes table and of the links table, and the zones with their node named. `connect` joins every
    zone by car, bike and walk, so each zone it joins must have demand that may use all three."""
    joined = zones[zones["node_id"].isna()]
    assert all(set(modes) == set(MODES) for modes in joined["modes"]), "a zone to connect does not use every mode"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)  # zones without a node, before they are connected
        network = omn.Network.from_tables(nodes, links, zones[["zone_id", "node_id", "lon_deg", "lat_deg"]])
        connected = network.connect()
    new_nodes = connected.nodes.iloc[len(nodes) :].reset_index(drop=True)
    new_links = connected.links.iloc[len(links) :].reset_index(drop=True)
    assert new_nodes["node_id"].str.startswith("centroid_").all() and (new_links["road_class"] == "connector").all()
    named = connected.zones.set_index("zone_id")["node_id"]
    return new_nodes, new_links, zones.assign(node_id=named.reindex(zones["zone_id"]).to_numpy())


# Step 7: the tables, written as Parquet files.


def write(table, path):
    """Write a pyarrow table as a Parquet file, without the schema's metadata (so that the bytes depend on the data
    and the pyarrow version only)."""
    pq.write_table(table.replace_schema_metadata(None), path)


def append_rows(published, rows):
    """The published table (pyarrow) with `rows` (a DataFrame) appended in its schema; a column `rows` lacks is
    missing on them."""
    columns = []
    for field in published.schema:
        values = rows[field.name] if field.name in rows.columns else pd.Series([None] * len(rows))
        values = [None if pd.isna(v) else v for v in values]
        if pa.types.is_integer(field.type):
            values = [None if v is None else int(v) for v in values]
        columns.append(pa.array(values, type=field.type))
    return pa.concat_tables([published, pa.Table.from_arrays(columns, schema=published.schema)])


def write_network(in_folder, out_folder, new_nodes, new_links):
    """nodes.parquet and links.parquet: the published files when nothing is added, else the published rows
    unchanged and in their order, then the centroids (nodes gain the column `through`) and the connectors (links
    gain the column `car_time_min`: `CAR_CONNECTOR_MIN` on a connector that serves cars, missing elsewhere)."""
    if len(new_nodes) == 0 and len(new_links) == 0:
        for name in ("nodes", "links"):
            shutil.copyfile(in_folder / f"{name}.parquet", out_folder / f"{name}.parquet")
        return
    nodes = pq.read_table(in_folder / "nodes.parquet")
    nodes = nodes.append_column("through", pa.array([True] * nodes.num_rows, type=pa.bool_()))
    write(append_rows(nodes, new_nodes.assign(through=False)), out_folder / "nodes.parquet")
    links = pq.read_table(in_folder / "links.parquet")
    links = links.append_column("car_time_min", pa.array([None] * links.num_rows, type=pa.float64()))
    by_car = new_links["modes"].str.split(";").apply(lambda modes: "car" in modes)
    write(append_rows(links, new_links.assign(car_time_min=np.where(by_car, CAR_CONNECTOR_MIN, np.nan))), out_folder / "links.parquet")


def write_tables(out_folder, zones, zone_points, demand, stops, lines, line_stops):
    """The case's tables other than nodes and links as Parquet files, with their columns' types fixed."""
    text, real, whole = pa.string(), pa.float64(), pa.int64()
    columns = {
        "stops": ([("stop_id", text), ("name", text), ("lon_deg", real), ("lat_deg", real)], stops),
        "lines": ([("line_id", text), ("name", text), ("kind", text), ("headway_min", real)], lines),
        "line_stops": ([("line_id", text), ("sequence", whole), ("stop_id", text), ("time_to_next_min", real)],
                       line_stops),
        "zones": ([("zone_id", text), ("node_id", text), ("lon_deg", real), ("lat_deg", real), ("kind", text),
                   ("shape", text), ("points", whole), ("trip_ends", whole)], zones),
        "zone_points": ([("lon_deg", real), ("lat_deg", real), ("zone_id", text), ("trip_ends", whole)], zone_points),
        "demand": ([("origin", text), ("destination", text), ("class_id", text), ("modes", text),
                    ("trips_per_h", real)], demand),
    }  # fmt: skip
    for name, (fields, frame) in columns.items():
        arrays = [pa.array([None if pd.isna(v) else v for v in frame[c]], type=t) for c, t in fields]
        write(pa.Table.from_arrays(arrays, schema=pa.schema(fields)), out_folder / f"{name}.parquet")


# Step 10: the transit lines, from the timetable (timetable.py).


def report_lines(lines, line_stops, stops, left_out, transit):
    headway = lines["headway_min"]
    print(f"lines: {len(lines)} ({left_out} stop sequences without a departure in the window left out), "
          f"{len(line_stops)} calls at {len(stops)} stops")  # fmt: skip
    print(f"  by kind: {lines['kind'].value_counts().sort_index().to_dict()}")
    print(f"  headway, min: least {headway.min():.1f}, median {headway.median():.1f}, largest {headway.max():.1f}; "
          f"{int((headway == headway.max()).sum())} line(s) at the largest")  # fmt: skip
    gap = transit.stops["gap_m"]
    print(f"  stops joined to a walk node: {len(gap)}; within 100 m: {int((gap <= 100).sum())}, "
          f"beyond 1 000 m: {int((gap > 1000).sum())}, the farthest {gap.max() / 1000:.1f} km")  # fmt: skip


# Step 9: case.toml, the licence and the checksums.


def licence_sentences(text):
    """Per file of the published case, what its LICENCE.md says of it: the bullet naming the file, or else the
    first paragraph after the title, which then covers every file."""
    lines = text.splitlines()
    bullets, paragraph = [], []
    for line in lines[1:]:
        if line.startswith("- "):
            bullets.append(line[2:].strip())
        elif line.startswith("  ") and bullets:
            bullets[-1] += " " + line.strip()
        elif line.strip() and not bullets:
            paragraph.append(line.strip())
        elif paragraph and not line.strip():
            break
    said = {}
    for name in ("nodes.parquet", "links.parquet", "trips.parquet", "gtfs.zip", "run.toml"):
        naming = [b for b in bullets if f"`{name}`" in b]
        # "The network (`nodes.parquet`, `links.parquet`): ..." becomes "The network: ...".
        said[name] = re.sub(r"\s*\(`[^)]*`\)", "", naming[0]) if naming else " ".join(paragraph)
    return said


def case_toml(name, run, licence, added):
    """The text of case.toml: the speeds and the classes' coefficients of run.toml, and the sources. `added` tells
    whether centroids and connectors follow the published nodes and links."""
    parameters = run["parameters"]
    said = licence_sentences(licence)
    nodes, links = "The published nodes.parquet, unchanged.", "The published links.parquet, unchanged."
    if added:
        nodes = "The published nodes unchanged and in their order, with through = true, then the centroids."
        links = "The published links unchanged and in their order, then the connectors."
    source = {
        "record": f'{SOURCE}, case "{name}"; the licences are in LICENCE.md.',
        "nodes": f"{said['nodes.parquet']} {nodes}",
        "links": f"{said['links.parquet']} {links}",
        "zones": METHOD,
        "zone_points": "The trip-end points of the published trips, each with its zone and its trip ends.",
        "demand": f"{said['trips.parquet']} The published trips, all departing within one hour, counted per origin "
        "zone, destination zone, class and set of modes.",
        "classes": f"{said['run.toml']} The coefficients and speeds of the published run.toml, the classes renamed by "
        "their modes, money_eur split into transit_fare_eur and cost_per_eur of the same value, and each is_<mode> "
        "named asc_<mode>.",
        "transit": f"{said['gtfs.zip']} One line per route and sequence of stops of the published timetable, its "
        f"headway the {(run['window_end_s'] - run['window_start_s']) // 60} minutes of the run's window divided by "
        "its departures from its first stop in them; a sequence without one is left out.",
    }
    document = {
        "format": 1,
        "name": name,
        "credit": CREDITS[name],
        "parameters": {"bike_speed": parameters["bike_speed"], "walk_speed": parameters["walk_speed"]},
        "classes": {c: {"coefficients": dict(v)} for c, v in parameters["coefficients"].items()},
        "source": source,
    }
    return to_toml(document)


def write_checksums(out_folder):
    """SHA256SUMS: the SHA-256 of every other file of the folder, by name, as `sha256sum` writes it."""
    files = sorted(p for p in out_folder.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files]
    (out_folder / "SHA256SUMS").write_text("".join(lines), encoding="utf-8", newline="\n")


def rows_sha256(path):
    """The SHA-256 of a Parquet table's rows written as CSV text (pandas, no index, a line feed after each row)."""
    text = pd.read_parquet(path).to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# What was made, printed.


def report(name, zones, zone_points, demand, new_links, in_folder, nodes, links):
    """Print the counts of the case: points, zones, trips inside one zone, demand rows, connectors and outlines."""
    inside, outside = zones[zones["kind"] == "inside"], zones[zones["kind"] == "outside"]
    on_node = zones["node_id"].isin(zones["node_id"][~zones["node_id"].str.startswith("centroid_")])
    same = demand["origin"] == demand["destination"]
    total, within = demand["trips_per_h"].sum(), demand.loc[same, "trips_per_h"].sum()
    print(f"case {name}: {len(zone_points)} trip-end points; {len(zones)} zones: {len(inside)} areas, {len(outside)} outside points")
    print(f"zones on a network node {int(on_node.sum())}, with a centroid {int((~on_node).sum())}")
    print(f"trips per hour {total:.0f}; inside one zone {within:.0f} ({100 * within / total:.2f} %)")
    by_class = demand.assign(same=np.where(same, demand["trips_per_h"], 0.0)).groupby("class_id")[["same", "trips_per_h"]].sum()
    print("trips inside one zone by class: " + ", ".join(f"{c} {r.same:.0f} of {r.trips_per_h:.0f}" for c, r in by_class.iterrows()))
    pairs = demand[~same].groupby(["origin", "destination"]).ngroups
    print(f"demand rows {len(demand)} (between two zones {int((~same).sum())}); pairs of zones with demand {pairs}")
    print(f"inside zone areas (km2): least {inside['area_km2'].min():.2f}, median {inside['area_km2'].median():.2f}, most {inside['area_km2'].max():.2f}")
    if len(new_links) == 0:
        print("connectors: none; centroids: none")
    else:
        report_connectors(zones, new_links)
        report_at_centres(zones, nodes, links)
    for kind in sorted({" and ".join(m) for m in outside["modes"]}):
        part = outside[outside["modes"].map(" and ".join) == kind]
        print(f"outside zones on a node of {kind}: {len(part)}, from their point (m): least {part['moved_m'].min():.0f}, most {part['moved_m'].max():.0f}")
    if len(new_links) > 0:
        for table in ("nodes", "links"):
            print(f"published {table} rows as CSV text, SHA-256: {rows_sha256(in_folder / f'{table}.parquet')}")


def report_connectors(zones, new_links):
    """Print the connectors per mode, their lengths, the car connectors per centroid, and the centroids' moves."""
    out = new_links[new_links["link_id"].str.endswith("_out")]
    per_mode = {m: out[out["modes"].str.split(";").apply(lambda modes, m=m: m in modes)] for m in MODES}
    counts = " / ".join(str(len(per_mode[m])) for m in MODES)
    print(f"connectors per mode (car / bike / walk): {counts} ({len(new_links)} link rows)")
    for m in MODES:
        lengths = per_mode[m]["length_m"]
        print(f"  {m}: length (m) least {lengths.min():.1f}, median {lengths.median():.0f}, 90 % {lengths.quantile(0.9):.0f}, longest {lengths.max():.0f}")
    lengths = out["length_m"]
    print(f"  all connectors: length (m) least {lengths.min():.1f}, median {lengths.median():.0f}, 90 % {lengths.quantile(0.9):.0f}, longest {lengths.max():.0f}")
    for m in MODES:
        per = per_mode[m].groupby("upstream").size()
        print(f"  {m} connectors per centroid: 3 on {int((per == 3).sum())}, 2 on {int((per == 2).sum())}, 1 on {int((per == 1).sum())}")
    print(f"  connectors of length 0: {int((out['length_m'] == 0).sum())}")
    centroid = zones[zones["node_id"].str.startswith("centroid_")]
    moved = centroid[centroid["street_m"] > STREET_WITHIN_M]
    print(f"centroids at their zone's k-means centre: {len(centroid) - len(moved)}; moved, with no street node within "
          f"{STREET_WITHIN_M:.0f} m of the centre: {len(moved)}; each inside its own outline: {len(centroid)} of {len(centroid)}")
    for z in moved.itertuples():
        print(f"  {z.zone_id}: the nearest street node {z.street_m:.1f} m from the centre; the centroid moved {z.moved_m:.1f} m "
              f"towards it, to {FROM_STREET_M:.0f} m from it")
    nearest = centroid.loc[centroid["off_m"].idxmin()]
    print(f"least distance of a centroid to any node: {nearest['off_m']:.2f} m ({nearest['zone_id']}, node {nearest['off_node']})")


def report_at_centres(zones, nodes, links):
    """Print the connectors the moved centroids would have at their zones' centres instead (for comparison; the
    case keeps the moved ones): per zone and mode their lengths, from `Network.connect` with its defaults."""
    moved = zones[zones["street_m"] > STREET_WITHIN_M]
    if len(moved) == 0:
        return
    at = moved[["zone_id", "centre_lon", "centre_lat"]].set_axis(["zone_id", "lon_deg", "lat_deg"], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)  # zones without a node, then connectors over 250 m
        network = omn.Network.from_tables(nodes, links, at.assign(node_id=None)).connect()
    out = network.connectors[network.connectors["link_id"].str.endswith("_out")]
    print("at their centres instead, these centroids would have the connectors (m):")
    for z in moved.itertuples():
        own = out[out["upstream"] == f"centroid_{z.zone_id}"]
        lengths = {m: own[own["modes"].str.split(";").apply(lambda modes, m=m: m in modes)]["length_m"] for m in MODES}
        print(f"  {z.zone_id}: " + "; ".join(f"{m} " + ", ".join(f"{v:.1f}" for v in lengths[m]) for m in MODES))


def main(in_folder, out_folder):
    started = time.perf_counter()
    in_folder, out_folder = Path(in_folder), Path(out_folder)
    out_folder.mkdir(parents=True, exist_ok=True)
    trips, nodes, links = (pd.read_parquet(in_folder / f"{n}.parquet") for n in ("trips", "nodes", "links"))
    with open(in_folder / "run.toml", "rb") as file:
        run = tomllib.load(file)
    trips, run = named_classes(trips, run)
    licence = (in_folder / "LICENCE.md").read_text(encoding="utf-8")
    name = in_folder.name
    groups, zone_points, origin = group_points(trips)
    demand = make_demand(trips, zone_points)
    zones = place_zones(groups, modes_of_zones(demand), nodes, links, origin)
    new_nodes, new_links, zones = connect(zones, nodes, links)
    write_network(in_folder, out_folder, new_nodes, new_links)
    feed = read_timetable(in_folder / run["transit"]["gtfs_file"])
    stops, lines, line_stops, left_out = make_lines(feed, run["window_start_s"], run["window_end_s"])
    write_tables(out_folder, zones, zone_points, demand, stops, lines, line_stops)
    toml = case_toml(name, run, licence, added=len(new_links) > 0)
    (out_folder / "case.toml").write_text(toml, encoding="utf-8", newline="\n")
    shutil.copyfile(in_folder / "LICENCE.md", out_folder / "LICENCE.md")
    write_checksums(out_folder)
    report(name, zones, zone_points, demand, new_links, in_folder, nodes, links)
    report_lines(lines, line_stops, stops, left_out, omn.read_case(out_folder).transit)
    print(f"written to {out_folder.name}/ in {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__.split("\n\n")[1])
    main(sys.argv[1], sys.argv[2])
