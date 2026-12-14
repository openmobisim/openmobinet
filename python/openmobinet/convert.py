"""Converters: a case from the TNTP files of the Transportation Networks for Research, or from a GMNS Plus folder.

TNTP: github.com/bstabler/TransportationNetworks. GMNS Plus: github.com/HanZhengIntelliTransport/GMNS_Plus_Dataset.
Both give car networks whose zones sit on network nodes: no centroid and no connector is made. The demand is one
class, `everyone`, by car.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from openmobinet import tables
from openmobinet.cases import Case
from openmobinet.classes import Classes
from openmobinet.demand import Demand
from openmobinet.network import Network

#: Metres in one unit of length.
METRES_PER = {"m": 1.0, "km": 1000.0, "mi": 1609.344, "ft": 0.3048}
#: Minutes in one unit of time.
MINUTES_PER = {"min": 1.0, "h": 60.0, "s": 1 / 60}
#: The columns of a TNTP network file, in their order.
TNTP_LINK_COLUMNS = (
    "init_node",
    "term_node",
    "capacity",
    "length",
    "free_flow_time",
    "b",
    "power",
    "speed",
    "toll",
    "link_type",
)
#: The GMNS Plus link columns read, and the names they take.
GMNS_LINK_NAMES = {
    "from_node_id": "upstream",
    "to_node_id": "downstream",
    "length": "length_m",
    "capacity": "capacity_veh_h",
    "free_speed": "car_speed_km_h",
    "vdf_alpha": "bpr_alpha",
    "vdf_beta": "bpr_beta",
    "vdf_fftt": "car_time_min",
    "vdf_toll": "toll",
    "geometry": "shape",
}


def from_tntp(net, trips, node=None, flow=None, time_unit="min", length_unit="mi"):
    """A case from TNTP files: the network file `net`, the trips file `trips`, and optionally the node file `node`
    (positions in longitude and latitude; positions that cannot be degrees are taken as plane coordinates as they
    stand) and the flow file `flow` (best-known flows).

    Nodes are 1 to the file's number of nodes; a node below the first through node gets `through = false`. Without
    a node file the nodes are placed on a circle (in metres; for drawing only). Each link gets `car_time_min` (the
    file's free-flow time, in `time_unit`: min, h or s), `capacity_veh_h`, `bpr_alpha` (b), `bpr_beta` (power),
    `length_m` (the file's length in `length_unit`: mi, km, m or ft), and `toll` and `link_type` as read (the toll
    in the file's own unit, kept as the column `toll`: no cost reads it unless a class gives a coefficient on it,
    `car.toll`); with a flow file, `reference_flow` (vehicles per hour). Each TNTP zone is a zone whose node is the node of the same
    number. The demand is class `everyone`, mode `car`, in trips per hour.
    """
    metres = _unit(METRES_PER, length_unit, "length_unit")
    minutes = _unit(MINUTES_PER, time_unit, "time_unit")
    metadata, rows = _read_tntp(net)
    links = _tntp_links(rows, metres, minutes)
    if flow is not None:
        links["reference_flow"] = _tntp_flow(flow, links)
    nodes = _tntp_nodes(metadata, links, node)
    # TNTP zones are the nodes 1 to the number of zones: each zone's node is the node of the same number.
    zones = nodes.iloc[: int(metadata["NUMBER OF ZONES"])].drop(columns="through")
    zones.insert(0, "zone_id", zones["node_id"])
    network = Network.from_tables(nodes, links, zones)
    demand = Demand.from_table(_tntp_trips(trips), network)
    net, trips = Path(net), Path(trips)
    placed = f"placed by {Path(node).name}" if node is not None else "placed on a circle"
    flows = f", with the flows of {Path(flow).name}" if flow is not None else ""
    source = {
        "nodes": f"The nodes of the TNTP file {net.name}, {placed}",
        "links": f"Converted from the TNTP file {net.name}{flows}",
        "zones": f"The zones of {net.name}, each on the node of the same number",
        "demand": f"Converted from the TNTP file {trips.name}",
    }
    name = net.stem[: -len("_net")] if net.stem.endswith("_net") else net.stem
    return Case(name, network, demand, Classes(), None, {}, source)


def from_gmns(folder):
    """A case from a GMNS Plus folder holding `node.csv`, `link.csv` and `demand.csv`.

    Nodes: `node_id`, `x_coord` and `y_coord` (longitude and latitude; positions that cannot be degrees are taken
    as plane coordinates as they stand). A node whose `zone_id` is not empty is that
    zone's node. Links: `link_id`, `from_node_id`, `to_node_id`, `length` (m), `lanes`, `capacity` (veh/h),
    `free_speed` (km/h), `vdf_alpha`, `vdf_beta`, `vdf_fftt` (min, the car's free-flow time), `vdf_toll` (as
    `toll`, which no cost reads unless a class gives a coefficient on it, `car.toll`), `geometry` (a WKT LINESTRING;
    its inner points become `shape`) and `link_type`. Demand: `o_zone_id`,
    `d_zone_id`, `volume` (trips per hour). Every other column is carried.
    """
    folder = Path(folder)
    node = pd.read_csv(folder / "node.csv", dtype={"node_id": str, "zone_id": str}, encoding="utf-8-sig")
    link_ids = {"link_id": str, "from_node_id": str, "to_node_id": str}
    link = pd.read_csv(folder / "link.csv", dtype=link_ids, encoding="utf-8-sig")
    trips = pd.read_csv(folder / "demand.csv", dtype={"o_zone_id": str, "d_zone_id": str}, encoding="utf-8-sig")
    tables.require(node, "node.csv", ["node_id", "x_coord", "y_coord"])
    x_name, y_name = _point_names(node["x_coord"], node["y_coord"])
    nodes = node.drop(columns=["zone_id"], errors="ignore").rename(columns={"x_coord": x_name, "y_coord": y_name})
    zones = pd.DataFrame(columns=["zone_id", "node_id", x_name, y_name])
    if "zone_id" in node.columns:
        on_zone = node[node["zone_id"].notna() & (node["zone_id"].str.strip() != "")]
        zones = pd.DataFrame(
            {
                "zone_id": on_zone["zone_id"].str.strip(),
                "node_id": on_zone["node_id"],
                x_name: on_zone["x_coord"],
                y_name: on_zone["y_coord"],
            }
        )
    links = link.rename(columns=GMNS_LINK_NAMES)
    links["modes"] = "car"
    if "shape" in links.columns:
        links["shape"] = pd.Series([_inner_points(text) for text in links["shape"]], index=links.index, dtype="str")
    network = Network.from_tables(nodes, links, zones)
    table = trips.rename(columns={"o_zone_id": "origin", "d_zone_id": "destination", "volume": "trips_per_h"})
    table["class_id"] = "everyone"
    table["modes"] = "car"
    demand = Demand.from_table(table, network)
    source = {
        "nodes": f"Converted from the GMNS Plus file {folder.name}/node.csv",
        "links": f"Converted from the GMNS Plus file {folder.name}/link.csv",
        "zones": f"The nodes of {folder.name}/node.csv that name a zone",
        "demand": f"Converted from the GMNS Plus file {folder.name}/demand.csv",
    }
    return Case(folder.name, network, demand, Classes(), None, {}, source)


# TNTP files.


def _unit(table, unit, argument):
    if unit not in table:
        raise ValueError(f"{argument} '{unit}' is not one of {', '.join(table)}")
    return table[unit]


def _is_number(text):
    try:
        float(text)
    except ValueError:
        return False
    return True


def _read_tntp(path):
    """The metadata (a dict from tag to text, from lines `<TAG> value`) and the data rows (lists of fields) of a
    TNTP network, node or flow file. Comment lines (`~`), headers and the `;` ending a row are left out."""
    metadata, rows = {}, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        tag = re.match(r"<([^>]+)>(.*)", line)
        if tag:
            metadata[tag.group(1).strip().upper()] = tag.group(2).strip()
            continue
        fields = line.replace(";", " ").split()
        if fields and not line.startswith("~") and _is_number(fields[0]):
            rows.append(fields)
    return metadata, rows


def _tntp_links(rows, metres, minutes):
    width = len(TNTP_LINK_COLUMNS)
    raw = pd.DataFrame([row[:width] + [None] * (width - len(row)) for row in rows], columns=TNTP_LINK_COLUMNS)

    def number(column):
        return pd.to_numeric(raw[column])

    return pd.DataFrame(
        {
            "link_id": [str(row) for row in range(1, len(raw) + 1)],
            "upstream": raw["init_node"],
            "downstream": raw["term_node"],
            "modes": "car",
            "length_m": number("length") * metres,
            "capacity_veh_h": number("capacity"),
            "car_time_min": number("free_flow_time") * minutes,
            "bpr_alpha": number("b"),
            "bpr_beta": number("power"),
            "toll": number("toll"),
            "link_type": number("link_type"),
        }
    )


def _tntp_nodes(metadata, links, node):
    """Nodes 1 to n, `through` false below the first through node, placed by the node file or on a circle."""
    if "NUMBER OF NODES" in metadata:
        count = int(metadata["NUMBER OF NODES"])
    else:
        count = int(pd.concat([links["upstream"], links["downstream"]]).astype(int).max())
    first_through = int(metadata.get("FIRST THRU NODE", "1"))
    numbers = np.arange(1, count + 1)
    nodes = pd.DataFrame({"node_id": [str(number) for number in numbers]})
    if node is None:
        nodes["x_m"], nodes["y_m"] = _circle(count, links["length_m"])
    else:
        _, rows = _read_tntp(node)
        positions = pd.DataFrame([row[:3] for row in rows], columns=["node_id", "x", "y"]).set_index("node_id")
        positions = positions.apply(pd.to_numeric)
        x_name, y_name = _point_names(positions["x"], positions["y"])
        nodes[x_name] = positions["x"].reindex(nodes["node_id"]).to_numpy()
        nodes[y_name] = positions["y"].reindex(nodes["node_id"]).to_numpy()
    nodes["through"] = numbers >= first_through
    return nodes


def _circle(count, lengths):
    """Positions in metres for `count` nodes on a circle, neighbours on it about one mean link length apart (1 km
    when no link has a length). For drawing only: the links' lengths are the file's."""
    positive = lengths[lengths > 0]
    spacing = float(positive.mean()) if len(positive) > 0 else 1000.0
    radius = count * spacing / (2 * np.pi)
    angles = 2 * np.pi * np.arange(count) / count
    return radius * np.cos(angles), radius * np.sin(angles)


def _tntp_trips(path):
    """The demand table of a TNTP trips file: blocks `Origin o` followed by entries `d : trips;`. Comment lines
    (`~`) are left out: one may hold a colon, as `~ Date: June 15, 1999` does."""
    rows, origin = [], None
    text = Path(path).read_text(encoding="utf-8")
    for line in text.split("<END OF METADATA>")[-1].splitlines():
        if line.lstrip().startswith("~"):
            continue
        start = re.match(r"\s*Origin\s+(\S+)", line, flags=re.IGNORECASE)
        if start:
            origin = start.group(1)
            continue
        for destination, trips in re.findall(r"(\S+)\s*:\s*([^;\s]+)", line):
            rows.append((origin, destination, "everyone", "car", float(trips)))
    return pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"])


def _tntp_flow(path, links):
    """The flow file's volume of each link, matched on its two nodes (parallel links in their order)."""
    _, rows = _read_tntp(path)
    flows = pd.DataFrame([row[:3] for row in rows], columns=["upstream", "downstream", "reference_flow"])
    flows["reference_flow"] = pd.to_numeric(flows["reference_flow"])
    flows["n"] = flows.groupby(["upstream", "downstream"]).cumcount()
    keys = links[["upstream", "downstream"]].copy()
    keys["n"] = keys.groupby(["upstream", "downstream"]).cumcount()
    return keys.merge(flows, on=["upstream", "downstream", "n"], how="left")["reference_flow"].to_numpy()


# GMNS Plus files.


def _point_names(x, y):
    """The names of the position columns: longitude and latitude in degrees when every position can be one
    (|x| <= 180 and |y| <= 90), else `x_m`, `y_m`: the file's own plane coordinates as they stand. Neither format
    says its unit, so distances between such positions are in the file's unit; they serve the drawing, and the
    links' lengths are the file's own."""
    x, y = pd.to_numeric(x), pd.to_numeric(y)
    if (x.abs() > 180).any() or (y.abs() > 90).any():
        return "x_m", "y_m"
    return "lon_deg", "lat_deg"


def _inner_points(wkt):
    """The points of a WKT LINESTRING between its two ends, as `x y;x y`; none when it has only its two ends."""
    if pd.isna(wkt) or not str(wkt).strip().upper().startswith("LINESTRING"):
        return None
    inside = re.search(r"\((.*)\)", str(wkt))
    points = [" ".join(point.split()) for point in inside.group(1).split(",")] if inside else []
    return ";".join(points[1:-1]) or None
