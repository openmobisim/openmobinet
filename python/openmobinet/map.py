"""The interactive map: one self-contained HTML page of a network (`network.map`) or of a run's results on it
(`Result.map`), adapted from the map of openmobisim, the sibling simulator.

The page holds its style, its script and its data, and loads nothing: it opens from disk in any current browser,
with no server, network connection or library, and names no file or folder of the machine that wrote it. Its
script and style are the files of `openmobinet/page/`. Writing a page prints its address as a clickable
`file://` link (and, in a notebook, shows a link below the cell) and returns its path.

The data are two blocks: `meta` (JSON: the title, the themes, what each array is) and `blob` (base64 of a zlib
stream of little-endian typed arrays laid end to end, each starting on a multiple of 8 bytes; `meta.arrays` gives
each array's name `n`, type `t` (`u8`, `u32`, `i32`, `f64`), byte offset `o` and count `c`). Positions are whole
decimetres from `meta.origin` (metres; positions in degrees are first put on a plane: x = R · Δlongitude · cos(mean
latitude), y = R · Δlatitude, R = 6 371 008.8 m). The arrays (4 294 967 295 in a `u32` means none):

| Arrays | Per | What |
|---|---|---|
| `nx`, `ny` (i32) | node | position |
| `vs` (u32) | link, + 1 | the first of the link's shape points in `dx`, `dy` |
| `dx`, `dy` (i32) | shape point | each from the one before it in the arrays (the first from the origin) |
| `nid`, `lid`, `zid`, `sid` (u8) | — | the ids of the nodes, links, zones, stops: UTF-8, each followed by a 0 byte |
| `lu`, `ld` (u32), `lm`, `cls`, `con` (u8) | link | its two nodes; its modes (1 car + 2 bike + 4 walk); its drawing class; 1 for a connector |
| `rc` (u32) | link | only when every link has a road class: its class in `meta.road_classes` |
| `L<i>` | link | the links table's column `meta.link_columns[i]`: f64 numbers, u32 categories, or u8 texts |
| `M<mode>`, `M<mode>.<column>` | row of the result's links of the mode | the link (u32) and the row's values (f64) |
| `zx`, `zy` (i32), `zn` (u32), `zk` (u8) | zone | its point, its node, its kind: 0 on a network node, 1 a centroid, 2 an outside zone (a gateway or station at the study area's edge) on a network node |
| `zs` (u32), `zpx`, `zpy` (i32) | zone + 1, outline point | the first of the zone's outline points; the points |
| `Z<i>` | zone | the zones table's column `meta.zone_columns[i]`, as `L<i>` |
| `tsx`, `tsy` (i32), `tsb` (f64) | stop | position; boardings per hour (NaN before a run) |
| `ta`, `tb` (u32), `tk` (u8), `tl`, `tv` (f64) | hop | from stop, to stop, kind, riders per hour (NaN before a run), vehicles per hour |
| `hs`, `hl` (u32) | hop + 1, line | the lines of each hop, as their place in `meta.lines` |
| `qo`, `qd` (u32), `qn`, `qr` (f64), `qs` (u32), `qm` (u8) | pair | its zones, its trips per hour, of them on rows naming one mode, its first journey, the modes its demand rows name (1 car + 2 bike + 4 walk + 8 transit) |
| `om` (u8), `on`, `ot`, `oc` (f64), `ol`, `os` (u32) | journey, + 1 for `ol`, `os` | mode (0 car, 1 bike, 2 walk, 3 transit), trips per hour, time (min), the mode's logsum, or its least cost for a mode by shortest routes (`meta.least_cost_modes`; without the ASC), first link in `pl`, first point in `xs` |
| `pl` (u32) | — | the journeys' links in order |
| `xs`, `xl` (u32), `xr` (u8) | point of a transit journey | its stop; 1 when ridden to from the point before (on the line `xl`), 0 when walked to (from the origin's point, for the first) |
"""

import base64
import json
import sys
import zlib
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from openmobinet import _core, tables
from openmobinet.assign import DEFAULTS
from openmobinet.loads import by_logit, picked
from openmobinet.transit import DEFAULTS as TRANSIT_DEFAULTS
from openmobinet.network import DEGREES, EARTH_RADIUS_M
from openmobinet.skim import shown_minutes, transit_method

NONE = 4_294_967_295
MODES = ("car", "bike", "walk", "transit")
MODE_BITS = {"car": 1, "bike": 2, "walk": 4}
#: openmobisim's road classes in order, the largest roads first: the drawing class of a link is its rank here.
ROAD_CLASSES = (
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
    "tertiary", "tertiary_link", "unclassified", "residential", "living_street", "service", "pedestrian", "footway",
    "cycleway", "ferry", "busway",
)  # fmt: skip
#: Names drawn as another class; any other name is drawn as `unclassified`; a connector as a `service` road.
ROAD_CLASS_AS = {"road": "unclassified", "steps": "footway", "path": "footway", "track": "footway", "corridor": "footway", "connector": "service"}
#: The drawing classes by capacity (veh/h), for a network without a road class on every link.
CLASS_BY_CAPACITY = ((3600.0, 0), (2400.0, 1), (1600.0, 2))
#: The kinds of transit service, in openmobisim's order (its colours of kinds are theirs).
KINDS = ("rail", "metro", "tram", "bus", "ferry", "other")
#: The two themes of openmobisim's pages, its values copied (`crates/map/src/theme.rs`); `bands` are the delay
#: ramp's four steps that colour the delay's and volume over capacity's bands. `journeys` (openmobinet's own): six
#: more colours after the kinds' for a pair's journeys, so that up to twelve on the map each have their own.
THEMES = {
    "paper": {
        "surface": "#fbfcfd", "ink": "#0a1626", "ink2": "#3d4c5f", "muted": "#55657a", "base": "#c5cfda",
        "mark": "#04938e", "glow": False, "kinds": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"],
        "journeys": ["#7a5cd6", "#8a5a3c", "#0f9bb5", "#9aa011", "#d6409f", "#1f3a93"],
        "modes": ["#ef4b53", "#04938e", "#ce9c0f", "#099acf"], "ramp_delay": ["#04938e", "#ce9c0f", "#ef4b53", "#6b0014"],
        "ramp_volume": ["#0eb5f1", "#099acf", "#057da9", "#055a7a"],
    },
    "night": {
        "surface": "#0a1220", "ink": "#f2f6fa", "ink2": "#cdd6e1", "muted": "#93a2b6", "base": "#364966",
        "mark": "#40c8c1", "glow": True, "kinds": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300"],
        "journeys": ["#9b82ee", "#b07a55", "#2cc0d8", "#b9bf2a", "#e865b6", "#7fa2ff"],
        "modes": ["#ef4b53", "#40c8c1", "#dcaa1e", "#0eb5f1"], "ramp_delay": ["#40c8c1", "#dcaa1e", "#ef4b53", "#a8101f"],
        "ramp_volume": ["#057da9", "#099acf", "#0eb5f1", "#67cdfe", "#ace2ff"],
    },
}  # fmt: skip
#: The display rules openmobisim's page keeps (`crates/map/src/rules.rs`).
RULES = {
    "delay_bands": [0.15, 0.5, 1.0], "delay_band_labels": ["0–15%", "15–50%", "50–100%", "100%+"], "delay_floor_s": 2.0,
    "vc_bands": [0.6, 0.8, 1.0], "vc_band_labels": ["0–0.6", "0.6–0.8", "0.8–1.0", "1.0+"],
    "road_tiers": [0.5, 0.8, 1.2, 2.0, 3.0], "road_tier_bounds": [0.25, 0.45, 0.75],
}  # fmt: skip
#: The result's link columns the page holds, per mode.
RESULT_COLUMNS = ("flow", "flow_car_equivalent", "free_flow_min", "time_min", "volume_capacity")
#: A text column with at most this many distinct values is held as categories (it can colour the links).
MOST_CATEGORIES = 4096
PAGE_FILES = ("page.html", "page.css", "data.js", "draw.js", "panels.js", "start.js")
#: The openmobisim mark: three shapes on a 64-unit square, as one SVG path.
LOGO = "M32 6a5 5 0 0 1 5 5v42a5 5 0 0 1-10 0V11a5 5 0 0 1 5-5ZM24 44H21Q13 44 13 36V27a4 4 0 0 1 8 0V36H24ZM40 36H43Q51 36 51 28V18a4 4 0 0 0-8 0V28H40Z"


class Blob:
    """Typed arrays laid end to end, each little-endian and starting on a multiple of 8 bytes, with their table of
    contents."""

    def __init__(self):
        self.parts, self.table, self.size = [], [], 0

    def add(self, name, kind, values):
        dtype = {"u8": "<u1", "u32": "<u4", "i32": "<i4", "f64": "<f8"}[kind]
        data = np.ascontiguousarray(np.asarray(values).astype(dtype, copy=False)).tobytes()
        self.table.append({"n": name, "t": kind, "o": self.size, "c": len(data) // np.dtype(dtype).itemsize})
        pad = (8 - len(data) % 8) % 8
        self.parts.append(data + b"\0" * pad)
        self.size += len(data) + pad

    def texts(self, name, values):
        self.add(name, "u8", np.frombuffer("".join(f"{value}\0" for value in values).encode("utf-8"), dtype=np.uint8))

    def packed(self):
        return base64.b64encode(zlib.compress(b"".join(self.parts), 6)).decode("ascii")


def read_blob(text):
    """The arrays of a page's data block by name, read back as the page reads them (for checks and tests)."""
    page = str(text)
    meta = json.loads(_between(page, '<script id="meta" type="application/json">', "</script>"))
    raw = zlib.decompress(base64.b64decode(_between(page, '<script id="blob" type="text/plain">', "</script>").strip()))
    dtypes = {"u8": "<u1", "u32": "<u4", "i32": "<i4", "f64": "<f8"}
    return meta, {a["n"]: np.frombuffer(raw, dtype=dtypes[a["t"]], count=a["c"], offset=a["o"]) for a in meta["arrays"]}


def _between(text, start, end):
    first = text.index(start) + len(start)
    return text[first : text.index(end, first)]


def _plane(network):
    """Each node's position in metres on a plane, and the function that puts other points (x, y arrays) on it."""
    nodes = network._nodes[list(network._points)].to_numpy(dtype=float)
    if network._points != DEGREES:
        return nodes, lambda x, y: (np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    lat0 = float(np.nanmean(nodes[:, 1])) if len(nodes) else 0.0
    lon0 = float(np.nanmean(nodes[:, 0])) if len(nodes) else 0.0
    east = EARTH_RADIUS_M * np.pi / 180 * np.cos(np.radians(lat0))
    north = EARTH_RADIUS_M * np.pi / 180

    def put(x, y):
        return (np.asarray(x, dtype=float) - lon0) * east, (np.asarray(y, dtype=float) - lat0) * north

    return np.column_stack(put(nodes[:, 0], nodes[:, 1])) if len(nodes) else nodes, put


def _decimetres(values, origin):
    d = np.round((np.asarray(values, dtype=float) - origin) * 10.0)
    d = np.where(np.isfinite(d), d, 0.0)
    if np.abs(d).max(initial=0.0) > 2**31 - 1:
        raise ValueError("map: a position more than 214 748 km from the network's corner cannot be drawn")
    return d.astype(np.int32)


def _shape_points(text):
    if text is None or (isinstance(text, float) and np.isnan(text)) or not str(text).strip():
        return []
    return [tuple(float(v) for v in point.split()[:2]) for point in str(text).split(";") if point.strip()]


def _add_network(blob, network, put, origin):
    """The nodes, each link's ends, shape, modes, drawing class and connector flag, and the ids (see the module)."""
    nodes, links = network._nodes, network._links
    plane = _plane(network)[0]
    blob.add("nx", "i32", _decimetres(plane[:, 0], origin[0]))
    blob.add("ny", "i32", _decimetres(plane[:, 1], origin[1]))
    node_row = pd.Series(np.arange(len(nodes)), index=nodes["node_id"].to_numpy())
    blob.add("lu", "u32", node_row.reindex(links["upstream"]).to_numpy(dtype=np.int64))
    blob.add("ld", "u32", node_row.reindex(links["downstream"]).to_numpy(dtype=np.int64))
    starts, xs, ys = [0], [], []
    shapes = links["shape"] if "shape" in links.columns else [None] * len(links)
    for shape in shapes:
        points = _shape_points(shape)
        xs.extend(p[0] for p in points)
        ys.extend(p[1] for p in points)
        starts.append(len(xs))
    px, py = put(np.array(xs, dtype=float), np.array(ys, dtype=float))
    absolute = np.column_stack([_decimetres(px, origin[0]), _decimetres(py, origin[1])]).astype(np.int64)
    steps = np.diff(np.vstack([[0, 0], absolute]), axis=0) if len(absolute) else absolute
    blob.add("vs", "u32", starts)
    blob.add("dx", "i32", steps[:, 0] if len(steps) else [])
    blob.add("dy", "i32", steps[:, 1] if len(steps) else [])
    blob.texts("nid", nodes["node_id"])
    blob.texts("lid", links["link_id"])
    modes = sum(bit * network._serves(mode).astype(np.uint8) for mode, bit in MODE_BITS.items())
    blob.add("lm", "u8", np.asarray(modes, dtype=np.uint8) if len(links) else [])
    blob.add("con", "u8", network._is_connector().astype(np.uint8))
    return _add_classes(blob, network)


def _add_classes(blob, network):
    """Each link's drawing class: its road class's rank when every link has one (and `rc`, its name's place among
    the names returned), else its class by capacity (0 to 3 for car links, 4 without cars) and None."""
    links = network._links
    named = links["road_class"] if "road_class" in links.columns else pd.Series([None] * len(links))
    if len(links) and named.notna().all():
        names = sorted(set(named.astype(str)))
        rank = {name: ROAD_CLASSES.index(ROAD_CLASS_AS.get(name, name)) if ROAD_CLASS_AS.get(name, name) in ROAD_CLASSES else 10 for name in names}
        blob.add("cls", "u8", [rank[name] for name in named.astype(str)])
        blob.add("rc", "u32", pd.Series(range(len(names)), index=names).reindex(named.astype(str)).to_numpy())
        return names
    capacity = pd.to_numeric(links["capacity_veh_h"], errors="coerce").fillna(np.inf).to_numpy() if "capacity_veh_h" in links.columns else np.full(len(links), np.inf)
    car = network._serves("car")
    by_capacity = np.select([capacity >= at_least for at_least, _ in CLASS_BY_CAPACITY], [c for _, c in CLASS_BY_CAPACITY], 3)
    blob.add("cls", "u8", np.where(car, by_capacity, 4))
    return None


def _add_columns(blob, prefix, frame, skip):
    """Every column of a table but those in `skip`, one array each (`<prefix><i>`): numbers as f64 (NaN missing),
    a text with few distinct values as categories (u32, NONE missing), any other text as texts. Returns their
    descriptions for `meta`."""
    described = []
    for column in frame.columns:
        if column in skip:
            continue
        values, name = frame[column], f"{prefix}{len(described)}"
        if pd.api.types.is_bool_dtype(values):
            values = values.astype(float)
        if pd.api.types.is_numeric_dtype(values):
            blob.add(name, "f64", pd.to_numeric(values, errors="coerce").to_numpy(dtype=float))
            described.append({"name": str(column), "kind": "num", "arr": name})
            continue
        words = values.astype("object").where(values.notna(), None)
        distinct = sorted({str(w) for w in words if w is not None})
        if len(distinct) <= MOST_CATEGORIES:
            place = {word: i for i, word in enumerate(distinct)}
            blob.add(name, "u32", [NONE if w is None else place[str(w)] for w in words])
            described.append({"name": str(column), "kind": "cat", "arr": name, "names": distinct})
        else:
            blob.texts(name, ["" if w is None else str(w).replace("\0", " ") for w in words])
            described.append({"name": str(column), "kind": "text", "arr": name})
    return described


def _add_zones(blob, network, put, origin):
    """Each zone's point, node, centroid flag and outline, and its columns (see the module)."""
    zones, nodes = network._zones, network._nodes
    node_row = pd.Series(np.arange(len(nodes)), index=nodes["node_id"].to_numpy())
    plane = _plane(network)[0]
    at = node_row.reindex(zones["node_id"]).to_numpy(dtype=float)
    on_node = np.isfinite(at)
    point = np.full((len(zones), 2), np.nan)
    point[on_node] = plane[at[on_node].astype(int)]
    if all(column in zones.columns for column in network._points):
        own = np.column_stack(put(zones[network._points[0]], zones[network._points[1]]))
        point = np.where(np.isnan(own), point, own)
    blob.add("zx", "i32", _decimetres(point[:, 0], origin[0]))
    blob.add("zy", "i32", _decimetres(point[:, 1], origin[1]))
    blob.add("zn", "u32", np.where(on_node, np.nan_to_num(at), NONE).astype(np.int64))
    centroid = zones["node_id"].isin(network.centroids["node_id"]).to_numpy()
    outside = (zones["kind"] == "outside").to_numpy() if "kind" in zones.columns else np.zeros(len(zones), dtype=bool)
    blob.add("zk", "u8", np.where(centroid, 1, np.where(outside & on_node, 2, 0)).astype(np.uint8))
    starts, xs, ys = [0], [], []
    for shape in zones["shape"] if "shape" in zones.columns else [None] * len(zones):
        points = _shape_points(shape)
        points = points if len(points) >= 3 else []
        xs.extend(p[0] for p in points)
        ys.extend(p[1] for p in points)
        starts.append(len(xs))
    px, py = put(np.array(xs, dtype=float), np.array(ys, dtype=float))
    blob.add("zs", "u32", starts)
    blob.add("zpx", "i32", _decimetres(px, origin[0]))
    blob.add("zpy", "i32", _decimetres(py, origin[1]))
    blob.texts("zid", zones["zone_id"])


def _zone_trips(network, result):
    """The zones table with, from a run's `modes` table, each zone's trips per hour from it and to it, all modes
    and per mode."""
    zones = network._zones.copy()
    modes = getattr(result, "modes", None) if result is not None else None
    if modes is None or len(modes) == 0:
        return zones
    for end, column in (("from", "origin"), ("to", "destination")):
        total = modes.groupby(column)["trips_per_h"].sum()
        zones[f"trips_{end}_per_h"] = total.reindex(zones["zone_id"]).fillna(0.0).to_numpy()
        for mode in MODES:
            mine = modes[modes["mode"] == mode]
            if len(mine):
                zones[f"{mode}_trips_{end}_per_h"] = mine.groupby(column)["trips_per_h"].sum().reindex(zones["zone_id"]).fillna(0.0).to_numpy()
    return zones


def _add_transit(blob, network, transit, put, origin, result):
    """The stops, and the hops between two consecutive calls of a line, merged per kind and ordered pair of stops:
    their riders per hour from the run's `lines` table (NaN without a run) and their vehicles per hour (60 over
    each line's headway, summed). Returns what `meta` says of them."""
    if transit is None:
        for name, kind in (("tsx", "i32"), ("tsy", "i32"), ("tsb", "f64"), ("ta", "u32"), ("tb", "u32"), ("tk", "u8"), ("tl", "f64"), ("tv", "f64"), ("hs", "u32"), ("hl", "u32")):
            blob.add(name, kind, [0] if name == "hs" else [])
        blob.texts("sid", [])
        return {"stops": [], "lines": [], "line_kinds": []}
    stops, lines, calls = transit._stops, transit._lines, transit._line_stops
    sx, sy = put(stops[network._points[0]], stops[network._points[1]])
    stop_row = pd.Series(np.arange(len(stops)), index=stops["stop_id"].to_numpy())
    flows = getattr(result, "lines", None) if result is not None else None
    calls = calls.copy()
    if flows is not None:
        calls = calls.merge(flows[["line_id", "sequence", "boardings", "flow"]], on=["line_id", "sequence"], how="left")
    else:
        calls["boardings"], calls["flow"] = np.nan, np.nan
    kind_of = lines.set_index("line_id")["kind"] if "kind" in lines.columns else pd.Series(dtype=object)
    line_names = lines["name"].where(lines["name"].notna(), lines["line_id"]) if "name" in lines.columns else lines["line_id"]
    per_hour = 60.0 / pd.to_numeric(lines.set_index("line_id")["headway_min"], errors="coerce")
    line_place = pd.Series(np.arange(len(lines)), index=lines["line_id"].to_numpy())
    nxt = calls.groupby("line_id", sort=False).shift(-1)
    hop = calls.assign(to=nxt["stop_id"]).dropna(subset=["to"])
    hop = hop.assign(a=stop_row.reindex(hop["stop_id"]).to_numpy(), b=stop_row.reindex(hop["to"]).to_numpy(),
                     k=[KINDS.index(str(kind_of.get(line))) if str(kind_of.get(line)) in KINDS else KINDS.index("other") for line in hop["line_id"]],
                     v=per_hour.reindex(hop["line_id"]).to_numpy(), place=line_place.reindex(hop["line_id"]).to_numpy())  # fmt: skip
    merged = hop.groupby(["k", "a", "b"], sort=True).agg(flow=("flow", lambda f: f.sum(min_count=1)), v=("v", "sum"), places=("place", lambda p: sorted(set(p))))
    merged = merged.reset_index()
    blob.add("tsx", "i32", _decimetres(sx, origin[0]))
    blob.add("tsy", "i32", _decimetres(sy, origin[1]))
    boardings = calls.groupby("stop_id")["boardings"].sum(min_count=1).reindex(stops["stop_id"]).to_numpy(dtype=float)
    blob.add("tsb", "f64", boardings)
    blob.add("ta", "u32", merged["a"].to_numpy(dtype=np.int64))
    blob.add("tb", "u32", merged["b"].to_numpy(dtype=np.int64))
    blob.add("tk", "u8", merged["k"].to_numpy(dtype=np.int64))
    blob.add("tl", "f64", merged["flow"].to_numpy(dtype=float))
    blob.add("tv", "f64", merged["v"].to_numpy(dtype=float))
    blob.add("hs", "u32", np.concatenate([[0], np.cumsum([len(p) for p in merged["places"]])]).astype(np.int64))
    blob.add("hl", "u32", [place for places in merged["places"] for place in places])
    blob.texts("sid", stops["stop_id"])
    names = stops["name"].where(stops["name"].notna(), stops["stop_id"]) if "name" in stops.columns else stops["stop_id"]
    kinds = [KINDS.index(str(kind_of.get(line))) if str(kind_of.get(line)) in KINDS else 5 for line in lines["line_id"]]
    return {"stops": [str(n) for n in names], "lines": [str(n) for n in line_names], "line_kinds": kinds}


def _add_results(blob, network, result):
    """Per mode of the result's links table, its rows' links and values (see the module)."""
    described = {}
    links = getattr(result, "links", None) if result is not None else None
    if links is None:
        return described
    row_of = pd.Series(np.arange(len(network._links)), index=network._links["link_id"].to_numpy())
    for mode in [m for m in MODES if m in set(links["mode"])]:
        mine = links[links["mode"] == mode]
        rows = row_of.reindex(mine["link_id"]).to_numpy(dtype=float)
        known = np.isfinite(rows)
        blob.add(f"M{mode}", "u32", rows[known].astype(np.int64))
        columns = [column for column in RESULT_COLUMNS if column in mine.columns and mine[column].notna().any()]
        for column in columns:
            blob.add(f"M{mode}.{column}", "f64", pd.to_numeric(mine[column], errors="coerce").to_numpy(dtype=float)[known])
        described[mode] = columns
    return described


def _mode_rows(result):
    """Per demand row and mode, its trips per hour, its least cost and its logsum (without the ASC; a mode by
    shortest routes has no logsum): a run's `modes` table; for an assignment (`omn.assign`, `omn.assign_transit`),
    which has none, the demand rows it assigned, each wholly by its mode (`Result._assigned`), with the cost and the
    logsum of its skims. None for a result that holds neither (an assignment opened from a folder)."""
    modes = getattr(result, "modes", None) if result is not None else None
    if modes is not None and len(modes):
        return modes
    assigned = getattr(result, "_assigned", None) if result is not None else None
    if assigned is None or len(assigned) == 0:
        return None
    keys = ["origin", "destination", "class_id", "mode"]
    return assigned.merge(result.skims[[*keys, "cost", "logsum"]], on=keys, how="left")


def _pair_tables(result, modes):
    """From the rows `modes` (`_mode_rows`): the trips per hour of each pair of zones (all classes) and of its rows
    naming one mode, and its trips, value and time per mode (the value its logsum, or its least cost where it has no
    logsum, without the ASC); the value and time each the trip-weighted mean over classes (the time from the skims)."""
    pairs = modes.groupby(["origin", "destination"], sort=False)["trips_per_h"].sum().rename("trips").to_frame()
    alone = modes[~modes["modes"].astype(str).str.contains(";")].drop_duplicates(["origin", "destination", "class_id", "modes"])
    pairs["alone"] = alone.groupby(["origin", "destination"])["trips_per_h"].sum().reindex(pairs.index).fillna(0.0)
    weighted = modes.assign(weight=modes["trips_per_h"].clip(lower=0.0) + 1e-12)
    skims = getattr(result, "skims", None)
    if skims is not None and "time_min" in skims.columns:
        shown = skims[["origin", "destination", "class_id", "mode"]].assign(time_min=shown_minutes(skims, transit_method(result.record)))
        weighted = weighted.merge(shown, on=["origin", "destination", "class_id", "mode"], how="left")
    else:
        weighted["time_min"] = np.nan
    value = weighted["logsum"].where(weighted["logsum"].notna(), weighted["cost"] if "cost" in weighted.columns else np.nan)
    weighted = weighted.assign(wc=weighted["weight"] * value.where(np.isfinite(value)), wt=weighted["weight"] * weighted["time_min"])
    by_mode = weighted.groupby(["origin", "destination", "mode"], sort=False).agg(trips=("trips_per_h", "sum"), weight=("weight", "sum"), wc=("wc", "sum"), wt=("wt", lambda t: t.sum(min_count=1)))
    by_mode["value"], by_mode["time"] = by_mode["wc"] / by_mode["weight"], by_mode["wt"] / by_mode["weight"]
    return pairs, by_mode[["trips", "value", "time"]]


def _road_journeys(found, drawn, mode):
    """Per pair, of the routes `found` a road mode's assignment used (with each route's links' rows, `rows`), those
    the map draws (`drawn`: those rows of `found` that `loads.picked` takes), the classes added: [links' rows, trips
    per hour, time at the final times, None]; and per pair the number of routes the assignment used (the classes
    added)."""
    used = found.assign(key=[rows.tobytes() for rows in found["rows"]]).groupby(["origin", "destination"])["key"].nunique()
    out, place = {}, {}
    for origin, destination, rows, flow, time in drawn[["origin", "destination", "rows", "flow", "time_min"]].itertuples(index=False):
        journeys = out.setdefault((origin, destination, mode), [])
        at = place.setdefault((origin, destination, rows.tobytes()), len(journeys))
        if at == len(journeys):
            journeys.append([rows, 0.0, float(time), None])
        journeys[at][1] += float(flow)
    return out, {(origin, destination, mode): int(n) for (origin, destination), n in used.items()}


def _load_journeys(kept, held):
    """`_road_journeys` of the pairs `held`, from a mode's routes kept in memory (`openmobinet.loads`): those its
    assignment picks (`Assigned.picked`)."""
    found = kept.found([o for o, _ in held], [d for _, d in held])
    found = found.assign(rows=[kept.graph.link_rows[arcs] for arcs in found["arcs"]])
    return _road_journeys(found, kept.picked(found), kept.mode)


def _table_journeys(routes, network, held, max_routes, tolerance):
    """`_road_journeys` of the pairs `held`, from the `routes` table (a result opened from a folder, which keeps no
    loads: `loads.picked` at the settings of its record, `max_routes` and `route_cost_tolerance`)."""
    routes = routes[pd.MultiIndex.from_frame(routes[["origin", "destination"]]).isin(held) & routes["links"].notna()]
    link_row = pd.Series(np.arange(len(network._links)), index=network._links["link_id"].to_numpy())
    rows = [link_row.reindex([link for link in links.split(";") if link]).dropna().to_numpy(dtype=np.int64) for links in routes["links"]]
    mode = routes["mode"].iloc[0] if len(routes) else None
    found = routes.assign(rows=rows, number=routes["route"])
    return _road_journeys(found, picked(found, max_routes, tolerance), mode)


def _line_calls(transit):
    """Per line: its calls' sequences, stops (their places in the stops table) and stop ids, in order, and the
    line's place in the lines table."""
    stop_row = pd.Series(np.arange(len(transit._stops)), index=transit._stops["stop_id"].to_numpy())
    place = pd.Series(np.arange(len(transit._lines)), index=transit._lines["line_id"].to_numpy())
    calls = transit._line_stops.sort_values(["line_id", "sequence"], kind="stable")
    return {
        line: (its["sequence"].to_numpy(dtype=np.int64), stop_row.reindex(its["stop_id"]).to_numpy(dtype=np.int64), its["stop_id"].astype(str).tolist(), int(place[line]))
        for line, its in calls.groupby("line_id", sort=False)
    }  # fmt: skip


def _points(rides, calls):
    """A transit journey's points: per ride the stop boarded (walked to) and every stop after it on the line up
    to the stop left (ridden to), each as (stop, ridden, line)."""
    points = []
    for line, boarded, left in rides:
        sequences, stops, _, place = calls[line]
        first, last = np.searchsorted(sequences, boarded), np.searchsorted(sequences, left)
        points.append((int(stops[first]), 0, NONE))
        points.extend((int(stops[i]), 1, place) for i in range(first + 1, last + 1))
    return points


def _rides_of_legs(legs, calls):
    """The rides of a route of the `routes` table, `line:stop boarded>stop left` joined by `;`, as (line, sequence
    boarded, sequence left): the first call at the stop boarded and the first call after it at the stop left.
    None when a ride names no call of a known line (the route is then not drawn)."""
    rides = []
    for leg in str(legs).split(";"):
        ride = None
        for i in (i for i, c in enumerate(leg) if c == ":"):
            line, rest = leg[:i], leg[i + 1 :]
            if line in calls and ride is None:
                sequences, _, ids, _ = calls[line]
                for j in (j for j, c in enumerate(rest) if c == ">"):
                    on = [k for k, stop in enumerate(ids) if stop == rest[:j]]
                    off = [k for k, stop in enumerate(ids) if stop == rest[j + 1 :] and on and k > on[0]]
                    if on and off:
                        ride = (line, int(sequences[on[0]]), int(sequences[off[0]]))
                        break
        if ride is None:
            return None
        rides.append(ride)
    return tuple(rides)


def _transit_journeys(found, calls):
    """Per pair, its transit routes (rows of `found`: `origin`, `destination`, `rides`, `flow`, `time_min`), one
    per sequence of rides, the classes added: their points, trips per hour and time."""
    out, place = {}, {}
    for origin, destination, rides, flow, time in zip(found["origin"], found["destination"], found["rides"], found["flow"], found["time_min"]):
        if rides is None:
            continue
        journeys = out.setdefault((origin, destination, "transit"), [])
        at = place.setdefault((origin, destination, rides), len(journeys))
        if at == len(journeys):
            journeys.append([None, 0.0, float(time), _points(rides, calls)])
        journeys[at][1] += float(flow)
    return out


#: What the page says of each mode's routes, by where they come from.
NOTES = {
    "user equilibrium": "{Mode}: the routes of the DUE, each the shortest route at the costs of one or more of its iterations, carrying the weight of those iterations in the pair's trips; of them the {routes} cheapest at the final times.",
    "system optimum": "{Mode}: the routes of the system optimum, each the shortest route of one or more of its iterations (at the time a vehicle adds to all), carrying the weight of those iterations in the pair's trips; of them the {routes} cheapest at the final times.",
    "all-or-nothing": "{Mode}: the pair's shortest route, carrying all its trips.",
    "logit": "{Mode}: the routes of the pair's route set, each with its logit share of the pair's trips; of them the {routes} cheapest at the final times.",
    "strategies": "Transit: the pair's {routes} cheapest transit routes, whose logsum is transit's in the choice of mode, each with its logit share; the lines' flows are those of the optimal strategies. Rides along their lines; walks dotted.",
    "transit logit": "Transit: the routes of the logit, each with its share of the pair's trips; of them the {routes} cheapest. Rides along their lines; walks dotted.",
    "not kept": "{Mode}: its routes are not kept (a result opened from a folder keeps none): not drawn.",
    "no routes": "Transit (optimal strategies): a strategy is a rule at each stop, not one route, so none is drawn; the lines' flows are the strategies'.",
    "no lines": "Transit: its routes are not drawn without the transit lines.",
}


def _journeys(result, transit, network, held, modes):
    """Every mode's journeys of the pairs `held`, drawn: per (origin, destination, mode) a list of [links' rows or
    None, trips per hour, time, transit points or None]; per mode in `modes` what the page says of them; and per
    (origin, destination, road mode) the number of routes its assignment used."""
    kept, routes = getattr(result, "loads", None) or {}, getattr(result, "routes", None)
    routes = routes if routes is not None and len(routes) else pd.DataFrame(columns=["origin", "destination", "mode"])
    out, notes, used, how = {}, {}, {}, _assignments(result)
    for mode in modes:
        word = mode[0].upper() + mode[1:] + (f" ({how[mode][0]})" if mode in how else "")
        tabled = routes[routes["mode"] == mode]
        if mode != "transit" and mode in kept:
            drawn, counted = _load_journeys(kept[mode], held)
            out.update(drawn), used.update(counted)
            notes[mode] = NOTES[kept[mode].kind].format(Mode=word, routes=kept[mode].max_routes)
        elif mode != "transit" and "links" in tabled.columns and tabled["links"].notna().any():
            settings = {**DEFAULTS, **_settings_of(result, mode)}
            max_routes = settings["max_routes"]
            drawn, counted = _table_journeys(tabled, network, held, max_routes, settings["route_cost_tolerance"])
            out.update(drawn), used.update(counted)
            notes[mode] = NOTES["logit"].format(Mode=word, routes=max_routes)
        elif mode == "transit" and transit is None and (mode in kept or len(tabled)):
            notes[mode] = NOTES["no lines"]
        elif mode == "transit" and mode in kept:
            choice = kept[mode]
            found = choice.found([o for o, _ in held], [d for _, d in held])
            # The `max_routes` cheapest of each pair's routes, found cheapest first (under the strategies all of them).
            out.update(_transit_journeys(found[found["number"] < choice.run["max_routes"]], _line_calls(transit)))
            notes[mode] = (NOTES["strategies"] if choice.kind == "strategies" else NOTES["transit logit"]).format(routes=choice.run["max_routes"])
        elif mode == "transit" and "legs" in tabled.columns and tabled["legs"].notna().any():
            calls = _line_calls(transit)
            max_routes = {**TRANSIT_DEFAULTS, **_settings_of(result, mode)}["max_routes"]
            tabled = tabled[pd.MultiIndex.from_frame(tabled[["origin", "destination"]]).isin(held) & (tabled["route"] < max_routes).to_numpy()]
            found = tabled.assign(rides=[_rides_of_legs(legs, calls) for legs in tabled["legs"]])
            found["time_min"] = found["time_min"] if "time_min" in found.columns else np.nan  # missing in older results
            out.update(_transit_journeys(found, calls))
            notes[mode] = NOTES["transit logit"].format(routes=max_routes)
        elif mode == "transit" and getattr(result, "network", None) is not None:  # an assignment by optimal strategies
            notes[mode] = NOTES["no routes"]
        else:
            notes[mode] = NOTES["not kept"].format(Mode=word)
    return out, notes, used


def _add_pairs(blob, network, transit, result, most):
    """The `most` busiest pairs of zones of a result (`_mode_rows`; most trips first, then by origin and
    destination), each with its journeys by mode (the mode with the most trips first), each mode's most trips first:
    every mode's routes (`_journeys`), or a mode without routes drawn (no links, no points); and the modes its demand
    rows name. Returns the pairs held, the pairs in all, and what the page says of each mode's routes."""
    names = ("qo", "qd", "qn", "qr", "qs", "qm", "qu", "om", "on", "ot", "oc", "ol", "pl", "os", "xs", "xr", "xl")
    kinds = dict(zip(names, ("u32", "u32", "f64", "f64", "u32", "u8", "u32", "u8", "f64", "f64", "f64", "u32", "u32", "u32", "u32", "u8", "u32")))
    rows = _mode_rows(result)
    if rows is None:
        for name in names:
            blob.add(name, kinds[name], [0] if name in ("qs", "ol", "os") else [])
        return 0, 0, {}
    pairs, by_mode = _pair_tables(result, rows)
    order = pairs.reset_index().sort_values(["trips", "origin", "destination"], ascending=[False, True, True], kind="stable")
    held = order.head(int(most))
    zone_row = pd.Series(np.arange(len(network._zones)), index=network._zones["zone_id"].to_numpy())
    modes = [mode for mode in MODES if mode in set(rows["mode"])]
    drawn_of, notes, used = _journeys(result, transit, network, list(zip(held["origin"], held["destination"])), modes)
    rows_named = rows.drop_duplicates(["origin", "destination", "class_id", "modes"])
    bits = rows_named["modes"].map(lambda text: sum(1 << MODES.index(m) for m in set(tables.mode_list(text)) if m in MODES))
    named = bits.groupby([rows_named["origin"], rows_named["destination"]]).agg(np.bitwise_or.reduce).to_dict()
    arrays = {name: [] for name in names}
    arrays["qs"], arrays["ol"], arrays["os"] = [0], [0], [0]
    by_mode_rows = by_mode.to_dict("index")
    for origin, destination, trips, alone in held[["origin", "destination", "trips", "alone"]].itertuples(index=False):
        journeys = []
        for m, mode in enumerate(MODES):
            of_mode = by_mode_rows.get((origin, destination, mode))
            if of_mode is None:
                continue
            for rows, n, time, points in drawn_of.get((origin, destination, mode)) or [(None, of_mode["trips"], of_mode["time"], None)]:
                journeys.append((-of_mode["trips"], m, -n, rows, points, n, time, of_mode["value"]))
        journeys.sort(key=lambda j: j[:3])
        for _, m, _, rows, points, n, time, value in journeys:
            arrays["om"].append(m), arrays["on"].append(n), arrays["ot"].append(time), arrays["oc"].append(value)
            arrays["pl"].extend([] if rows is None else rows)
            arrays["ol"].append(len(arrays["pl"]))
            for stop, ridden, line in points or []:
                arrays["xs"].append(stop), arrays["xr"].append(ridden), arrays["xl"].append(line)
            arrays["os"].append(len(arrays["xs"]))
        arrays["qo"].append(zone_row.get(origin, NONE)), arrays["qd"].append(zone_row.get(destination, NONE))
        arrays["qn"].append(trips), arrays["qr"].append(alone), arrays["qs"].append(len(arrays["om"]))
        arrays["qm"].append(named.get((origin, destination), 0))
        arrays["qu"].extend(used.get((origin, destination, mode), 0) for mode in MODES)  # the routes each mode's assignment used
    for name in names:
        blob.add(name, kinds[name], np.asarray(arrays[name], dtype=float if kinds[name] == "f64" else np.int64))
    return len(held), len(order), notes


def _bands(ramp):
    """The four bands' colours: the ramp read at i / 3 of its length on a ramp of 24 steps (openmobisim's)."""
    stops = [[int(color[i : i + 2], 16) for i in (1, 3, 5)] for color in ramp]
    out = []
    for i in range(4):
        t = round(i / 3 * 23) / 23 * (len(stops) - 1)
        k = min(int(np.floor(t)), len(stops) - 2)
        out.append("#" + "".join(f"{int(np.floor(a + (b - a) * (t - k) + 0.5)):02x}" for a, b in zip(stops[k], stops[k + 1])))
    return out


def _provenance(network, result):
    """The footer's line: the version, then what the page shows (the network's counts, or what the run found)."""
    parts = [f"openmobinet {_core.version()}"]
    if result is None:
        return " · ".join(parts + [f"network: {len(network._nodes):,} nodes, {len(network._links):,} links, {len(network._zones):,} zones"])
    record = result.record or {}
    found = record.get("found", {})
    parts.append(str(record.get("model", "run")))
    how = _assignments(result)
    if how:
        parts.append(", ".join(f"{mode} {name[0]}" for mode, name in how.items()))
    if "mode_gap" in found:
        parts.append(f"mode gap {found['mode_gap']:.2g} after {found.get('iterations', '?')} iterations")
    car_gap = found.get("car_gap", found.get("gap"))  # `omn.run`'s record names it apart from the mode loop's
    if isinstance(car_gap, (int, float)) and np.isfinite(car_gap):
        parts.append(f"gap of cars {car_gap:.2g}" + ("" if "mode_gap" in found else f" after {found.get('iterations', '?')} iterations"))
    if "seconds" in record:
        parts.append(f"run time {record['seconds']:.1f} s")
    return " · ".join(parts)


def assignment_name(mode, settings):
    """How a run assigned a mode, as the assignments are usually named: a short name and a long one, or None."""
    routes = settings.get("routes")
    if mode == "transit":
        return {"strategies": ["strategies", "optimal strategies"], "logit": ["logit", "stochastic assignment (logit)"]}.get(routes)
    if settings.get("congestion", mode == "car"):
        if routes == "logit":  # `route_set`: fixed (route-based) or grown (link-based)
            if settings.get("route_set") == "grown":
                return ["SUE link-based", "stochastic user equilibrium, link-based (SUE)"]
            return ["SUE route-based", "stochastic user equilibrium, route-based (SUE)"]
        return ["SO", "system optimum"] if settings.get("objective") == "system" else ["DUE", "deterministic user equilibrium (DUE)"]
    if routes == "logit" and settings.get("route_set") == "grown":  # a set grows only under congestion
        return ["AON", "all-or-nothing (shortest path)"]
    return {"logit": ["logit", "stochastic assignment (logit)"], "shortest": ["AON", "all-or-nothing (shortest path)"]}.get(routes)


def _modes_settings(result):
    """Per mode the result assigned, the settings its record holds: of a run, the modes its record found trips for
    (a mode without transit lines, or that no demand row names, is not assigned)."""
    record = (result.record or {}) if result is not None else {}
    settings = record.get("settings") or {}
    if record.get("model") == "assign":
        return {record.get("mode"): settings}
    if record.get("model") == "assign_transit":
        return {"transit": settings}
    assigned = (record.get("found") or {}).get("modes")
    return {mode: settings[mode] for mode in MODES if isinstance(settings.get(mode), dict) and (not isinstance(assigned, dict) or mode in assigned)}


def _settings_of(result, mode):
    """The settings of `mode` in the result's record (none when it has none)."""
    return _modes_settings(result).get(mode) or {}


def _assignments(result):
    """Per mode the result assigned, how it was assigned (`assignment_name`), from its record."""
    named = {mode: assignment_name(mode, of) for mode, of in _modes_settings(result).items() if mode in MODES}
    return {mode: name for mode, name in named.items() if name is not None}


def _least_cost_modes(result):
    """The modes the result assigned to shortest routes, from its record: they have no logsum, and their value in the
    choice of mode is their least cost (`loads.by_logit`)."""
    return [mode for mode, settings in _modes_settings(result).items() if mode in MODES and not by_logit(mode, settings)]


def _transit_routes(result):
    """How the run assigned transit, from its record: `strategies`, `logit`, or None."""
    return transit_method(result.record if result is not None else None)


def _page(network, transit, result, title, show, source, max_pairs):
    """The page's text."""
    plane, put = _plane(network)
    origin = (float(np.nanmin(plane[:, 0])), float(np.nanmin(plane[:, 1]))) if len(plane) else (0.0, 0.0)
    blob = Blob()
    road_classes = _add_network(blob, network, put, origin)
    link_columns = _add_columns(blob, "L", network._links, {"link_id", "upstream", "downstream", "shape"})
    _add_zones(blob, network, put, origin)
    zone_columns = _add_columns(blob, "Z", _zone_trips(network, result), {"zone_id", "shape"})
    lines = _add_transit(blob, network, transit, put, origin, result)
    results = _add_results(blob, network, result)
    held, total, notes = _add_pairs(blob, network, transit, result, max_pairs)
    tokens = {name: {**theme, "bands": _bands(theme["ramp_delay"])} for name, theme in THEMES.items()}
    meta = {
        "version": _core.version(), "title": title, "kind": "network" if result is None else "result",
        "origin": list(origin), "n_nodes": len(network._nodes), "n_links": len(network._links), "n_zones": len(network._zones),
        "road_classes": road_classes, **RULES, "kinds": list(KINDS), **lines, "modes": list(MODES), "tokens": tokens,
        "link_columns": link_columns, "zone_columns": zone_columns, "results": results, "transit": transit is not None,
        "n_pairs": held, "pairs_total": total, "route_notes": notes, "transit_routes": _transit_routes(result), "assignments": _assignments(result), "least_cost_modes": _least_cost_modes(result), "show": show, "provenance": _provenance(network, result),
        "source": (network.credit or "") if source is None else source, "megabytes": 0.0, "arrays": blob.table,
    }  # fmt: skip
    files = {name: resources.files("openmobinet").joinpath("page").joinpath(name).read_text(encoding="utf-8") for name in PAGE_FILES}
    script = "".join(files[name] for name in ("data.js", "draw.js", "panels.js", "start.js")).replace("__LOGO__", LOGO)
    packed = blob.packed()

    def assemble():
        text = json.dumps(meta, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
        page = files["page.html"].replace("__CSS__", files["page.css"]).replace("__LOGO__", LOGO).replace("__TITLE__", _escape(title))
        page = page.replace("__GENERATOR__", f"openmobinet {_core.version()}")
        head, tail = page.split("__META__")
        return head + text + tail.replace("__BLOB__", packed).replace("__JS__", script)

    page = assemble()
    for _ in range(2):  # the size the footer says, measured on the page that says it
        meta["megabytes"] = round(len(page.encode("utf-8")) / 1e6, 1)
        page = assemble()
    return page


def _escape(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _save(path, text):
    """Write `text` to `path` whole or not at all: to a sibling `.<name>.partial`, then renamed to `path`."""
    partial = path.with_name(f".{path.name}.partial")
    try:
        partial.write_text(text, encoding="utf-8", newline="\n")  # the same bytes on every system
        partial.replace(path)
    except OSError:
        partial.unlink(missing_ok=True)
        raise


def show_link(path, what):
    """Print a file's address as a clickable `file://` link; in a notebook, also show a link below the cell
    (IPython only when it is already imported: it is not a dependency)."""
    path = Path(path).resolve()
    print(f"{what}: {path.as_uri()}")
    shell = sys.modules.get("IPython")
    shell = shell.get_ipython() if shell is not None and hasattr(shell, "get_ipython") else None
    if shell is None or type(shell).__name__ != "ZMQInteractiveShell":
        return
    from IPython.display import HTML, display

    try:
        href = path.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        href = path.as_uri()
    display(HTML(f'<a href="{_escape(href)}" target="_blank">{_escape(what)}: {_escape(path.name)}</a>'))


def _show_of(network, result, mode, color, width):
    """What the page draws when it opens: the mode, the colour and the width (a column's name or a quantity)."""
    if mode is not None and mode not in (*MODE_BITS, "all"):
        raise ValueError(f"map: mode '{mode}' is not one of {', '.join(MODE_BITS)}")
    for given in (color, width):
        known = given is None or given in network._links.columns or given in ("flow", "volume_capacity", "time_min", "free_flow_min", "delay", "capacity", "none")
        if not known:
            raise ValueError(f"map: '{given}' is not a column of the links table nor a quantity of a run (flow, volume_capacity, time_min, free_flow_min, delay)")
    if mode is None and result is not None and result.links is not None:
        mode = next((m for m in MODES if m in set(result.links["mode"])), None)
    return {"mode": mode or "all", "colour": color, "width": width}


def write(path, network, transit=None, result=None, mode=None, color=None, width=None, title=None, source=None, max_pairs=2000):
    """Write the page of `network` (and of `result` on it) at `path`, print its address and return its path."""
    path = Path(path)
    if path.is_dir():
        raise IsADirectoryError(f"map: {path.name} is a folder; give the page's file name, such as map.html")
    show = _show_of(network, result, mode, color, width)
    text = _page(network, transit, result, title or path.stem, show, source, max_pairs)
    _save(path, text)
    show_link(path, "Map written")
    return path
