"""The network: its nodes, links and zones, their checks, its changes, its summary, its problems, and connectors.

A network is read from three tables (the columns are those of the tables' reference): nodes, links (one row per
direction, from its upstream node to its downstream node) and zones (each naming the node where its trips start and
end). Its tables are never edited in place: every change returns a new network.
"""

import networkx as nx
import numpy as np
import pandas as pd

from openmobinet import tables

#: The radius of the Earth in metres (the mean radius of the WGS 84 ellipsoid), for distances between degrees.
EARTH_RADIUS_M = 6_371_008.8
#: The modes a link can serve, in the order they are reported.
MODES = ("car", "bike", "walk")
DEGREES = ("lon_deg", "lat_deg")
METRES = ("x_m", "y_m")
NODE_COLUMNS = ("node_id", *DEGREES, *METRES, "through")
LINK_NUMBERS = (
    "length_m",
    "car_speed_km_h",
    "capacity_veh_h",
    "car_time_min",
    "bike_time_min",
    "walk_time_min",
    "bike_speed_km_h",
    "walk_speed_km_h",
    "bpr_alpha",
    "bpr_beta",
)
LINK_COLUMNS = ("link_id", "upstream", "downstream", "modes", "lanes", "shape", "road_class", *LINK_NUMBERS)
ZONE_COLUMNS = ("zone_id", "node_id", *DEGREES, *METRES, "kind", "shape", "name")


def distance_m(x1, y1, x2, y2, degrees):
    """The distance in metres between points (x1, y1) and (x2, y2), element by element.

    With `degrees`, x is the longitude and y the latitude in degrees, and the distance is the great circle's on a
    sphere of radius 6 371 008.8 m (the haversine formula). Otherwise x and y are metres on a plane, and the
    distance is the straight line's (Euclid).
    """
    x1, y1, x2, y2 = (np.asarray(value, dtype=float) for value in (x1, y1, x2, y2))
    if not degrees:
        return np.hypot(x2 - x1, y2 - y1)
    lon1, lat1, lon2, lat2 = np.radians(x1), np.radians(y1), np.radians(x2), np.radians(y2)
    half = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.minimum(1.0, np.sqrt(half)))


class Network:
    """Nodes, links and zones, with the network's parameters `bike_speed` and `walk_speed` (km/h).

    Build one with `Network.from_tables`. `warnings` holds the count of each warning met while reading the tables.
    `credit` is the credit its data's licence asks of every map drawn from it (for example "© OpenStreetMap
    contributors"), or None: a built-in case gives its own, every changed copy of the network keeps it, and the
    interactive map shows it in its footer unless its `source` is given.
    """

    def __init__(self, nodes, links, zones=None, *, bike_speed=15.0, walk_speed=4.8, credit=None):
        self.warnings = {}
        self.credit = None if credit is None else str(credit)
        self.bike_speed = float(bike_speed)
        self.walk_speed = float(walk_speed)
        self._nodes, self._points = _read_nodes(nodes, self.warnings)
        self._links = _read_links(links, self._nodes, self._points, self.warnings)
        self._zones = _read_zones(zones, self._nodes, self._points, self.warnings)

    @classmethod
    def from_tables(cls, nodes, links, zones=None, **parameters):
        """A network from its nodes, links and (optionally) zones: DataFrames or paths of Parquet or CSV files.

        The parameters are `bike_speed` (default 15 km/h) and `walk_speed` (default 4.8 km/h), the speeds of a link
        without its own `bike_speed_km_h` or `walk_speed_km_h`; `credit` is the credit the data's licence asks of
        a map (default None). Without zones, nothing can be assigned yet.
        """
        return cls(nodes, links, zones, **parameters)

    def __repr__(self):
        return f"Network({len(self._nodes)} nodes, {len(self._links)} links, {len(self._zones)} zones)"

    # The tables, as copies.

    @property
    def nodes(self):
        """The nodes table (a copy), with `through` filled (true where it was missing)."""
        return self._nodes.copy()

    @property
    def links(self):
        """The links table (a copy), with `length_m` filled by the straight line between its ends where missing."""
        return self._links.copy()

    @property
    def zones(self):
        """The zones table (a copy); `node_id` is missing for a zone that names no node."""
        return self._zones.copy()

    @property
    def connectors(self):
        """The links whose `road_class` is `connector` (a copy)."""
        return self._links[self._is_connector()].copy()

    @property
    def centroids(self):
        """The nodes that are a zone's node with `through = false` (a copy)."""
        is_zone_node = self._nodes["node_id"].isin(self._zones["node_id"])
        return self._nodes[is_zone_node & ~self._nodes["through"]].copy()

    @property
    def parameters(self):
        """The network's parameters as a dict: `bike_speed` and `walk_speed` in km/h."""
        return {"bike_speed": self.bike_speed, "walk_speed": self.walk_speed}

    def _modes(self):
        """The modes that at least one usable link serves: car, bike, walk in that order, then any other."""
        named = {mode for cell in self._links["modes"] for mode in tables.mode_list(cell)}
        ordered = [mode for mode in MODES if mode in named] + sorted(named - set(MODES))
        return [mode for mode in ordered if self._serves(mode).any()]

    def _serves(self, mode):
        """For each link, in table order, whether `mode` can use it, as a boolean array.

        A link serves a mode when its `modes` names it and both its ends are nodes; a car link also needs a
        `car_time_min` or a `car_speed_km_h` (otherwise it is left out: warning `links_without_time`). Worked out
        once per mode and kept (a changed network is a new network); the array is not to be written to.
        """
        kept = self.__dict__.setdefault("_served", {})
        if mode not in kept:
            links = self._links
            usable = tables.has_mode(links["modes"], mode) & _ends_known(links, self._nodes)
            if mode == "car":
                usable &= _has_car_time(links)
            usable.flags.writeable = False
            kept[mode] = usable
        return kept[mode]

    def _is_connector(self):
        if "road_class" not in self._links.columns:
            return np.zeros(len(self._links), dtype=bool)
        return (self._links["road_class"] == "connector").to_numpy()

    # Changes: each returns a new network.

    def _changed(self, nodes=None, links=None, zones=None):
        network = Network(
            self._nodes if nodes is None else nodes,
            self._links if links is None else links,
            self._zones if zones is None else zones,
            **self.parameters,
            credit=self.credit,
        )
        # What `connect` found stays counted on the networks made from this one.
        if "long_connectors" in self.warnings:
            network.warnings["long_connectors"] = self.warnings["long_connectors"]
        return network

    def close(self, link_ids):
        """A new network without the links `link_ids` (a closure). An id that is not a link raises a ValueError."""
        rows = _rows_of(self._links, link_ids)
        return self._changed(links=self._links.drop(index=rows))

    def update(self, link_ids, **columns):
        """A new network whose links `link_ids` take the given values, for example `capacity_veh_h=1800`.

        A value is one for all those links, or a list with one value per link id. A new column is added, missing
        on the other links.
        """
        links = self._links.copy()
        rows = _rows_of(links, link_ids)
        for name, value in columns.items():
            values = list(value) if _is_list(value) else [value] * len(rows)
            if len(values) != len(rows):
                raise ValueError(f"links: {len(values)} values of '{name}' for {len(rows)} links")
            column = links[name].tolist() if name in links.columns else [None] * len(links)
            for row, one in zip(rows, values):
                column[row] = one
            links[name] = pd.Series(column, index=links.index)
        return self._changed(links=links)

    def add_links(self, table):
        """A new network with the rows of `table` (a links table, or its path) appended to the links."""
        added = tables.read_table(table, "links", ["link_id", "upstream", "downstream"])
        return self._changed(links=pd.concat([self._links, added], ignore_index=True))

    def with_column(self, name, values):
        """A new network whose links have the column `name`, added or replaced.

        `values` is a list or array with one value per link in table order, or a Series whose index is `link_id`
        (a link the Series does not name gets a missing value).
        """
        links = self._links.copy()
        if isinstance(values, pd.Series):
            ids = tables.as_text(pd.Series(values.index))
            _rows_of(links, ids)  # every link id of the Series must be a link
            by_id = pd.Series(values.to_numpy(), index=ids.to_numpy())
            links[name] = by_id.reindex(links["link_id"]).to_numpy()
        else:
            values = list(values)
            if len(values) != len(links):
                raise ValueError(f"links: {len(values)} values of '{name}' for {len(links)} links")
            links[name] = pd.Series(values, index=links.index)
        return self._changed(links=links)

    def replace(self, nodes=None, links=None, zones=None):
        """A new network with the tables given replaced, the others kept."""
        return self._changed(nodes=nodes, links=links, zones=zones)

    # Looking at the network.

    def summary(self):
        """A table of counts: per mode the links, their length (km) and the connectors apart, for car the range of
        capacity (veh/h); then the nodes, centroids and zones (all, drawn as areas, on a network node)."""
        rows = []
        connector = self._is_connector()
        for mode in self._modes():
            usable = self._serves(mode)
            plain = usable & ~connector
            rows.append(("links", mode, int(plain.sum()), "links"))
            rows.append(("length", mode, float(self._links["length_m"][plain].sum()) / 1000, "km"))
            rows.append(("connectors", mode, int((usable & connector).sum()), "links"))
            if mode == "car" and "capacity_veh_h" in self._links.columns:
                capacity = self._links["capacity_veh_h"][plain].dropna()
                rows.append(("least capacity", mode, float(capacity.min()), "veh/h"))
                rows.append(("largest capacity", mode, float(capacity.max()), "veh/h"))
        centroids = set(self.centroids["node_id"])
        zones = self._zones
        on_node = zones["node_id"].isin(self._nodes["node_id"]) & ~zones["node_id"].isin(centroids)
        areas = zones["shape"].notna() if "shape" in zones.columns else pd.Series(False, index=zones.index)
        rows.append(("nodes", "", len(self._nodes) - len(centroids), "nodes"))
        rows.append(("centroids", "", len(centroids), "nodes"))
        rows.append(("zones", "", len(zones), "zones"))
        rows.append(("zones drawn as areas", "", int(areas.sum()), "zones"))
        rows.append(("zones on a network node", "", int(on_node.sum()), "zones"))
        # The type `object` keeps counts as whole numbers beside lengths and capacities.
        return pd.DataFrame(rows, columns=["quantity", "mode", "value", "unit"], dtype=object)

    def map(self, path, color=None, width=None, mode=None, transit=None, title=None, source=None):
        """Write an interactive map of the network: one self-contained HTML page at `path` (opened from disk in a
        browser; it loads nothing). Prints the page's address as a clickable link and returns its path.

        The links are drawn by their road class; with `color` or `width` (a link column's name) each link of `mode`
        (`car`, `bike`, `walk`; default all) is a ribbon coloured and as wide as its value, and the page lets any
        column be chosen. Zones are outlines, centroids stars with their connectors (which can be hidden), zones on
        network nodes squares; with `transit`, its lines (width: vehicles per hour). Pointing at a link or a zone
        shows its row. `title` defaults to the file's name; `source` is the footer's credit, by default the
        network's `credit` ("" for none).
        """
        from openmobinet import map as page

        return page.write(path, self, transit=transit, mode=mode, color=color, width=width, title=title, source=source)

    def check(self, max_connector_m=500.0):
        """A table of the network's problems, one row each: `kind`, `id` (a zone, node or link), `mode`, `what`.

        Kinds: a zone without a node; a zone whose node no link of a mode reaches; a zone that cannot reach some
        other zones by a mode (one row per zone and mode, with the count; no route passes through a node with
        `through = false` unless it starts or ends there); a dead end (a node of a mode with no link of the mode
        leaving or arriving); a link with a missing value; a connector longer than `max_connector_m` metres; a
        centroid on a node (a connector of length 0 leaving a centroid: the centroid stands on the node it joins,
        one row per such connector).
        An empty table: no problem found. It never raises.
        """
        problems = self._zones_without_node()
        for mode in self._modes():
            problems += self._zones_off_mode(mode)
            problems += self._zones_not_reached(mode)
            problems += self._dead_ends(mode)
        problems += self._missing_values()
        problems += self._long_connectors(max_connector_m)
        problems += self._centroids_on_nodes()
        return pd.DataFrame(problems, columns=["kind", "id", "mode", "what"])

    def _zone_nodes(self):
        """The zones that name a node of the nodes table, as a dict from zone id to node id, in table order."""
        zones = self._zones[self._zones["node_id"].isin(self._nodes["node_id"])]
        return dict(zip(zones["zone_id"], zones["node_id"]))

    def _zones_without_node(self):
        lost = self._zones[~self._zones["node_id"].isin(self._nodes["node_id"])]
        return [("zone without node", zone, "", "it names no node of the nodes table") for zone in lost["zone_id"]]

    def _zones_off_mode(self, mode):
        arrivals = set(self._links["downstream"][self._serves(mode)])
        return [
            ("zone off mode", zone, mode, f"no {mode} link reaches its node '{node}'")
            for zone, node in self._zone_nodes().items()
            if node not in arrivals
        ]

    def _mode_graph(self, mode):
        """The directed graph of `mode`'s links (networkx), every node of the nodes table in it."""
        links = self._links[self._serves(mode)]
        graph = nx.DiGraph()
        graph.add_nodes_from(self._nodes["node_id"])
        graph.add_edges_from(zip(links["upstream"], links["downstream"]))
        return graph

    def _zones_not_reached(self, mode):
        graph = self._mode_graph(mode)
        # A route may end at a node with `through = false` but not leave it again: drop the arcs leaving it, except
        # from the route's first node (below, the first step from each zone's node uses the full graph).
        closed = list(self._nodes["node_id"][~self._nodes["through"]])
        passable = graph.copy()
        passable.remove_edges_from(list(graph.out_edges(closed)))
        zone_nodes = self._zone_nodes()
        problems = []
        for zone, node in zone_nodes.items():
            reached = {node}
            for first in graph.successors(node):
                reached |= {first} | nx.descendants(passable, first)
            missed = sum(1 for other, end in zone_nodes.items() if other != zone and end not in reached)
            if missed:
                what = f"it cannot reach {missed} of the other {len(zone_nodes) - 1} zones"
                problems.append(("zones not reached", zone, mode, what))
        return problems

    def _dead_ends(self, mode):
        links = self._links[self._serves(mode)]
        leaving, arriving = set(links["upstream"]), set(links["downstream"])
        problems = []
        for node in self._nodes["node_id"]:
            if node in arriving and node not in leaving:
                problems.append(("dead end", node, mode, f"no {mode} link leaves it"))
            elif node in leaving and node not in arriving:
                problems.append(("dead end", node, mode, f"no {mode} link arrives at it"))
        return problems

    def _missing_values(self):
        links, problems = self._links, []
        node_ids = set(self._nodes["node_id"])
        car_without_time = tables.has_mode(links["modes"], "car") & ~_has_car_time(links)
        for row, link in enumerate(links.itertuples(index=False)):
            ends_known = link.upstream in node_ids and link.downstream in node_ids
            if not tables.mode_list(link.modes):
                problems.append(("missing value", link.link_id, "", "modes is empty: the link serves no mode"))
            for end in ("upstream", "downstream"):
                if getattr(link, end) not in node_ids:
                    what = f"its {end} node '{getattr(link, end)}' is not in the nodes table"
                    problems.append(("missing value", link.link_id, "", what))
            if ends_known and pd.isna(link.length_m):
                what = "length_m is missing and its ends have no position"
                problems.append(("missing value", link.link_id, "", what))
            if car_without_time[row]:
                what = "neither car_time_min nor car_speed_km_h is given: left out for car"
                problems.append(("missing value", link.link_id, "car", what))
        return problems

    def _long_connectors(self, max_connector_m):
        connectors = self._links[self._is_connector()]
        long = connectors[connectors["length_m"] > max_connector_m]
        return [
            ("long connector", link_id, modes, f"{length:.0f} m long, more than {max_connector_m:g} m")
            for link_id, modes, length in zip(long["link_id"], long["modes"], long["length_m"])
        ]

    def _centroids_on_nodes(self):
        connectors = self._links[self._is_connector()]
        on = connectors[(connectors["length_m"] == 0) & connectors["upstream"].isin(self.centroids["node_id"])]
        return [
            ("centroid on a node", link_id, modes, f"its centroid '{up}' stands on the node '{down}' it joins (0 m)")
            for link_id, modes, up, down in zip(on["link_id"], on["modes"], on["upstream"], on["downstream"])
        ]

    # Centroids and connectors for zones that name no node.

    def connect(
        self,
        k=3,
        modes=("car", "bike", "walk"),
        min_gap_m=100,
        max_length_m=250,
        car_speed_km_h=30,
        capacity_veh_h=99_999,
        not_on=("motorway", "motorway_link", "trunk", "trunk_link"),
    ):
        """A new network in which every zone that names no node has a centroid and connectors; other zones are
        left alone.

        The centroid is a node `centroid_<zone_id>` at the zone's point, with `through = false`. Per mode, the
        candidates are the ends of the mode's links (for car, not of a link whose `road_class` is in `not_on`),
        never a centroid. The nearest candidate is taken (ties to the node earlier in the nodes table), even when
        it is farther than `max_length_m` (warning `long_connectors`); then, going outwards, each candidate at
        least `min_gap_m` from every node already taken and at most `max_length_m` from the centroid, until `k`
        are taken. A node taken for several modes makes one connector serving those modes: two links,
        `connector_<zone_id>_<n>_out` from the centroid and `connector_<zone_id>_<n>_in` to it, n = 1, 2, ... by
        length, with `length_m` the distance, `lanes` 1, `road_class` `connector`, and for cars `car_speed_km_h`
        and `capacity_veh_h` as given. A zone without a point is left without a node.
        """
        zones = self._zones.copy()
        node_ids = set(self._nodes["node_id"])
        candidates = {mode: self._connect_candidates(mode, not_on) for mode in modes}
        new_nodes, new_links, long = [], [], []
        for row, zone in zones.iterrows():
            if zone["node_id"] in node_ids or not _has_point(zone, self._points):
                continue
            zone_id, centroid = zone["zone_id"], f"centroid_{zone['zone_id']}"
            x, y = zone[self._points[0]], zone[self._points[1]]
            new_nodes.append({"node_id": centroid, self._points[0]: x, self._points[1]: y, "through": False})
            taken = {}  # node's row in the nodes table -> (distance in m, the modes it was taken for)
            for mode in modes:
                for node_row, distance in self._nearest_nodes(x, y, candidates[mode], k, min_gap_m, max_length_m):
                    taken.setdefault(node_row, (distance, []))[1].append(mode)
            ends = sorted(taken.items(), key=lambda item: (item[1][0], item[0]))  # by length, then table order
            for n, (node_row, (distance, its_modes)) in enumerate(ends, start=1):
                node_id = self._nodes["node_id"].iloc[node_row]
                cars = (car_speed_km_h, capacity_veh_h) if "car" in its_modes else (np.nan, np.nan)
                for way, up, down in (("out", centroid, node_id), ("in", node_id, centroid)):
                    new_links.append(
                        {
                            "link_id": f"connector_{zone_id}_{n}_{way}",
                            "upstream": up,
                            "downstream": down,
                            "modes": ";".join(its_modes),
                            "length_m": distance,
                            "lanes": 1,
                            "road_class": "connector",
                            "car_speed_km_h": cars[0],
                            "capacity_veh_h": cars[1],
                        }
                    )
                if distance > max_length_m:
                    long.append(f"zone '{zone_id}' to node '{node_id}', {distance:.0f} m")
            zones.loc[row, "node_id"] = centroid
        nodes, links = self._nodes, self._links
        if new_nodes:
            nodes = pd.concat([nodes, pd.DataFrame(new_nodes)], ignore_index=True)
        if new_links:
            links = pd.concat([links, pd.DataFrame(new_links)], ignore_index=True)
        network = self._changed(nodes=nodes, links=links, zones=zones)
        about = f"connector(s) to a nearest node farther than {max_length_m} m"
        tables.warn(network.warnings, "long_connectors", long, about)
        return network

    def _connect_candidates(self, mode, not_on):
        """The rows of the nodes table that `connect` may join to a centroid for `mode`, in table order."""
        links = self._links[self._serves(mode)]
        if mode == "car" and "road_class" in links.columns:
            links = links[~links["road_class"].isin(not_on)]
        ends = set(links["upstream"]) | set(links["downstream"])
        nodes = self._nodes
        usable = nodes["node_id"].isin(ends) & ~nodes["node_id"].isin(self.centroids["node_id"])
        usable &= nodes[self._points[0]].notna() & nodes[self._points[1]].notna()
        return np.flatnonzero(usable.to_numpy())

    def _nearest_nodes(self, x, y, rows, k, min_gap_m, max_length_m):
        """The nodes (rows of the nodes table, with their distance in m) `connect` takes for one zone and mode."""
        if len(rows) == 0:
            return []
        xs = self._nodes[self._points[0]].to_numpy()[rows]
        ys = self._nodes[self._points[1]].to_numpy()[rows]
        degrees = self._points == DEGREES
        distances = distance_m(x, y, xs, ys, degrees)
        order = sorted(range(len(rows)), key=lambda i: (distances[i], rows[i]))  # ties: earlier in the table
        taken = [order[0]]  # the nearest, whatever its distance
        for i in order[1:]:
            if len(taken) == k or distances[i] > max_length_m:
                break
            gaps = distance_m(xs[i], ys[i], xs[taken], ys[taken], degrees)
            if (gaps >= min_gap_m).all():
                taken.append(i)
        return [(int(rows[i]), float(distances[i])) for i in taken]


# Reading the three tables.


def _point_columns(frame, table):
    """The coordinate columns of a table: DEGREES, METRES, or None when it has neither kind."""
    has_degrees = any(column in frame.columns for column in DEGREES)
    has_metres = any(column in frame.columns for column in METRES)
    if has_degrees and has_metres:
        raise ValueError(f"{table}: the columns lon_deg, lat_deg and x_m, y_m are both given; give one kind only")
    if has_degrees:
        tables.require(frame, table, DEGREES)
        return DEGREES
    if has_metres:
        tables.require(frame, table, METRES)
        return METRES
    return None


def _read_nodes(source, counts):
    frame = tables.read_table(source, "nodes", ["node_id"])
    tables.require(frame, "nodes", ["node_id"])
    frame["node_id"] = tables.as_text(frame["node_id"])
    tables.unique(frame, "nodes", "node_id")
    points = _point_columns(frame, "nodes")
    if points is None:
        raise ValueError("nodes: the columns 'lon_deg' and 'lat_deg' (or 'x_m' and 'y_m') are missing")
    for column in points:
        frame[column] = tables.as_number(frame, "nodes", column)
    if "through" in frame.columns:
        frame["through"] = tables.as_flag(frame, "nodes", "through", default=True)
    else:
        frame["through"] = True
    tables.warn_unread(counts, frame, "nodes", NODE_COLUMNS)
    return frame.reset_index(drop=True), points


def _read_links(source, nodes, points, counts):
    frame = tables.read_table(source, "links", ["link_id", "upstream", "downstream"])
    tables.require(frame, "links", ["link_id", "upstream", "downstream", "modes"])
    for column in ("link_id", "upstream", "downstream", "modes"):
        frame[column] = tables.as_text(frame[column])
    tables.unique(frame, "links", "link_id")
    for column in LINK_NUMBERS:
        if column in frame.columns:
            frame[column] = tables.as_number(frame, "links", column)
    frame = frame.reset_index(drop=True)
    if "capacity_veh_h" in frame.columns and (frame["capacity_veh_h"] <= 0).any():
        link = frame["link_id"][frame["capacity_veh_h"] <= 0].iloc[0]
        value = frame["capacity_veh_h"][frame["capacity_veh_h"] <= 0].iloc[0]
        raise ValueError(
            f"links: the capacity_veh_h of link '{link}' is {value:g}; a capacity is above zero "
            "(a closed link is taken out with network.close; an empty cell means no congestion)"
        )
    tables.warn_unread(counts, frame, "links", LINK_COLUMNS)
    unknown = frame["link_id"][~_ends_known(frame, nodes)]
    about = "link(s) with an end that is not in the nodes table, left out"
    tables.warn(counts, "links_of_unknown_node", [f"link '{link}'" for link in unknown], about)
    without_time = frame["link_id"][tables.has_mode(frame["modes"], "car") & ~_has_car_time(frame)]
    about = "car link(s) with neither car_time_min nor car_speed_km_h, left out for car"
    tables.warn(counts, "links_without_time", [f"link '{link}'" for link in without_time], about)
    frame["length_m"] = _length_m(frame, nodes, points)
    return frame


def _read_zones(source, nodes, points, counts):
    if source is None:
        return pd.DataFrame({"zone_id": pd.Series(dtype="str"), "node_id": pd.Series(dtype="str")})
    frame = tables.read_table(source, "zones", ["zone_id", "node_id"])
    tables.require(frame, "zones", ["zone_id"])
    frame["zone_id"] = tables.as_text(frame["zone_id"])
    tables.unique(frame, "zones", "zone_id")
    if "node_id" in frame.columns:
        frame["node_id"] = tables.as_text(frame["node_id"])
    else:
        frame["node_id"] = pd.Series([None] * len(frame), index=frame.index, dtype="str")
    kind = _point_columns(frame, "zones")
    if kind is not None and kind != points:
        raise ValueError(f"zones: the columns {kind[0]}, {kind[1]} are not the nodes' kind, {points[0]}, {points[1]}")
    for column in kind or ():
        frame[column] = tables.as_number(frame, "zones", column)
    frame = frame.reset_index(drop=True)
    tables.warn_unread(counts, frame, "zones", ZONE_COLUMNS)
    # Two zones never share a node of the network (a zone naming no node of it gets its own centroid).
    placed = frame[frame["node_id"].isin(nodes["node_id"])]
    shared = placed[placed["node_id"].duplicated(keep=False)].groupby("node_id", sort=False)["zone_id"].apply(list)
    if len(shared) > 0:
        examples = "; ".join(f"node '{node}' has the zones {', '.join(repr(zone) for zone in zones[:3])}" for node, zones in list(shared.items())[:3])
        raise ValueError(
            f"zones: two zones never share a node, and {len(shared)} node(s) have several: {examples}; give each zone a node of its own, or no node and a point (network.connect() gives it a centroid)"
        )
    lost = frame["zone_id"][~frame["node_id"].isin(nodes["node_id"])]
    about = "zone(s) naming no node of the nodes table (network.connect() gives each a centroid)"
    tables.warn(counts, "zones_without_node", [f"zone '{zone}'" for zone in lost], about)
    return frame


def _ends_known(links, nodes):
    """For each link, whether both its ends are nodes of the nodes table."""
    return (links["upstream"].isin(nodes["node_id"]) & links["downstream"].isin(nodes["node_id"])).to_numpy()


def _has_car_time(links):
    """For each link, whether it gives a car time or a car speed."""
    known = np.zeros(len(links), dtype=bool)
    for column in ("car_time_min", "car_speed_km_h"):
        if column in links.columns:
            known |= links[column].notna().to_numpy()
    return known


def _length_m(links, nodes, points):
    """The links' `length_m`, a missing one filled by the distance between the link's two ends."""
    position = nodes.set_index("node_id")[list(points)]
    up = position.reindex(links["upstream"])
    down = position.reindex(links["downstream"])
    straight = distance_m(up[points[0]], up[points[1]], down[points[0]], down[points[1]], points == DEGREES)
    given = links["length_m"].to_numpy() if "length_m" in links.columns else np.full(len(links), np.nan)
    return np.where(np.isnan(given), straight, given)


def _has_point(zone, points):
    return all(column in zone.index and pd.notna(zone[column]) for column in points)


def _is_list(value):
    return isinstance(value, (list, tuple, np.ndarray, pd.Series))


def _rows_of(links, link_ids):
    """The positions in the links table of `link_ids` (one id or a list); an id that is not a link raises."""
    ids = tables.as_text(pd.Series(link_ids if _is_list(link_ids) else [link_ids]))
    position = pd.Series(np.arange(len(links)), index=links["link_id"].to_numpy())
    unknown = ids[~ids.isin(position.index)]
    if len(unknown) > 0:
        raise ValueError(f"links: '{unknown.iloc[0]}' is not a link_id of this network")
    return position[ids.to_numpy()].tolist()
