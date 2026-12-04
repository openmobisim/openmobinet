"""Figures (matplotlib): a network by any column as colour and width, zones as areas with their centroids and
connectors, zones filled by a value, desire lines, routes, the convergence of a run, volume over capacity.

Each function draws on the axes `ax` (new axes when none is given) and returns them. Positions in longitude and
latitude are drawn with the aspect 1 / cos(mean latitude), so that a metre is as long east as north; positions in
metres with equal axes.

The colours are those of openmobisim, the sibling simulator, in its light theme. Numbers are drawn with its two
ramps: `openmobinet_volume` (light to dark blue) for flows and other volumes, `openmobinet_delay` (teal, gold, red,
dark red) for ratios such as volume over capacity or a time over the free-flow time. Any `cmap` argument takes
these two names or any matplotlib colour map. Words take openmobisim's colours of kinds in order, and a mode's
name its mode's colour.
"""

import numpy as np
import pandas as pd

from openmobinet import tables
from openmobinet.network import DEGREES

# openmobisim's light theme ("paper"), as `#rrggbb`.
SURFACE = "#fbfcfd"  # the figure's background
INK = "#0a1626"  # the text; centroids and zones on a node
INK2 = "#3d4c5f"  # the softer text: axis labels, legend entries
MUTED = "#55657a"  # the muted text: ticks, titles of legends; connectors and zone outlines
BASE = "#c5cfda"  # the network's grey: links without a colour, missing values, axis lines, the grid
KINDS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")  # words and routes, in this order
MODES = {"car": "#ef4b53", "bike": "#04938e", "walk": "#ce9c0f", "transit": "#099acf"}
RAMP_VOLUME = ("#0eb5f1", "#099acf", "#057da9", "#055a7a")  # from the least to the most
RAMP_DELAY = ("#04938e", "#ce9c0f", "#ef4b53", "#6b0014")  # from free flow to the worst
RAMPS = {"openmobinet_volume": RAMP_VOLUME, "openmobinet_delay": RAMP_DELAY}
# Past the six kinds, words take the mode colours, so that ten words are told apart; then the colours repeat.
CATEGORIES = KINDS + tuple(MODES.values())
GREY = BASE
CONNECTOR_COLOR = MUTED
DESIRE_COLOR = RAMP_VOLUME[2]


def _axes(ax, figsize=(9, 9)):
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    return plt.subplots(figsize=figsize, facecolor=SURFACE)[1]


def _style(ax, grid=False):
    """The palette's look: the surface behind, thin axis lines in the network's grey on the left and below only,
    muted ticks, softer labels; with `grid`, faint lines across at the values."""
    ax.set_facecolor(SURFACE)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(BASE)
        spine.set_linewidth(0.8)
    ax.tick_params(color=BASE, labelcolor=MUTED, width=0.8)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    if grid:
        ax.grid(axis="y", color=BASE, linewidth=0.6, alpha=0.75)
        ax.set_axisbelow(True)


def _colormap(cmap):
    """A colour map: openmobisim's ramps by their names here (each channel linear between its colours, as
    openmobisim reads a ramp), any other colour map as matplotlib takes it."""
    import matplotlib as mpl

    if isinstance(cmap, str) and cmap in RAMPS:
        return mpl.colors.LinearSegmentedColormap.from_list(cmap, RAMPS[cmap])
    return cmap


def _colorbar(ax, mappable, label):
    bar = ax.figure.colorbar(mappable, ax=ax, shrink=0.6, label=label)
    bar.outline.set_visible(False)
    bar.ax.tick_params(color=BASE, labelcolor=MUTED, width=0.8)
    bar.ax.yaxis.label.set_color(INK2)
    return bar


def _legend(ax, **settings):
    legend = ax.legend(facecolor=SURFACE, edgecolor=BASE, labelcolor=INK2, **settings)
    legend.get_frame().set_linewidth(0.8)
    legend.get_title().set_color(MUTED)
    return legend


def _category_colors(names):
    """One colour per name, in the order given: a mode's name takes its mode's colour, every other name the next of
    the categories' colours that no mode among the names takes."""
    taken = {MODES[name] for name in names if name in MODES}
    free = [color for color in CATEGORIES if color not in taken]
    others = [name for name in names if name not in MODES]
    colors = {name: free[i % len(free)] for i, name in enumerate(others)}
    return {name: MODES.get(name, colors.get(name)) for name in names}


def _east_scale(network):
    """How long a unit of x is against a unit of y: cos(mean latitude) for degrees, 1 for metres."""
    if network._points != DEGREES:
        return 1.0
    return float(np.cos(np.radians(network._nodes["lat_deg"].mean())))


def _finish(ax, network):
    ax.set_aspect(1.0 / _east_scale(network))
    ax.autoscale_view()
    x, y = ("longitude (degrees)", "latitude (degrees)") if network._points == DEGREES else ("x (m)", "y (m)")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    _style(ax)
    return ax


def _shape_points(text):
    """The points of a `shape` cell, `x y;x y;...`, as an array of rows (x, y); none for a missing cell."""
    if text is None or pd.isna(text) or not str(text).strip():
        return np.empty((0, 2))
    return np.array([[float(v) for v in point.split()] for point in str(text).split(";") if point.strip()])


def _link_lines(network, rows):
    """Each link's line as an array of points: its upstream node, the points of its `shape`, its downstream node."""
    nodes = network._nodes.set_index("node_id")[list(network._points)]
    links = network._links.iloc[rows]
    up = nodes.reindex(links["upstream"]).to_numpy(dtype=float)
    down = nodes.reindex(links["downstream"]).to_numpy(dtype=float)
    shapes = links["shape"] if "shape" in links.columns else [None] * len(links)
    return [np.vstack([a, _shape_points(shape), b]) for a, shape, b in zip(up, shapes, down)]


def _moved_right(line, distance, east):
    """A line moved to its right-hand side by `distance` (in units of y), so that the two directions of a street
    lie side by side."""
    scaled = line * [east, 1.0]
    step = np.diff(scaled, axis=0)
    length = np.hypot(step[:, 0], step[:, 1])
    length[length == 0] = 1.0
    normal = np.column_stack([step[:, 1], -step[:, 0]]) / length[:, None]
    at_points = np.vstack([normal[:1], (normal[:-1] + normal[1:]) / 2, normal[-1:]])
    return (scaled + distance * at_points) / [east, 1.0]


def _link_values(network, values, name):
    """The values of `name` for every link in table order: `name` is a Series whose index is `link_id`, or the
    name of a column of `values` (a table with `link_id`, such as a result's `links`) or of the links table."""
    links = network._links
    if isinstance(name, pd.Series):
        series = pd.Series(name.to_numpy(), index=tables.as_text(pd.Series(name.index)).to_numpy())
    elif values is not None and name in values.columns:
        series = values.drop_duplicates("link_id").set_index("link_id")[name]
    elif name in links.columns:
        return links[name].to_numpy()
    else:
        raise ValueError(f"plot: '{name}' is not a column of the links table or of the values given")
    return series.reindex(links["link_id"]).to_numpy()


def _colors(values, cmap):
    """Colours for values: a colour map for numbers (with what a colour bar needs), one colour per word otherwise."""
    import matplotlib as mpl

    if pd.api.types.is_numeric_dtype(pd.Series(values).dropna().infer_objects()):
        numbers = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
        finite = numbers[np.isfinite(numbers)]
        low, high = (float(finite.min()), float(finite.max())) if len(finite) else (0.0, 1.0)
        norm = mpl.colors.Normalize(low, high if high > low else low + 1.0)
        mappable = mpl.cm.ScalarMappable(norm, _colormap(cmap))
        colors = mappable.to_rgba(np.nan_to_num(numbers, nan=low))
        colors[~np.isfinite(numbers)] = mpl.colors.to_rgba(GREY)
        return colors, mappable, None
    words = pd.Series(values).astype("object").where(pd.notna(values), "none")
    kinds = sorted(words.unique())
    palette = _category_colors([kind for kind in kinds if kind != "none"]) | {"none": GREY}
    palette = {kind: mpl.colors.to_rgba(palette[kind]) for kind in kinds}
    return np.array([palette[word] for word in words]), None, palette


def network(network, color=None, width=None, mode=None, values=None, zones=False, connectors=True, ax=None,
            cmap=None, max_width=0.012, label=None):  # fmt: skip
    """Draw a network's links, each beside its own centre line so that the two directions lie side by side.

    `color` and `width` are each a link column's name or a Series whose index is `link_id` (for example a result's
    flows); a name is looked up first in `values`, a table with `link_id` such as a result's `links`. With
    `width` each link is a band whose width is its value, the widest `max_width` of the map's size. `mode` keeps
    the links of one mode. Connectors are thin dashed lines of their own colour (`connectors=False`: left out).
    With `zones`, each zone's outline is drawn as an area, a centroid as a star and a zone on a network node as a
    square. Numbers are coloured by `cmap`: by default `openmobinet_delay` for `volume_capacity` and
    `openmobinet_volume` for any other column; links without a value, and all links without `color`, are grey.
    """
    return _network(network, color, width, mode, values, zones, connectors, ax, cmap, max_width, label)


def _network(net, color=None, width=None, mode=None, values=None, zones=False, connectors=True, ax=None,
             cmap=None, max_width=0.012, label=None):  # fmt: skip
    import matplotlib as mpl

    if cmap is None:
        cmap = "openmobinet_delay" if isinstance(color, str) and color == "volume_capacity" else "openmobinet_volume"
    ax = _axes(ax)
    east = _east_scale(net)
    is_connector = net._is_connector()
    keep = net._serves(mode) if mode is not None else np.ones(len(net._links), dtype=bool)
    rows = np.flatnonzero(keep & ~is_connector)
    lines = _link_lines(net, rows)
    points = net._nodes[list(net._points)].to_numpy(dtype=float)
    size = max(np.ptp(points[:, 0]) * east, np.ptp(points[:, 1]), 1e-9)
    colors, mappable, palette = (None, None, None)
    if color is not None:
        colors, mappable, palette = _colors(_link_values(net, values, color)[rows], cmap)
    if width is None:
        moved = [_moved_right(line, 0.0015 * size, east) for line in lines]
        ax.add_collection(mpl.collections.LineCollection(moved, colors=GREY if colors is None else colors, linewidths=1.2))
    else:
        widths = np.nan_to_num(pd.to_numeric(pd.Series(_link_values(net, values, width)[rows]), errors="coerce").to_numpy(dtype=float))
        widths = max_width * size * widths / max(widths.max(), 1e-12) if len(widths) else widths
        bands = [np.vstack([line, _moved_right(line, w, east)[::-1]]) for line, w in zip(lines, widths)]
        ax.add_collection(mpl.collections.PolyCollection(bands, facecolors=GREY if colors is None else colors, edgecolors="none"))
    if mappable is not None:
        _colorbar(ax, mappable, label or (color if isinstance(color, str) else ""))
    if palette is not None:
        handles = [mpl.lines.Line2D([], [], color=c, linewidth=3, label=str(kind)) for kind, c in palette.items()]
        _legend(ax, handles=handles, title=label or (color if isinstance(color, str) else None), loc="best")
    if connectors and is_connector.any():
        connector_lines = _link_lines(net, np.flatnonzero(keep & is_connector))
        ax.add_collection(mpl.collections.LineCollection(connector_lines, colors=CONNECTOR_COLOR, linewidths=0.8, linestyles="dashed"))
    if zones:
        _draw_zones(ax, net)
    return _finish(ax, net)


def _zone_points(net):
    """Each zone's point: its own position columns where given, else its node's position."""
    zones, columns = net._zones, list(net._points)
    at_node = net._nodes.set_index("node_id")[columns].reindex(zones["node_id"]).to_numpy(dtype=float)
    if all(column in zones.columns for column in columns):
        own = zones[columns].to_numpy(dtype=float)
        return np.where(np.isnan(own), at_node, own)
    return at_node


def _outlines(net):
    """Each zone's outline as an array of points, None for a zone without one."""
    if "shape" not in net._zones.columns:
        return [None] * len(net._zones)
    return [points if len(points) >= 3 else None for points in map(_shape_points, net._zones["shape"])]


def _draw_zones(ax, net):
    import matplotlib as mpl

    areas = [outline for outline in _outlines(net) if outline is not None]
    ax.add_collection(mpl.collections.PolyCollection(areas, facecolors=mpl.colors.to_rgba(BASE, 0.2), edgecolors=MUTED, linewidths=0.8))
    points = _zone_points(net)
    is_centroid = net._zones["node_id"].isin(net.centroids["node_id"]).to_numpy()
    ring = {"color": INK, "markeredgecolor": SURFACE, "markeredgewidth": 0.8, "linestyle": "none"}
    ax.plot(points[is_centroid, 0], points[is_centroid, 1], "*", markersize=12, label="centroid", **ring)
    ax.plot(points[~is_centroid, 0], points[~is_centroid, 1], "s", markersize=5, label="zone on a node", **ring)


def zones(network, values, ax=None, cmap="openmobinet_volume", label=None):
    """Fill each zone's outline by a value; a zone without an outline is a coloured square at its point.

    `values` is a Series whose index is `zone_id`, or the name of a column of the zones table. `cmap` is a colour
    map or its name; `openmobinet_delay` draws openmobisim's ramp for ratios.
    """
    import matplotlib as mpl

    ax = _axes(ax)
    net = network
    if isinstance(values, str):
        label = label or values
        values = net._zones.set_index("zone_id")[values]
    values = pd.Series(values.to_numpy(), index=tables.as_text(pd.Series(values.index)).to_numpy())
    colors, mappable, _ = _colors(pd.to_numeric(values.reindex(net._zones["zone_id"]), errors="coerce").to_numpy(), cmap)
    outlines = _outlines(net)
    has_area = np.array([outline is not None for outline in outlines], dtype=bool)
    areas = [outline for outline in outlines if outline is not None]
    ax.add_collection(mpl.collections.PolyCollection(areas, facecolors=colors[has_area], edgecolors=SURFACE, linewidths=0.6))
    points = _zone_points(net)[~has_area]
    ax.scatter(points[:, 0], points[:, 1], c=colors[~has_area], marker="s", s=60, edgecolors=INK, linewidths=0.5)
    _colorbar(ax, mappable, label or "")
    ax.update_datalim(_zone_points(net)[np.isfinite(_zone_points(net)).all(axis=1)])
    return _finish(ax, net)


def desire_lines(demand, network, ax=None, max_width=8.0, color=DESIRE_COLOR):
    """One straight line per pair of zones with trips, both directions added, its width in proportion to the
    trips per hour (the widest `max_width` points); trips inside one zone are not drawn."""
    import matplotlib as mpl

    ax = _axes(ax)
    table = demand._table[demand._table["origin"] != demand._table["destination"]]
    first = np.where(table["origin"] < table["destination"], table["origin"], table["destination"])
    second = np.where(table["origin"] < table["destination"], table["destination"], table["origin"])
    pairs = table.assign(first=first, second=second).groupby(["first", "second"])["trips_per_h"].sum()
    pairs = pairs[pairs > 0]
    position = pd.DataFrame(_zone_points(network), index=network._zones["zone_id"].to_numpy())
    a = position.reindex(pairs.index.get_level_values(0)).to_numpy()
    b = position.reindex(pairs.index.get_level_values(1)).to_numpy()
    widths = max_width * pairs.to_numpy() / max(pairs.max(), 1e-12) if len(pairs) else []
    lines = mpl.collections.LineCollection(np.stack([a, b], axis=1), linewidths=widths, colors=color, alpha=0.5)
    ax.add_collection(lines)
    ax.plot(position[0], position[1], "s", color=INK, markersize=4, linestyle="none")
    return _finish(ax, network)


def routes(network, routes, ax=None):
    """Draw the routes of a routes table (its `links` column: link ids joined by `;`) over the network in grey,
    one colour per route (openmobisim's colours of kinds, in order)."""
    import matplotlib as mpl

    if "links" not in routes.columns:
        raise ValueError("plot: this routes table has no column 'links' (a transit route is rides, not links of the network): it cannot be drawn here")
    ax = _network(network, ax=ax, connectors=False)
    row_of = pd.Series(np.arange(len(network._links)), index=network._links["link_id"].to_numpy())
    for i, (_, route) in enumerate(routes.iterrows()):
        ids = [link for link in str(route["links"]).split(";") if link]
        lines = _link_lines(network, row_of.reindex(ids).to_numpy(dtype=int))
        ax.add_collection(mpl.collections.LineCollection(lines, colors=[CATEGORIES[i % len(CATEGORIES)]], linewidths=3.5, alpha=0.8))
    return ax


def convergence(result, ax=None):
    """The gap of a run against its iterations, on a logarithmic axis, one line per model (a mode's in its colour)."""
    ax = _axes(ax, figsize=(7, 4))
    models = result.iterations.groupby("model", sort=False)
    colors = _category_colors([str(model) for model, _ in models])
    for model, rows in models:
        ax.plot(rows["iteration"], rows["gap"], color=colors[str(model)], linewidth=1.8, marker="o", markersize=4,
                markeredgecolor=SURFACE, markeredgewidth=0.8, label=str(model))  # fmt: skip
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("gap")
    _style(ax, grid=True)
    _legend(ax)
    return ax


def volume_capacity(result, ax=None, bins=20):
    """How many car links carry each ratio of volume over capacity, connectors left out; a line marks 1. (For
    the map of the same ratio: `plot.network(network, color="volume_capacity", values=result.links)`.)"""
    import matplotlib as mpl

    ax = _axes(ax, figsize=(7, 4))
    links = result.links[(result.links["mode"] == "car") & (result.links["road_class"] != "connector")]
    _, edges, bars = ax.hist(links["volume_capacity"].dropna(), bins=bins, edgecolor=SURFACE, linewidth=0.8)
    # Each bar in the colour the map of the same links gives its middle ratio (the delay ramp, least to most).
    shade = mpl.cm.ScalarMappable(mpl.colors.Normalize(edges[0], edges[-1]), _colormap("openmobinet_delay"))
    for bar, middle in zip(bars, (edges[:-1] + edges[1:]) / 2):
        bar.set_facecolor(shade.to_rgba(middle))
    ax.axvline(1.0, color=INK, linewidth=1.0, linestyle="dashed")
    ax.set_xlabel("volume over capacity")
    ax.set_ylabel("car links")
    _style(ax, grid=True)
    return ax
