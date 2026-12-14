"""Figures (matplotlib): a network by any column as colour and width, zones as areas with their centroids and
connectors, zones filled by a value, desire lines, routes, the convergence of a run, volume over capacity; and of a
run: one mode's flows, the transit lines with their riders, an origin-destination matrix, the mode shares, the
choice of one pair of zones as a tree, and the convergence of the mode loop beside the car's; and the Lorenz curve
of any value over zones.

Where the figures show: in a Jupyter notebook (also in VS Code's and PyCharm's notebooks) each one shows below its
cell; in a script, they all show when it calls `matplotlib.pyplot.show()` (PyCharm shows them in its plots pane, VS
Code's interactive window below the cell). No function shows a figure by itself, so several can be drawn on one
set of axes first. With `path`, the figure is also saved there (the suffix gives the format: .png, .svg, .pdf) and
the file's address is printed as a clickable link.

Each function draws on the axes `ax` (new axes when none is given) and returns them. Positions in longitude and
latitude are drawn with the aspect 1 / cos(mean latitude), so that a metre is as long east as north; positions in
metres with equal axes. A map shows no coordinates on its axes, and a scale bar in a margin below its lower right corner instead.

The colours are those of openmobisim, the sibling simulator, in its light theme. Numbers are drawn with its two
ramps: `openmobinet_volume` (light to dark blue) for flows and other volumes, `openmobinet_delay` (teal, gold, red,
dark red) for ratios such as volume over capacity or a time over the free-flow time; and one ramp per mode,
`openmobinet_car`, `openmobinet_bike`, `openmobinet_walk`, `openmobinet_transit` (a pale tint to the mode's colour to a
dark shade), for maps of several modes side by side. Any `cmap` argument takes these names or any matplotlib colour
map. Words take openmobisim's colours of kinds in order, and a mode's
name its mode's colour.
"""

import numpy as np
import pandas as pd

from openmobinet import tables
from openmobinet.network import DEGREES, EARTH_RADIUS_M
from openmobinet.skim import shown_minutes, transit_method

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
# One ramp per mode, from a pale tint through the mode's colour to a dark shade: maps of several modes side by side.
RAMP_MODES = {"car": ("#fde4e5", "#ef4b53", "#6b1418"), "bike": ("#d8f1ef", "#04938e", "#013d3b"),
              "walk": ("#f8eecd", "#ce9c0f", "#5c4506"), "transit": ("#d5eef8", "#099acf", "#033f55")}  # fmt: skip
# Losses in red, no change pale, gains in blue: a change between two situations, centred on zero (`zones(center=0)`).
RAMP_CHANGE = ("#6b1418", "#ef4b53", "#eef1f4", "#099acf", "#033f55")
RAMPS = {"openmobinet_volume": RAMP_VOLUME, "openmobinet_delay": RAMP_DELAY, "openmobinet_change": RAMP_CHANGE} | {f"openmobinet_{m}": r for m, r in RAMP_MODES.items()}
# Past the six kinds, words take the mode colours, so that ten words are told apart; then the colours repeat.
CATEGORIES = KINDS + tuple(MODES.values())
GREY = BASE
CONNECTOR_COLOR = MUTED
DESIRE_COLOR = RAMP_VOLUME[2]


#: The id of the scale bar a map carries (one per map), and the height of the margin left below a map for it (pixels).
_SCALE_BAR = "openmobinet scale bar"
_BAR_PIXELS = 24.0


def theme():
    """Give every matplotlib figure drawn after this call the look of openmobinet's own (openmobisim's light theme,
    "paper"): its surface behind the figure and the axes, its ink for text, softer labels, muted ticks, the
    network's grey for the axis lines and the grid, the top and right axis lines hidden, no frame round a legend,
    and the colours of `CATEGORIES` in turn for lines and bars. For figures drawn with matplotlib beside those of
    `omn.plot`; `matplotlib.rcdefaults()` undoes it."""
    import matplotlib as mpl
    from cycler import cycler

    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK,
        "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.edgecolor": BASE, "xtick.color": MUTED, "ytick.color": MUTED,
        "grid.color": BASE, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.prop_cycle": cycler(color=list(CATEGORIES)),
    })  # fmt: skip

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
        # The change ramp has an odd number of steps, so that its middle step, no change, is exactly its middle colour.
        steps = 257 if cmap == "openmobinet_change" else 256
        return mpl.colors.LinearSegmentedColormap.from_list(cmap, RAMPS[cmap], N=steps)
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
    """A map: a metre as long east as north, no axes (a position's coordinates tell a reader nothing), and a scale
    bar in a margin below the map's lower right corner."""
    ax.set_aspect(1.0 / _east_scale(network))
    ax.autoscale_view()
    if ax.get_autoscaley_on():  # a margin below the map for the scale bar, made again from the data with each layer
        ax.apply_aspect()
        box = ax.get_position(original=False).transformed(ax.figure.transFigure)  # the map as drawn, in pixels
        share = min(0.3, _BAR_PIXELS / max(box.height, 1.0))
        low, high = ax.get_ylim()
        ax.set_ylim(low - share / (1 - share) * (high - low), high, auto=None)
    ax.set_facecolor(SURFACE)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)
    _scale_bar(ax, network)
    if not hasattr(ax, "_openmobinet_map"):  # the bar drawn again whenever the map's limits change (a zoom)
        ax._openmobinet_map = network
        for change in ("xlim_changed", "ylim_changed"):
            ax.callbacks.connect(change, lambda axes: _scale_bar(axes, axes._openmobinet_map))
    return ax


def _scale_bar(ax, network):
    """A bar of a round length (1, 2 or 5 times a power of ten metres), at most a fifth of the map's longer side and
    at most nine tenths of its width, in its lower right corner; one per map, so a map drawn in layers (a network,
    then routes on it) keeps one."""
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    for artist in [a for a in ax.artists if a.get_gid() == _SCALE_BAR]:
        artist.remove()
    degrees = network._points == DEGREES
    north = EARTH_RADIUS_M * np.pi / 180 if degrees else 1.0  # metres per unit of y
    east = north * _east_scale(network)  # metres per unit of x
    width_m = abs(np.diff(ax.get_xlim())[0]) * east
    height_m = abs(np.diff(ax.get_ylim())[0]) * north
    longest = min(max(width_m, height_m) / 5, 0.9 * width_m)
    lengths = [n * 10**k for k in range(0, 8) for n in (1, 2, 5) if n * 10**k <= longest]
    if not lengths:
        return
    metres = lengths[-1]
    label = f"{metres / 1000:g} km" if metres >= 1000 else f"{metres:g} m"
    bar = AnchoredSizeBar(ax.transData, metres / east, label, "lower right", pad=0.3, borderpad=0.2, sep=3,
                          color=MUTED, frameon=False, size_vertical=0, fontproperties={"size": 8})  # fmt: skip
    bar.set_gid(_SCALE_BAR)
    ax.add_artist(bar)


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


#: The gap between a band and its street's centre line, as a share of the widest band, and the width of a band's
#: outline in points: the two directions of a street stand apart.
GAP = 0.06
OUTLINE = 0.3


def _bands(lines, widths, gap, east):
    """Each line's band: from `gap` to `gap` plus its width on its right-hand side (units of y)."""
    return [np.vstack([_moved_right(line, gap, east), _moved_right(line, gap + w, east)[::-1]]) for line, w in zip(lines, widths)]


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


def _colors(values, cmap, center=None):
    """Colours for values: a colour map for numbers (with what a colour bar needs), one colour per word otherwise.
    With `center`, the numbers' scale reaches as far below `center` as above it, so `center` takes the map's middle."""
    import matplotlib as mpl

    if pd.api.types.is_numeric_dtype(pd.Series(values).dropna().infer_objects()):
        numbers = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
        finite = numbers[np.isfinite(numbers)]
        low, high = (float(finite.min()), float(finite.max())) if len(finite) else (0.0, 1.0)
        if center is not None:
            reach = max(abs(low - center), abs(high - center)) or 1.0
            low, high = center - reach, center + reach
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
            cmap=None, max_width=0.012, label=None, path=None):  # fmt: skip
    """Draw a network's links, each beside its own centre line so that the two directions lie side by side.

    `color` and `width` are each a link column's name or a Series whose index is `link_id` (for example a result's
    flows); a name is looked up first in `values`, a table with `link_id` such as a result's `links`. With
    `width` each link is a band whose width is its value, the widest `max_width` of the map's size. `mode` keeps
    the links of one mode. Connectors are thin dashed lines of their own colour (`connectors=False`: left out).
    With `zones`, each zone's outline is drawn as an area, a centroid as a star and a zone on a network node as a
    square. Numbers are coloured by `cmap`: by default `openmobinet_delay` for `volume_capacity` and
    `openmobinet_volume` for any other column; links without a value, and all links without `color`, are grey.
    """
    return _saved(_network(network, color, width, mode, values, zones, connectors, ax, cmap, max_width, label), path)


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
        bands = _bands(lines, widths, GAP * max_width * size, east)
        ax.add_collection(mpl.collections.PolyCollection(bands, facecolors=GREY if colors is None else colors, edgecolors=SURFACE, linewidths=OUTLINE))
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


def zones(network, values, ax=None, cmap="openmobinet_volume", label=None, center=None, path=None):
    """Fill each zone's outline by a value; a zone without an outline is a coloured square at its point.

    `values` is a Series whose index is `zone_id`, or the name of a column of the zones table. `cmap` is a colour
    map or its name; `openmobinet_delay` draws openmobisim's ramp for ratios. For a change between two situations,
    give `center=0` with `cmap="openmobinet_change"`: losses red, gains blue, no change pale, the scale as far below
    zero as above.
    """
    import matplotlib as mpl

    ax = _axes(ax)
    net = network
    if isinstance(values, str):
        label = label or values
        values = net._zones.set_index("zone_id")[values]
    values = pd.Series(values.to_numpy(), index=tables.as_text(pd.Series(values.index)).to_numpy())
    colors, mappable, _ = _colors(pd.to_numeric(values.reindex(net._zones["zone_id"]), errors="coerce").to_numpy(), cmap, center)
    outlines = _outlines(net)
    has_area = np.array([outline is not None for outline in outlines], dtype=bool)
    areas = [outline for outline in outlines if outline is not None]
    ax.add_collection(mpl.collections.PolyCollection(areas, facecolors=colors[has_area], edgecolors=SURFACE, linewidths=0.6))
    points = _zone_points(net)[~has_area]
    ax.scatter(points[:, 0], points[:, 1], c=colors[~has_area], marker="s", s=60, edgecolors=INK, linewidths=0.5)
    _colorbar(ax, mappable, label or "")
    ax.update_datalim(_zone_points(net)[np.isfinite(_zone_points(net)).all(axis=1)])
    return _saved(_finish(ax, net), path)


def desire_lines(demand, network, ax=None, max_width=8.0, color=DESIRE_COLOR, path=None):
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
    return _saved(_finish(ax, network), path)


def routes(network, routes, ax=None, path=None):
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
    return _saved(ax, path)


def convergence(result, ax=None, path=None):
    """The gap of a run against its iterations, on a logarithmic axis, one line per loop of the `iterations` table
    (a mode's in its colour; `modes`, the mode loop of `omn.run`)."""
    ax = _axes(ax, figsize=(7, 4))
    loops = result.iterations.groupby("loop", sort=False)
    colors = _category_colors([str(loop) for loop, _ in loops])
    for loop, rows in loops:
        ax.plot(rows["iteration"], rows["gap"], color=colors[str(loop)], linewidth=1.8, marker="o", markersize=4,
                markeredgecolor=SURFACE, markeredgewidth=0.8, label=str(loop))  # fmt: skip
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("gap")
    _style(ax, grid=True)
    _legend(ax)
    return _saved(ax, path)


def volume_capacity(result, ax=None, bins=20, path=None):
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
    return _saved(ax, path)


def _saved(ax, path):
    """Save the figure of `ax` (axes or an array of axes) at `path` when one is given, the suffix giving the format,
    and print the file's address as a clickable link."""
    if path is not None:
        from openmobinet.map import show_link

        figure = np.ravel(ax)[0].figure
        figure.savefig(path, dpi=150, bbox_inches="tight", facecolor=figure.get_facecolor())
        show_link(path, "Figure saved")
    return ax


def _title(ax, text):
    ax.set_title(text, loc="left", color=INK, fontsize=11)


#: The unit of a mode's flow and the words of a run's quantities, for labels.
FLOW_UNITS = {"car": "veh/h", "bike": "cyclists/h", "walk": "walkers/h", "transit": "riders/h"}
QUANTITIES = {"volume_capacity": "volume over capacity", "time_min": "time (min)", "free_flow_min": "free-flow time (min)",
              "flow_car_equivalent": "flow (car equivalents per hour)", "trips_per_h": "trips per hour", "cost": "cost",
              "length_m": "length (m)", "share": "share", "in_vehicle_min": "in-vehicle time (min)", "wait_min": "wait (min)", "walk_min": "walk (min)"}  # fmt: skip
#: The kinds of transit service in openmobisim's order: each takes its colour of kinds.
TRANSIT_KINDS = ("rail", "metro", "tram", "bus", "ferry", "other")


def flows(result, network, mode="car", color=None, width=None, ax=None, cmap=None, max_width=0.012, path=None):
    """One mode's links of a run as bands, each direction beside its street's centre line, coloured by `color`: a
    column of the result's links table, `volume_capacity` by default for cars with a capacity and `flow` otherwise,
    or of the network's links table. Each band is as wide as `width` (a column of either table; the widest
    `max_width` of the map's size): by default its capacity (`capacity_veh_h`) for cars with a capacity, at least 0.3
    of the widest so that every street shows, otherwise the same for every link; `width="flow"` draws each
    band as wide as its flow. The mode's other links are grey lines beneath; connectors thin dashed lines."""
    links = result.links
    if links is None or mode not in set(links["mode"]):
        raise ValueError(f"plot: the result has no links of mode '{mode}'")
    mine = links[links["mode"] == mode]
    if color is None:
        color = "volume_capacity" if mode == "car" and mine["volume_capacity"].notna().any() else "flow"
    if width is None:
        capacity = network._links["capacity_veh_h"] if "capacity_veh_h" in network._links.columns else None
        if mode == "car" and capacity is not None and capacity.notna().any():
            capacity = pd.to_numeric(capacity, errors="coerce")
            width = pd.Series(capacity.clip(lower=0.3 * capacity.max()).to_numpy(), index=network._links["link_id"]).rename("capacity_veh_h")
        else:
            width = pd.Series(1.0, index=network._links["link_id"])
    unit = FLOW_UNITS.get(mode, "per hour")
    label = f"flow ({unit})" if color == "flow" else QUANTITIES.get(color, color)
    ax = _network(network, mode=mode, ax=ax, connectors=False)
    for beneath in ax.collections:
        beneath.set_zorder(0.5)  # the grey lines under the bands
    _network(network, color=color, width=width, mode=mode, values=mine, ax=ax, cmap=cmap, max_width=max_width, label=label)
    named = width if isinstance(width, str) else getattr(width, "name", None)
    widths = {"capacity_veh_h": "capacity (veh/h)", "flow": f"flow ({unit})"}
    what = widths.get(named, str(named)) if named is not None else "the same for every link"
    _title(ax, f"{mode} flows: width = {what}; colour = {label}")
    return _saved(ax, path)


def _hops(transit, result):
    """The segments of the transit lines between two consecutive stops, per kind of service and ordered pair of
    stops: their riders per hour after a run (the `lines` table's `flow`, added over the lines), else their
    vehicles per hour (60 over each line's headway, added)."""
    calls = transit._line_stops
    lines = transit._lines.set_index("line_id")
    flows = getattr(result, "lines", None) if result is not None else None
    if flows is not None:
        calls = calls.merge(flows[["line_id", "sequence", "flow", "boardings"]], on=["line_id", "sequence"], how="left")
        calls["value"] = calls["flow"].fillna(0.0)
    else:
        calls = calls.assign(value=(60.0 / pd.to_numeric(lines["headway_min"], errors="coerce")).reindex(calls["line_id"]).to_numpy(), boardings=np.nan)
    calls = calls.assign(to=calls.groupby("line_id", sort=False)["stop_id"].shift(-1))
    kind = lines["kind"].reindex(calls["line_id"]).astype(str).to_numpy() if "kind" in lines.columns else np.full(len(calls), "other")
    calls["kind"] = np.where(np.isin(kind, TRANSIT_KINDS), kind, "other")
    hops = calls.dropna(subset=["to"]).groupby(["kind", "stop_id", "to"], sort=True)["value"].sum().reset_index()
    return hops, calls.groupby("stop_id")["boardings"].sum(min_count=1)


#: The width of each kind of service's band, as a share of the widest (rail and metro carry the most).
KIND_WIDTHS = {"rail": 1.0, "metro": 1.0, "tram": 0.65, "bus": 0.4, "ferry": 0.5, "other": 0.4}


def transit_lines(transit, result=None, network=None, width="kind", color="kind", ax=None, cmap=None, max_width=0.012, path=None):
    """The transit lines from stop to stop, as bands: the two directions between two stops side by side, one on
    each side of the straight line through the stops (a small gap and a thin outline between them). With
    `width="kind"` (the default) each band is as wide as its kind of service (`KIND_WIDTHS`: rail and metro the
    widest, then tram, then bus); with `width="riders"` as its riders per hour after a run (the `lines` table), or
    its vehicles per hour before one (60 over the headway, added over the lines); the widest `max_width` of the
    map's size. With `color="kind"` (the default) each kind of service takes its colour (openmobisim's colours of
    kinds); with `color="riders"` each band is coloured by its riders per hour after a run (or vehicles per hour
    before one) on `cmap` (`openmobinet_volume` by default). Several kinds between the same two stops are drawn
    widest first. Stops are rings (sized by boardings after a run); the network, when given, grey beneath."""
    import matplotlib as mpl

    net = network if network is not None else transit.network
    ax = _axes(ax)
    if network is not None:
        _network(network, ax=ax, connectors=False)
        for beneath in ax.collections:
            beneath.set_zorder(0.5)  # the grey streets under the lines
    hops, boardings = _hops(transit, result)
    stops = transit._stops.set_index("stop_id")[list(net._points)]
    points = net._nodes[list(net._points)].to_numpy(dtype=float)
    east = _east_scale(net)
    size = max(np.ptp(points[:, 0]) * east, np.ptp(points[:, 1]), 1e-9)
    top = max(float(hops["value"].max()) if len(hops) else 0.0, 1e-12)
    what = "riders per hour on board" if result is not None and getattr(result, "lines", None) is not None else "vehicles per hour"
    shade = mpl.cm.ScalarMappable(mpl.colors.Normalize(0.0, top), _colormap(cmap or "openmobinet_volume"))
    kinds = [k for k in TRANSIT_KINDS if k in set(hops["kind"])]
    for kind in sorted(kinds, key=lambda k: -KIND_WIDTHS[k]):
        mine = hops[hops["kind"] == kind]
        lines = [np.vstack([stops.loc[a].to_numpy(dtype=float), stops.loc[b].to_numpy(dtype=float)]) for a, b in zip(mine["stop_id"], mine["to"])]
        share = mine["value"].to_numpy() / top if width == "riders" else np.full(len(mine), KIND_WIDTHS[kind])
        faces = shade.to_rgba(mine["value"].to_numpy()) if color == "riders" else KINDS[TRANSIT_KINDS.index(kind)]
        bands = _bands(lines, max_width * size * share, GAP * max_width * size, east)
        ax.add_collection(mpl.collections.PolyCollection(bands, facecolors=faces, edgecolors=SURFACE, linewidths=OUTLINE, label=kind))
    ring = boardings.reindex(stops.index).to_numpy(dtype=float)
    sizes = 8 + 60 * np.nan_to_num(ring) / max(np.nanmax(ring), 1e-12) if np.isfinite(ring).any() else np.full(len(stops), 12.0)
    ax.scatter(stops.iloc[:, 0], stops.iloc[:, 1], s=sizes, facecolors=SURFACE, edgecolors=INK2, linewidths=0.8, zorder=3)
    widths = {"kind": "kind of service", "riders": f"{what}, the widest {top:,.0f}"}
    colours = {"kind": "kind of service", "riders": what}
    _title(ax, f"transit lines: width = {widths.get(width, width)}; colour = {colours.get(color, color)}")
    if color == "riders":
        _colorbar(ax, shade, what)
    handles = [mpl.lines.Line2D([], [], color=GREY if color == "riders" else KINDS[TRANSIT_KINDS.index(k)],
                                linewidth=1.5 + 4.5 * (KIND_WIDTHS[k] if width == "kind" else 1.0), label=k) for k in kinds]  # fmt: skip
    _legend(ax, handles=handles, title="kind of service", loc="best")
    ax.update_datalim(stops.to_numpy(dtype=float))
    return _saved(_finish(ax, net), path)


def _matrix_frame(table, value, mode, class_id):
    """The rows a matrix is drawn from, the column of its values and its zones' order (None: sorted)."""
    if hasattr(table, "_table") and hasattr(table, "network"):  # a Demand
        frame, zones = table._table, list(table.network._zones["zone_id"])
        if mode is not None:
            frame = frame[tables.has_mode(frame["modes"], mode)]
        value = value or "trips_per_h"
    else:
        frame, zones = table, None
        if mode is not None and "mode" in frame.columns:
            frame = frame[frame["mode"] == mode]
        value = value or next((c for c in ("trips_per_h", "time_min", "cost") if c in frame.columns), None)
    if class_id is not None:
        frame = frame[frame["class_id"] == str(class_id)]
    if value is None or value not in frame.columns:
        raise ValueError(f"plot: '{value}' is not a column of this table; name the values to draw with `value`")
    return frame, value, zones


def od_matrix(table, value=None, mode=None, class_id=None, zones=None, ax=None, cmap="openmobinet_volume", path=None):
    """An origin-destination matrix as a coloured grid, origins as rows and destinations as columns: the trips per
    hour of a `Demand` (with `mode`, of its rows that name the mode), or `value` of a table with `origin` and
    `destination`, such as a run's `skims` (by default `time_min`) or `modes` (by default `trips_per_h`), of its
    rows of `mode` and `class_id` when given. Trips are added over a pair's rows, any other value is their mean
    (the classes of a skim); a pair without a value is left blank. `zones` gives the order (default: the
    network's for a Demand, else sorted)."""
    frame, value, order = _matrix_frame(table, value, mode, class_id)
    added = value in ("trips_per_h", "flow")
    cells = frame.groupby(["origin", "destination"])[value].agg("sum" if added else "mean").unstack()
    order = list(zones) if zones is not None else order or sorted(set(frame["origin"]) | set(frame["destination"]))
    matrix = cells.reindex(index=order, columns=order)
    matrix = matrix.fillna(0.0) if added else matrix
    ax = _axes(ax, figsize=(8, 7))
    import matplotlib as mpl

    colors = mpl.colormaps[_colormap(cmap)] if isinstance(_colormap(cmap), str) else _colormap(cmap)
    image = ax.imshow(np.ma.masked_invalid(matrix.to_numpy(dtype=float)), cmap=colors.with_extremes(bad=SURFACE), interpolation="nearest", aspect="equal")
    step = max(1, int(np.ceil(len(order) / 50)))
    ax.set_xticks(range(0, len(order), step), [order[i] for i in range(0, len(order), step)], rotation=90, fontsize=6)
    ax.set_yticks(range(0, len(order), step), [order[i] for i in range(0, len(order), step)], fontsize=6)
    ax.set_xlabel("destination zone")
    ax.set_ylabel("origin zone")
    label = QUANTITIES.get(value, value)
    _colorbar(ax, image, label)
    _style(ax)
    of = " · ".join(str(x) for x in (mode, class_id) if x is not None)
    _title(ax, f"{label}{' of ' + of if of else ''}" + (f", {float(np.nansum(matrix.to_numpy())):,.0f} in all" if added else ""))
    return _saved(ax, path)


def mode_shares(result, by=None, ax=None, path=None):
    """The share of the trips per hour taken by each mode, from a run's `modes` table: one bar of all trips, or one
    bar per value of `by` (a column of the modes table, such as `class_id` or `origin`), split by mode in the mode's
    colour, each part labelled with its percentage and each bar with its trips per hour."""
    modes = result.modes
    if modes is None or len(modes) == 0:
        raise ValueError("plot: the result has no modes table (it is made by omn.run)")
    group = modes[by].astype(str) if by is not None else pd.Series("all trips", index=modes.index)
    table = modes.assign(group=group).pivot_table(index="group", columns="mode", values="trips_per_h", aggfunc="sum", fill_value=0.0)
    table = table[[mode for mode in MODES if mode in table.columns] + sorted(set(table.columns) - set(MODES))]
    totals = table.sum(axis=1)
    shares = table.div(totals.where(totals > 0, 1.0), axis=0) * 100.0
    ax = _axes(ax, figsize=(8, 1.6 + 0.4 * len(shares)))
    colors = _category_colors(list(shares.columns))
    rows = np.arange(len(shares))[::-1]
    left = np.zeros(len(shares))
    for mode in shares.columns:
        values = shares[mode].to_numpy()
        ax.barh(rows, values, left=left, color=colors[mode], edgecolor=SURFACE, linewidth=0.8, label=mode, height=0.7)
        for y, x, v in zip(rows, left, values):
            if v >= 4.0:
                ax.text(x + v / 2, y, f"{v:.1f}%", ha="center", va="center", fontsize=8, color=SURFACE if mode != "walk" else INK)
        left += values
    for y, total in zip(rows, totals):
        ax.text(101, y, f"{total:,.0f} trips/h", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(rows, [str(name) for name in shares.index], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the trips per hour (%)")
    _style(ax)
    _legend(ax, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(shares.columns), frameon=False, fontsize=8)
    _title(ax, "mode shares" + (f" by {by}" if by is not None else ""))
    return _saved(ax, path)


def _tree_rows(result, origin, destination, class_id):
    """The pair's trips per mode (trips, the trip-weighted logsum, least cost and time, the time from the skims; the
    ASC where it is the same for every class, else `asc_differs`) and, per mode with routes, its routes (trips, probability within
    the mode, time; a transit route is its rides), the classes added unless `class_id` names one."""
    modes = result.modes
    mine = modes[(modes["origin"] == str(origin)) & (modes["destination"] == str(destination))]
    if class_id is not None:
        mine = mine[mine["class_id"] == str(class_id)]
    if len(mine) == 0 or mine["trips_per_h"].sum() <= 0:
        raise ValueError(f"plot: the run has no trips from zone {origin} to zone {destination}" + (f" of class {class_id}" if class_id is not None else ""))
    skims, keys = getattr(result, "skims", None), ["origin", "destination", "class_id", "mode"]
    if skims is not None and "time_min" in skims.columns:
        shown = skims[keys].assign(time_min=shown_minutes(skims, transit_method(result.record)))
        mine = mine.merge(shown.astype({key: str for key in keys}), on=keys, how="left")
    else:
        mine = mine.assign(time_min=np.nan)
    weighted = mine.assign(
        weighted=mine["trips_per_h"] * mine["logsum"].where(np.isfinite(mine["logsum"]), np.nan),
        least_weighted=mine["trips_per_h"] * (mine["cost"].where(np.isfinite(mine["cost"]), np.nan) if "cost" in mine.columns else np.nan),
        asc_weighted=mine["trips_per_h"] * mine["asc"],
        timed=mine["trips_per_h"] * mine["time_min"],
    )
    by_mode = weighted.groupby("mode", sort=False).agg(
        trips=("trips_per_h", "sum"), weighted=("weighted", lambda t: t.sum(min_count=1)), least_weighted=("least_weighted", lambda t: t.sum(min_count=1)),
        asc_weighted=("asc_weighted", "sum"), timed=("timed", lambda t: t.sum(min_count=1)),
    )  # fmt: skip
    by_mode["logsum"] = by_mode["weighted"] / by_mode["trips"].where(by_mode["trips"] > 0)
    by_mode["least_cost"] = by_mode["least_weighted"] / by_mode["trips"].where(by_mode["trips"] > 0)
    # The ASC is shown only where every class added has the same one: a mean of different ASCs explains no share,
    # so the tree says that they differ.
    same = (mine.groupby("mode", sort=False)["asc"].nunique() == 1).reindex(by_mode.index, fill_value=False)
    by_mode["asc"] = (by_mode["asc_weighted"] / by_mode["trips"].where(by_mode["trips"] > 0)).where(same)
    by_mode["asc_differs"] = mine.groupby("mode", sort=False)["asc"].nunique().reindex(by_mode.index, fill_value=0) > 1
    by_mode["time"] = by_mode["timed"] / by_mode["trips"].where(by_mode["trips"] > 0)
    by_mode = by_mode.reindex([m for m in MODES if m in by_mode.index] + sorted(set(by_mode.index) - set(MODES)))
    routes, of_mode = getattr(result, "routes", None), {}
    if routes is not None and len(routes) and ({"links", "legs"} & set(routes.columns)):
        pair = routes[(routes["origin"] == str(origin)) & (routes["destination"] == str(destination))]
        if class_id is not None:
            pair = pair[pair["class_id"] == str(class_id)]
        drawn = pair["links"] if "links" in pair.columns else pd.Series(np.nan, index=pair.index, dtype=object)
        if "legs" in pair.columns:  # a transit route is its rides
            drawn = drawn.fillna(pair["legs"])
        pair = pair.assign(drawn=drawn, time_min=pair["time_min"] if "time_min" in pair.columns else np.nan)
        for mode, rows in pair.groupby("mode", sort=False):
            grouped = rows.groupby("drawn", sort=False).agg(trips=("flow", "sum"), time=("time_min", "mean")).sort_values("trips", ascending=False)
            grouped["probability"] = grouped["trips"] / max(grouped["trips"].sum(), 1e-12)
            of_mode[mode] = grouped.reset_index(drop=True)
    return by_mode, of_mode


def choice_tree(result, origin, destination, class_id=None, shown_routes=6, ax=None, path=None):
    """The choice of one pair of zones as a tree: its trips per hour, split by mode (each mode's share of the trips
    and its logsum, or its least cost for a mode by shortest routes, which has no logsum, and its ASC when it is not 0
    and the same for every class, "ASC differs by class" when the classes
    added have different ones, from the `modes` table), then, for the modes with routes in the
    `routes` table, by route (each route's probability within its mode and its time; the `shown_routes` likeliest,
    the others together). A mode without routes there shows its time from the `skims` (for transit by optimal
    strategies, the strategy's expected minutes ridden, waited and walked). The classes are added (the logsum and the
    time trip-weighted means) unless `class_id` names one. A branch is as thick as its trips."""
    by_mode, of_mode = _tree_rows(result, origin, destination, class_id)
    total = float(by_mode["trips"].sum())
    leaves = {mode: min(len(of_mode.get(mode, [])), shown_routes + 1) or 1 for mode in by_mode.index}
    ax = _axes(ax, figsize=(9, max(3.0, 0.42 * sum(leaves.values()) + 1.0)))
    colors = _category_colors(list(by_mode.index))
    y, at = sum(leaves.values()), {}
    box = {"boxstyle": "round,pad=0.3", "facecolor": SURFACE, "edgecolor": BASE, "linewidth": 0.8}

    def branch(x0, y0, x1, y1, trips, color):
        ax.plot([x0, x0 + 0.35, x1 - 0.35, x1], [y0, y1, y1, y1], color=color, linewidth=0.8 + 9.0 * trips / max(total, 1e-12), solid_capstyle="butt", zorder=1)

    for mode, row in by_mode.iterrows():
        routes = of_mode.get(mode)
        tops = []
        if routes is not None and len(routes):
            shown = routes.head(shown_routes)
            rest = routes.iloc[shown_routes:]
            items = [(f"route {i + 1}: {r.probability:.1%} · {r.time:.1f} min", r.trips) for i, r in enumerate(shown.itertuples())]
            if len(rest):
                items.append((f"{len(rest)} other routes: {rest['probability'].sum():.1%}", float(rest["trips"].sum())))
            for text, trips in items:
                y -= 1
                tops.append(y)
                at[(mode, text)] = (y, trips)
        else:
            y -= 1
            tops.append(None)
        at[mode] = (np.mean([t for t in tops if t is not None]) if any(t is not None for t in tops) else y)
    root = np.mean([at[mode] for mode in by_mode.index])
    for mode, row in by_mode.iterrows():
        branch(0.0, root, 1.5, at[mode], row["trips"], colors[mode])
        cost = f" · logsum {row['logsum']:.2f}" if np.isfinite(row["logsum"]) else f" · least cost {row['least_cost']:.2f}" if np.isfinite(row["least_cost"]) else ""
        if row["asc_differs"]:
            cost += " · ASC differs by class"
        elif np.isfinite(row["asc"]) and row["asc"] != 0:
            cost += f" · ASC {row['asc']:.2f}"
        cost += f" · {row['time']:.1f} min" if not len(of_mode.get(mode, [])) and np.isfinite(row["time"]) else ""
        ax.text(1.5, at[mode], f"{mode}: {row['trips'] / max(total, 1e-12):.1%}{cost}", ha="center", va="center", fontsize=8.5, color=INK, bbox={**box, "edgecolor": colors[mode]}, zorder=3)
        for (key_mode, text), (leaf, trips) in [(k, v) for k, v in at.items() if isinstance(k, tuple) and k[0] == mode]:
            branch(1.5, at[mode], 3.2, leaf, trips, colors[mode])
            ax.text(3.2, leaf, text, ha="left", va="center", fontsize=8, color=INK2, bbox=box, zorder=3)
    ax.text(0.0, root, f"{origin} → {destination}\n{total:,.1f} trips/h", ha="center", va="center", fontsize=9, color=INK, bbox={**box, "edgecolor": INK2}, zorder=3)
    ax.set_xlim(-0.6, 5.4)
    ax.set_ylim(y - 0.8, sum(leaves.values()) - 0.2)
    ax.axis("off")
    ax.figure.set_facecolor(SURFACE)
    _title(ax, f"choice of zone {origin} to zone {destination}" + (f", class {class_id}" if class_id is not None else ", all classes") + ": modes by share and logsum or least cost, routes by probability")
    return _saved(ax, path)


def run_convergence(result, axes=None, path=None):
    """The convergence of `omn.run`, two panels side by side: the mode loop (the mode gap at each mode iteration,
    and the car's relative gap at its end) and the car's relative gap over the iterations of its last assignment;
    each stopping gap of the record as a dashed line. Returns the two axes."""
    import matplotlib.pyplot as plt

    if axes is None:
        axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)[1]
    iterations, settings = result.iterations, result.record.get("settings", {})
    loop, car = iterations[iterations["loop"] == "modes"], iterations[iterations["loop"] == "car"]
    left, right = axes
    marks = {"marker": "o", "markersize": 4, "markeredgecolor": SURFACE, "markeredgewidth": 0.8, "linewidth": 1.8}
    left.plot(loop["iteration"], loop["gap"], color=KINDS[0], label="mode gap", **marks)
    if "car_gap" in loop.columns and loop["car_gap"].notna().any():
        left.plot(loop["iteration"], loop["car_gap"], color=MODES["car"], label="gap of cars at the end", **marks)
    right.plot(car["iteration"], car["gap"], color=MODES["car"], label="gap of cars", linewidth=1.6)
    for ax, line, words in ((left, settings.get("mode_gap"), "mode_gap"), (right, settings.get("car", {}).get("gap"), "gap of cars")):
        if isinstance(line, (int, float)):
            ax.axhline(line, color=INK, linewidth=0.9, linestyle="dashed", label=f"{words} asked, {line:g}")
        ax.set_yscale("log")
        ax.set_ylabel("gap (no unit)")
        _style(ax, grid=True)
        _legend(ax, fontsize=8)
    import matplotlib as mpl

    for ax, rows in ((left, loop), (right, car)):  # iterations are whole numbers, even when the loop stops after one
        ax.set_xlim(0.5, max(len(rows), 1) + 0.5)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True, min_n_ticks=1))
    from openmobinet.map import assignment_name  # the map's names, so the two never differ

    left.set_xlabel("mode iteration")
    right.set_xlabel("iteration of the cars' last assignment")
    _title(left, "the mode loop")
    car_settings = settings.get("car", {}) if isinstance(settings.get("car"), dict) else {}
    named = assignment_name("car", car_settings)  # SUE and DUE only under congestion
    _title(right, f"the cars: {named[1]}" if named else "the cars")
    return _saved(axes, path)


def lorenz(values, weights=None, ax=None, label=None, path=None):
    """The Lorenz curve of `values` over zones (`omn.accessibility.lorenz`: the zones sorted from the least value,
    the cumulative share of zones, or of their `weights`, against the cumulative share of the value), with the line
    of equality and the curve's Gini coefficient in the legend. Several calls on one `ax` draw several curves, each
    in the next colour, for example one per mode (a curve whose `label` is a mode takes its mode's colour)."""
    from openmobinet import accessibility

    ax = _axes(ax, figsize=(5.5, 5.5))
    curve = accessibility.lorenz(values, weights)
    if not any(line.get_gid() == "equality" for line in ax.get_lines()):
        ax.plot([0.0, 1.0], [0.0, 1.0], color=MUTED, linewidth=0.8, linestyle="dashed", label="equality", gid="equality")
    drawn = sum(line.get_gid() == "lorenz" for line in ax.get_lines())
    name = f"{label or 'Lorenz curve'}: Gini {accessibility._gini_of(curve):.3f}"
    colour = MODES.get(label, KINDS[drawn % len(KINDS)])  # a mode's curve takes its mode's colour
    ax.plot(curve["weight_share"].to_numpy(), curve["value_share"].to_numpy(), color=colour, linewidth=1.6,
            marker="o" if len(curve) <= 60 else None, markersize=3, label=name, gid="lorenz")  # fmt: skip
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(min(0.0, float(curve["value_share"].min())), 1.0)
    ax.set_xlabel("cumulative share of zones" if weights is None else "cumulative share of the weight")
    ax.set_ylabel("cumulative share of the value")
    _style(ax, grid=True)
    _legend(ax, loc="upper left")
    return _saved(ax, path)
