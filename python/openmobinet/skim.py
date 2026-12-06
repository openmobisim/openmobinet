"""Zone-to-zone costs: for each pair of zones the least cost of a class by a mode, and the time, the length and
the other attributes summed along that cheapest route. Also the shortest route of one pair.
"""

import numpy as np
import pandas as pd

from openmobinet import costs, tables
from openmobinet.classes import Classes
from openmobinet.graph import mode_graph


def mode_times(network, mode, given=None):
    """The time of every link for `mode` in minutes, table order: the free-flow time, replaced by `given` (a
    Series of minutes whose index is `link_id`, for example a run's congested times) on the links it names. A name
    that is not a link of this network is passed over, so the times of a run serve a network with a link closed."""
    time = costs.free_flow_min(network, mode)
    if given is None:
        return time
    given = pd.Series(given)
    by_id = pd.Series(given.to_numpy(dtype=float), index=tables.as_text(pd.Series(given.index)).to_numpy())
    named = by_id.reindex(network._links["link_id"]).to_numpy()
    return np.where(np.isnan(named) | np.isnan(time), time, named)


def zone_costs(network, classes, class_id, mode, time_min, origins, destinations, threads=0):
    """For one class: the least cost from each zone of `origins` to each zone of `destinations` as a matrix (the
    sum over the route's links plus the mode's constant), and a dict of matrices of what is summed along those
    routes: `time_min`, `length_m`, then one per link column that enters the class's cost (its `<mode>.<column>`
    coefficients; `toll_eur`). Zones are zone ids with a node."""
    graph = mode_graph(network, mode)
    links = network._links
    attributes = costs.attribute_columns(network, classes, class_id, mode)
    base = ("origin", "destination", "class_id", "mode", "cost", "time_min", "length_m")
    names = ["time_min", "length_m", *(costs.skim_column(name, base) for name in attributes)]
    extras = [np.nan_to_num(time_min, nan=0.0), np.nan_to_num(links["length_m"].to_numpy(dtype=float), nan=0.0)]
    extras += [np.nan_to_num(links[name].to_numpy(dtype=float), nan=0.0) for name in attributes]
    cost = costs.class_cost(network, classes, class_id, mode, time_min)
    matrix, sums = graph.costs(
        cost, [graph.zone_node[zone] for zone in origins], [graph.zone_node[zone] for zone in destinations], extras, threads
    )
    return matrix + costs.mode_constant(classes, class_id, mode), dict(zip(names, sums))


def pairs_table(class_id, mode, origins, destinations, matrix, sums, rows, columns):
    """The skims table of the pairs (`origins[rows[i]]`, `destinations[columns[i]]`) read from the matrices."""
    table = pd.DataFrame(
        {
            "origin": np.asarray(origins, dtype=object)[rows],
            "destination": np.asarray(destinations, dtype=object)[columns],
            "class_id": class_id,
            "mode": mode,
            "cost": matrix[rows, columns],
        }
    )
    for name, one in sums.items():
        table[name] = one[rows, columns]
    return table


def skim(network, classes=None, mode="car", link_times=None, threads=0):
    """The zone-to-zone table of `mode`: one row per origin zone, destination zone and class, with the least
    `cost` (the sum over the route's links of coefficient times attribute, plus the mode's constant), and
    `time_min`, `length_m` and the class's other cost attributes summed along that cheapest route.

    `link_times` (a Series of minutes by `link_id`) replaces the free-flow times, for congested costs. A pair
    without a route has an infinite cost and missing sums; a zone to itself has no link, so it costs the mode's
    constant. Zones without a node are left out. `threads`: 0 for one per core.
    """
    classes = Classes() if classes is None else classes
    graph = mode_graph(network, mode)
    time_min = mode_times(network, mode, link_times)
    zones = list(graph.zone_node)
    rows, columns = (index.ravel() for index in np.indices((len(zones), len(zones))))
    parts = []
    for class_id in classes.ids:
        matrix, sums = zone_costs(network, classes, class_id, mode, time_min, zones, zones, threads)
        parts.append(pairs_table(class_id, mode, zones, zones, matrix, sums, rows, columns))
    return pd.concat(parts, ignore_index=True)


def shortest_route(network, origin, destination, mode="car", classes=None, class_id=None, link_times=None):
    """The shortest (cheapest) route from zone `origin` to zone `destination` by `mode`, as a routes table of one row
    (no row when there is no route, or from a zone to itself): its `links` (ids joined by `;`), `length_m`, `time_min` and `cost`.

    The cost is that of `class_id` in `classes` (default: the first class; without classes, time-only): the sum
    over the route's links plus the mode's constant.
    """
    classes = Classes() if classes is None else classes
    class_id = classes.ids[0] if class_id is None else str(class_id)
    if class_id not in classes:
        raise ValueError(f"classes: '{class_id}' is not one of the classes {', '.join(classes.ids)}")
    graph = mode_graph(network, mode)
    for zone in (origin, destination):
        if str(zone) not in graph.zone_node:
            raise ValueError(f"zones: '{zone}' is not a zone with a node")
    time_min = mode_times(network, mode, link_times)
    cost = costs.class_cost(network, classes, class_id, mode, time_min)
    rows = graph.paths(cost, [graph.zone_node[str(origin)]], [graph.zone_node[str(destination)]], 1)[0]
    links = network._links.iloc[rows]
    route = {
        "origin": str(origin),
        "destination": str(destination),
        "class_id": class_id,
        "mode": mode,
        "route": 0,
        "links": ";".join(links["link_id"]),
        "length_m": float(links["length_m"].sum()),
        "time_min": float(time_min[rows].sum()),
        "cost": float(cost[rows].sum()) + costs.mode_constant(classes, class_id, mode),
        "path_size": 1.0,
        "probability": 1.0,
        "flow": np.nan,
    }
    return pd.DataFrame([route] if len(rows) > 0 else [], columns=list(route))
