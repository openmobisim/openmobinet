"""Zone-to-zone costs (skims): for each pair of zones, class and mode, the cost of the least-cost path and the
time, the length and the other attributes summed along it, and the logsum over the pair's routes. Also the shortest
route of one pair.
"""

import numpy as np
import pandas as pd

from openmobinet import costs, logit, tables
from openmobinet.classes import Classes
from openmobinet.graph import mode_graph
from openmobinet.loads import logsums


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
    sum over the route's links, without the ASC), and a dict of matrices of what is summed along those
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
    return matrix, dict(zip(names, sums))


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


def every_pair(zones):
    """Every pair of the zones `zones`, each zone to itself among them, origin by origin: `origin`, `destination`."""
    zones = np.asarray(list(zones), dtype=object)
    return pd.DataFrame({"origin": np.repeat(zones, len(zones)), "destination": np.tile(zones, len(zones))})


def searched_logsums(network, classes, class_id, mode, time_min, origins, destinations, run, store=None):
    """The logsum of each pair (origins[i], destinations[i]) over the routes of the search of `route_set = "fixed"`
    done at the class's costs at the times `time_min` (`logit.route_set`: `max_routes` routes, `link_penalty`,
    `path_size_penalty`), at `nest_scale` and the class's `<mode>_ln_path_size`; infinite for a pair without a route.
    Routes found at times other than the free-flow times are kept in `store` (a dict), which classes of the same
    costs share, not with the network."""
    graph = mode_graph(network, mode)
    cost = costs.class_cost(network, classes, class_id, mode, time_min)[graph.link_rows]
    at_free_flow = np.array_equal(time_min, costs.free_flow_min(network, mode), equal_nan=True)
    found = logit.route_set(
        network, graph, cost, [graph.zone_node[z] for z in origins], [graph.zone_node[z] for z in destinations], run["max_routes"],
        run["threads"], store=None if at_free_flow else ({} if store is None else store), penalty=(run["link_penalty"], run["path_size_penalty"]),
    )  # fmt: skip
    route_cost = found.sum(np.where(np.isfinite(cost), cost, 0.0))
    return found.probabilities(route_cost, run["nest_scale"], classes[class_id]["coefficients"][f"{mode}_ln_path_size"])[1]


def inside_zones(table, share):
    """One class's skims of one mode with the rows of a zone to itself filled: each value (`cost` and every column
    after it) is `share` times that of the zone nearest by `cost` (the least finite cost from it to another zone of
    the table), and its `logsum` is its `cost` (one notional route). A zone that reaches no other zone has an
    infinite cost and missing values."""
    inside = (table["origin"] == table["destination"]).to_numpy()
    if not inside.any():
        return table
    values = list(table.columns[table.columns.get_loc("cost") :])
    reached = table[~inside & np.isfinite(table["cost"].to_numpy(dtype=float))]
    nearest = reached.loc[reached.groupby("origin", sort=False)["cost"].idxmin()].set_index("origin")[values]
    filled = share * nearest.reindex(table["origin"][inside]).to_numpy(dtype=float)
    filled[:, 0] = np.where(np.isnan(filled[:, 0]), np.inf, filled[:, 0])
    table.loc[inside, values] = filled
    table.loc[inside, "logsum"] = table.loc[inside, "cost"]
    return table


def pair_skims(network, classes, mode, time_min, pairs_by_class, run, known=None):
    """The skims of the road mode `mode` at the times `time_min` for the pairs of each class (`pairs_by_class`: a
    table of `origin` and `destination` per class id): `cost` and the sums along the least-cost path
    (`zone_costs`), and `logsum`: `known` (by origin, destination and class: the assignment's, where the pair has
    demand), else that of the search of `route_set = "fixed"` at those times (`searched_logsums`); walkers take
    their shortest path alone, so walking's logsum is its cost. A zone to itself: `inside_zones` at
    `intrazonal_share`. `run` holds the settings (`max_routes`, `nest_scale`, `link_penalty`, `path_size_penalty`,
    `intrazonal_share`, `threads`)."""
    known, store, parts = {} if known is None else known, {}, []
    for class_id, pairs in pairs_by_class.items():
        if len(pairs) == 0:
            continue
        origins, destinations = list(pd.unique(pairs["origin"])), list(pd.unique(pairs["destination"]))
        matrix, sums = zone_costs(network, classes, class_id, mode, time_min, origins, destinations, run["threads"])
        row = pairs["origin"].map({zone: i for i, zone in enumerate(origins)}).to_numpy()
        column = pairs["destination"].map({zone: i for i, zone in enumerate(destinations)}).to_numpy()
        table = pairs_table(class_id, mode, origins, destinations, matrix, sums, row, column)
        if mode == "walk":
            logsum = table["cost"].to_numpy(dtype=float)
        else:
            logsum = np.array([known.get((o, d, class_id), np.nan) for o, d in zip(table["origin"], table["destination"])], dtype=float)
            missing = np.isnan(logsum) & (table["origin"] != table["destination"]).to_numpy()
            if missing.any():
                logsum[missing] = searched_logsums(network, classes, class_id, mode, time_min, table["origin"][missing], table["destination"][missing], run, store)
        table.insert(5, "logsum", logsum)
        parts.append(inside_zones(table, run["intrazonal_share"]))
    if not parts:
        return pd.DataFrame(columns=["origin", "destination", "class_id", "mode", "cost", "logsum", "time_min", "length_m"])
    return pd.concat(parts, ignore_index=True)


#: What the warning `classes_without_cost` says.
WITHOUT_COST = "class(es) without trips whose cost cannot be made (a coefficient or its barred links name a column the links lack): left out of the skims of every pair"


def costed_classes(network, classes, mode, with_trips, counts):
    """The classes whose cost of `mode` can be made, in order. A class without trips (not in `with_trips`) whose cost
    names a column the links lack is left out, warned of and counted in `counts`; one with trips is refused."""
    kept, unmade = [], []
    for class_id in classes.ids:
        try:
            costs.fixed_cost(network, classes, class_id, mode)
        except ValueError:  # its cost names a column the links lack (`assign.link_costs`)
            if class_id in with_trips:
                raise
            unmade.append(f"{class_id} by {mode}")
            continue
        kept.append(class_id)
    tables.warn(counts, "classes_without_cost", unmade, WITHOUT_COST)
    return kept


def of_assignment(network, classes, mode, time_min, rows, run, loads, counts=None):
    """The `skims` of an assignment of the road mode `mode` that ended at the times `time_min`: the pairs with demand
    of each class (`rows`), or with `skim_pairs = "all"` every pair of zones for every class; where a pair has
    demand its logsum is over the routes the assignment used (`loads.logsums`, as the choice of mode takes it).
    Warnings are counted in `counts`."""
    known = logsums(network, classes, mode, run, rows, loads) if mode != "walk" and len(rows) else {}
    if run["skim_pairs"] == "all":
        pairs = every_pair(mode_graph(network, mode).zone_node)
        by_class = {class_id: pairs for class_id in costed_classes(network, classes, mode, set(rows["class_id"]), {} if counts is None else counts)}
    else:
        by_class = {class_id: rows[rows["class_id"] == class_id][["origin", "destination"]].drop_duplicates() for class_id in classes.ids}
    return pair_skims(network, classes, mode, time_min, by_class, run, known)


def of_result(network, classes, mode, result, run):
    """Give the `result` of a road mode's assignment the skims of every pair at its final times (`skim_pairs =
    "all"`), and say so in its record; a pair with demand keeps the logsum over the routes its assignment used."""
    times = result.links[result.links["mode"] == mode].set_index("link_id")["time_min"]
    rows = result.skims[["origin", "destination", "class_id"]]  # the pairs with demand of each class
    every = {**run, "skim_pairs": "all"}
    result.skims = of_assignment(network, classes, mode, mode_times(network, mode, times), rows, every, result.loads[mode], result.record["warnings"])
    result.record["settings"].update(skim_pairs="all", intrazonal_share=run["intrazonal_share"])


def skim(network, classes=None, mode="car", link_times=None, threads=0, **settings):
    """The skims of `mode` for every pair of zones (a zone to itself among them) and class: `cost`, the least-cost
    path's cost (the sum over its links of coefficient times attribute; the ASC is no cost), `logsum` over the pair's
    routes, and `time_min`, `length_m` and the class's other cost attributes summed along the least-cost path.

    The times are the free-flow times, or `link_times` (a Series of minutes by `link_id`, such as a run's congested
    car times) where given. A pair's routes for the logsum are those of the search of `route_set = "fixed"` at those
    times: its `max_routes` routes, which differ by `link_penalty` and `path_size_penalty`, at `nest_scale` and the
    class's `<mode>_ln_path_size` (walking: its shortest path alone). A zone to itself: each value is
    `intrazonal_share` times that of the zone nearest by cost. A pair without a route has an infinite cost and
    missing sums. Zones without a node are left out. `threads`: 0 for one per core. The settings are those of
    `omn.assign`, at its defaults.
    """
    from openmobinet.assign import settings_of  # here: the assignment imports this module

    classes = Classes() if classes is None else classes
    run = settings_of(mode, {**settings, "threads": threads})
    time_min = mode_times(network, mode, link_times)
    pairs = every_pair(mode_graph(network, mode).zone_node)
    return pair_skims(network, classes, mode, time_min, {class_id: pairs for class_id in costed_classes(network, classes, mode, set(), {})}, run)

def shortest_route(network, origin, destination, mode="car", classes=None, class_id=None, link_times=None):
    """The shortest (cheapest) route from zone `origin` to zone `destination` by `mode`, as a routes table of one row
    (no row when there is no route, or from a zone to itself): its `links` (ids joined by `;`), `length_m`, `time_min` and `cost`.

    The cost is that of `class_id` in `classes` (default: the first class; without classes, time-only): the sum
    over the route's links (the ASC is no cost).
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
        "cost": float(cost[rows].sum()),
        "path_size": 1.0,
        "probability": 1.0,
        "flow": np.nan,
    }
    return pd.DataFrame([route] if len(rows) > 0 else [], columns=list(route))
