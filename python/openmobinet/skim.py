"""Zone-to-zone costs (skims): for each pair of zones, class and mode, the cost of the least-cost path and the
time, the length and the other attributes summed along it, and the logsum over the pair's routes. Also the shortest
route of one pair.
"""

import numpy as np
import pandas as pd

from openmobinet import costs, tables, transit_routes
from openmobinet.classes import Classes
from openmobinet.graph import mode_graph
from openmobinet.loads import logsums, route_sets, used_routes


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


def final_times(network, mode, result):
    """The link times at which the assignment `result` of `mode` ended, in the links table's order (`mode_times`)."""
    return mode_times(network, mode, result.links[result.links["mode"] == mode].set_index("link_id")["time_min"])


def shown_minutes(skims):
    """Each skim row's minutes as the map and the choice tree show them: transit's the optimal strategy's expected
    minutes (`strategy_time_min`), the minutes its trips spend under optimal strategies; every other mode's
    `time_min`, along its cheapest route."""
    minutes = skims["time_min"].to_numpy(dtype=float).copy()
    if "strategy_time_min" in skims.columns:
        transit = (skims["mode"] == "transit").to_numpy()
        minutes[transit] = skims["strategy_time_min"].to_numpy(dtype=float)[transit]
    return minutes


def every_pair(zones):
    """Every pair of the zones `zones`, each zone to itself among them, origin by origin: `origin`, `destination`."""
    zones = np.asarray(list(zones), dtype=object)
    return pd.DataFrame({"origin": np.repeat(zones, len(zones)), "destination": np.tile(zones, len(zones))})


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


def road_skims(network, classes, mode, time_min, pairs_by_class, run, loads=None):
    """The skims of the road mode `mode` at the link times `time_min` for the pairs of each class (`pairs_by_class`:
    a table of `origin` and `destination` per class id), all from each pair's route set (`loads.route_sets`: the
    routes the assignment `loads` used where it has them, else those of the fixed search at those times): `cost`,
    the cost of the pair's cheapest route (`RouteSet.cheapest`: the least-cost path found so far), `logsum` over its
    routes (`loads.logsums`, as the choice of mode takes it), and `time_min`, `length_m` and the class's other cost
    attributes summed along the cheapest route. A zone to itself: `inside_zones` at `intrazonal_share`."""
    graph = mode_graph(network, mode)
    links = network._links.iloc[graph.link_rows]
    minutes = np.nan_to_num(np.asarray(time_min, dtype=float)[graph.link_rows], nan=0.0)
    every = pd.concat(list(pairs_by_class.values()), ignore_index=True).drop_duplicates() if pairs_by_class else pd.DataFrame(columns=["origin", "destination"])
    used, store, parts = used_routes(loads, mode, every["origin"], every["destination"], run), {}, []
    for class_id, pairs in pairs_by_class.items():
        if len(pairs) == 0:
            continue
        origins, destinations = pairs["origin"].to_numpy(dtype=object), pairs["destination"].to_numpy(dtype=object)
        routes, route_cost = route_sets(network, classes, class_id, mode, time_min, origins, destinations, run, used, store)
        cheapest = routes.cheapest(route_cost)
        reached = cheapest >= 0

        def along(per_route, reached=reached, cheapest=cheapest):
            out = np.full(len(reached), np.nan)
            out[reached] = np.asarray(per_route, dtype=float)[cheapest[reached]]
            return out

        table = pd.DataFrame({"origin": origins, "destination": destinations, "class_id": class_id, "mode": mode})
        table["cost"] = np.where(reached, along(route_cost), np.inf)
        table["logsum"] = logsums(classes, class_id, mode, routes, route_cost, run)
        table["time_min"], table["length_m"] = along(routes.sum(minutes)), along(routes.length_m)
        taken = tuple(table.columns)
        for column in costs.attribute_columns(network, classes, class_id, mode):
            table[costs.skim_column(column, taken)] = along(routes.sum(np.nan_to_num(links[column].to_numpy(dtype=float), nan=0.0)))
        parts.append(inside_zones(table, run["intrazonal_share"]))
    if not parts:
        return pd.DataFrame(columns=["origin", "destination", "class_id", "mode", "cost", "logsum", "time_min", "length_m"])
    return pd.concat(parts, ignore_index=True)


#: What the warning `classes_without_cost` says.
WITHOUT_COST = "class(es) without trips whose cost cannot be made (a coefficient or its barred links name a column the links lack): left out of the skims of every pair"


def pair_logsums(network, classes, class_id, mode, time_min, origins, destinations, run, transit=None):
    """Each pair's logsum by `mode` for one class, over the routes of the search (road: `loads.route_sets` at the
    times `time_min`, with no assignment's routes; transit: `transit_routes.route_sets`), by `loads.logsums`: for a
    pair whose skims do not hold the mode. Infinite for a pair without a route or a zone to itself."""
    if mode == "transit":
        zone_node = mode_graph(network, "walk").zone_node
        logsum = np.full(len(origins), np.inf)
        between = [i for i, (o, d) in enumerate(zip(origins, destinations)) if o != d]
        if between and transit is not None:
            _, routes, route_cost = transit_routes.route_sets(
                network, transit, classes, class_id, [zone_node[origins[i]] for i in between], [zone_node[destinations[i]] for i in between], run
            )
            logsum[between] = logsums(classes, class_id, mode, routes, route_cost, run)
        return logsum
    routes, route_cost = route_sets(network, classes, class_id, mode, time_min, origins, destinations, run)
    return logsums(classes, class_id, mode, routes, route_cost, run)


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
    """The `skims` of an assignment of the road mode `mode` that ended at the times `time_min` (`road_skims`): the
    pairs with demand of each class (`rows`), or with `skim_pairs = "all"` every pair of zones for every class whose
    cost can be made (`costed_classes`, its warnings counted in `counts`)."""
    if run["skim_pairs"] == "all":
        pairs = every_pair(mode_graph(network, mode).zone_node)
        by_class = {class_id: pairs for class_id in costed_classes(network, classes, mode, set(rows["class_id"]), {} if counts is None else counts)}
    else:
        by_class = {class_id: rows[rows["class_id"] == class_id][["origin", "destination"]].drop_duplicates() for class_id in classes.ids}
    return road_skims(network, classes, mode, time_min, by_class, run, loads)


def skim(network, classes=None, mode="car", link_times=None, transit=None, threads=0, **settings):
    """The skims of `mode` for every pair of zones (a zone to itself among them) and class (`road_skims`): `cost`,
    the cost of the pair's least-cost path (the cheapest route of its set; the ASC is no cost), `logsum` over the
    pair's routes, and `time_min`, `length_m` and the class's other cost attributes summed along that path.

    The times are the free-flow times, or `link_times` (a Series of minutes by `link_id`, such as a run's congested
    car times) where given. A pair's routes are those of the search of `route_set = "fixed"` at those times: its
    `max_routes` routes, which differ by `link_penalty` and `path_size_penalty`, at `nest_scale` and the class's
    `<mode>_ln_path_size` (walking: its shortest path alone). A zone to itself: each value is `intrazonal_share`
    times that of the zone nearest by cost. A pair without a route has an infinite cost and missing sums. Zones
    without a node are left out, and classes whose cost cannot be made (`costed_classes`). `threads`: 0 for one per
    core. The settings are those of `omn.assign`, at its defaults.

    Transit (`mode="transit"`, with its lines `transit`): `cost` and the parts of a journey along the pair's cheapest
    transit route, `logsum` over its `max_routes` cheapest transit routes, and the optimal strategy's expected cost
    and parts (`transit.transit_skims`); the settings are those of `omn.assign_transit`.
    """
    from openmobinet.assign import settings_of  # here: the assignment imports this module

    classes = Classes() if classes is None else classes
    if mode == "transit":
        from openmobinet.transit import settings_of as transit_settings, transit_skims  # here: transit imports this module

        if transit is None:
            raise ValueError("skim: transit needs its lines, `transit`")
        pairs = every_pair(mode_graph(network, "walk").zone_node)
        return transit_skims(network, transit, classes, {class_id: pairs for class_id in classes.ids}, transit_settings({**settings, "threads": threads}))
    run = settings_of(mode, {**settings, "threads": threads})
    pairs = every_pair(mode_graph(network, mode).zone_node)
    by_class = {class_id: pairs for class_id in costed_classes(network, classes, mode, set(), {})}
    return road_skims(network, classes, mode, mode_times(network, mode, link_times), by_class, run)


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
