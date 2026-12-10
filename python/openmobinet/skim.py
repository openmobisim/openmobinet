"""Zone-to-zone costs (skims): for each pair of zones, class and mode, the cost of the least-cost path and the
time, the length and the other attributes summed along it, and the logsum over the pair's routes. Also the shortest
route of one pair.

Every skim of every mode is made by one assembler (`skims_of`) from the mode's route source (`loads.RouteSource`), for
the pairs of `skim_pairs`.
"""

import numpy as np
import pandas as pd

from openmobinet import costs, tables
from openmobinet.classes import Classes
from openmobinet.graph import mode_graph
from openmobinet.loads import RouteSource, demand_pairs

#: The columns that name a skim's pair, class and mode.
KEYS = ("origin", "destination", "class_id", "mode")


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


def transit_method(record):
    """How the result of the record `record` assigned transit (`omn.assign_transit`, or `omn.run` with its settings
    of transit): `strategies`, `logit`, or None (a result of another model)."""
    record = record or {}
    settings = record.get("settings") or {}
    of_transit = settings if record.get("model") == "assign_transit" else settings.get("transit")
    method = of_transit.get("routes") if isinstance(of_transit, dict) else None
    return method if method in ("strategies", "logit") else None


def shown_minutes(skims, method):
    """Each skim row's minutes as the map and the choice tree show them: transit's, when it was assigned by optimal
    strategies (`method`, as `transit_method` gives it), the optimal strategy's expected minutes
    (`strategy_time_min`), the minutes its trips spend; every other mode's, and transit's under the logit,
    `time_min`, along its cheapest route."""
    minutes = skims["time_min"].to_numpy(dtype=float).copy()
    if method == "strategies" and "strategy_time_min" in skims.columns:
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


def skims_of(source, pairs_by_class, extra=None, extra_columns=()):
    """The skims of the pairs of each class (`pairs_by_class`: per class id a table of `origin` and `destination`)
    by the mode of the route source `source` (`loads.RouteSource`), all from each pair's route set (`sets`): `cost`,
    the cost of the pair's cheapest route (`RouteSet.cheapest`: the least-cost path found so far), `logsum` over its
    routes (or the one the source knows already, `RouteSource.logsums`), and the values summed along the cheapest
    route (`RouteSource.values`: `time_min`, `length_m` and the class's other cost attributes; transit's minutes and
    the parts of a journey); then the columns `extra` gives,
    a function of a class and its pairs' origins and destinations (transit's optimal strategy,
    `transit.strategy_columns`), named `extra_columns`. Without the ASC. A pair without a route has an infinite cost
    and logsum and missing values; a zone to itself: `inside_zones` at `intrazonal_share`."""
    parts = []
    for class_id, one in source.sets(pairs_by_class).items():
        cheapest = one.routes.cheapest(one.cost)
        reached = cheapest >= 0

        def along(per_route, reached=reached, cheapest=cheapest):
            out = np.full(len(reached), np.nan)
            out[reached] = np.asarray(per_route, dtype=float)[cheapest[reached]]
            return out

        origin, destination = one.pairs["origin"].to_numpy(dtype=object), one.pairs["destination"].to_numpy(dtype=object)
        table = pd.DataFrame({"origin": origin, "destination": destination, "class_id": class_id, "mode": source.mode})
        table["cost"] = np.where(reached, along(one.cost), np.inf)
        table["logsum"] = one.logsum
        for name, values in source.values(class_id, one).items():
            table[name] = along(values)
        for name, values in ({} if extra is None else extra(class_id, origin, destination)).items():
            table[name] = values
        parts.append(inside_zones(table, source.run["intrazonal_share"]))
    if not parts:
        return pd.DataFrame(columns=[*KEYS, "cost", "logsum", *source.value_names, *extra_columns])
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


def skim_pairs(network, classes, mode, rows, which, counts=None):
    """The pairs of each class a skim of `mode` holds: with `which = "demand"` those of the demand rows `rows`
    (`loads.demand_pairs`); with `"all"` every pair of zones (`every_pair`) for every class whose cost of the mode
    can be made (`costed_classes`; its warnings counted in `counts`; `rows` None: no class has trips)."""
    if which == "all":
        pairs = every_pair(mode_graph(network, "walk" if mode == "transit" else mode).zone_node)
        with_trips = set() if rows is None else set(rows["class_id"])
        return {class_id: pairs for class_id in costed_classes(network, classes, mode, with_trips, {} if counts is None else counts)}
    return demand_pairs(rows, classes.ids)


def of_assignment(network, classes, mode, rows, run, loads, counts=None, logsums=None):
    """The `skims` of an assignment of the road mode `mode` (`skims_of`), from its `loads` (`RouteSource.of_loads`: its
    final costs and settings `run`; with the `logsums` known already): the pairs of `skim_pairs`, those with demand
    (`rows`) or every pair of zones for every class whose cost can be made (its warnings counted in `counts`)."""
    return skims_of(RouteSource.of_loads(network, classes, loads, logsums), skim_pairs(network, classes, mode, rows, run["skim_pairs"], counts))


def skim(network, classes=None, mode="car", link_times=None, transit=None, threads=0, **settings):
    """The skims of `mode` for every pair of zones (a zone to itself among them) and class (`skims_of`): `cost`,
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
        run = transit_settings({**settings, "threads": threads})
        return transit_skims(network, transit, classes, skim_pairs(network, classes, mode, None, "all"), run)
    run = settings_of(mode, {**settings, "threads": threads})
    source = RouteSource(network, classes, mode, run, time_min=mode_times(network, mode, link_times))
    return skims_of(source, skim_pairs(network, classes, mode, None, "all"))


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
