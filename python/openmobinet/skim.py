"""Zone-to-zone costs (skims): for each pair of zones, class and mode, the cost of the least-cost path and the
time, the length and the other attributes summed along it, and the logsum over the pair's routes for a mode whose
routes are chosen by a logit (`loads.by_logit`; a mode by shortest routes has none). Also the shortest route of one
pair.

Every skim of every mode is made by one assembler (`skims_of`) from the mode's route source (`loads.RouteSource`), for
the pairs of `skim_pairs`. A zone to itself takes the values of its nearest zone (`inside_zones`), and the choice of
mode of a run prices the trips inside one zone by it when they are chosen (`inside_costs`).
"""

import numpy as np
import pandas as pd

from openmobinet import costs, route_sets, tables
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


def every_pair(zones, origins=None):
    """Every pair of the zones `zones`, each zone to itself among them, origin by origin: `origin`, `destination`; or
    of the zones `origins` to every zone of `zones`."""
    zones = np.asarray(list(zones), dtype=object)
    origins = zones if origins is None else np.asarray(list(origins), dtype=object)
    return pd.DataFrame({"origin": np.repeat(origins, len(zones)), "destination": np.tile(zones, len(origins))})


def inside_zones(table, factor):
    """One class's skims of one mode with the rows of a zone to itself filled: each value (`cost` and every column
    after it) is `factor` times that of the zone nearest by `cost` (the least finite cost from it to another zone of
    the table), and its `logsum` is its `cost` (one notional route). A zone that reaches no other zone has an
    infinite cost and missing values."""
    inside = (table["origin"] == table["destination"]).to_numpy()
    if not inside.any():
        return table
    values = list(table.columns[table.columns.get_loc("cost") :])
    reached = table[~inside & np.isfinite(table["cost"].to_numpy(dtype=float))]
    nearest = reached.loc[reached.groupby("origin", sort=False)["cost"].idxmin()].set_index("origin")[values]
    filled = factor * nearest.reindex(table["origin"][inside]).to_numpy(dtype=float)
    filled[:, 0] = np.where(np.isnan(filled[:, 0]), np.inf, filled[:, 0])
    table.loc[inside, values] = filled
    table.loc[inside, "logsum"] = table.loc[inside, "cost"]
    return table


def skims_of(source, pairs_by_class, extra=None, extra_columns=()):
    """The skims of the pairs of each class (`pairs_by_class`: per class id a table of `origin` and `destination`)
    by the mode of the route source `source` (`loads.RouteSource`), all from each pair's route set (`sets`): `cost`,
    the cost of the pair's cheapest route (`RouteSet.cheapest`: the least-cost path found so far), `logsum` over its
    routes (or the one the source knows already, `RouteSource.logsums`; missing for a mode by shortest routes, which
    has none), and the values summed along the cheapest
    route (`RouteSource.values`: `time_min`, `length_m` and the class's other cost attributes; transit's minutes and
    the parts of a journey); then the columns `extra` gives,
    a function of a class and its pairs' origins and destinations (transit's optimal strategy,
    `transit.strategy_columns`), named `extra_columns`. Without the ASC. A pair without a route has an infinite cost
    and logsum (a mode by shortest routes: no logsum) and missing values; a zone to itself: `inside_zones` at
    `intrazonal_factor`. A pair whose `kept` is
    false (`skim_pairs`) is skimmed only for a zone to itself to find its nearest zone, and left out."""
    parts = []
    for class_id, one in source.sets(pairs_by_class).items():
        cheapest = one.cheapest
        reached = cheapest >= 0

        def along(per_route, reached=reached, cheapest=cheapest):
            out = np.full(len(reached), np.nan)
            out[reached] = np.asarray(per_route, dtype=float)[cheapest[reached]]
            return out

        origin, destination = one.pairs["origin"].to_numpy(dtype=object), one.pairs["destination"].to_numpy(dtype=object)
        table = pd.DataFrame({"origin": origin, "destination": destination, "class_id": class_id, "mode": source.mode})
        table["cost"] = one.least
        table["logsum"] = one.logsum
        for name, values in source.values(class_id, one).items():
            table[name] = along(values)
        for name, values in ({} if extra is None else extra(class_id, origin, destination)).items():
            table[name] = values
        table = inside_zones(table, source.run["intrazonal_factor"])
        if not source.by_logit:  # a mode by shortest routes has no logsum, a zone to itself none either
            table["logsum"] = np.nan
        parts.append(table[one.pairs["kept"].to_numpy(dtype=bool)] if "kept" in one.pairs.columns else table)
    if not parts:
        return pd.DataFrame(columns=[*KEYS, "cost", "logsum", *source.value_names, *extra_columns])
    return pd.concat(parts, ignore_index=True)


#: The settings `skim` reads for a road mode, and for transit; it reads no other setting of an assignment.
ROAD_SETTINGS = ("nest_scale", "route_set_size", "max_routes", "route_cost_tolerance", "link_penalty", "path_size_penalty", "intrazonal_factor", *route_sets.DEFAULTS)
TRANSIT_SETTINGS = ("wait_factor", "tie_tolerance", "route_set_size", "max_routes", "nest_scale", "intrazonal_factor")
#: Walkers take their shortest path alone: of the road mode's settings their skims read `intrazonal_factor` only, and
#: `routes` (asked as the logit, it is warned of as `walking_by_logit` and replaced).
WALK_SETTINGS = ("routes", "intrazonal_factor")
#: What the warning `settings_ignored` of `skim` says.
IGNORED = "setting(s) that omn.skim does not read, ignored (its skims of every pair come from no assignment: the routes of a fixed route set's search at the times given, a walker's shortest path alone, for transit both its cheapest routes and its optimal strategy)"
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


def skim_pairs(network, classes, mode, rows, which, counts=None, inside=None):
    """The pairs of each class a skim of `mode` holds: with `which = "demand"` those of the demand rows `rows`
    (`loads.demand_pairs`); with `"demand_and_inside"` also each zone to itself that has trips (the demand rows
    `inside`, each from a zone to itself), skimmed with the zone to every zone so that it finds its nearest zone as
    among every pair (those pairs `kept` false, left out of the skims); with `"all"` every pair of zones
    (`every_pair`) for every class whose cost of the mode can be made (`costed_classes`; its warnings counted in
    `counts`; `rows` None: no class has trips)."""
    zone_node = mode_graph(network, "walk" if mode == "transit" else mode).zone_node
    if which == "all":
        pairs = every_pair(zone_node)
        with_trips = set() if rows is None else set(rows["class_id"])
        return {class_id: pairs for class_id in costed_classes(network, classes, mode, with_trips, {} if counts is None else counts)}
    pairs = demand_pairs(rows, classes.ids)
    if which != "demand_and_inside" or inside is None or len(inside) == 0:
        return pairs
    inside = inside[inside["origin"].isin(list(zone_node))]
    for class_id in classes.ids:
        zones = pd.unique(inside.loc[(inside["class_id"] == class_id).to_numpy(), "origin"])
        if len(zones) == 0:
            continue
        helpers = every_pair(zone_node, zones)
        helpers["kept"] = (helpers["origin"] == helpers["destination"]).to_numpy()
        joined = helpers if class_id not in pairs else pd.concat([pairs[class_id].assign(kept=True), helpers], ignore_index=True)
        pairs[class_id] = joined.drop_duplicates(["origin", "destination"]).reset_index(drop=True)
    return {class_id: pairs[class_id] for class_id in classes.ids if class_id in pairs}


def inside_costs(source, rows):
    """Each row's cost of a zone to itself (the demand rows `rows`, each from a zone to itself) by the mode of the
    route source `source`, as its skims give it: the zone to every zone skimmed (`skims_of`), the zone to itself
    takes `intrazonal_factor` times the cost of the zone nearest by the mode's cost (`inside_zones`; infinite when it
    reaches no other zone). It is also its logsum (one notional route) for a mode that has one. Without the ASC."""
    zone_node = mode_graph(source.network, "walk" if source.mode == "transit" else source.mode).zone_node
    of_class = {class_id: (rows["class_id"] == class_id).to_numpy() for class_id in pd.unique(rows["class_id"])}
    table = skims_of(source, {class_id: every_pair(zone_node, pd.unique(rows.loc[mine, "origin"])) for class_id, mine in of_class.items()})
    own = table[(table["origin"] == table["destination"]).to_numpy()].set_index(["origin", "class_id"])["cost"]
    return own.reindex(pd.MultiIndex.from_arrays([rows["origin"].to_numpy(), rows["class_id"].to_numpy()])).to_numpy(dtype=float)


def of_assignment(network, classes, mode, rows, run, loads, counts=None, logsums=None, inside=None):
    """The `skims` of an assignment of the road mode `mode` (`skims_of`), from its `loads` (`RouteSource.of_loads`: its
    final costs and settings `run`; with the `logsums` known already): the pairs of `skim_pairs`, those with demand
    (`rows`; with `"demand_and_inside"` also each zone to itself of the rows `inside`) or every pair of zones for every
    class whose cost can be made (its warnings counted in `counts`)."""
    pairs = skim_pairs(network, classes, mode, rows, run["skim_pairs"], counts, inside)
    return skims_of(RouteSource.of_loads(network, classes, loads, logsums), pairs)


def skim(network, classes=None, mode="car", link_times=None, transit=None, threads=0, **settings):
    """The skims of `mode` for every pair of zones (a zone to itself among them) and class (`skims_of`): `cost`,
    the cost of the pair's least-cost path (the cheapest route of its set; the ASC is no cost), `logsum` over the
    pair's routes, and `time_min`, `length_m` and the class's other cost attributes summed along that path.

    The times are the free-flow times, or `link_times` (a Series of minutes by `link_id`, such as a run's congested
    car times) where given. A pair's routes are those of the search of `route_set = "fixed"` at those times: its
    `route_set_size` routes, which differ by `link_penalty` and `path_size_penalty`, of which the `max_routes` of
    lowest cost (`loads.picked`, at `route_cost_tolerance`), at `nest_scale` and the class's `<mode>_ln_path_size`
    (walking: its shortest path alone, and no logsum: a walker takes the cheapest route). A zone to itself: each value is `intrazonal_factor` times that of the zone
    nearest by cost. A pair without a route has an infinite cost and missing sums. Zones without a node are left out,
    and classes whose cost cannot be made (`costed_classes`). `threads`: 0 for one per core. The settings are those
    of `omn.assign` that these read (`ROAD_SETTINGS`; walking, `WALK_SETTINGS`: its one route sets no route set and
    no logit), at its defaults; any other setting of an assignment is warned of once and ignored
    (`settings_ignored`): the skims of every pair come from no assignment.

    Transit (`mode="transit"`, with its lines `transit`): `cost` and the parts of a journey along the pair's cheapest
    transit route, `logsum` over the `max_routes` cheapest of its `route_set_size` cheapest transit routes, and the
    optimal strategy's expected cost and parts (`transit.transit_skims`); the settings are those of
    `omn.assign_transit` that these read (`TRANSIT_SETTINGS`), the others warned of and ignored.
    """
    from openmobinet.assign import settings_of  # here: the assignment imports this module

    classes = Classes() if classes is None else classes
    counts = {}
    if mode == "transit":
        from openmobinet.transit import settings_of as transit_settings, transit_skims  # here: transit imports this module

        if transit is None:
            raise ValueError("skim: transit needs its lines, `transit`")
        run = transit_settings({**settings, "threads": threads})
        tables.warn(counts, "settings_ignored", sorted(set(settings) - set(TRANSIT_SETTINGS)), IGNORED)
        return transit_skims(network, transit, classes, skim_pairs(network, classes, mode, None, "all"), run)
    run = settings_of(mode, {**settings, "threads": threads}, counts)
    if mode != "walk":  # cars and bikes by the logit over the routes of the search, whatever `routes` (not read) says
        run["routes"] = "logit"
    read = WALK_SETTINGS if mode == "walk" else ROAD_SETTINGS
    tables.warn(counts, "settings_ignored", sorted(set(settings) - set(read)), IGNORED)
    route_sets.check_columns(network, mode, run, counts)
    if mode == "car":
        tables.warn(counts, "tolls_not_priced", [f"class '{c}'" for c in costs.unpriced_tolls(network, classes, classes.ids)], costs.TOLLS_NOT_PRICED)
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
