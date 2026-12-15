"""Route sets made by a recipe, and the statistics of a route set.

A pair's route set is made in three steps, each chosen by settings (the recipe):

    candidates = the pair's cheapest route, and the routes of every generator named in `route_generators`
    taken      = the candidates in order (the cheapest first, then by `route_selection`), each one taken unless a
                 filter drops it, until `route_set_size` are taken
    the set    = the routes taken, cheapest first

A search is one call for the pairs of one class at one set of link costs: a fixed set, the routes a set that grows
starts from or gains at an iteration, the skims of pairs without demand, `omn.routes` (`searches`). The filters
compare the candidates of one search with each other, not with routes a pair holds from an earlier search.

The generators (each gives routes for every pair at once, at the link costs of the search):

    penalty      the search of `logit.searched_routes`: the cheapest route, then each next the cheapest at link costs
                 raised by the routes already found (`link_penalty`, `path_size_penalty`)
    cheapest     the cheapest loopless routes (Yen 1971)
    draws        Monte Carlo: per draw every link's cost is multiplied by a random factor and each pair takes its
                 cheapest route at the drawn costs, one tree per origin (`draw_routes`)
    labels       per label the cheapest route by one link column alone, such as the length (`label_routes`)
    elimination  the cheapest route when one link of the pair's cheapest route is closed (`elimination_routes`)

The filters (`taken_routes`): a bound on the detour by cost and by length against the pair's cheapest route, a bound
on the length a route has in common with a route already taken, and routes that differ only by parallel links. With
every setting that a search reads at its default the recipe is the penalty search alone, and
`logit.searched_routes` makes the sets without this module.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from openmobinet import costs, logit, tables
from openmobinet.graph import mode_graph

#: The settings of the recipe and their defaults: the penalty search alone, no filter.
DEFAULTS = {
    "route_generators": ["penalty"],
    "route_candidates": 0,
    "route_labels": ["length_m"],
    "route_draws": 20,
    "draw_spread": 0.2,
    "draw_congestion": 0.0,
    "draw_congestion_column": None,
    "route_seed": 1,
    "route_eliminations": 5,
    "max_detour_cost": np.inf,
    "max_detour_length": np.inf,
    "max_overlap": 1.0,
    "parallel_routes": "kept",
    "route_selection": "cheapest",
}
#: The words a setting of the recipe may take.
CHOICES = {"parallel_routes": ("kept", "dropped"), "route_selection": ("cheapest", "frequent")}
#: The settings each generator reads beside `route_generators`.
READ_BY = {
    "penalty": ("route_candidates",),
    "cheapest": ("route_candidates",),
    "draws": ("route_draws", "draw_spread", "draw_congestion", "draw_congestion_column", "route_seed"),
    "labels": ("route_labels",),
    "elimination": ("route_eliminations",),
}
#: The filters and the order of taking: read whatever the generators.
FILTERS = ("max_detour_cost", "max_detour_length", "max_overlap", "parallel_routes", "route_selection")


def checked(run):
    """The settings `run` (a dict) with those of the recipe checked and put in one form; a setting that cannot be
    used is refused."""
    for name in ("route_generators", "route_labels"):
        words = [run[name]] if isinstance(run[name], str) else run[name]
        if not isinstance(words, (list, tuple)) or len(words) == 0 or not all(isinstance(word, str) for word in words) or len(set(words)) < len(words):
            raise ValueError(f"settings: {name} is {run[name]!r}; it is a list of names, each once")
        run[name] = list(words)
    unknown = [word for word in run["route_generators"] if word not in READ_BY]
    if unknown:
        raise ValueError(f"settings: route_generators names '{unknown[0]}'; the generators are {', '.join(READ_BY)}")
    for name, least in (("route_candidates", 0), ("route_draws", 1), ("route_seed", 0), ("route_eliminations", 1)):
        whole = isinstance(run[name], (int, np.integer, float)) and float(run[name]).is_integer()
        if isinstance(run[name], bool) or not whole or run[name] < least:
            raise ValueError(f"settings: {name} is {run[name]!r}; it is a whole number, {least} or more")
        run[name] = int(run[name])
    for name, most in (("draw_spread", None), ("draw_congestion", None), ("max_detour_cost", np.inf), ("max_detour_length", np.inf), ("max_overlap", 1.0)):
        number = isinstance(run[name], (int, float, np.integer, np.floating)) and not isinstance(run[name], (bool, np.bool_))
        if not number or not run[name] >= 0 or (most is None and not np.isfinite(run[name])) or (most is not None and run[name] > most):
            limit = "zero or more" if most in (None, np.inf) else f"from 0 to {most:g}"
            raise ValueError(f"settings: {name} is {run[name]!r}; it is a number, {limit}")
        run[name] = float(run[name])
    for name, words in CHOICES.items():
        if run[name] not in words:
            raise ValueError(f"settings: {name} is {run[name]!r}; it is one of {', '.join(words)}")
    if run["draw_congestion_column"] is not None and not isinstance(run["draw_congestion_column"], str):
        raise ValueError(f"settings: draw_congestion_column is {run['draw_congestion_column']!r}; it is the name of a link column")
    return run


def read_names(recipe):
    """The names of the settings a search by `recipe` reads: the generators, the settings of each generator named,
    and the filters. A setting of a generator that is not named is read by nothing."""
    of_generators = [name for generator in READ_BY for name in READ_BY[generator] if generator in recipe["route_generators"]]
    return ["route_generators", *dict.fromkeys(of_generators), *FILTERS]


def recipe_of(run):
    """The recipe in the settings `run` (those it lacks at their defaults), or None when every setting a search
    would read (`read_names`) is at its default: the sets are then those of `logit.searched_routes` alone."""
    recipe = {name: run.get(name, default) for name, default in DEFAULTS.items()}
    return None if all(recipe[name] == DEFAULTS[name] for name in read_names(recipe)) else recipe


def searches(run):
    """Whether an assignment with the settings `run` searches route sets of more than one route, which is where a
    recipe is read: a fixed set (logit routes on sets made once); the routes a set that grows starts from
    (`seed_routes` above 1) or gains at a search (`search_routes` above 1); the skims of pairs without demand
    (`skim_pairs` other than "demand"). An assignment to shortest routes with the skims of its demand, a set that
    grows by each pair's cheapest route alone (the link-based SUE with `seed_routes` 0 and `search_routes` 1), and a
    walker's one route search none."""
    by_logit = run["routes"] == "logit"
    fixed = by_logit and run["route_set"] == "fixed" and run["route_set_size"] > 1
    grown = by_logit and run["route_set"] == "grown" and (run["seed_routes"] > 1 or run["search_routes"] > 1)
    return fixed or grown or (run["skim_pairs"] != "demand" and run["route_set_size"] > 1)


def settings_read(run):
    """The names of the recipe's settings that an assignment with the settings `run` reads, for its record: none
    when it searches no route set (`searches`) or the recipe is the penalty search alone (`recipe_of`); else those of
    `read_names`."""
    recipe = recipe_of(run)
    if recipe is None or not searches(run):
        return []
    return [name for name in read_names(recipe) if recipe[name] is not None]


def check_columns(network, mode, run, counts, searched=True):
    """The link columns the recipe in `run` names, checked against the links of `network`: a column that
    `route_labels` or `draw_congestion_column` names and that is no numeric column of the links is refused, whether
    the setting is read or not (a name misspelt is found at once). When the labels are searched for `mode`
    (`searched`, the generator `labels` named), each label whose column lacks a value on a link of the mode is
    left out for that mode: warned of once and counted in `counts` as `labels_left_out`."""
    links = network._links
    named = [("route_labels", label) for label in run["route_labels"] if label != "time"]
    named += [("draw_congestion_column", run["draw_congestion_column"])] if run["draw_congestion_column"] is not None else []
    for setting, name in named:
        if name not in links.columns or not pd.api.types.is_numeric_dtype(links[name]) or pd.api.types.is_bool_dtype(links[name]):
            raise ValueError(f"settings: {setting} names '{name}', which is not a numeric column of the links")
    if searched and "labels" in run["route_generators"] and run["route_set_size"] > 1:
        rows = mode_graph(network, mode).link_rows
        left_out = [f"'{label}' for {mode}" for label in run["route_labels"] if label != "time" and links[label].isna().to_numpy()[rows].any()]
        tables.warn(counts, "labels_left_out", left_out, "label(s) of route_labels whose column lacks a value on a link of the mode, left out for that mode")


def generated(network, graph, arc_cost, origins, destinations, k, threads=0, store=None, penalty=(0.0, 0.0), recipe=None):
    """At most `k` routes of each pair of nodes by the `recipe` (the module's text) at the link costs `arc_cost`, per
    pair a list of routes, cheapest first, each the array of its links' places in `graph.link_rows`. Kept as
    `logit.searched_routes` keeps its routes: with the network, or in `store`."""
    recipe = checked({**DEFAULTS, **(recipe or {})})
    arc_cost = np.where(np.isnan(arc_cost), np.inf, np.asarray(arc_cost, dtype=float))
    if (arc_cost < 0).any():
        link = graph.link_ids[np.flatnonzero(arc_cost < 0)[0]]
        raise ValueError(f"costs: the {graph.mode} cost of link '{link}' is negative; a cost is zero or more")
    held = network.__dict__.setdefault("_route_sets", {}) if store is None else store
    key = ("recipe", graph.mode, int(k), *(float(value) for value in penalty), repr([(name, recipe[name]) for name in read_names(recipe)]), arc_cost.tobytes())
    kept = held.setdefault(key, {})
    pairs = list(zip((int(o) for o in origins), (int(d) for d in destinations)))
    missing = sorted({pair for pair in pairs if pair not in kept})
    if missing:
        search = search_of(network, graph, arc_cost, [o for o, _ in missing], [d for _, d in missing], k, threads, store, penalty, recipe)
        found = {name: GENERATORS[name](search) for name in recipe["route_generators"]}
        # Each pair's cheapest route, its first candidate: the first route of the penalty search or of the cheapest
        # routes when one of them is named (the route a set of that search alone starts with, also among routes of
        # equal cost), else the route of the tree.
        first = next((found[name] for name in recipe["route_generators"] if name in ("penalty", "cheapest")), None)
        candidates = cheapest_route(search) if first is None else [list(routes[:1]) for routes in first]
        for name in recipe["route_generators"]:
            for of_pair, more in zip(candidates, found[name]):
                of_pair.extend(more)
        for pair, of_pair in zip(missing, candidates):
            kept[pair] = taken_routes(of_pair, search)
    return [kept[pair] for pair in pairs]


def search_of(network, graph, arc_cost, origins, destinations, k, threads, store, penalty, recipe):
    """What the generators and the filters of one search read: the network and the mode's graph, the link costs
    `cost`, the pairs (`origins`, `destinations`, node numbers), the size `k` of a set, the recipe, and per link of
    the mode its `length` and its `downstream` node as a number (two routes of a pair with the same ones pass the
    same nodes)."""
    links = network._links.iloc[graph.link_rows]
    return SimpleNamespace(
        network=network, graph=graph, cost=np.asarray(arc_cost, dtype=float), k=int(k), threads=threads, store=store, penalty=penalty, recipe=recipe,
        origins=np.asarray(origins, dtype=int), destinations=np.asarray(destinations, dtype=int),
        length=np.nan_to_num(links["length_m"].to_numpy(dtype=float)), downstream=pd.factorize(links["downstream"])[0],
    )  # fmt: skip


def routes_of(lengths, arcs):
    """The routes `graph.paths_arcs` gives (each route's number of links, and all the links end to end) as one list
    per pair: its route, or nothing when it has none."""
    return [[route] if len(route) > 0 else [] for route in np.split(arcs, np.cumsum(lengths)[:-1])]


def cheapest_route(search):
    """Each pair's cheapest route at the costs of the search (one tree per origin): the first candidate of every
    pair when neither the penalty search nor the cheapest routes are named, so that a set always holds it."""
    return routes_of(*search.graph.paths_arcs(search.cost, search.origins, search.destinations, search.threads))


def penalty_routes(search, penalty=None):
    """The penalty search (`logit.searched_routes`): `route_candidates` routes of each pair (0: `route_set_size`)."""
    count = search.recipe["route_candidates"] or search.k
    penalty = search.penalty if penalty is None else penalty
    return logit.searched_routes(search.network, search.graph, search.cost, search.origins, search.destinations, count, search.threads, search.store, penalty)


def cheapest_routes(search):
    """The `route_candidates` cheapest loopless routes of each pair (0: `route_set_size`): the penalty search without
    a penalty."""
    return penalty_routes(search, (0.0, 0.0))


def draw_routes(search):
    """Monte Carlo generation: `route_draws` draws of the link costs, and each pair's cheapest route at each draw.

    In draw d the cost of link a is c_a * exp(s_a * z), z a standard normal number drawn for the link and the draw:
    a factor whose median is 1, half of the draws within exp(-0.67 s_a) and exp(0.67 s_a). The spread is
    s_a = `draw_spread` * (1 + `draw_congestion` * w_a), with w_a the link's value in the column
    `draw_congestion_column` (0 where it has none): a link prone to congestion is drawn wider, so that routes around
    it are found. One tree per origin per draw serves all its pairs. The numbers of draw d come from `route_seed`
    and d alone, so the routes are the same on every run and at any number of threads."""
    recipe, cost = search.recipe, search.cost
    spread = np.full(len(cost), recipe["draw_spread"])
    if recipe["draw_congestion_column"] is not None and recipe["draw_congestion"] > 0:
        prone = np.nan_to_num(link_column(search, recipe["draw_congestion_column"], "draw_congestion_column"))
        spread = spread * (1.0 + recipe["draw_congestion"] * prone)
    found = [[] for _ in search.origins]
    for draw in range(recipe["route_draws"]):
        z = np.random.default_rng([recipe["route_seed"], draw]).standard_normal(len(cost))
        drawn = cost * np.exp(spread * z)
        for of_pair, route in zip(found, routes_of(*search.graph.paths_arcs(drawn, search.origins, search.destinations, search.threads))):
            of_pair.extend(route)
    return found


def label_routes(search):
    """Labelling (Ben-Akiva et al. 1984): for each label of `route_labels` each pair's cheapest route by that link
    column alone, on the links the class may use: `length_m` its shortest route, `time` its quickest at the mode's
    free-flow times, another column (the times of an earlier run, a toll, a measure of stress) the route of the least
    sum of it. A label whose column lacks a value on a link of the mode is left out for that mode (`check_columns`
    warns of it once, before the search)."""
    found = [[] for _ in search.origins]
    for label in search.recipe["route_labels"]:
        values = link_column(search, label, "route_labels")
        if np.isnan(values).any():
            continue
        by_label = np.where(np.isfinite(search.cost), values, np.inf)
        for of_pair, route in zip(found, routes_of(*search.graph.paths_arcs(by_label, search.origins, search.destinations, search.threads))):
            of_pair.extend(route)
    return found


def link_column(search, name, setting):
    """The values of the link column `name` on the links of the mode (`time`: the mode's free-flow minutes), each
    zero or more or missing."""
    links = search.network._links
    if name == "time":
        return costs.free_flow_min(search.network, search.graph.mode)[search.graph.link_rows]
    if name not in links.columns or not pd.api.types.is_numeric_dtype(links[name]) or pd.api.types.is_bool_dtype(links[name]):
        raise ValueError(f"settings: {setting} names '{name}', which is not a numeric column of the links")
    values = links[name].to_numpy(dtype=float)[search.graph.link_rows]
    if (values < 0).any():
        raise ValueError(f"settings: {setting} names '{name}', which is negative on link '{search.graph.link_ids[np.flatnonzero(values < 0)[0]]}'; its values are zero or more")
    return values


def elimination_routes(search):
    """Link elimination (Azevedo et al. 1993): each pair's cheapest route when one link of its cheapest route is
    closed, for `route_eliminations` links spread evenly along that route by cost (the links in which the route's
    cost passes 1/2n, 3/2n, ... of its whole, n the number asked; fewer when the route has fewer links). The pairs
    of one origin that close the same link share one tree; the others need a tree each, so this generator is the
    slow one."""
    n, cost = search.recipe["route_eliminations"], search.cost
    lengths, arcs = search.graph.paths_arcs(cost, search.origins, search.destinations, search.threads)
    closing = {}  # (origin, link closed) -> the pairs that close it
    for pair, route in enumerate(np.split(arcs, np.cumsum(lengths)[:-1])):
        if len(route) > 0:
            along = np.cumsum(cost[route])
            places = np.minimum(np.searchsorted(along, (np.arange(n) + 0.5) / n * along[-1]), len(route) - 1)
            for link in route[np.unique(places)]:
                closing.setdefault((int(search.origins[pair]), int(link)), []).append(pair)
    found = [[] for _ in search.origins]
    for (_, link), pairs in closing.items():
        without = cost.copy()
        without[link] = np.inf
        routes = routes_of(*search.graph.paths_arcs(without, search.origins[pairs], search.destinations[pairs], search.threads))
        for pair, route in zip(pairs, routes):
            found[pair].extend(route)
    return found


GENERATORS = {"penalty": penalty_routes, "cheapest": cheapest_routes, "draws": draw_routes, "labels": label_routes, "elimination": elimination_routes}


def shared_length(routes, length):
    """The length every route has in common with every other, as a matrix: row i, column j holds the summed length
    of the links that routes i and j both take (on the diagonal a route's own length). `routes` are arrays of link
    numbers, `length` the length of every link by its number."""
    links, place = np.unique(np.concatenate(routes), return_inverse=True)
    on = np.zeros((len(routes), len(links)))
    on[np.repeat(np.arange(len(routes)), [len(route) for route in routes]), place] = 1.0
    return (on * length[links]) @ on.T


def taken_routes(candidates, search):
    """The routes of one pair's set, from its `candidates` (its cheapest route first; a route found several times is
    one candidate, found that many times).

    The pair's cheapest route is always taken. The others are tried in order of cost, or under `route_selection`
    "frequent" in order of how often the generators found them (of equal count the cheaper first), and one is dropped
    when: its cost is more than (1 + `max_detour_cost`) times the cheapest route's; its length is more than
    (1 + `max_detour_length`) times the cheapest route's; or the length it has in common with one route already
    taken is more than `max_overlap` times that route's length (Chondrogiannis et al. 2020: the small detour, a route
    that leaves a taken route for a block; taken cheapest first, no two routes of a set then share more than that
    part of the one taken first). With `parallel_routes` "dropped", of the candidates through the same nodes (they
    differ only by parallel links) only the cheapest is a candidate, found as often as all of them. The taking stops
    at `route_set_size` routes; the set is listed cheapest first, routes of equal cost in the order they were found.
    A route's cost is summed link by link, as the compiled search sums it, so that routes of equal cost stay in the
    order that search lists them in."""
    recipe, cost, length = search.recipe, search.cost, search.length
    if not candidates:
        return []
    found = {}  # each different route, in the order found, and how often it was found
    for route in candidates:
        key = route.tobytes()
        found[key] = (route, found[key][1] + 1 if key in found else 1)
    routes, times = [route for route, _ in found.values()], np.array([count for _, count in found.values()])
    route_cost = np.array([np.cumsum(cost[route])[-1] for route in routes])
    if recipe["parallel_routes"] == "dropped":
        same = pd.factorize(pd.Series([search.downstream[route].tobytes() for route in routes]))[0]
        stays = [int(np.flatnonzero(same == group)[np.argmin(route_cost[same == group])]) for group in range(same.max() + 1)]
        times = np.bincount(same, weights=times)[same[stays]]
        routes, route_cost = [routes[r] for r in stays], route_cost[stays]
    route_length = np.array([length[route].sum() for route in routes])
    order = np.lexsort((route_cost, -times)) if recipe["route_selection"] == "frequent" else np.argsort(route_cost, kind="stable")
    shared = shared_length(routes, length) if recipe["max_overlap"] < 1.0 else None
    taken = [0]  # the pair's cheapest route: the first candidate
    for r in (int(r) for r in order if r != 0):
        if len(taken) >= search.k:
            break
        if route_cost[r] > (1.0 + recipe["max_detour_cost"]) * route_cost[0]:
            continue
        if route_length[r] > (1.0 + recipe["max_detour_length"]) * route_length[0]:
            continue
        if shared is not None and (shared[r, taken] > recipe["max_overlap"] * route_length[taken]).any():
            continue
        taken.append(r)
    return [routes[r] for r in sorted(taken, key=lambda r: (route_cost[r], r))]


def route_stats(routes, network=None, overlap=0.8, tiny=0.01, detours=(1.1, 1.25, 1.5)):
    """What a routes table holds, per mode and class: one row each, to judge a route set or to compare two.

    `routes` is the `routes` table of a result, or what `omn.routes` gives. A pair is an origin and a destination of
    one class and mode; its cheapest route is its route of least `cost` (the first of equal ones). The columns:

    - `pairs`, `routes`: how many pairs and routes; `routes_mean`, `routes_median`, `routes_max`: routes per pair.
    - `cost_detour_mean`, `cost_detour_max`: a route's cost over that of its pair's cheapest route, over all routes
      (the cheapest counts as 1); `cost_over_110`, `cost_over_125`, `cost_over_150`: the share of the routes above
      1.1, 1.25 and 1.5 times (one column per value of `detours`, named by its hundredths). `length_detour_mean`,
      `length_detour_max`, `length_over_110`, ...: the same for a route's length over the length of the pair's
      cheapest route (below 1 for a shorter route). A pair whose cheapest route costs nothing or has no length is
      left out of these.
    - `path_size_mean`: the mean path size of the routes (1: a route shares no link with another of its pair).
    - `routes_overlapping`: the routes with more than `overlap` (0.8) of their length on links that one other route
      of the pair takes too, for example a route that leaves another for one block.
    - `routes_parallel`: the routes that pass the same nodes as another route of the pair (they differ only by
      parallel links).
    - `trips_off_cheapest`: the share of the trips that are not on their pair's cheapest route.
    - `routes_tiny`: the routes with less than `tiny` (0.01) of their pair's trips.

    The trips are the routes' `flow`; a pair none of whose routes has a flow (the rows of `omn.routes`) counts as one
    trip, spread by `probability`. `routes_overlapping` and `routes_parallel` need the links' lengths and nodes: they
    are missing without `network`, and for a mode and class with a route whose `links` are missing or are not links
    of the network (transit routes)."""
    columns = ["mode", "class_id", "pairs", "routes", "routes_mean", "routes_median", "routes_max", "cost_detour_mean", "cost_detour_max",
               *(f"cost_over_{round(100 * d)}" for d in detours), "length_detour_mean", "length_detour_max", *(f"length_over_{round(100 * d)}" for d in detours),
               "path_size_mean", "routes_overlapping", "routes_parallel", "trips_off_cheapest", "routes_tiny"]  # fmt: skip
    if routes is None or len(routes) == 0:
        return pd.DataFrame(columns=columns)
    table = routes.reset_index(drop=True)
    pair = table.groupby(["mode", "class_id", "origin", "destination"], sort=False).ngroup().to_numpy()
    order = np.lexsort((np.arange(len(table)), table["cost"].to_numpy(dtype=float), pair))
    cheapest = np.empty(pair.max() + 1, dtype=int)  # each pair's cheapest route: its row
    cheapest[pair[order][::-1]] = order[::-1]
    flow = table["flow"].to_numpy(dtype=float)
    with_flows = np.bincount(pair, weights=np.isfinite(flow))[pair] > 0  # per route: whether its pair has flows
    trips = np.nan_to_num(np.where(with_flows, flow, table["probability"].to_numpy(dtype=float)))
    share = trips / np.maximum(np.bincount(pair, weights=trips)[pair], np.finfo(float).tiny)
    measures = pd.DataFrame({"mode": table["mode"], "class_id": table["class_id"], "pair": pair, "trips": trips})
    for name in ("cost", "length"):
        values = table["cost" if name == "cost" else "length_m"].to_numpy(dtype=float)
        base = values[cheapest][pair]
        measures[name] = np.where(base > 0, values / np.where(base > 0, base, 1.0), np.nan)
    measures["path_size"] = table["path_size"].to_numpy(dtype=float)
    measures["off_cheapest"] = np.where(np.arange(len(table)) == cheapest[pair], 0.0, trips)
    measures["tiny"] = share < tiny
    measures["overlapping"], measures["parallel"] = overlaps(table["links"], pair, network, overlap)
    rows = []
    for (mode, class_id), mine in measures.groupby(["mode", "class_id"], sort=False):
        per_pair = mine.groupby("pair").size()
        row = {"mode": mode, "class_id": class_id, "pairs": len(per_pair), "routes": len(mine), "routes_mean": per_pair.mean(), "routes_median": per_pair.median(), "routes_max": per_pair.max()}
        for name in ("cost", "length"):
            detour = mine[name].dropna()
            row |= {f"{name}_detour_mean": detour.mean(), f"{name}_detour_max": detour.max()}
            row |= {f"{name}_over_{round(100 * d)}": (detour > d).mean() for d in detours}
        row |= {"path_size_mean": mine["path_size"].mean()}
        row |= {f"routes_{name}": (np.nan if mine[name].isna().any() else int(mine[name].sum())) for name in ("overlapping", "parallel")}
        row |= {"trips_off_cheapest": mine["off_cheapest"].sum() / mine["trips"].sum() if mine["trips"].sum() > 0 else np.nan, "routes_tiny": int(mine["tiny"].sum())}
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def overlaps(links, pair, network, overlap):
    """For `route_stats`, per route (its `links`, ids joined by `;`; `pair` its pair's number): whether it has more
    than `overlap` of its length in common with one other route of its pair, and whether another route of its pair
    passes the same nodes; both missing without a network, and for a route whose links are missing or not all
    links of the network."""
    overlapping, parallel = np.full(len(links), np.nan), np.full(len(links), np.nan)
    if network is None:
        return overlapping, parallel
    of_link = network._links.set_index("link_id")
    number = pd.Series(np.arange(len(of_link)), index=of_link.index)
    length, downstream = np.nan_to_num(of_link["length_m"].to_numpy(dtype=float)), pd.factorize(of_link["downstream"])[0]
    split = [one.split(";") if isinstance(one, str) else [None] for one in links.tolist()]
    routes = np.split(number.reindex(np.concatenate(split)).to_numpy(), np.cumsum([len(one) for one in split])[:-1])
    known = np.array([not np.isnan(route).any() for route in routes])
    for rows in pd.Series(np.arange(len(links))).groupby(pair).apply(list):
        rows = [row for row in rows if known[row]]
        if not rows:
            continue
        mine = [routes[row].astype(int) for row in rows]
        shared = shared_length(mine, length)
        own = np.diag(shared).copy()
        np.fill_diagonal(shared, 0.0)
        overlapping[rows] = shared.max(axis=1) > overlap * own
        nodes = pd.Series([downstream[route].tobytes() for route in mine])
        parallel[rows] = nodes.duplicated(keep=False).to_numpy()
    return overlapping, parallel
