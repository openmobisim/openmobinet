"""Appraisal: what a change of the network is worth, and to whom.

An add-on for analysis, made for teaching, after Rietveld (2013), "Appraisal methods for transport policy": the
benefit of a scenario to the travellers by the rule of half, the hours, kilometres and emissions of a run's
vehicles, the net present value and the benefit-cost ratio of a project, a weighted score of alternatives over
several criteria (multi-criteria analysis), and the zones that win or lose.

**Rule of half.** It is reckoned for each origin-destination pair, class and mode: one origin zone i, one destination
zone j, one class k and one mode m. With T their trips per hour and c their price, the mean generalised cost of one
of their trips, in the base (0) and in the scenario (1):

    benefit = 1/2 (T0 + T1) (c0 - c1)                       in the class's cost units per hour
    benefit in euros = benefit / beta_k                     beta_k the class's coefficient `cost_per_eur`

The travellers who stay with the pair, class and mode gain T0 (c0 - c1), those who come to it half of that each
(Rietveld 2013, p. 331). Only trips between two different zones inside the study area count (both of kind
`inside`). The price of an origin-destination pair, class and mode is the mean cost of its trips over the routes its
travellers use, without the alternative-specific constant: under logit routes the route costs weighted by the
routes' probabilities (the result's `routes`); for a mode assigned to shortest routes (all-or-nothing, the DUE) the
cost of the cheapest route at the final times, which every route a DUE uses costs; for transit assigned by optimal
strategies the strategy's expected cost.

**Logit routes: the rule of half per route.** Under logit routes the travellers of one pair, class and mode spread
over several routes of different costs, and the mean cost of a trip can rise although no route became dearer: with
P_r proportional to exp(-mu c_r) (mu = 1 / nest_scale), dE/dc_r = P_r (1 - mu (c_r - E)), E the mean cost, so a
route that becomes cheaper but still costs more than the mean by more than nest_scale draws travellers from cheaper
routes. So each route r of the pair, class and mode is an alternative with its own price, priced and counted apart
as each mode is:

    benefit = sum over r of 1/2 (T0 P0_r + T1 P1_r) (c0_r - c1_r)

over the routes of either run (known by their links, transit's by their legs), P_r 0 in a run whose set lacks r. A
route is priced in a run by its cost there: from the run's routes where its set holds it, else summed over its
links at the run's final link times with the class's coefficients (car, bike and walk, on the network the run kept).
A route a run cannot price (a link it lacks, a transit route outside its set, a result opened from a folder: warned)
takes the mean cost of its pair, class and mode in that run, bounded so that a route of the scenario only is priced
in the base at least at its scenario cost (it brings no loss by appearing) and a route of the base only is priced in
the scenario at least at its base cost (no gain by disappearing). No pair, class and mode then loses unless some
link became dearer, a route was closed, or a route left the set of a run that cannot price it by its links. The
columns `cost_base` and `cost_scenario` keep the mean costs.
"""

import numpy as np
import pandas as pd

from openmobinet import costs, tables
from openmobinet.accessibility import _by_zone

#: The columns of one origin-destination pair, class and mode: the unit of the rule of half.
KEY = ["origin", "destination", "class_id", "mode"]
#: Words for which way a criterion is better, in `weighted_score`.
BETTER = ("more", "less")


def vehicle_hours(result, mode="car", connectors=False):
    """The hours travelled per hour by the mode's vehicles (travellers for bike and walk): the sum over the mode's
    links of flow times time. Connectors are left out unless `connectors` is true (as in `Result.summary`)."""
    links = _links_of(result, mode, connectors)
    return float(np.nansum(links["flow"].to_numpy() * links["time_min"].to_numpy()) / 60.0)


def vehicle_km(result, network=None, mode="car", connectors=False):
    """The kilometres travelled per hour by the mode's vehicles: the sum over the mode's links of flow times length.
    `network` is the network the run was made on (by default the result's own, kept in memory)."""
    links = _links_of(result, mode, connectors)
    km = _lengths_km(result, network, links)
    return float(np.nansum(links["flow"].to_numpy() * km))  # as `Result.summary`: a link without a flow adds nothing


def emissions(result, factor, network=None, mode="car", connectors=False):
    """The kilograms emitted per hour by the mode's vehicles: the sum over its links of flow times length times the
    emission factor, in grams per vehicle kilometre. `factor` is one number, or a function that takes the links'
    speeds at the final times (km/h, a numpy array) and gives each link's factor: emissions per kilometre change
    with speed, and so with congestion. There is no default factor: it depends on the fleet, the pollutant and the
    year."""
    links = _links_of(result, mode, connectors)
    km = _lengths_km(result, network, links)
    flow = links["flow"].to_numpy(dtype=float)
    if callable(factor):
        hours = links["time_min"].to_numpy(dtype=float) / 60.0
        with np.errstate(divide="ignore", invalid="ignore"):
            speed = np.where(hours > 0, km / hours, np.inf)
        grams = np.asarray(factor(speed), dtype=float) * np.ones(len(links))
    else:
        grams = np.full(len(links), float(factor))
    used = flow > 0  # a link without flow emits nothing, whatever its factor
    unknown = used & ~np.isfinite(grams)
    tables.warn({}, "missing_factors", links["link_id"][unknown], "used link(s) whose emission factor is not a number: counted as emitting nothing")  # fmt: skip
    return float(np.sum(np.where(used & ~unknown, flow * km * grams, 0.0)) / 1000.0)


def rule_of_half(base, scenario, network=None):
    """The benefit of `scenario` against `base` (two results of `omn.run` on the same zones and classes) to the
    travellers of each origin-destination pair, class and mode, by the rule of half (see the module's text).

    One row per origin-destination pair, class and mode with trips in either run: `origin`, `destination`,
    `class_id`, `mode`, `trips_base_per_h`, `trips_scenario_per_h`, `cost_base`, `cost_scenario` (the row's price,
    in the class's cost units), `benefit` (cost units per hour; for a mode on logit routes summed over the row's
    routes, each priced in both runs) and `benefit_eur_h` (euros per hour: divided by the class's `cost_per_eur`,
    the cost units a euro is worth to it). The zones' kinds are read from `network` (by default the base's
    network): only pairs of two different inside zones count. A pair, class and mode without a price in one of the
    runs (no route) is left out, counted and warned."""
    network = network if network is not None else base.network
    inside = _inside_zones(network)
    counts = {}
    before, after = _trips_and_prices(base, inside, "base"), _trips_and_prices(scenario, inside, "scenario")
    order = [*KEY, "trips_base_per_h", "trips_scenario_per_h", "cost_base", "cost_scenario", "benefit", "benefit_eur_h"]
    if len(before) == 0 and len(after) == 0:  # no trips between two different inside zones
        return pd.DataFrame({name: pd.Series(dtype=object if name in KEY else float) for name in order})
    table = before.merge(after, on=KEY, how="outer", suffixes=("_base", "_scenario"))
    for name in ("trips_base_per_h", "trips_scenario_per_h"):
        table[name] = table[name].fillna(0.0)
    table = table[(table["trips_base_per_h"] > 0) | (table["trips_scenario_per_h"] > 0)].reset_index(drop=True)
    priced = np.isfinite(table["cost_base"].to_numpy(dtype=float)) & np.isfinite(table["cost_scenario"].to_numpy(dtype=float))
    names = table["origin"] + " to " + table["destination"] + ", " + table["class_id"] + ", " + table["mode"]
    tables.warn(counts, "rows_without_a_price", names[~priced], "origin-destination pair(s), class and mode without a route in one of the two runs: left out (the rule of half needs a price in both)")  # fmt: skip
    table = table[priced].reset_index(drop=True)
    trips = table["trips_base_per_h"] + table["trips_scenario_per_h"]
    table["benefit"] = 0.5 * trips * (table["cost_base"] - table["cost_scenario"])
    by_routes = _route_benefits(base, scenario, table, counts)  # rows on logit routes: the rule of half per route
    table["benefit"] = np.where(np.isnan(by_routes), table["benefit"], by_routes)
    table["benefit_eur_h"] = table["benefit"] / table["class_id"].map(_per_euro(base, scenario, set(table["class_id"]), counts)).astype(float)
    return table[order].sort_values(KEY, ignore_index=True)


def net_present_value(benefits, investment, rate, years, upkeep=0.0, residual=0.0):
    """The net present value of a project: NPV = -I + sum over t = 1..N of (B_t - M_t) / (1 + r)^t + R / (1 + r)^N.

    `benefits` (B) and `upkeep` (M) are one amount for each year 1 to N, or a list of N amounts; `investment` (I) is
    paid in year 0; `residual` (R) is the project's value left at year N; `rate` (r) the discount rate per year, for
    example 0.04; `years` (N) the appraisal period. There is no default rate or period: both are a country's choice."""
    b, m, factors = _discounting(benefits, upkeep, rate, years)
    return float(-investment + np.sum((b - m) * factors) + residual * factors[-1])


def benefit_cost_ratio(benefits, investment, rate, years, upkeep=0.0, residual=0.0):
    """The benefit-cost ratio of a project: the present value of the benefits and the residual value over the
    investment and the present value of the upkeep (the arguments as `net_present_value`). Where the upkeep and the
    residual value are put moves the ratio, not the net present value. Missing (warned) when the costs are 0."""
    b, m, factors = _discounting(benefits, upkeep, rate, years)
    costs = investment + np.sum(m * factors)
    if costs == 0:
        tables.warn({}, "zero_costs", [investment], "project(s) without investment or upkeep: no benefit-cost ratio")
        return float("nan")
    return float((np.sum(b * factors) + residual * factors[-1]) / costs)


def weighted_score(table, weights, better):
    """A weighted score of alternatives over criteria (multi-criteria analysis, by weighted summation).

    `table` has one row per alternative (the base among them) and one column per criterion; `weights` gives each
    criterion's weight (a dict); `better` says for each weighted criterion whether `"more"` or `"less"` is better.
    Each criterion is scaled from 0 (the worst alternative) to 1 (the best), s = (x - worst) / (best - worst); the
    score is the sum over the criteria of weight times s. A criterion equal for every alternative separates none:
    each gets 0.5 (warned). Returns the scaled criteria and `score`, one row per alternative."""
    missing = [name for name in weights if name not in table.columns]
    if missing:
        raise ValueError(f"weighted_score: {missing} are not columns of the table; its columns are {list(table.columns)}")
    unsaid = [name for name in weights if better.get(name) not in BETTER]
    if unsaid:
        raise ValueError(f"weighted_score: say for {unsaid} whether 'more' or 'less' is better (`better`)")
    counts, scaled = {}, pd.DataFrame(index=table.index)
    for name in weights:
        x = pd.to_numeric(table[name], errors="coerce").astype(float)
        low, high = x.min(), x.max()
        if not high > low:
            tables.warn(counts, "criteria_without_spread", [name], "criterion (criteria) equal for every alternative: scaled to 0.5 for each")  # fmt: skip
            scaled[name] = np.where(x.notna(), 0.5, np.nan)
            continue
        scaled[name] = (x - low) / (high - low) if better[name] == "more" else (high - x) / (high - low)
    tables.warn(counts, "missing_values", [str(a) for a in scaled.index[scaled.isna().any(axis=1)]], "alternative(s) with a missing value of a criterion: no score")  # fmt: skip
    scaled["score"] = sum(float(weights[name]) * scaled[name] for name in weights)
    return scaled


def winners_losers(before, after, threshold, relative=True):
    """The zones that win, lose or stay as they were between two situations, by any value per zone (an
    accessibility, a benefit per traveller): `before` and `after` are Series (or dicts) indexed by `zone_id`.

    One row per zone: `zone_id`, `before`, `after`, `change` (after - before), `change_pct` (100 change / |before|;
    missing where before is 0) and `label`: `winner` when the change is above `threshold`, `loser` when below
    minus `threshold`, `unchanged` otherwise; with `relative` (the default) the threshold is in per cent of the
    value before, and a zone at 0 before and above 0 after is `newly reached`; without, it is in the value's unit.
    There is no default threshold. A zone whose value is missing or infinite before or after is left out (warned)."""
    first, second = _by_zone(before), _by_zone(after)
    if first is None or second is None:
        raise ValueError("winners_losers: before and after must be Series (or dicts) indexed by zone_id")
    table = pd.DataFrame({"before": first, "after": second})
    gone = table.index[~np.isfinite(table.to_numpy(dtype=float)).all(axis=1)]
    tables.warn({}, "missing_values", list(gone), "zone(s) without a finite value before or after: left out")
    table = table.drop(index=gone)
    table["change"] = table["after"] - table["before"]
    base = table["before"].abs()
    table["change_pct"] = np.where(base > 0, 100.0 * table["change"] / base.where(base > 0, 1.0), np.nan)
    measure = table["change_pct"] if relative else table["change"]
    label = np.where(measure > threshold, "winner", np.where(measure < -threshold, "loser", "unchanged"))
    if relative:
        label = np.where((table["before"] == 0) & (table["after"] > 0), "newly reached", label)
        label = np.where((table["before"] == 0) & (table["after"] < 0), "loser", label)
    table["label"] = label
    return table.rename_axis("zone_id").reset_index()


def _links_of(result, mode, connectors):
    """The rows of the result's `links` of the mode, connectors left out unless asked for."""
    if result.links is None:
        raise ValueError("appraisal: the result has no links table")
    if mode not in set(result.links["mode"]):
        raise ValueError(f"appraisal: the result has no links of mode '{mode}'; it has {sorted(set(result.links['mode']))}")
    links = result.links[result.links["mode"] == mode]
    if not connectors:
        links = links[links["road_class"] != "connector"]
    return links


def _lengths_km(result, network, links):
    """The lengths of `links` in km, from the network the run was made on."""
    network = network if network is not None else result.network
    if network is None:
        raise ValueError("appraisal: give the network the run was made on (a result opened from a folder holds none)")
    metres = network._links.set_index("link_id")["length_m"].reindex(links["link_id"]).to_numpy(dtype=float)
    unknown = ~np.isfinite(metres)
    tables.warn({}, "links_not_in_network", links["link_id"][unknown], "link(s) of the result not in the network given: counted as 0 km (give the network the run was made on)")  # fmt: skip
    return np.where(unknown, 0.0, metres) / 1000.0


def _inside_zones(network):
    """The ids of the zones inside the study area (kind `inside`, the default); refused when there is no network."""
    if network is None:
        raise ValueError("rule_of_half: give the network (a result opened from a folder holds none): its zones say which are inside")  # fmt: skip
    zones = network._zones
    kind = zones["kind"].fillna("inside") if "kind" in zones.columns else pd.Series("inside", index=zones.index)
    return set(tables.as_text(zones.loc[kind == "inside", "zone_id"]))


def _trips_and_prices(result, inside, name):
    """Per origin-destination pair, class and mode of `result` between two different inside zones, its trips per
    hour and its price."""
    if result.modes is None:
        raise ValueError(f"rule_of_half: the {name} is not a result of omn.run (it has no modes table)")
    optimum = [m for m, s in result.record.get("settings", {}).items() if isinstance(s, dict) and s.get("objective") == "system"]
    if optimum:
        raise ValueError(f"rule_of_half: the {name} assigns {optimum} at the system optimum, whose routes of one pair cost differently and are not kept: there is no price of its trips (appraise runs at the user equilibrium)")  # fmt: skip
    modes = result.modes.assign(origin=tables.as_text(result.modes["origin"]), destination=tables.as_text(result.modes["destination"]))
    keep = (modes["origin"] != modes["destination"]) & modes["origin"].isin(inside) & modes["destination"].isin(inside)
    trips = modes[keep].groupby(KEY, as_index=False)["trips_per_h"].sum().rename(columns={"trips_per_h": f"trips_{name}_per_h"})
    return trips.merge(_prices(result), on=KEY, how="left").rename(columns={"cost": f"cost_{name}"})


def _prices(result):
    """The price of each origin-destination pair, class and mode of `result`: the mean cost of its trips over the
    routes they use (see the module)."""
    skims = result.skims
    price = skims["cost"].astype(float)
    if "strategy_cost" in skims.columns:  # transit by optimal strategies: the strategy's expected cost
        strategy = skims["strategy_cost"].astype(float)
        price = price.where(~((skims["mode"] == "transit") & strategy.notna()), strategy)
    prices = skims[KEY].assign(cost=price.to_numpy())
    routes = result.routes
    if routes is not None and len(routes):  # logit routes: the route costs weighted by their probabilities
        weighted = routes.assign(weighted=routes["probability"] * routes["cost"])
        mean = weighted.groupby(KEY, as_index=False)[["weighted", "probability"]].sum()
        mean["mean"] = mean["weighted"] / mean["probability"]
        prices = prices.merge(mean[[*KEY, "mean"]], on=KEY, how="left")
        prices["cost"] = prices["mean"].where(prices["mean"].notna(), prices["cost"])
        prices = prices.drop(columns="mean")
    for column in ("origin", "destination"):
        prices[column] = tables.as_text(prices[column])
    return prices


def _route_benefits(base, scenario, table, counts):
    """For each row of `table` (an origin-destination pair, class and mode) whose mode is on logit routes in either
    run, the rule of half summed over its routes (see the module); NaN for the other rows, and for a row whose route
    shares in a run with trips do not sum to one. A route is known by its links (road modes) or its legs (transit)."""
    found = []
    for name, result in (("base", base), ("scenario", scenario)):
        routes = result.routes
        if routes is not None and len(routes):
            one = routes[[*KEY, "probability", "cost"]].assign(run=name)
            one["route"] = _route_keys(routes, name)
            one["by_links"] = routes["links"].notna().to_numpy() if "links" in routes.columns else False
            for column in ("origin", "destination"):
                one[column] = tables.as_text(one[column])
            found.append(one)
    if not found:
        return np.full(len(table), np.nan)
    found = pd.concat(found, ignore_index=True)
    rows = table[[*KEY, "trips_base_per_h", "trips_scenario_per_h", "cost_base", "cost_scenario"]]
    routes = found[[*KEY, "route", "by_links"]].drop_duplicates([*KEY, "route"]).merge(rows, on=KEY).reset_index(drop=True)
    for name, result in (("base", base), ("scenario", scenario)):
        mine = found.loc[found["run"] == name, [*KEY, "route", "probability", "cost"]]
        routes = routes.merge(mine.rename(columns={"probability": f"p_{name}", "cost": f"c_{name}"}), on=[*KEY, "route"], how="left")
        routes[f"p_{name}"] = routes[f"p_{name}"].fillna(0.0)
        missing = routes[f"c_{name}"].isna().to_numpy()
        routes.loc[missing, f"c_{name}"] = _route_costs(result, routes[missing])
        if result.network is None:
            road = missing & routes["by_links"].to_numpy(dtype=bool) & routes["mode"].isin(list(costs.TIME_COEFFICIENT)).to_numpy()
            names = routes.loc[road, "origin"] + " to " + routes.loc[road, "destination"] + ", " + routes.loc[road, "class_id"] + ", " + routes.loc[road, "mode"]
            tables.warn(counts, "routes_without_network", names, f"route(s) the {name} lacks, priced by the bound on the mean cost of its pair, class and mode, not by their links: the {name} keeps no network (opened from a folder); give it its network (result.network = network)")  # fmt: skip
    # A route a run cannot price: at that run's mean cost, bounded so that a route of one run only brings no loss
    # by appearing (base) and no gain by disappearing (scenario).
    routes["c_base"] = routes["c_base"].where(routes["c_base"].notna(), np.maximum(routes["cost_base"], routes["c_scenario"]))
    routes["c_scenario"] = routes["c_scenario"].where(routes["c_scenario"].notna(), np.maximum(routes["cost_scenario"], routes["c_base"]))
    trips = routes["p_base"] * routes["trips_base_per_h"] + routes["p_scenario"] * routes["trips_scenario_per_h"]
    routes["benefit"] = 0.5 * trips * (routes["c_base"] - routes["c_scenario"])
    summed = routes.groupby(KEY, as_index=False).agg(benefit=("benefit", "sum"), p_base=("p_base", "sum"), p_scenario=("p_scenario", "sum"))
    summed = rows.merge(summed, on=KEY, how="left")
    whole = [(summed[f"trips_{name}_per_h"] == 0) | ((summed[f"p_{name}"] - 1.0).abs() < 1e-9) for name in ("base", "scenario")]
    return summed["benefit"].where(whole[0] & whole[1]).to_numpy(dtype=float)


def _route_keys(routes, name):
    """What makes each route of a result's `routes` itself, as text: its links (road modes) or its legs (transit);
    a route with neither (a table made by hand) is a route of its own, never met in the other run."""
    key = pd.Series(None, index=routes.index, dtype=object)
    for column in ("links", "legs"):
        if column in routes.columns:
            key = key.where(key.notna(), routes[column].astype(object))
    alone = key.isna().to_numpy()
    key[alone] = [f"{name} {i}" for i in np.flatnonzero(alone)]
    return key.astype(str).to_numpy()


def _route_costs(result, routes):
    """The cost in `result` of each route of `routes` (its links joined by `;` in `route`): its class's cost of each
    link at the run's final link times, summed; NaN where the run cannot price it (no network kept, a mode other
    than car, bike and walk, a class whose coefficients do not make a cost, a link it lacks or bars)."""
    out = np.full(len(routes), np.nan)
    network, links = result.network, result.links
    classes = {k: {"coefficients": v.get("coefficients", {}), "barred": v.get("barred")} for k, v in result.record.get("classes", {}).items()}
    if network is None or links is None or len(routes) == 0:
        return out
    ids = tables.as_text(network._links["link_id"]).to_numpy()
    kinds = pd.DataFrame({"class_id": routes["class_id"].to_numpy(), "mode": routes["mode"].to_numpy()})
    for (class_id, mode), rows in kinds.groupby(["class_id", "mode"]):
        if mode not in costs.TIME_COEFFICIENT or class_id not in classes:
            continue
        mine = links[links["mode"] == mode]
        times = pd.Series(mine["time_min"].to_numpy(dtype=float), index=tables.as_text(mine["link_id"]))
        try:
            cost = pd.Series(costs.class_cost(network, classes, class_id, mode, times.reindex(ids).to_numpy()), index=ids)
        except (KeyError, ValueError):  # coefficients that make no cost here (a result made by hand)
            continue
        parts = pd.Series(routes["route"].to_numpy()[rows.index], index=rows.index).str.split(";").explode()
        values = pd.Series(cost.reindex(parts.to_numpy()).to_numpy(), index=parts.index)  # NaN: a link the run lacks
        whole = np.isfinite(values).groupby(level=0).all()
        out[whole.index] = np.where(whole, values.groupby(level=0).sum(), np.nan)
    return out


def _per_euro(base, scenario, used, counts):
    """Each class's coefficient `cost_per_eur` (the cost units a euro is worth to it); missing (warned) where a class
    of `used` has none."""
    classes = base.record.get("classes", {})
    if scenario.record.get("classes", {}) != classes:
        tables.warn(counts, "classes_differ", ["the two runs"], "pair(s) of runs with different classes: their costs are not comparable")  # fmt: skip
    per_euro = {k: one.get("coefficients", {}).get("cost_per_eur", 0.0) for k, one in classes.items()}
    tables.warn(counts, "no_cost_per_eur", [k for k, v in per_euro.items() if not v and k in used], "class(es) without a coefficient cost_per_eur: no benefit in euros")  # fmt: skip
    return {k: (v if v else np.nan) for k, v in per_euro.items()}


def _discounting(benefits, upkeep, rate, years):
    """The yearly benefits and upkeep of years 1 to N as arrays, and each year's discount factor 1 / (1 + r)^t."""
    if years != int(years) or years < 1:
        raise ValueError(f"appraisal: the appraisal period must be a whole number of years, at least one (not {years})")
    years = int(years)
    if not rate > -1:
        raise ValueError("appraisal: the discount rate must be above -1 (0.04 is 4 per cent)")
    factors = 1.0 / (1.0 + float(rate)) ** np.arange(1, years + 1)
    return _yearly(benefits, years, "benefits"), _yearly(upkeep, years, "upkeep"), factors


def _yearly(amount, years, name):
    """One amount for every year 1 to N, or a list of N amounts, as an array."""
    if np.ndim(amount) == 0:
        return np.full(years, float(amount))
    values = np.asarray(amount, dtype=float)
    if len(values) != years:
        raise ValueError(f"appraisal: {len(values)} amounts of {name} for an appraisal period of {years} years")
    return values
