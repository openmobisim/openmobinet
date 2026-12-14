"""Accessibility: how many opportunities each zone reaches, and how equally a value is spread over the zones.

An add-on for analysis, made for teaching: the location-based and utility-based measures of Geurs and van Wee (2004),
computed from a skims table (`omn.skim` for every pair of zones, or the `skims` of a result run with
`skim_pairs="all"`), and the Lorenz curve and Gini coefficient of any value over zones (Lorenz 1905; Gini 1912).

With i the zone of origin, j a zone of destination, D_j the opportunities of zone j and c_ij the skims' value in
`column` (minutes for `time_min`, the class's cost units for `cost` and `logsum`):

- contour (cumulative opportunities):  A_i = sum_j D_j 1(c_ij <= T)
- gravity (potential, their eq. 1):     A_i = sum_j D_j exp(-beta c_ij)
- logsum (their eqs. 4 and 5, with the opportunities in the utility of a destination, V_ij = ln D_j - beta c_ij):
                                        A_i = (1 / beta) ln sum_j D_j exp(-beta c_ij), in the unit of c

Each sum runs over every zone j of the skims, the zone itself included when the skims hold it (at its
zone-to-itself value; leave those rows out to leave a zone's own opportunities out); a pair without a route (an
infinite or missing value) reaches nothing. A mode by shortest routes (cars under the DUE or all-or-nothing, walking,
bikes by `shortest`) has no logsum in its skims: a measure asked of its `logsum` is refused, with what to do instead
(`NO_LOGSUM`). Contour and gravity count opportunities; the logsum
is a benefit in the unit of its column (larger is better): only its differences between two situations mean
something, since its level moves with the unit of D. Each measure returns one row per zone of origin, class and
mode: `zone_id`, `class_id`, `mode` and `accessibility`.
"""

import numpy as np
import pandas as pd

from openmobinet import tables

#: The columns that tell one class's and mode's skims from another's, where the skims have them.
GROUPS = ("class_id", "mode")
#: Why a measure of the logsum is refused for a mode by shortest routes, and what to do instead.
NO_LOGSUM = (
    "a logsum belongs to a mode whose routes are chosen by a logit (cars at the SUE, routes 'logit'); a mode by shortest "
    "routes (cars under the DUE or all-or-nothing, walking, bikes by 'shortest') takes the cheapest route and has none. "
    "Run the mode with routes 'logit', or measure by its least cost (column='cost'), or leave its rows out of the skims"
)


def contour(skims, opportunities, threshold, column="time_min"):
    """The opportunities each zone reaches within `threshold` (in the unit of `column`: minutes by default):
    A_i = sum_j D_j 1(c_ij <= T). A pair exactly at the threshold counts.

    `opportunities` is a Series (or a dict) of each zone's opportunities, indexed by `zone_id`; a zone it does not
    give has none. There is no default threshold: its value depends on the mode, the purpose and the place."""
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        threshold = np.nan
    if np.isnan(threshold):
        raise ValueError("contour: the threshold must be a number (minutes for time_min)")
    pairs = _pairs(skims, opportunities, column)
    c = pairs["c"].to_numpy()
    pairs["term"] = np.where(np.isfinite(c) & (c <= threshold), pairs["D"], 0.0)  # a pair without a route: never
    return _per_zone(pairs)


def gravity(skims, opportunities, decay, column="time_min"):
    """The opportunities each zone reaches, each weighed by how far it is: A_i = sum_j D_j exp(-beta c_ij), beta the
    `decay` per unit of `column` (per minute by default). At no decay it counts every opportunity reached.
    There is no default decay: its value depends on the mode, the purpose and the place."""
    beta = _decay(decay, "gravity")
    pairs = _pairs(skims, opportunities, column)
    reached = np.isfinite(pairs["c"].to_numpy())
    pairs["term"] = np.where(reached, pairs["D"] * np.exp(-beta * np.where(reached, pairs["c"], 0.0)), 0.0)
    return _per_zone(pairs)


def logsum(skims, opportunities, decay, column="logsum"):
    """The expected benefit of a destination choice among the zones: A_i = (1 / beta) ln sum_j D_j exp(-beta c_ij),
    beta the `decay` per unit of `column` (by default each pair's logsum over its routes, in the class's cost units:
    divide by the class's time coefficient for minutes, by its `cost_per_eur` for euros). Larger is better. A zone that
    reaches no opportunity has minus infinity.

    It is a nested logit whose nest parameter is beta times the route choice's `nest_scale` when `column` is the
    route logsum; that is consistent with random utility only when the product is at most 1."""
    beta = _decay(decay, "logsum")
    if beta == 0:
        raise ValueError("logsum: the decay must not be 0 (the measure divides by it)")
    pairs = _pairs(skims, opportunities, column)
    usable = np.isfinite(pairs["c"].to_numpy()) & (pairs["D"].to_numpy() > 0)
    # u_ij = -beta c_ij; the greatest u of each zone of origin, M_i, is taken out before the exponential and added
    # back after: A_i = (M_i + ln sum_j D_j exp(u_ij - M_i)) / beta, so that zones far away do not round to zero.
    pairs["u"] = np.where(usable, -beta * np.where(usable, pairs["c"], 0.0), -np.inf)
    greatest = pairs.groupby([*pairs.attrs["groups"], "origin"], sort=False)["u"].transform("max").to_numpy()
    pairs["term"] = np.where(usable, pairs["D"] * np.exp(pairs["u"] - np.where(usable, greatest, 0.0)), 0.0)
    pairs["greatest"] = greatest
    table = _per_zone(pairs, also="greatest")
    reached = table["accessibility"].to_numpy() > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        value = (table.pop("greatest").to_numpy() + np.log(table["accessibility"].to_numpy())) / beta
    table["accessibility"] = np.where(reached, value, -np.inf)
    tables.warn({}, "no_opportunity_reached", table.loc[~reached, "zone_id"],
                "zone(s) of origin reach no opportunity: their logsum is minus infinity")  # fmt: skip
    return table


def lorenz(values, weights=None):
    """The Lorenz curve of `values` over zones: the zones sorted from the least value, the cumulative share of their
    weight (`weight_share`; with no weights, each zone counts once) against the cumulative share of the value
    (`value_share`, the value times the weight), from (0, 0) to (1, 1).

    `values` and `weights` are Series or dicts by `zone_id` (matched by zone, a zone without a weight left out), or
    lists of the same length (matched by position). A missing or infinite value or weight leaves its zone out, as
    does a negative weight (each warned). When every value is 0 the curve is the line of equality; when the values
    sum to 0 without being all 0, the value's shares do not exist and are missing (warned)."""
    x, w = _values(values, weights)
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    total_weight, total_value = w.sum(), (w * x).sum()
    weight_share = np.concatenate([[0.0], np.cumsum(w) / total_weight])
    if total_value != 0:
        value_share = np.concatenate([[0.0], np.cumsum(w * x) / total_value])
    elif not np.any(x != 0):
        value_share = weight_share.copy()
    else:
        tables.warn({}, "zero_total", [total_value], "values that sum to zero without being all zero: the shares and the Gini coefficient do not exist")  # fmt: skip
        value_share = np.concatenate([[0.0], np.full(len(x), np.nan)])
    return pd.DataFrame({"weight_share": weight_share, "value_share": value_share})


def gini(values, weights=None):
    """The Gini coefficient of `values` over zones: 0 when every zone has the same value, (n - 1) / n when one zone
    of n holds it all. It is one minus twice the area under the Lorenz curve, taken as straight lines between its
    points: G = 1 - sum_k (X_k - X_(k-1)) (Y_k + Y_(k-1)), X the weight's and Y the value's cumulative share. Without
    weights it is G = sum_i (2i - n - 1) A_(i) / (n sum A), A sorted from the least; with weights, Gini's mean
    absolute difference over pairs of zones, each pair weighed by the product of their weights, over twice the
    mean. With negative values it is no longer between 0 and 1 (warned); when the values sum to 0 without being all
    0 it does not exist and is missing (warned). Values and weights are matched as `lorenz` matches them."""
    return _gini_of(lorenz(values, weights))


def _gini_of(curve):
    """The Gini coefficient of a Lorenz curve (`lorenz`): G = 1 - sum_k (X_k - X_(k-1)) (Y_k + Y_(k-1))."""
    p, q = curve["weight_share"].to_numpy(), curve["value_share"].to_numpy()
    return float(1.0 - np.sum((p[1:] - p[:-1]) * (q[1:] + q[:-1])))


def _by_zone(values):
    """A Series or dict as a Series of floats whose index is the zone ids as text; anything else as None."""
    if isinstance(values, dict):
        values = pd.Series(values, dtype=object)
    if not isinstance(values, pd.Series):
        return None
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return pd.Series(numbers, index=tables.as_text(pd.Series(values.index)).to_numpy())


def _values(values, weights):
    """The values and weights as two arrays of floats: matched by zone id when both are Series or dicts, else by
    position; the zones whose value or weight is missing or infinite, or whose weight is negative, left out (each
    warned once)."""
    labelled_x, labelled_w = _by_zone(values), _by_zone(weights)
    if labelled_x is not None:
        x, labels = labelled_x.to_numpy(), labelled_x.index.to_numpy(dtype=object)
    else:
        x = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(dtype=float)
        labels = np.arange(len(x)).astype(object)
    if weights is None:
        w = np.ones(len(x))
    elif labelled_x is not None and labelled_w is not None:
        w = labelled_w[~labelled_w.index.duplicated()].reindex(labels).to_numpy(dtype=float)
    else:
        w = pd.to_numeric(pd.Series(list(weights.values() if isinstance(weights, dict) else weights)), errors="coerce").to_numpy(dtype=float)
        if len(w) != len(x):
            raise ValueError(f"lorenz, gini: {len(w)} weights for {len(x)} values")
    counts = {}
    missing = ~np.isfinite(x) | ~np.isfinite(w)
    tables.warn(counts, "missing_values", labels[missing], "zone(s) with a missing or infinite value or weight: left out")
    negative = ~missing & (w < 0)
    tables.warn(counts, "negative_weights", labels[negative], "zone(s) with a negative weight: left out")
    keep = ~missing & ~negative
    tables.warn(counts, "negative_values", labels[keep & (x < 0)], "zone(s) with a negative value: the Gini coefficient is no longer between 0 and 1")  # fmt: skip
    if not keep.any() or w[keep].sum() <= 0:
        raise ValueError("lorenz, gini: no zone with a value and a positive weight")
    return x[keep], w[keep]


def _decay(decay, measure):
    """The decay beta as a float; refused when it is not a finite number, warned when it is below 0."""
    try:
        beta = float(decay)
    except (TypeError, ValueError):
        beta = np.nan
    if not np.isfinite(beta):
        raise ValueError(f"{measure}: the decay must be a finite number")
    if beta < 0:
        tables.warn({}, "negative_decay", [beta], "decay below zero: farther opportunities weigh more")
    return beta


def _pairs(skims, opportunities, column):
    """One row per pair of the skims: its groups (`class_id`, `mode` where the skims have them), `origin`,
    `destination`, its value `c` of `column` (infinite where missing: no route) and its destination's
    opportunities `D` (zero where not given, warned). Warns when a class's and mode's skims lack a pair of an
    origin they hold with another zone they hold, and when a pair is given twice (the first kept)."""
    absent = [name for name in ("origin", "destination", column) if name not in skims.columns]
    if absent:
        raise ValueError(f"the skims have no column {', '.join(absent)}")
    groups = [name for name in GROUPS if name in skims.columns]
    pairs = pd.DataFrame({name: skims[name].to_numpy() for name in groups})
    pairs["origin"] = tables.as_text(skims["origin"]).to_numpy()
    pairs["destination"] = tables.as_text(skims["destination"]).to_numpy()
    c = pd.to_numeric(skims[column], errors="coerce").to_numpy(dtype=float)
    if column == "logsum":
        _refuse_without_logsum(pairs.assign(missing=np.isnan(c)), groups)
    pairs["c"] = np.where(np.isnan(c), np.inf, c)
    counts = {}
    twice = pairs.duplicated([*groups, "origin", "destination"])
    tables.warn(counts, "duplicate_pairs", (pairs["origin"] + " to " + pairs["destination"])[twice], "pair(s) given twice in one class's and mode's skims: the first kept")  # fmt: skip
    pairs = pairs[~twice].reset_index(drop=True)
    given = _by_zone(opportunities if isinstance(opportunities, (pd.Series, dict)) else pd.Series(opportunities))
    if given.index.duplicated().any():
        raise ValueError(f"the opportunities give zone {given.index[given.index.duplicated()][0]} more than once")
    invalid = given.index[~(given >= 0) | ~np.isfinite(given)]
    tables.warn(counts, "invalid_opportunities", invalid, "zone(s) with missing, infinite or negative opportunities: taken as none")  # fmt: skip
    given = given.where((given >= 0) & np.isfinite(given), 0.0)
    destinations = pd.unique(pairs["destination"])
    tables.warn(counts, "zones_without_opportunities", [z for z in destinations if z not in given.index],
                "zone(s) of destination not in the opportunities: taken as none")  # fmt: skip
    pairs["D"] = given.reindex(pairs["destination"]).fillna(0.0).to_numpy()
    short = []
    for key, one in pairs.groupby(groups, sort=False) if groups else [(None, pairs)]:
        # Every origin held should have a row to every other zone held, as an origin or a destination. A zone to
        # itself is not asked for: skims without it leave a zone's own opportunities out, by the user's choice.
        zones = set(one["origin"]) | set(one["destination"])
        between = one[one["origin"] != one["destination"]]
        expected = one["origin"].nunique() * (len(zones) - 1)
        if len(between) < expected:
            name = "" if key is None else " ".join(map(str, np.atleast_1d(key))) + ": "
            short.append(f"{name}{len(between)} of {expected} pairs of different zones")
    tables.warn(counts, "pairs_missing", short, "class and mode skims without every pair of their zones (a missing pair reaches nothing)")  # fmt: skip
    pairs.attrs["groups"] = groups
    return pairs


def _refuse_without_logsum(pairs, groups):
    """Refuse the skims when a class's and mode's rows (`groups`) have no logsum at all (`missing` on every row): the
    skims of a mode by shortest routes (`NO_LOGSUM`)."""
    if len(pairs) == 0:
        return
    every = pairs.groupby(groups, sort=False)["missing"].all().reset_index() if groups else pd.DataFrame({"missing": [bool(pairs["missing"].all())]})
    without = every[every["missing"].to_numpy(dtype=bool)]
    if len(without):
        named = f" of {', '.join(pd.unique(without['mode']))}" if "mode" in without.columns else ""
        raise ValueError(f"the skims{named} have no logsum: {NO_LOGSUM}")


def _per_zone(pairs, also=None):
    """The sum of `term` per class, mode and zone of origin, in the skims' order: `zone_id`, the groups,
    `accessibility` (and the first value of `also` per zone)."""
    groups = pairs.attrs["groups"]
    grouped = pairs.groupby([*groups, "origin"], sort=False)
    table = grouped["term"].sum().rename("accessibility").reset_index()
    if also is not None:
        table[also] = grouped[also].first().to_numpy()
    table = table.rename(columns={"origin": "zone_id"})
    return table[["zone_id", *groups, "accessibility", *([also] if also else [])]]
