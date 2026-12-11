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

Each sum runs over every zone j of the skims, the zone itself included (at its zone-to-itself value); a pair
without a route (an infinite or missing value) reaches nothing. Contour and gravity count opportunities; the logsum
is a benefit in the unit of its column (larger is better): only its differences between two situations mean
something, since its level moves with the unit of D. Each measure returns one row per zone of origin, class and
mode: `zone_id`, `class_id`, `mode` and `accessibility`.
"""

import numpy as np
import pandas as pd

from openmobinet import tables

#: The columns that tell one class's and mode's skims from another's, where the skims have them.
GROUPS = ("class_id", "mode")


def contour(skims, opportunities, threshold, column="time_min"):
    """The opportunities each zone reaches within `threshold` (in the unit of `column`: minutes by default):
    A_i = sum_j D_j 1(c_ij <= T). A pair exactly at the threshold counts.

    `opportunities` is a Series (or a dict) of each zone's opportunities, indexed by `zone_id`; a zone it does not
    give has none. There is no default threshold: its value depends on the mode, the purpose and the place."""
    if threshold is None or np.isnan(float(threshold)):
        raise ValueError("contour: the threshold must be a number (minutes for time_min)")
    pairs = _pairs(skims, opportunities, column)
    c = pairs["c"].to_numpy()
    pairs["term"] = np.where(np.isfinite(c) & (c <= threshold), pairs["D"], 0.0)  # a pair without a route: never
    return _per_zone(pairs)


def gravity(skims, opportunities, decay, column="time_min"):
    """The opportunities each zone reaches, each weighed by how far it is: A_i = sum_j D_j exp(-beta c_ij), beta the
    `decay` per unit of `column` (per minute by default). At no decay it counts every opportunity reached.
    There is no default decay: its value depends on the mode, the purpose and the place."""
    beta = _decay(decay, "gravity", 0.0)
    pairs = _pairs(skims, opportunities, column)
    reached = np.isfinite(pairs["c"].to_numpy())
    pairs["term"] = np.where(reached, pairs["D"] * np.exp(-beta * np.where(reached, pairs["c"], 0.0)), 0.0)
    return _per_zone(pairs)


def logsum(skims, opportunities, decay, column="logsum"):
    """The expected benefit of a destination choice among the zones: A_i = (1 / beta) ln sum_j D_j exp(-beta c_ij),
    beta the `decay` per unit of `column` (by default each pair's logsum over its routes, in the class's cost units:
    divide by the class's time coefficient for minutes, by `money_eur` for euros). Larger is better. A zone that
    reaches no opportunity has minus infinity.

    It is a nested logit whose nest parameter is beta times the route choice's `nest_scale` when `column` is the
    route logsum; that is consistent with random utility only when the product is at most 1."""
    beta = _decay(decay, "logsum", None)
    pairs = _pairs(skims, opportunities, column)
    usable = np.isfinite(pairs["c"].to_numpy()) & (pairs["D"].to_numpy() > 0)
    # The least usable cost of each zone of origin, m_i, is taken out before the exponential and added back after:
    # A_i = (1 / beta) ln sum_j D_j exp(-beta (c_ij - m_i)) - m_i, so that zones far away do not round to zero.
    pairs["c_usable"] = np.where(usable, pairs["c"], np.inf)
    least = pairs.groupby([*pairs.attrs["groups"], "origin"], sort=False)["c_usable"].transform("min").to_numpy()
    pairs["term"] = np.where(usable, pairs["D"] * np.exp(-beta * (pairs["c_usable"] - np.where(usable, least, 0.0))), 0.0)
    pairs["least"] = least
    table = _per_zone(pairs, also="least")
    with np.errstate(divide="ignore"):
        table["accessibility"] = np.log(table["accessibility"]) / beta - table.pop("least")
    table.loc[~np.isfinite(table["accessibility"]), "accessibility"] = -np.inf
    tables.warn({}, "no_opportunity_reached", table.loc[np.isneginf(table["accessibility"]), "zone_id"],
                "zone(s) of origin reach no opportunity: their logsum is minus infinity")  # fmt: skip
    return table


def lorenz(values, weights=None):
    """The Lorenz curve of `values` over zones: the zones sorted from the least value, the cumulative share of their
    weight (`weight_share`; with no weights, each zone counts once) against the cumulative share of the value
    (`value_share`, the value times the weight), from (0, 0) to (1, 1). A missing value or weight leaves its zone
    out; a negative weight too."""
    x, w = _values(values, weights)
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    total_weight, total_value = w.sum(), (w * x).sum()
    weight_share = np.concatenate([[0.0], np.cumsum(w) / total_weight])
    value_share = np.concatenate([[0.0], np.cumsum(w * x) / total_value]) if total_value != 0 else weight_share.copy()
    return pd.DataFrame({"weight_share": weight_share, "value_share": value_share})


def gini(values, weights=None):
    """The Gini coefficient of `values` over zones: 0 when every zone has the same value, (n - 1) / n when one zone
    of n holds it all. It is one minus twice the area under the Lorenz curve, taken as straight lines between its
    points: G = 1 - sum_k (X_k - X_(k-1)) (Y_k + Y_(k-1)), X the weight's and Y the value's cumulative share. Without
    weights it is G = sum_i (2i - n - 1) A_(i) / (n sum A), A sorted from the least; with weights, Gini's mean
    absolute difference over pairs of zones, each pair weighed by the product of their weights, over twice the mean. With negative values
    it is no longer between 0 and 1 (warned)."""
    return gini_of(lorenz(values, weights))


def gini_of(curve):
    """The Gini coefficient of a Lorenz curve (`lorenz`): G = 1 - sum_k (X_k - X_(k-1)) (Y_k + Y_(k-1))."""
    p, q = curve["weight_share"].to_numpy(), curve["value_share"].to_numpy()
    return float(1.0 - np.sum((p[1:] - p[:-1]) * (q[1:] + q[:-1])))


def _values(values, weights):
    """The values and weights as two arrays of floats, aligned on the values' index when both are Series, with the
    zones left out whose value or weight is missing or whose weight is negative (each warned once)."""
    names = values.index if isinstance(values, pd.Series) else None
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    if weights is None:
        w = np.ones(len(x))
    elif isinstance(weights, pd.Series) and names is not None:
        w = pd.to_numeric(weights.reindex(names), errors="coerce").to_numpy(dtype=float)
    else:
        w = pd.to_numeric(pd.Series(weights), errors="coerce").to_numpy(dtype=float)
        if len(w) != len(x):
            raise ValueError(f"lorenz, gini: {len(w)} weights for {len(x)} values")
    labels = np.asarray(names if names is not None else np.arange(len(x)), dtype=object)
    counts = {}
    missing = np.isnan(x) | np.isnan(w)
    tables.warn(counts, "missing_values", labels[missing], "zone(s) with a missing value or weight: left out")
    negative = ~missing & (w < 0)
    tables.warn(counts, "negative_weights", labels[negative], "zone(s) with a negative weight: left out")
    keep = ~missing & ~negative
    tables.warn(counts, "negative_values", labels[keep & (x < 0)], "zone(s) with a negative value: the Gini coefficient is no longer between 0 and 1")  # fmt: skip
    if not keep.any() or w[keep].sum() <= 0:
        raise ValueError("lorenz, gini: no zone with a value and a positive weight")
    return x[keep], w[keep]


def _decay(decay, measure, least):
    """The decay beta as a float: a number; for gravity a negative one is warned, for the logsum it must be above 0."""
    beta = float(decay) if decay is not None else np.nan
    if not np.isfinite(beta) or (least is None and beta <= 0):
        raise ValueError(f"{measure}: the decay must be a finite number" + (" above 0" if least is None else ""))
    if least is not None and beta < least:
        tables.warn({}, "negative_decay", [beta], "decay below zero: farther opportunities weigh more")
    return beta


def _pairs(skims, opportunities, column):
    """One row per pair of the skims: its groups (`class_id`, `mode` where the skims have them), `origin`,
    `destination`, its value `c` of `column` (infinite where missing: no route) and its destination's
    opportunities `D` (zero where not given, warned). Warns when a class and mode lack pairs."""
    absent = [name for name in ("origin", "destination", column) if name not in skims.columns]
    if absent:
        raise ValueError(f"the skims have no column {', '.join(absent)}")
    groups = [name for name in GROUPS if name in skims.columns]
    pairs = pd.DataFrame({name: skims[name].to_numpy() for name in groups})
    pairs["origin"] = tables.as_text(skims["origin"]).to_numpy()
    pairs["destination"] = tables.as_text(skims["destination"]).to_numpy()
    c = pd.to_numeric(skims[column], errors="coerce").to_numpy(dtype=float)
    pairs["c"] = np.where(np.isnan(c), np.inf, c)
    given = pd.Series(opportunities, dtype=float) if not isinstance(opportunities, pd.Series) else opportunities
    given = pd.Series(pd.to_numeric(given, errors="coerce").to_numpy(dtype=float), index=tables.as_text(pd.Series(given.index)).to_numpy())
    counts = {}
    invalid = given.index[~(given >= 0)]
    tables.warn(counts, "invalid_opportunities", invalid, "zone(s) with missing or negative opportunities: taken as none")
    given = given.where(given >= 0, 0.0)
    destinations = pd.unique(pairs["destination"])
    tables.warn(counts, "zones_without_opportunities", [z for z in destinations if z not in given.index],
                "zone(s) of destination not in the opportunities: taken as none")  # fmt: skip
    pairs["D"] = given.reindex(pairs["destination"]).fillna(0.0).to_numpy()
    short = []
    for key, one in pairs.groupby(groups, sort=False) if groups else [((), pairs)]:
        expected = one["origin"].nunique() * one["destination"].nunique()
        if len(one.drop_duplicates(["origin", "destination"])) < expected:
            short.append(f"{' '.join(map(str, np.atleast_1d(key)))}: {len(one)} of {expected} pairs".strip())
    tables.warn(counts, "pairs_missing", short, "class and mode skims without every pair of their zones (a missing pair reaches nothing)")  # fmt: skip
    pairs.attrs["groups"] = groups
    return pairs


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
