"""Link times and class costs, from the links table's columns and a class's coefficients.

Everything is a cost: the cost of a link for a class and mode is the sum of coefficient times attribute. The
attributes are the mode's time in minutes and any numeric link column a coefficient names as `<mode>.<column>`.
Positive is worse. A time-only class has coefficient 1 on time and 0 elsewhere, so its cost is minutes.
"""

import numpy as np

from openmobinet import tables

#: The coefficient on each mode's time on a link.
TIME_COEFFICIENT = {"car": "car_drive_min", "bike": "bike_ride_min", "walk": "walk_min"}
#: The link column a class pays its `money_eur` coefficient on by car, when the links table has it.
TOLL_COLUMN = "toll_eur"


def pays_toll_by_money(network, classes, class_id, mode):
    """Whether the class's `money_eur` prices the links' `toll_eur` for `mode`. A toll is priced once: by car only,
    and not when the class gives its own coefficient `car.toll_eur`, which then prices the toll alone (given as
    0, it makes the toll free for the class)."""
    one = classes[class_id]["coefficients"]
    return mode == "car" and one["money_eur"] != 0.0 and TOLL_COLUMN in network._links.columns and f"car.{TOLL_COLUMN}" not in one


def _column(links, name):
    """A numeric link column as an array, all missing when the table does not have it."""
    if name not in links.columns:
        return np.full(len(links), np.nan)
    return links[name].to_numpy(dtype=float, na_value=np.nan)


def free_flow_min(network, mode):
    """The free-flow time of every link for `mode`, in minutes, in table order; missing (NaN) on a link that does
    not serve the mode.

    The column `<mode>_time_min` when given; else the link's length divided by the mode's speed: the column
    `<mode>_speed_km_h` when given, else for bike and walk the network's `bike_speed` or `walk_speed`.
    """
    links = network._links
    speed = _column(links, f"{mode}_speed_km_h")
    if mode in ("bike", "walk"):
        speed = np.where(np.isnan(speed), getattr(network, f"{mode}_speed"), speed)
    with np.errstate(divide="ignore", invalid="ignore"):
        from_speed = links["length_m"].to_numpy(dtype=float) / 1000.0 / speed * 60.0
    given = _column(links, f"{mode}_time_min")
    time = np.where(np.isnan(given), from_speed, given)
    return np.where(network._serves(mode), time, np.nan)


def link_time(free_flow, flow, capacity, alpha, beta):
    """The time of car links under flow, in minutes: t = t0 * (1 + alpha * (x / c) ** beta) (Bureau of Public
    Roads 1964), x the flow in car equivalents per hour and c the capacity in vehicles per hour. A link without a
    capacity (a missing value) has no congestion: its time is its free-flow time. Flow may exceed capacity. With
    beta = 0 the delay does not depend on the flow: t = t0 * (1 + alpha) even on an empty link. (A capacity is
    above zero: a network refuses a capacity of zero or less when it is read.)
    """
    flow, capacity = np.asarray(flow, dtype=float), np.asarray(capacity, dtype=float)
    with np.errstate(invalid="ignore"):
        delay = alpha * (flow / capacity) ** beta
    return free_flow * (1.0 + np.where(np.isnan(capacity), 0.0, delay))


def delay_parameters(links, link_ids, alpha, beta):
    """The capacity and the delay function's alpha and beta of each of `links` (rows of the links table; `link_ids`
    their ids): a link's own `bpr_alpha` and `bpr_beta` where given, else the run's `alpha` and `beta`. A link's
    own parameter below zero is refused by the link's name."""

    def column(name, default):
        if name not in links.columns:
            return np.full(len(links), float(default))
        values = links[name].to_numpy(dtype=float, na_value=np.nan)
        return np.where(np.isnan(values), default, values)

    own = {"bpr_alpha": column("bpr_alpha", alpha), "bpr_beta": column("bpr_beta", beta)}
    for name, values in own.items():
        if (values < 0).any():
            link = np.asarray(link_ids)[np.flatnonzero(values < 0)[0]]
            raise ValueError(f"links: the {name} of link '{link}' is below zero; it is zero or more")
    return column("capacity_veh_h", np.nan), own["bpr_alpha"], own["bpr_beta"]


def marginal_time(free_flow, flow, capacity, alpha, beta):
    """The time one more vehicle adds to the total time of a car link, in minutes: t(x) + x * t'(x), which for
    the delay function above is t0 * (1 + alpha * (beta + 1) * (x / c) ** beta). A system optimum is the
    equilibrium of travellers who each pay this instead of their own time.
    """
    return link_time(free_flow, flow, capacity, np.asarray(alpha, dtype=float) * (np.asarray(beta, dtype=float) + 1.0), beta)


def link_time_slope(free_flow, flow, capacity, alpha, beta):
    """How fast the time of a car link rises with its flow, in minutes per vehicle per hour: the derivative of the
    delay function, t0 * alpha * beta * (x / c) ** (beta - 1) / c. Zero on a link without a capacity."""
    flow, capacity = np.asarray(flow, dtype=float), np.asarray(capacity, dtype=float)
    alpha, beta = np.asarray(alpha, dtype=float), np.asarray(beta, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = free_flow * alpha * beta * (flow / capacity) ** (beta - 1.0) / capacity
    return np.where(np.isnan(capacity) | (beta == 0.0), 0.0, np.nan_to_num(slope, nan=0.0, posinf=0.0))


def marginal_time_slope(free_flow, flow, capacity, alpha, beta):
    """How fast the time one more vehicle adds to all (`marginal_time`) rises with the flow: the slope of the
    delay function with alpha * (beta + 1) for alpha."""
    return link_time_slope(free_flow, flow, capacity, np.asarray(alpha, dtype=float) * (np.asarray(beta, dtype=float) + 1.0), beta)


def time_integral(free_flow, flow, capacity, alpha, beta):
    """The integral of a car link's time from zero flow to `flow`, in vehicle minutes per hour:
    t0 * x * (1 + alpha / (beta + 1) * (x / c) ** beta). Its sum over the links is the objective that the user
    equilibrium minimises (Beckmann, McGuire and Winsten 1956).
    """
    flow = np.asarray(flow, dtype=float)
    return flow * link_time(free_flow, flow, capacity, np.asarray(alpha, dtype=float) / (np.asarray(beta, dtype=float) + 1.0), beta)


def fixed_cost(network, classes, class_id, mode):
    """The part of a class's link cost that does not depend on time, for every link in table order: the sum over
    the class's `<mode>.<column>` coefficients of coefficient times that column, plus, by car, `money_eur` times
    the column `toll_eur` (`pays_toll_by_money`). Infinite on a link the class is barred from. A missing attribute
    counts 0.
    """
    links = network._links
    one = classes[class_id]
    cost = np.zeros(len(links))
    for name, coefficient in one["coefficients"].items():
        attribute_mode, dot, column = name.partition(".")
        if dot and attribute_mode == mode and coefficient != 0.0:
            if column not in links.columns:
                raise ValueError(f"classes: class '{class_id}' has the coefficient '{name}', and the links have no column '{column}'")
            cost += coefficient * np.nan_to_num(tables.as_number(links, "links", column).to_numpy(), nan=0.0)
    if pays_toll_by_money(network, classes, class_id, mode):
        cost += one["coefficients"]["money_eur"] * np.nan_to_num(_column(links, TOLL_COLUMN), nan=0.0)
    cost[barred_links(links, classes, class_id)] = np.inf
    return cost


def barred_links(links, classes, class_id):
    """For each link of the links table `links`, in table order, whether the class is barred from it: true where
    its `barred` column is true (a missing value is false); all false for a class without one. A column the links
    lack raises a ValueError."""
    column = classes[class_id]["barred"]
    if column is None:
        return np.zeros(len(links), dtype=bool)
    if column not in links.columns:
        raise ValueError(f"classes: class '{class_id}' is barred by the column '{column}', and the links have none")
    return tables.as_flag(links, "links", column, default=False).to_numpy()


def other_cost(network, classes, class_id, mode, needed):
    """`fixed_cost`, but for a class that has no trip by the mode (`needed` false) zero everywhere: a column its
    coefficients or its barred links name may then be missing from the links without stopping the run."""
    if needed:
        return fixed_cost(network, classes, class_id, mode)
    return np.zeros(len(network._links))


def class_cost(network, classes, class_id, mode, time_min):
    """The cost of every link for a class and mode at the link times `time_min` (minutes, table order): the
    class's time coefficient times the time, plus `fixed_cost`. Infinite on a link the class is barred from or
    that does not serve the mode (a missing time).
    """
    coefficient = classes[class_id]["coefficients"][TIME_COEFFICIENT[mode]]
    cost = coefficient * np.asarray(time_min, dtype=float) + fixed_cost(network, classes, class_id, mode)
    return np.where(np.isnan(cost), np.inf, cost)


def mode_constant(classes, class_id, mode):
    """The class's alternative-specific constant (ASC) of `mode`, its coefficient `is_<mode>`. It is part of no cost
    and no logsum: only the choice of mode adds it, to the mode's logsum (`run`)."""
    return classes[class_id]["coefficients"][f"is_{mode}"]


def skim_column(column, taken):
    """The name a link column takes in a skims table: its own, or `link_<column>` when the table already has a
    column of that name (a link column called `cost`, for example)."""
    return f"link_{column}" if column in taken else column


def attribute_columns(network, classes, class_id, mode):
    """The link columns that enter the class's cost for `mode` beside time: those of its `<mode>.<column>`
    coefficients, then `toll_eur` when the class's `money_eur` prices it (`pays_toll_by_money`)."""
    one = classes[class_id]["coefficients"]
    names = [name.partition(".")[2] for name, value in one.items() if name.startswith(f"{mode}.") and value != 0.0]
    if pays_toll_by_money(network, classes, class_id, mode):
        names.append(TOLL_COLUMN)
    return names
