"""Accessibility: the contour, gravity and logsum measures of Geurs and van Wee (2004) from a skims table, and the
Lorenz curve and Gini coefficient of a value over zones. Every expected value is worked out by hand in its comment,
or comes from networkx or from a formula written out in the test (the lecture's sorted form of the Gini coefficient,
its mean difference over pairs, the area under the Lorenz curve by trapezoids)."""

import math
import warnings

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import openmobinet as omn
from openmobinet import accessibility

# Three zones; the minutes between them (None: no route). B reaches no route to C.
MINUTES = {
    ("A", "A"): 2.0, ("A", "B"): 10.0, ("A", "C"): 20.0,
    ("B", "A"): 10.0, ("B", "B"): 3.0, ("B", "C"): None,
    ("C", "A"): 20.0, ("C", "B"): 15.0, ("C", "C"): 4.0,
}  # fmt: skip
OPPORTUNITIES = pd.Series({"A": 100.0, "B": 50.0, "C": 10.0})


def skims_of(minutes=MINUTES, class_id="c", mode="car", per_minute=0.1):
    """A skims table of one class and mode: `time_min` the minutes (missing without a route), `cost` and `logsum`
    the minutes times `per_minute` (infinite without a route), as `omn.skim` gives them."""
    rows = []
    for (origin, destination), t in minutes.items():
        cost = math.inf if t is None else per_minute * t
        rows.append({"origin": origin, "destination": destination, "class_id": class_id, "mode": mode, "cost": cost,
                     "logsum": cost, "time_min": np.nan if t is None else t})  # fmt: skip
    return pd.DataFrame(rows)


def by_zone(table):
    return table.set_index("zone_id")["accessibility"].to_dict()


def quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return function(*args, **kwargs)


# --- Contour ---


def test_a_contour_counts_the_opportunities_within_the_threshold():
    # T = 12 min: A reaches A (2) and B (10): 150; B reaches A (10) and B (3): 150; C reaches only C (4): 10.
    result = accessibility.contour(skims_of(), OPPORTUNITIES, 12.0)
    assert by_zone(result) == {"A": 150.0, "B": 150.0, "C": 10.0}


def test_a_pair_exactly_at_the_threshold_counts():
    # T = 15 min: C reaches B at exactly 15 min and C itself: 50 + 10 = 60.
    assert by_zone(accessibility.contour(skims_of(), OPPORTUNITIES, 15.0))["C"] == 60.0


def test_below_every_trip_to_another_zone_a_zone_reaches_its_own_opportunities():
    # T = 5 min: each zone reaches only itself (2, 3 and 4 min): its own opportunities.
    assert by_zone(accessibility.contour(skims_of(), OPPORTUNITIES, 5.0)) == {"A": 100.0, "B": 50.0, "C": 10.0}


def test_a_pair_without_a_route_is_never_within_the_threshold():
    # T infinite: B reaches A and B, never C (no route): 150.
    assert by_zone(accessibility.contour(skims_of(), OPPORTUNITIES, math.inf))["B"] == 150.0


def test_each_class_and_mode_has_its_own_accessibility():
    # Class "slow" takes twice the minutes: at T = 12 min its A reaches only A (4 min): 100.
    slow = skims_of({pair: None if t is None else 2 * t for pair, t in MINUTES.items()}, class_id="slow")
    result = accessibility.contour(pd.concat([skims_of(), slow]), OPPORTUNITIES, 12.0)
    assert result.set_index(["class_id", "zone_id"]).loc[("slow", "A"), "accessibility"] == 100.0


def test_a_zone_missing_from_the_opportunities_counts_none():
    # Without C's opportunities, C reaches B (15) and C (4) at T = 15 min: 50.
    result = quiet(accessibility.contour, skims_of(), OPPORTUNITIES.drop("C"), 15.0)
    assert by_zone(result)["C"] == 50.0


def test_a_zone_missing_from_the_opportunities_is_warned_once_and_counted():
    with pytest.warns(omn.TableWarning, match="zones_without_opportunities: 1 "):
        accessibility.contour(skims_of(), OPPORTUNITIES.drop("C"), 15.0)


def test_skims_without_every_pair_are_warned_with_the_pairs_they_hold():
    skims = skims_of()
    skims = skims[~((skims["origin"] == "A") & (skims["destination"] == "C"))]
    with pytest.warns(omn.TableWarning, match="pairs_missing: 1 .*8 of 9"):
        accessibility.contour(skims, OPPORTUNITIES, 12.0)


# --- Gravity (potential) ---


def test_gravity_weighs_each_zones_opportunities_by_the_exponential_of_its_minutes():
    # beta = 0.1 per minute: A = 100 e^-0.2 + 50 e^-1 + 10 e^-2; B = 100 e^-1 + 50 e^-0.3 (no route to C);
    # C = 100 e^-2 + 50 e^-1.5 + 10 e^-0.4.
    expected = {
        "A": 100 * math.exp(-0.2) + 50 * math.exp(-1.0) + 10 * math.exp(-2.0),
        "B": 100 * math.exp(-1.0) + 50 * math.exp(-0.3),
        "C": 100 * math.exp(-2.0) + 50 * math.exp(-1.5) + 10 * math.exp(-0.4),
    }
    result = by_zone(accessibility.gravity(skims_of(), OPPORTUNITIES, 0.1))
    assert result == pytest.approx(expected, rel=1e-12)


def test_gravity_without_decay_is_every_opportunity_a_zone_reaches():
    # beta = 0: A and C reach all three zones, 160; B reaches A and B, 150 (no route to C, even at no decay).
    assert by_zone(accessibility.gravity(skims_of(), OPPORTUNITIES, 0.0)) == {"A": 160.0, "B": 150.0, "C": 160.0}


def test_the_column_given_is_the_cost_that_decays():
    # On `cost` (0.1 per minute) at beta = 1 per cost unit, A = 100 e^-0.2 + 50 e^-1 + 10 e^-2, as 0.1 per minute.
    result = by_zone(accessibility.gravity(skims_of(), OPPORTUNITIES, 1.0, column="cost"))
    assert result["A"] == pytest.approx(100 * math.exp(-0.2) + 50 * math.exp(-1.0) + 10 * math.exp(-2.0), rel=1e-12)


# --- Logsum ---


def test_the_logsum_is_the_log_of_the_opportunities_weighted_by_cost_over_beta():
    # From A: A at cost 0, B at cost ln 3, one opportunity each, beta = 1: ln(1 + 1/3) = ln(4/3).
    skims = pd.DataFrame({"origin": ["A", "A"], "destination": ["A", "B"], "logsum": [0.0, math.log(3.0)]})
    result = by_zone(accessibility.logsum(skims, pd.Series({"A": 1.0, "B": 1.0}), 1.0))
    assert result["A"] == pytest.approx(math.log(4.0 / 3.0), rel=1e-12)


def test_the_logsum_weighs_each_destination_by_its_opportunities():
    # Two destinations at cost 0 with 3 and 1 opportunities, beta = 1: ln(3 + 1) = ln 4 (ln 2 if each counted once).
    skims = pd.DataFrame({"origin": ["A", "A"], "destination": ["A", "B"], "logsum": [0.0, 0.0]})
    result = by_zone(accessibility.logsum(skims, pd.Series({"A": 3.0, "B": 1.0}), 1.0))
    assert result["A"] == pytest.approx(math.log(4.0), rel=1e-12)


def test_the_logsum_is_in_the_units_of_its_column():
    # One zone, e opportunities at cost 3, beta = 0.5: (1 / 0.5) ln(e * e^-1.5) = 2 * (1 - 1.5) = -1 cost unit.
    skims = pd.DataFrame({"origin": ["A"], "destination": ["B"], "logsum": [3.0]})
    result = by_zone(accessibility.logsum(skims, pd.Series({"B": math.e}), 0.5))
    assert result["A"] == pytest.approx(-1.0, rel=1e-12)


def test_the_logsum_of_a_zone_far_away_is_exact():
    # One opportunity at 2 000 cost units, beta = 1: ln(e^-2000) = -2 000 (e^-2000 itself is below a float's range).
    skims = pd.DataFrame({"origin": ["A"], "destination": ["B"], "logsum": [2000.0]})
    assert by_zone(accessibility.logsum(skims, pd.Series({"B": 1.0}), 1.0))["A"] == pytest.approx(-2000.0, rel=1e-12)


def test_a_zone_that_reaches_no_opportunity_has_a_logsum_of_minus_infinity():
    # B reaches only A and B; with opportunities only in C, B reaches none: ln 0 = minus infinity.
    result = quiet(accessibility.logsum, skims_of(), pd.Series({"C": 10.0}), 1.0)
    assert by_zone(result)["B"] == -math.inf


def test_a_logsum_without_decay_is_refused():
    with pytest.raises(ValueError, match="decay"):
        accessibility.logsum(skims_of(), OPPORTUNITIES, 0.0)


# --- On DOTNET, against networkx ---


def test_dotnet_contour_counts_what_networkx_reaches_within_the_threshold():
    # Every pair's free-flow minutes by networkx on the car links (length over speed); a zone to itself half the
    # minutes to its nearest zone (`intrazonal_share` 0.5; the class is time-only, so nearest by cost is nearest by
    # time); the opportunities are the trips each zone attracts. T = 6.5 min (DOTNET's minutes are multiples of 1.2).
    case = omn.case("dotnet")
    links = case.network.links
    links = links[links["modes"].str.split(";").apply(lambda modes: "car" in modes)]
    graph = nx.DiGraph()
    for row in links.itertuples():
        minutes = row.length_m / 1000.0 / row.car_speed_km_h * 60.0
        if not graph.has_edge(row.upstream, row.downstream) or graph[row.upstream][row.downstream]["weight"] > minutes:
            graph.add_edge(row.upstream, row.downstream, weight=minutes)
    zones = case.network.zones.set_index("zone_id")["node_id"]
    attracted = case.demand.table.groupby("destination")["trips_per_h"].sum()
    threshold, expected = 6.5, {}
    for zone, node in zones.items():
        reach = nx.single_source_dijkstra_path_length(graph, node)
        times = {other: reach[zones[other]] for other in zones.index if other != zone and zones[other] in reach}
        times[zone] = 0.5 * min(times.values())
        assert all(abs(t - threshold) > 1e-6 for t in times.values())
        expected[zone] = sum(attracted.get(other, 0.0) for other, t in times.items() if t <= threshold)
    result = accessibility.contour(omn.skim(case.network, mode="car"), attracted, threshold)
    assert by_zone(result) == pytest.approx(expected, rel=1e-12)


# --- Gini coefficient and Lorenz curve ---


def test_the_gini_of_equal_values_is_zero():
    assert accessibility.gini([1.0, 1.0, 1.0]) == pytest.approx(0.0, abs=1e-15)


def test_the_gini_of_one_zone_holding_everything_among_three_is_two_thirds():
    assert accessibility.gini([0.0, 0.0, 1.0]) == pytest.approx(2.0 / 3.0, rel=1e-12)


def test_the_gini_is_the_lectures_sorted_formula():
    # G = sum over i of (2i - n - 1) x_(i) / (n sum x), x sorted from the least, i from 1.
    x = np.random.default_rng(5).uniform(0.0, 100.0, 25)
    s, n = np.sort(x), len(x)
    expected = float(np.sum((2 * np.arange(1, n + 1) - n - 1) * s) / (n * s.sum()))
    assert accessibility.gini(x) == pytest.approx(expected, rel=1e-12)


def test_a_weighted_gini_is_the_mean_difference_over_pairs_of_weighted_zones():
    # G = sum over i, j of w_i w_j |x_i - x_j| / (2 W^2 mean), the mean weighted by w: a double loop.
    rng = np.random.default_rng(7)
    x, w = rng.uniform(0.0, 50.0, 12), rng.integers(1, 6, 12).astype(float)
    pairs = sum(w[i] * w[j] * abs(x[i] - x[j]) for i in range(12) for j in range(12))
    expected = pairs / (2 * w.sum() ** 2 * (np.sum(w * x) / w.sum()))
    assert accessibility.gini(x, weights=w) == pytest.approx(expected, rel=1e-12)


def test_a_weight_of_two_counts_a_zone_twice():
    # (0, 1) with weights (2, 1) is (0, 0, 1): 2/3.
    assert accessibility.gini([0.0, 1.0], weights=[2.0, 1.0]) == pytest.approx(2.0 / 3.0, rel=1e-12)


def test_a_missing_value_is_left_out():
    assert quiet(accessibility.gini, [1.0, np.nan, 1.0]) == pytest.approx(0.0, abs=1e-15)


def test_a_missing_value_is_warned_once_and_counted():
    with pytest.warns(omn.TableWarning, match="missing_values: 1 "):
        accessibility.gini([1.0, np.nan, 1.0])


def test_the_lorenz_curve_of_one_zone_holding_everything_among_three():
    curve = accessibility.lorenz([0.0, 1.0, 0.0])
    assert curve["weight_share"].tolist() == pytest.approx([0.0, 1 / 3, 2 / 3, 1.0], rel=1e-12)
    assert curve["value_share"].tolist() == pytest.approx([0.0, 0.0, 0.0, 1.0], abs=1e-15)


def test_a_weighted_lorenz_curve_steps_by_the_weights():
    # Values (3, 1) with weights (1, 3): sorted 1 (weight 3) then 3 (weight 1); the weight's shares 0, 3/4, 1; the
    # value's (value times weight) 0, 3/6, 1.
    curve = accessibility.lorenz([3.0, 1.0], weights=[1.0, 3.0])
    assert curve["weight_share"].tolist() == pytest.approx([0.0, 0.75, 1.0], rel=1e-12)
    assert curve["value_share"].tolist() == pytest.approx([0.0, 0.5, 1.0], rel=1e-12)


def test_twice_the_area_under_the_lorenz_curve_is_one_minus_the_lectures_gini():
    x = np.random.default_rng(11).uniform(0.0, 10.0, 30)
    s, n = np.sort(x), len(x)
    gini = float(np.sum((2 * np.arange(1, n + 1) - n - 1) * s) / (n * s.sum()))
    curve = accessibility.lorenz(x)
    p, q = curve["weight_share"].to_numpy(), curve["value_share"].to_numpy()
    area = float(np.sum((p[1:] - p[:-1]) * (q[1:] + q[:-1]) / 2.0))
    assert 2.0 * area == pytest.approx(1.0 - gini, rel=1e-12)


def test_the_lorenz_figure_draws_the_curves_points():
    ax = omn.plot.lorenz([0.0, 1.0, 0.0])
    (line,) = [line for line in ax.get_lines() if line.get_gid() == "lorenz"]
    assert line.get_xdata().tolist() == pytest.approx([0.0, 1 / 3, 2 / 3, 1.0], rel=1e-12)
    assert line.get_ydata().tolist() == pytest.approx([0.0, 0.0, 0.0, 1.0], abs=1e-15)


def test_the_lorenz_figure_names_each_curve_with_its_gini():
    ax = omn.plot.lorenz([0.0, 1.0, 0.0], label="car")
    assert "car: Gini 0.667" in [text.get_text() for text in ax.get_legend().get_texts()]
