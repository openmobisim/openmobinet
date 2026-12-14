"""Accessibility: the contour, gravity and logsum measures of Geurs and van Wee (2004) from a skims table, and the
Lorenz curve and Gini coefficient of a value over zones. Every expected value is worked out by hand in its comment,
or comes from networkx or from a formula written out in the test (the sorted formula of the Gini coefficient, its
mean difference over pairs, the area under the Lorenz curve by trapezoids)."""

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


def only_warning(name, function, *args, **kwargs):
    """The one warning that the call shows, checked to be the warning `name`; its message."""
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        function(*args, **kwargs)
    messages = [str(w.message) for w in shown if issubclass(w.category, omn.TableWarning)]
    assert len(messages) == 1 and messages[0].startswith(f"{name}: "), messages
    return messages[0]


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
    # Without C's opportunities, C reaches B (15) and C (4) at T = 16 min: 50.
    result = quiet(accessibility.contour, skims_of(), OPPORTUNITIES.drop("C"), 16.0)
    assert by_zone(result)["C"] == 50.0


def test_a_zone_missing_from_the_opportunities_is_warned_once_and_counted():
    message = only_warning("zones_without_opportunities", accessibility.contour, skims_of(), OPPORTUNITIES.drop("C"), 16.0)
    assert message.startswith("zones_without_opportunities: 1 ")


def test_skims_without_every_pair_are_warned_with_the_pairs_they_hold():
    skims = skims_of()
    skims = skims[~((skims["origin"] == "A") & (skims["destination"] == "C"))]
    # A to C missing: 5 of the 6 pairs of different zones.
    assert "5 of 6 pairs" in only_warning("pairs_missing", accessibility.contour, skims, OPPORTUNITIES, 12.0)


def test_skims_without_a_zone_as_destination_are_warned():
    # No row to C: A, B and C as origins with three zones among them, 4 of the 6 pairs of different zones.
    skims = skims_of()
    skims = skims[skims["destination"] != "C"]
    assert "4 of 6 pairs" in only_warning("pairs_missing", accessibility.contour, skims, OPPORTUNITIES, 12.0)


def test_skims_without_a_zone_to_itself_leave_its_own_opportunities_out():
    # Without the rows of a zone to itself, at T = 12 min A reaches B (10) only: 50; B reaches A (10): 100.
    skims = skims_of()
    skims = skims[skims["origin"] != skims["destination"]]
    assert by_zone(accessibility.contour(skims, OPPORTUNITIES, 12.0)) == {"A": 50.0, "B": 100.0, "C": 0.0}


def test_skims_without_a_zone_to_itself_are_not_warned():
    skims = skims_of()
    skims = skims[skims["origin"] != skims["destination"]]
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        accessibility.contour(skims, OPPORTUNITIES, 12.0)
    assert [str(w.message) for w in shown] == []


def test_a_pair_given_twice_counts_once():
    # A to B given twice: A still reaches A and B at T = 12 min, 150.
    skims = skims_of()
    skims = pd.concat([skims, skims[(skims["origin"] == "A") & (skims["destination"] == "B")]])
    assert by_zone(quiet(accessibility.contour, skims, OPPORTUNITIES, 12.0))["A"] == 150.0


def test_invalid_opportunities_are_taken_as_none():
    # B's opportunities negative: A reaches A (2) and B (10) at T = 12 min, 100 + 0.
    result = quiet(accessibility.contour, skims_of(), pd.Series({"A": 100.0, "B": -5.0, "C": 10.0}), 12.0)
    assert by_zone(result)["A"] == 100.0


def test_invalid_opportunities_are_warned():
    opportunities = pd.Series({"A": 100.0, "B": -5.0, "C": 10.0})
    only_warning("invalid_opportunities", accessibility.contour, skims_of(), opportunities, 12.0)


def test_zone_ids_given_as_numbers_match_the_skims_zone_ids():
    # Zones 1 and 2 (1 to 2: 10 min); opportunities by the numbers 1 and 2: zone 1 reaches both at T = 12, 150.
    skims = pd.DataFrame({"origin": ["1", "1", "2", "2"], "destination": ["1", "2", "1", "2"], "time_min": [2.0, 10.0, 10.0, 3.0]})
    assert by_zone(accessibility.contour(skims, pd.Series({1: 100.0, 2: 50.0}), 12.0))["1"] == 150.0


def test_opportunities_that_give_a_zone_twice_are_refused():
    with pytest.raises(ValueError, match="more than once"):
        accessibility.contour(skims_of(), pd.Series([1.0, 2.0], index=["A", "A"]), 12.0)


def test_a_missing_threshold_is_refused():
    with pytest.raises(ValueError, match="threshold"):
        accessibility.contour(skims_of(), OPPORTUNITIES, None)


def test_skims_without_the_column_asked_for_are_refused():
    with pytest.raises(ValueError, match="no column length_m"):
        accessibility.contour(skims_of(), OPPORTUNITIES, 12.0, column="length_m")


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


def test_a_negative_decay_is_warned():
    only_warning("negative_decay", accessibility.gravity, skims_of(), OPPORTUNITIES, -0.1)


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
    # One zone, e opportunities at cost 3 (A to itself without a route), beta = 0.5: (1 / 0.5) ln(e * e^-1.5) = -1.
    skims = pd.DataFrame({"origin": ["A", "A"], "destination": ["A", "B"], "logsum": [math.inf, 3.0]})
    result = by_zone(accessibility.logsum(skims, pd.Series({"A": 0.0, "B": math.e}), 0.5))
    assert result["A"] == pytest.approx(-1.0, rel=1e-12)


def test_the_logsum_of_a_zone_far_away_is_exact():
    # One opportunity at 2 000 cost units (A to itself without a route), beta = 1: ln(e^-2000) = -2 000 (e^-2000
    # itself is below a float's range).
    skims = pd.DataFrame({"origin": ["A", "A"], "destination": ["A", "B"], "logsum": [math.inf, 2000.0]})
    assert by_zone(accessibility.logsum(skims, pd.Series({"A": 0.0, "B": 1.0}), 1.0))["A"] == pytest.approx(-2000.0, rel=1e-12)


def test_a_zone_that_reaches_no_opportunity_has_a_logsum_of_minus_infinity():
    # B reaches only A and B; with opportunities only in C, B reaches none: ln 0 = minus infinity.
    result = quiet(accessibility.logsum, skims_of(), pd.Series({"C": 10.0}), 1.0)
    assert by_zone(result)["B"] == -math.inf


def test_a_zone_that_reaches_no_opportunity_is_warned():
    only_warning("no_opportunity_reached", accessibility.logsum, skims_of(), pd.Series({"A": 0.0, "B": 0.0, "C": 10.0}), 1.0)


def test_a_logsum_with_a_negative_decay_is_computed():
    # One opportunity at cost 2 (A to itself without a route), beta = -1: (1 / -1) ln(e^2) = -2.
    skims = pd.DataFrame({"origin": ["A", "A"], "destination": ["A", "B"], "logsum": [math.inf, 2.0]})
    assert by_zone(quiet(accessibility.logsum, skims, pd.Series({"B": 1.0}), -1.0))["A"] == pytest.approx(-2.0, rel=1e-12)


def test_a_logsum_without_decay_is_refused():
    with pytest.raises(ValueError, match="decay"):
        accessibility.logsum(skims_of(), OPPORTUNITIES, 0.0)


def skims_of_a_run_by_due():
    """The skims of a run whose cars take the DUE: zones A and B, a car link each way of 10 min and 1 000 veh/h, 100
    cars from A to B and back, every pair skimmed."""
    nodes = pd.DataFrame({"node_id": ["A", "B"], "x_m": [0.0, 3000.0], "y_m": 0.0})
    links = pd.DataFrame({"link_id": ["ab", "ba"], "upstream": ["A", "B"], "downstream": ["B", "A"], "modes": "car", "length_m": 3000.0,
                          "car_time_min": 10.0, "capacity_veh_h": 1000.0})  # fmt: skip
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["A", "B"], "node_id": ["A", "B"]}))
    rows = pd.DataFrame({"origin": ["A", "B"], "destination": ["B", "A"], "class_id": "everyone", "modes": "car", "trips_per_h": 100.0})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.run(network, omn.Demand.from_table(rows, network), routes={"car": "shortest"}, skim_pairs="all").skims


# A logsum belongs to a choice of route by a logit: cars under the DUE take the cheapest route
# and have none, so a measure of their logsum is refused, saying why and what to do instead.
def test_the_logsum_of_cars_under_the_due_is_refused_saying_why():
    with pytest.raises(ValueError, match=r"of car have no logsum: a logsum belongs to a mode whose routes are chosen by a logit.*column='cost'"):
        accessibility.logsum(skims_of_a_run_by_due(), OPPORTUNITIES, 1.0)


def test_a_gravity_measure_of_the_logsum_of_cars_under_the_due_is_refused_too():
    with pytest.raises(ValueError, match="of car have no logsum"):
        accessibility.gravity(skims_of_a_run_by_due(), OPPORTUNITIES, 1.0, column="logsum")


def test_a_contour_measure_of_the_logsum_of_cars_under_the_due_is_refused_too():
    with pytest.raises(ValueError, match="of car have no logsum"):
        accessibility.contour(skims_of_a_run_by_due(), OPPORTUNITIES, 15.0, column="logsum")


# --- On DOTNET, against networkx ---


def test_dotnet_contour_counts_what_networkx_reaches_within_the_threshold():
    # Every pair's free-flow minutes by networkx on the car links (length over speed); a zone to itself half the
    # minutes to its nearest zone (`intrazonal_factor` 0.5; the class is time-only, so nearest by cost is nearest by
    # time); the opportunities are the trips each zone attracts. T = 6.5 min, no pair's minutes within 1e-6 of it.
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


def test_the_gini_is_the_sorted_formula():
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
    assert only_warning("missing_values", accessibility.gini, [1.0, np.nan, 1.0]).startswith("missing_values: 1 ")


def test_an_infinite_value_is_left_out():
    assert quiet(accessibility.gini, [1.0, math.inf, 1.0]) == pytest.approx(0.0, abs=1e-15)


def test_a_negative_weight_is_left_out():
    # (0, 1, 5) with weights (1, 1, -2): 5 is left out; the Gini of (0, 1) is (-1 * 0 + 1 * 1) / (2 * 1) = 1/2.
    assert quiet(accessibility.gini, [0.0, 1.0, 5.0], weights=[1.0, 1.0, -2.0]) == pytest.approx(0.5, rel=1e-12)


def test_a_negative_weight_is_warned():
    only_warning("negative_weights", accessibility.gini, [0.0, 1.0, 5.0], weights=[1.0, 1.0, -2.0])


def test_weights_are_matched_to_the_values_by_zone():
    # Values a 1, b 2, c 3; weights by zone a 5, b 2, c 1 (given in another order). The pairs: 2 (5*2*1 + 5*1*2 +
    # 2*1*1) = 44; W = 8; the weighted mean (5 + 4 + 3) / 8 = 1.5: G = 44 / (2 * 64 * 1.5) = 11/48.
    values = pd.Series({"a": 1.0, "b": 2.0, "c": 3.0})
    assert accessibility.gini(values, weights={"c": 1.0, "a": 5.0, "b": 2.0}) == pytest.approx(11.0 / 48.0, rel=1e-12)


def test_every_value_zero_is_equal():
    assert accessibility.gini([0.0, 0.0, 0.0]) == 0.0


def test_values_that_sum_to_zero_without_being_all_zero_have_no_gini():
    # (-1, 1): the mean is 0, so the coefficient (a difference over twice the mean) does not exist.
    assert math.isnan(quiet(accessibility.gini, [-1.0, 1.0]))


def test_values_that_sum_to_zero_are_warned():
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        accessibility.gini([-1.0, 1.0])
    assert [str(w.message).split(":")[0] for w in shown] == ["negative_values", "zero_total"]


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


def test_twice_the_area_under_the_lorenz_curve_is_one_minus_the_sorted_formulas_gini():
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


def test_the_lorenz_figure_with_weights_draws_the_weighted_curve():
    # As the weighted curve above: (0, 0.75, 1) against (0, 0.5, 1).
    ax = omn.plot.lorenz([3.0, 1.0], weights=[1.0, 3.0])
    (line,) = [line for line in ax.get_lines() if line.get_gid() == "lorenz"]
    assert line.get_xdata().tolist() == pytest.approx([0.0, 0.75, 1.0], rel=1e-12)
    assert line.get_ydata().tolist() == pytest.approx([0.0, 0.5, 1.0], rel=1e-12)


def test_the_lorenz_figure_with_weights_names_its_weighted_gini():
    # 1 - (0.75 (0 + 0.5) + 0.25 (0.5 + 1)) = 1 - 0.75 = 0.25.
    ax = omn.plot.lorenz([3.0, 1.0], weights=[1.0, 3.0], label="bike")
    assert "bike: Gini 0.250" in [text.get_text() for text in ax.get_legend().get_texts()]
