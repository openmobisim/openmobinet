"""Optimisation: the genetic algorithm and NSGA-II over selections of projects. Every expected optimum and front is
found by brute force in the test (every selection of the projects, with itertools), sharing no code with the
searches; the operators (two-point crossover, bit-flip mutation, the tournament, the fronts and the crowding
distance) are checked against values worked out by hand in their comments."""

import itertools
import math

import numpy as np
import pytest

import openmobinet as omn
from openmobinet import optimize

# Twelve projects with whole values and costs (seeded, so fixed); the budget about 40 % of their total cost.
RNG = np.random.default_rng(7)
VALUE = RNG.integers(1, 100, 12).astype(float)
COST = RNG.integers(1, 50, 12).astype(float)
BUDGET = float(math.floor(0.4 * COST.sum()))
# A penalty above the total value: one unit of money above the budget (costs and budget are whole numbers) then costs
# more than any selection can gain, so every selection above the budget is worse than every one within it.
PENALTY = float(VALUE.sum()) + 1.0
SIZES = dict(population=40, generations=50)
ALL = list(itertools.product((0, 1), repeat=12))


def additive(selection):
    return float(np.dot(VALUE, selection))


def brute_best(objective, budget=None):
    """The best selection by brute force, and its objective."""
    allowed = [s for s in ALL if budget is None or np.dot(COST, s) <= budget]
    best = max(allowed, key=objective)
    return "".join(map(str, best)), objective(best)


# --- The genetic algorithm ----------------------------------------------------------------------------------------
def test_genetic_finds_the_brute_force_optimum_within_a_budget():
    selection, value = brute_best(additive, BUDGET)
    found = optimize.genetic(additive, list(COST), budget=BUDGET, penalty=PENALTY, **SIZES)
    assert (found.best.at[0, "selection"], found.best.at[0, "value"]) == (selection, value)


def test_genetic_finds_the_brute_force_optimum_with_synergies():
    # Projects 1 and 2 together are worth 150 more than apart, projects 3 and 4 together 120 less: the benefit of a
    # selection is not the sum of its projects' (the lecture's synergies).
    def synergy(s):
        return additive(s) + 150.0 * s[0] * s[1] - 120.0 * s[2] * s[3]

    selection, value = brute_best(synergy, BUDGET)
    found = optimize.genetic(synergy, list(COST), budget=BUDGET, penalty=PENALTY, **SIZES)
    assert (found.best.at[0, "selection"], found.best.at[0, "value"]) == (selection, value)


def test_genetic_without_a_budget_finds_the_brute_force_optimum():
    # Half the values made negative, so the optimum is not to build everything.
    signed = VALUE * np.where(np.arange(12) % 2 == 0, 1.0, -1.0)
    selection, value = brute_best(lambda s: float(np.dot(signed, s)))
    found = optimize.genetic(lambda s: float(np.dot(signed, s)), list(COST), **SIZES)
    assert (found.best.at[0, "selection"], found.best.at[0, "value"]) == (selection, value)


def test_genetic_with_a_small_penalty_finds_the_best_penalised_selection():
    # At 1 per unit of money above the budget, overspending pays: the best is the brute-force best of value minus
    # the penalty, above the budget.
    def penalised(s):
        return additive(s) - 1.0 * max(0.0, float(np.dot(COST, s)) - BUDGET)

    selection, fitness = brute_best(penalised)
    found = optimize.genetic(additive, list(COST), budget=BUDGET, penalty=1.0, **SIZES)
    assert (found.best.at[0, "selection"], found.best.at[0, "fitness"]) == (selection, fitness)


def test_the_penalty_is_the_money_above_the_budget_times_the_penalty():
    # Projects costing 3, 4 and 5 with values 10, 20 and 30, budget 8, penalty 2. The selection 111 costs 12, 4 above
    # the budget: fitness 60 - 2 x 4 = 52. The selection 011 costs 9: 50 - 2 x 1 = 48; 001 costs 5: 30.
    found = optimize.genetic(lambda s: float(np.dot([10, 20, 30], s)), [3, 4, 5], budget=8, penalty=2, population=8,
                             generations=10)  # fmt: skip
    by = found.evaluated.set_index("selection")
    assert (by.at["111", "fitness"], by.at["011", "fitness"], by.at["001", "fitness"]) == (52.0, 48.0, 30.0)


def test_elitism_never_loses_the_best():
    found = optimize.genetic(additive, list(COST), budget=BUDGET, penalty=PENALTY, **SIZES)
    assert found.history["best"].is_monotonic_increasing


def test_each_selection_is_evaluated_once():
    calls = []

    def counted(s):
        calls.append(s)
        return additive(s)

    found = optimize.genetic(counted, list(COST), budget=BUDGET, penalty=PENALTY, **SIZES)
    assert len(calls) == len(set(calls)) == len(found.evaluated) == found.history["evaluations"].iloc[-1]


def test_the_same_seed_gives_the_same_search():
    first = optimize.genetic(additive, list(COST), budget=BUDGET, penalty=PENALTY, population=10, generations=5, seed=3)
    again = optimize.genetic(additive, list(COST), budget=BUDGET, penalty=PENALTY, population=10, generations=5, seed=3)
    assert first.evaluated["selection"].tolist() == again.evaluated["selection"].tolist()


def test_the_projects_are_named_by_the_keys_of_the_costs():
    # Only the road is worth building (the bike loses 1): the best selection is 01, named "road".
    found = optimize.genetic(lambda s: float(s[1] - s[0]), {"bike": 1.0, "road": 2.0}, population=4, generations=3)
    assert found.best.at[0, "projects"] == "road"


def test_a_fitness_that_is_not_a_number_is_the_worst_and_warned():
    with pytest.warns(omn.TableWarning, match="fitness_not_a_number"):
        found = optimize.genetic(lambda s: math.nan if s[0] else float(sum(s)), [1, 1, 1], population=8, generations=5)
    assert found.best.at[0, "selection"] == "011"


def test_a_budget_without_a_penalty_is_refused():
    with pytest.raises(ValueError, match="penalty"):
        optimize.genetic(additive, list(COST), budget=BUDGET)


def test_fewer_than_two_projects_are_refused():
    with pytest.raises(ValueError, match="two projects"):
        optimize.genetic(lambda s: 1.0, [5.0])


# --- The operators --------------------------------------------------------------------------------------------------
def test_two_point_crossover_exchanges_one_middle_block():
    # A mother of 0s and a father of 1s: the first child is 0s, then one block of 1s between two cuts inside the
    # string (never at its ends), then 0s; the second child is its complement.
    rng = np.random.default_rng(0)
    for _ in range(50):
        first, second = optimize._crossover(rng, (0,) * 8, (1,) * 8, 1.0)
        text = "".join(map(str, first))
        assert text.strip("0") == "1" * text.count("1") and 0 < text.count("1") < 7 and text[0] == text[-1] == "0"
        assert all(a + b == 1 for a, b in zip(first, second))


def test_mutation_at_rate_one_flips_every_place():
    assert optimize._mutate(np.random.default_rng(0), (0, 1, 1, 0), 1.0) == (1, 0, 0, 1)


def test_mutation_at_rate_zero_flips_nothing():
    assert optimize._mutate(np.random.default_rng(0), (0, 1, 1, 0), 0.0) == (0, 1, 1, 0)


def test_a_tournament_of_the_whole_population_takes_the_fittest():
    pool, scores = [(0, 0), (0, 1), (1, 0), (1, 1)], [3.0, 9.0, 1.0, 4.0]
    assert optimize._tournament(np.random.default_rng(0), pool, scores, 4) == (0, 1)


def two_objectives(points):
    """A judge whose selections (a), (b), ... have the given objectives, no budget."""
    judge = optimize._judge(None, np.zeros(2), None, None, "nsga2")
    pool = [(i, 0) for i in range(len(points))]
    for selection, (x, y) in zip(pool, points):
        judge.memory[selection] = ({"x": x, "y": y}, None, 0)
    return judge, pool


def test_fronts_are_peeled_like_an_onion():
    # Points (1, 4), (2, 3), (4, 1) beat none of each other: the first front. (1, 2) is beaten by (2, 3); (0, 1) by
    # (1, 2): the second and third fronts.
    judge, pool = two_objectives([(1, 4), (1, 2), (2, 3), (0, 1), (4, 1)])
    assert optimize._fronts(judge, pool, 0) == [[0, 2, 4], [1], [3]]


def test_crowding_distance_by_hand():
    # Front (1, 4), (2, 3), (4, 1): each objective's range is 3. The middle point's neighbours differ by 4 - 1 = 3 in
    # x and by 4 - 1 = 3 in y: distance 3/3 + 3/3 = 2; the two ends are infinite.
    judge, pool = two_objectives([(1, 4), (2, 3), (4, 1)])
    assert optimize._crowding(judge, pool, [0, 1, 2]) == {0: math.inf, 1: 2.0, 2: math.inf}


# --- NSGA-II -------------------------------------------------------------------------------------------------------
# Eight projects (256 selections); objectives: the value (more is better) and the cost (less is better, so given
# with a minus sign). Every selection's pair of objectives differs from every other's (checked in the test).
EIGHT_VALUE, EIGHT_COST = VALUE[:8] * 10 + np.arange(8), COST[:8] * 10 + np.arange(8) / 10


def value_and_cost(s):
    return {"value": float(np.dot(EIGHT_VALUE, s)), "minus_cost": -float(np.dot(EIGHT_COST, s))}


def brute_front(budget=None):
    """The selections no other beats on both objectives, by brute force (within the budget, when one is given)."""
    allowed = [s for s in itertools.product((0, 1), repeat=8) if budget is None or np.dot(EIGHT_COST, s) <= budget]
    points = {s: tuple(value_and_cost(s).values()) for s in allowed}
    assert len(set(points.values())) == len(points)
    beaten = {s for s in allowed for t in allowed if all(a >= b for a, b in zip(points[t], points[s])) and points[t] != points[s]}  # fmt: skip
    return {"".join(map(str, s)) for s in allowed if s not in beaten}


def test_nsga2_finds_the_brute_force_front():
    found = optimize.nsga2(value_and_cost, list(EIGHT_COST), population=60, generations=60)
    assert set(found.best["selection"]) == brute_front()


def test_nsga2_within_a_budget_finds_the_brute_force_front_of_the_selections_within_it():
    budget = float(math.floor(0.4 * EIGHT_COST.sum()))
    found = optimize.nsga2(value_and_cost, list(EIGHT_COST), budget=budget, population=60, generations=60)
    assert set(found.best["selection"]) == brute_front(budget)


def test_nsga2_names_its_objectives_by_the_keys_of_the_fitness():
    found = optimize.nsga2(value_and_cost, list(EIGHT_COST), population=10, generations=3)
    assert {"value", "minus_cost"} <= set(found.best.columns)


def test_nsga2_with_one_objective_is_refused():
    with pytest.raises(ValueError, match="two objectives"):
        optimize.nsga2(lambda s: (1.0,), [1.0, 2.0], population=4, generations=2)
