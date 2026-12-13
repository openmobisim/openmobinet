"""Optimisation: the genetic algorithm and NSGA-II over selections of projects. Every expected optimum and front is
found by brute force in the test (every selection of the projects, with itertools), sharing no code with the
searches; the operators (two-point crossover, bit-flip mutation, the tournaments, constrained domination, the fronts,
the crowding distance and the survivors) are checked against values worked out by hand in their comments; the
searches' tables against the definitions of their columns, computed in the test."""

import itertools
import math
import warnings
from fractions import Fraction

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


def quiet(search, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return search(*args, **kwargs)


# --- The genetic algorithm: what it finds ---------------------------------------------------------------------------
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


def test_genetic_with_a_small_penalty_finds_the_best_penalised_fitness():
    # At 1 per unit of money above the budget, overspending pays: the best fitness is the brute-force best of value
    # minus the penalty, above the budget (two selections share it, so the fitness is compared, not the selection).
    def penalised(s):
        return additive(s) - 1.0 * max(0.0, float(np.dot(COST, s)) - BUDGET)

    _, fitness = brute_best(penalised)
    found = quiet(optimize.genetic, additive, list(COST), budget=BUDGET, penalty=1.0, **SIZES)
    assert found.best.at[0, "penalised"] == fitness


def test_the_penalty_is_the_money_above_the_budget_times_the_penalty():
    # Projects costing 3, 4 and 5 with values 10, 20 and 30, budget 8, penalty 2. The selection 111 costs 12, 4 above
    # the budget: fitness 60 - 2 x 4 = 52. The selection 011 costs 9: 50 - 2 x 1 = 48; 001 costs 5: 30.
    memory = optimize._Memory(lambda s: float(np.dot([10, 20, 30], s)), np.array([3.0, 4.0, 5.0]), 8.0, "genetic", 2.0)
    assert [memory.evaluate(s, 0) for s in [(1, 1, 1), (0, 1, 1), (0, 0, 1)]] == [52.0, 48.0, 30.0]


def test_a_selection_exactly_on_the_budget_is_within_it():
    # 0.1 + 0.2 is 0.30000000000000004 in floating point; exactly 3/10, the budget.
    assert Fraction("0.1") + Fraction("0.2") == Fraction("0.3")
    memory = optimize._Memory(lambda s: 1.0, np.array([0.1, 0.2, 0.7]), 0.3, "genetic", 1.0)
    memory.evaluate((1, 1, 0), 0)
    assert memory.over[(1, 1, 0)] == 0.0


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


# --- The genetic algorithm: its steps -------------------------------------------------------------------------------
def test_the_first_population_builds_each_project_with_probability_one_half():
    # 50 selections of 12 projects: 600 places, each 1 with probability 1/2; the share of 1s has a standard deviation
    # of sqrt(0.25 / 600) = 0.02, so it lies within 0.4 to 0.6 (five deviations) but for a chance below one in a million.
    found = optimize.genetic(additive, list(COST), population=50, generations=1)
    places = [int(u) for text in found.evaluated["selection"] for u in text]
    assert 0.4 < np.mean(places) < 0.6


def test_without_crossover_or_mutation_no_new_selection_is_met():
    # Children are copies of their parents: every selection evaluated is one of the first population.
    found = optimize.genetic(additive, list(COST), population=20, generations=10, crossover=0.0, mutation=0.0)
    assert set(found.evaluated["generation"]) == {0}


def test_crossover_without_mutation_meets_new_selections():
    found = optimize.genetic(additive, list(COST), population=20, generations=10, crossover=1.0, mutation=0.0)
    assert found.evaluated["generation"].max() > 0


def test_a_tournament_of_the_whole_population_makes_copies_of_the_fittest():
    # Both parents are the fittest selection, so crossing them changes nothing and, without mutation, no new
    # selection is met; parents drawn at random would cross different selections and meet new ones.
    found = optimize.genetic(additive, list(COST), population=20, generations=10, crossover=1.0, mutation=0.0, tournament=20)
    assert set(found.evaluated["generation"]) == {0}


def test_the_mean_is_the_mean_fitness_of_the_population():
    # Without crossover and mutation the population is the first one at every generation: its mean is the mean of the
    # selections evaluated, all of the first population.
    found = optimize.genetic(additive, list(COST), population=20, generations=4, crossover=0.0, mutation=0.0)
    assert np.allclose(found.history["mean"], found.evaluated["penalised"].mean())


def test_the_history_has_one_row_per_generation():
    found = optimize.genetic(additive, list(COST), population=10, generations=7)
    assert found.history["generation"].tolist() == list(range(7))


def test_cost_and_within_budget_follow_the_selection():
    found = quiet(optimize.genetic, additive, list(COST), budget=BUDGET, penalty=1.0, population=20, generations=5)
    bits = np.array([[int(u) for u in text] for text in found.evaluated["selection"]])
    assert np.allclose(found.evaluated["cost"], bits @ COST)
    assert (found.evaluated["within_budget"] == (bits @ COST <= BUDGET)).all()


def test_the_same_seed_gives_the_same_search():
    first = optimize.genetic(additive, list(COST), budget=BUDGET, penalty=PENALTY, population=10, generations=5, seed=3)
    again = optimize.genetic(additive, list(COST), budget=BUDGET, penalty=PENALTY, population=10, generations=5, seed=3)
    assert first.evaluated["selection"].tolist() == again.evaluated["selection"].tolist()


def test_another_seed_gives_another_search():
    first = optimize.genetic(additive, list(COST), population=10, generations=5, seed=3)
    other = optimize.genetic(additive, list(COST), population=10, generations=5, seed=4)
    assert first.evaluated["selection"].tolist() != other.evaluated["selection"].tolist()


def test_the_projects_are_named_by_the_keys_of_the_costs():
    # Only the road is worth building (the bike loses 1): the best selection is 01, named "road".
    found = optimize.genetic(lambda s: float(s[1] - s[0]), {"bike": 1.0, "road": 2.0}, population=4, generations=3)
    assert found.best.at[0, "projects"] == "road"


def test_a_fitness_that_is_not_a_number_is_the_worst():
    found = quiet(optimize.genetic, lambda s: math.nan if s[0] else float(sum(s)), [1, 1, 1], population=8, generations=5)
    assert found.best.at[0, "selection"] == "011"


def test_a_fitness_that_is_not_a_number_is_warned_once():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        optimize.genetic(lambda s: math.nan if s[0] else float(sum(s)), list(COST), population=20, generations=10)
    assert [str(w.message).split(":")[0] for w in caught if issubclass(w.category, omn.TableWarning)] == ["fitness_not_a_number"]


def test_a_best_selection_above_the_budget_is_warned():
    with pytest.warns(omn.TableWarning, match="best_above_budget"):
        optimize.genetic(additive, list(COST), budget=BUDGET, penalty=0.0, population=20, generations=5)


@pytest.mark.parametrize(
    "settings",
    [{"budget": 10.0}, {"budget": -1.0, "penalty": 1.0}, {"budget": math.nan, "penalty": 1.0}, {"budget": 10.0, "penalty": -1.0}],
)
def test_a_budget_without_a_penalty_or_below_zero_is_refused(settings):
    with pytest.raises(ValueError):
        optimize.genetic(additive, list(COST), **settings)


def test_fewer_than_two_projects_are_refused():
    with pytest.raises(ValueError, match="two projects"):
        optimize.genetic(lambda s: 1.0, [5.0])


def test_a_genetic_fitness_of_two_numbers_is_refused():
    with pytest.raises(ValueError, match="one number"):
        optimize.genetic(lambda s: (1.0, 2.0), [1.0, 2.0], population=4, generations=2)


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
    pool = [(0, 0), (0, 1), (1, 0), (1, 1)]
    score = dict(zip(pool, [3.0, 9.0, 1.0, 4.0]))
    assert optimize._tournament(np.random.default_rng(0), pool, score, 4) == (0, 1)


def objectives(points, over=None):
    """A memory whose selections (0, 0), (1, 0), ... have the given objectives (x, y) and money above the budget."""
    memory = optimize._Memory(None, np.zeros(2), None, "nsga2")
    memory.objectives = ["x", "y"]
    pool = [(i, 0) for i in range(len(points))]
    for k, (selection, (x, y)) in enumerate(zip(pool, points)):
        memory.values[selection] = {"x": x, "y": y}
        memory.over[selection] = 0.0 if over is None else over[k]
    return memory, pool


def test_within_the_budget_beats_above_it_whatever_the_objectives():
    # (1, 1) within the budget, (9, 9) 5 above it: the first beats the second, not the reverse.
    memory, (a, b) = objectives([(1, 1), (9, 9)], over=[0.0, 5.0])
    assert (optimize._beats(memory, a, b), optimize._beats(memory, b, a)) == (True, False)


def test_of_two_above_the_budget_the_one_less_above_wins():
    memory, (a, b) = objectives([(1, 1), (9, 9)], over=[2.0, 5.0])
    assert (optimize._beats(memory, a, b), optimize._beats(memory, b, a)) == (True, False)


def test_of_two_equally_above_the_budget_neither_wins():
    memory, (a, b) = objectives([(1, 1), (9, 9)], over=[5.0, 5.0])
    assert (optimize._beats(memory, a, b), optimize._beats(memory, b, a)) == (False, False)


def test_objectives_are_compared_by_name_not_by_order():
    # a = {x: 3, y: 1}; b's dict lists y before x: {y: 0, x: 2}. By name a beats b (3 > 2 in x, 1 > 0 in y); by
    # position a's (3, 1) against b's (0, 2) would beat in neither direction.
    memory, (a, b) = objectives([(3, 1), (0, 0)])
    memory.values[b] = {"y": 0, "x": 2}
    assert (optimize._beats(memory, a, b), optimize._beats(memory, b, a)) == (True, False)


def test_fronts_are_peeled_like_an_onion():
    # Points (1, 4), (2, 3), (4, 1) beat none of each other: the first front. (1, 2) is beaten by (2, 3); (0, 1) by
    # (1, 2): the second and third fronts.
    memory, pool = objectives([(1, 4), (1, 2), (2, 3), (0, 1), (4, 1)])
    assert optimize._fronts(memory, pool) == [[pool[0], pool[2], pool[4]], [pool[1]], [pool[3]]]


def test_crowding_distance_by_hand():
    # Front (1, 40), (2, 30), (3, 25), (4, 10): x's range is 3, y's 30. (2, 30): its neighbours differ by 3 - 1 = 2 in
    # x and by 40 - 25 = 15 in y: 2/3 + 15/30 = 7/6. (3, 25): 4 - 2 = 2 in x and 30 - 10 = 20 in y: 2/3 + 20/30 = 4/3.
    # The two ends are infinite.
    memory, pool = objectives([(1, 40), (2, 30), (3, 25), (4, 10)])
    distance = optimize._crowding(memory, pool)
    assert [distance[s] for s in pool] == pytest.approx([math.inf, 7 / 6, 4 / 3, math.inf])


def test_a_front_of_two_has_two_ends():
    memory, pool = objectives([(1, 4), (4, 1)])
    assert optimize._crowding(memory, pool) == {pool[0]: math.inf, pool[1]: math.inf}


def test_survivors_cut_the_last_front_by_crowding():
    # One front of four (the crowding test's), three places: the two ends and (3, 25), farther from its neighbours (4/3)
    # than (2, 30) (7/6).
    memory, pool = objectives([(1, 40), (2, 30), (3, 25), (4, 10)])
    kept, rank, crowd = optimize._survivors(memory, pool, 3)
    assert set(kept) == {pool[0], pool[2], pool[3]}


def test_survivors_keep_the_crowding_of_their_whole_front():
    memory, pool = objectives([(1, 40), (2, 30), (3, 25), (4, 10)])
    kept, rank, crowd = optimize._survivors(memory, pool, 3)
    assert crowd[pool[2]] == pytest.approx(4 / 3)


def test_the_crowded_tournament_prefers_the_better_front():
    pool = [(0,), (1,)]
    rank, crowd = {(0,): 1, (1,): 0}, {(0,): math.inf, (1,): 0.0}
    rng = np.random.default_rng(0)
    assert {optimize._crowded_tournament(rng, pool, rank, crowd) for _ in range(20)} == {(1,)}


def test_the_crowded_tournament_prefers_the_less_crowded_on_one_front():
    pool = [(0,), (1,)]
    rank, crowd = {(0,): 0, (1,): 0}, {(0,): 0.5, (1,): 2.0}
    rng = np.random.default_rng(0)
    assert {optimize._crowded_tournament(rng, pool, rank, crowd) for _ in range(20)} == {(1,)}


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


def test_nsga2_finds_the_ends_and_the_steps_of_a_front_without_trying_most_selections():
    # 16 projects (65 536 selections): the first objective counts the projects built among the first eight, the
    # second minus all projects built. A selection is on the front when it builds none of the last eight; its point is
    # (k, -k) for k = 0 to 8, nine points (by hand). A search of 30 x 30 evaluates at most 900 selections, 1.4 %.
    def first_eight(s):
        return {"first": float(sum(s[:8])), "fewer": -float(sum(s))}

    found = optimize.nsga2(first_eight, [1.0] * 16, population=30, generations=30)
    assert set(zip(found.best["first"], found.best["fewer"])) == {(float(k), -float(k)) for k in range(9)}


def test_nsga2_names_its_objectives_by_the_keys_of_the_fitness():
    found = optimize.nsga2(value_and_cost, list(EIGHT_COST), population=10, generations=3)
    assert {"value", "minus_cost"} <= set(found.best.columns)


def test_nsga2_numbers_the_objectives_of_a_tuple():
    found = optimize.nsga2(lambda s: (float(s[0]), -float(s[1])), [1.0, 1.0, 1.0], population=8, generations=3)
    row = found.evaluated.iloc[0]
    assert (row["objective_1"], row["objective_2"]) == (float(row["selection"][0]), -float(row["selection"][1]))


def test_nsga2_names_the_projects_by_the_keys_of_the_costs():
    found = optimize.nsga2(lambda s: (float(s[0]), float(s[1])), {"a": 1.0, "b": 2.0, "c": 3.0}, population=8, generations=3)
    named = [", ".join(n for n, u in zip("abc", text) if u == "1") for text in found.evaluated["selection"]]
    assert found.evaluated["projects"].tolist() == named


def first_population_front():
    """NSGA-II's first population (one generation) and its front by brute force over that population."""
    found = optimize.nsga2(value_and_cost, list(EIGHT_COST), population=20, generations=1)
    points = {text: (row.value, row.minus_cost) for text, row in found.evaluated.set_index("selection").iterrows()}
    front = {s for s, p in points.items() if not any(all(a >= b for a, b in zip(q, p)) and q != p for q in points.values())}
    return found, front


def test_nsga2_best_is_the_front_of_its_last_population():
    found, front = first_population_front()
    assert set(found.best["selection"]) == front


def test_nsga2_front_size_counts_the_first_front():
    found, front = first_population_front()
    assert found.history["front_size"].iloc[0] == len(front) < len(found.evaluated)


def test_nsga2_counts_the_population_within_the_budget():
    # A budget of 0: only the selection that builds nothing is within it, and it is met and kept (the front).
    found = quiet(optimize.nsga2, value_and_cost, list(EIGHT_COST), budget=0.0, population=20, generations=10)
    assert found.history["within_budget"].iloc[-1] == 1


def test_nsga2_the_same_seed_gives_the_same_search():
    first = optimize.nsga2(value_and_cost, list(EIGHT_COST), population=10, generations=5, seed=2)
    again = optimize.nsga2(value_and_cost, list(EIGHT_COST), population=10, generations=5, seed=2)
    assert first.evaluated["selection"].tolist() == again.evaluated["selection"].tolist()


def test_nsga2_another_seed_gives_another_search():
    first = optimize.nsga2(value_and_cost, list(EIGHT_COST), population=10, generations=5, seed=2)
    other = optimize.nsga2(value_and_cost, list(EIGHT_COST), population=10, generations=5, seed=5)
    assert first.evaluated["selection"].tolist() != other.evaluated["selection"].tolist()


def test_nsga2_an_objective_that_is_not_a_number_is_the_worst():
    # Building project 1 gives a missing first objective and the best second one: by "the worst" it never reaches
    # the front while selections with numbers exist.
    def fitness(s):
        return {"a": math.nan if s[0] else float(sum(s)), "b": 100.0 if s[0] else -float(sum(s))}

    found = quiet(optimize.nsga2, fitness, [1.0] * 4, population=8, generations=6)
    assert not found.best["selection"].str.startswith("1").any()


def test_nsga2_with_one_objective_is_refused():
    with pytest.raises(ValueError, match="two objectives"):
        optimize.nsga2(lambda s: (1.0,), [1.0, 2.0], population=4, generations=2)


def test_nsga2_with_one_number_is_refused():
    with pytest.raises(ValueError, match="two objectives"):
        optimize.nsga2(lambda s: 1.0, [1.0, 2.0], population=4, generations=2)


def test_nsga2_with_other_objectives_for_another_selection_is_refused():
    with pytest.raises(ValueError, match="same two objectives"):
        optimize.nsga2(lambda s: {"a": 1.0, "b": 2.0} if s[0] else {"a": 1.0, "c": 2.0}, [1.0, 2.0, 3.0], population=8, generations=3)
