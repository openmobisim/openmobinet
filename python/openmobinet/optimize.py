"""Optimisation: which projects to build, by a genetic algorithm or by NSGA-II.

An add-on for analysis, made for teaching. A design is a selection of projects: a tuple of 0 and 1, one place per
project, 1 when the project is built (binary encoding). Each selection is judged by a function the user writes,
`fitness(selection)`, which builds the network it describes, runs the model and returns what it is worth (for
example its net present value by `omn.appraisal`). That is the bi-level program: the search chooses the design
(upper level), the model gives the travellers' response (lower level). Every function here maximises: to minimise
a quantity, return it with a minus sign.

**The genetic algorithm** (Holland 1975) keeps a population of selections and makes each generation from the last:
two parents, each the winner of a tournament (the fitter of `tournament` selections drawn at random), are cut at
two points and exchange the middle (two-point crossover, with probability `crossover`); each place of a child then
flips with probability `mutation` (bit-flip mutation). The next population is the fittest of parents and children
together, each selection once (elitism at its strongest: a parent stays while no child beats it; the scheme of
NSGA-II and of pymoo's genetic algorithm, which finds the optimum far more often than keeping only a few parents).
A budget B is kept by a penalty on the money spent above it, with c_i the cost of project i and u_i its place:

    fitness with penalty = fitness(u) - penalty * max(0, sum_i c_i u_i - B)

**NSGA-II** (Deb et al. 2002) searches for the selections no other selection beats on every objective at once (the
Pareto front). It sorts a population into fronts (the selections no other beats, then those only the first beat,
and so on), keeps diversity along a front by the crowding distance (how far apart its neighbours are), and makes
each new population from the parents and their children together, so that the best are never lost. A budget is kept
by constrained domination (Deb et al. 2002, section VI): a selection within the budget beats every selection above
it, and of two above it the one that spends less above it wins.

Each selection is evaluated once: a selection met again takes its value from memory, so the number of evaluations
(runs of the model) is that of the different selections, given in each search's `history`. These are the plain
algorithms of the lecture, written to be read; packages such as pymoo offer more operators and algorithms.
"""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from openmobinet import tables


@dataclass
class Search:
    """What a search found. `best`: the best selections, one row each (the genetic algorithm: the fittest; NSGA-II:
    its final front); `history`: one row per generation; `evaluated`: every selection evaluated, one row each;
    `seconds`: the run time. Each selection is shown as a string of 0 and 1 (`selection`) and by the names of its
    projects (`projects`), with its `cost` and `within_budget`."""

    best: pd.DataFrame
    history: pd.DataFrame
    evaluated: pd.DataFrame
    seconds: float


def genetic(fitness, costs, budget=None, penalty=None, population=50, generations=50, crossover=0.8, mutation=None,
            tournament=2, seed=0):  # fmt: skip
    """The selection of projects with the greatest fitness, by a genetic algorithm.

    `fitness(selection)` returns one number, the larger the better; `costs` gives each project's cost (a list, or
    a dict or Series whose keys name the projects). With a `budget`, a selection that costs more loses `penalty`
    times the money above it (no default: too small a penalty lets the budget be broken, too large one leaves the
    search no way through selections above it). `population` selections, `generations` populations evaluated (the
    random first one included), so at most population x generations evaluations; `mutation` is the probability
    that one place flips (by default 1 / number of projects: one flip per child on average). Seeded: the same
    arguments give the same search. Returns a `Search`; its `best` has the columns `value` (the fitness) and
    `fitness` (with the penalty)."""
    start, names, cost = time.perf_counter(), *_projects(costs)
    rng, judge = np.random.default_rng(seed), _judge(fitness, cost, budget, penalty, "genetic")
    mutation = _check(len(names), population, generations, crossover, mutation, "genetic")
    if tournament < 1:
        raise ValueError("genetic: give tournament >= 1")
    pool, rows = _unique([_random(rng, len(names)) for _ in range(population)]), []
    for generation in range(generations):
        if generation > 0:  # the children of the last population, then the fittest of parents and children together
            scores = [judge(selection, generation)[1] for selection in pool]
            children = []
            while len(children) < population:
                mother, father = (_tournament(rng, pool, scores, tournament) for _ in range(2))
                for child in _crossover(rng, mother, father, crossover):
                    children.append(_mutate(rng, child, mutation))
            both = _unique(pool + children[:population])
            fit = [judge(selection, generation)[1] for selection in both]
            order = sorted(range(len(both)), key=lambda i: -fit[i])  # fittest first; ties keep their order
            pool = [both[i] for i in order[:population]]
        scores = [judge(selection, generation)[1] for selection in pool]
        rows.append({"generation": generation, "evaluations": len(judge.memory), "best": max(scores),
                     "mean": float(np.mean(scores))})  # fmt: skip
    evaluated = judge.table(names)
    best = evaluated.sort_values("fitness", ascending=False, kind="stable").head(1).reset_index(drop=True)
    return Search(best, pd.DataFrame(rows), evaluated, time.perf_counter() - start)


def nsga2(fitness, costs, budget=None, population=50, generations=50, crossover=0.8, mutation=None, seed=0):
    """The selections of projects that no other selection beats on every objective (the Pareto front), by NSGA-II.

    `fitness(selection)` returns two or more numbers, each the larger the better: a dict (its keys name the
    objectives) or a tuple (`objective_1`, `objective_2`, ...). `costs`, `budget`, `population`, `generations`,
    `crossover`, `mutation` and `seed` as in `genetic`; a budget is kept by constrained domination. A selection is
    at most once in a population. Returns a `Search`; its `best` is the first front of the last population, with
    one column per objective."""
    start, names, cost = time.perf_counter(), *_projects(costs)
    rng, judge = np.random.default_rng(seed), _judge(fitness, cost, budget, None, "nsga2")
    mutation = _check(len(names), population, generations, crossover, mutation, "nsga2")
    pool, rows = _unique([_random(rng, len(names)) for _ in range(population)]), []
    for generation in range(generations):
        if generation > 0:  # the children of the last population, then the best of parents and children together
            rank, crowd = _ranks(judge, pool)
            children = []
            while len(children) < population:
                mother, father = (_crowded_tournament(rng, pool, rank, crowd) for _ in range(2))
                for child in _crossover(rng, mother, father, crossover):
                    children.append(_mutate(rng, child, mutation))
            pool = _survivors(judge, _unique(pool + children[:population]), population, generation)
        fronts = _fronts(judge, pool, generation)
        rows.append({"generation": generation, "evaluations": len(judge.memory), "front_size": len(fronts[0]),
                     "within_budget": sum(judge.over(s) == 0 for s in pool)})  # fmt: skip
    evaluated = judge.table(names)
    first = {_text(pool[i]) for i in _fronts(judge, pool, generations)[0]}
    best = evaluated[evaluated["selection"].isin(first)].reset_index(drop=True)
    return Search(best, pd.DataFrame(rows), evaluated, time.perf_counter() - start)


def _projects(costs):
    """The projects' names and costs from a list, a dict or a Series."""
    if isinstance(costs, dict):
        costs = pd.Series(costs)
    names = [str(n) for n in costs.index] if isinstance(costs, pd.Series) else [f"project {i + 1}" for i in range(len(costs))]  # fmt: skip
    cost = np.asarray(costs, dtype=float)
    if len(cost) < 2 or not np.all(np.isfinite(cost)) or np.any(cost < 0):
        raise ValueError("give the costs of two projects or more, each a number of 0 or more")
    return names, cost


def _check(n, population, generations, crossover, mutation, name):
    """The settings checked; the mutation's default, 1 / number of projects."""
    mutation = 1.0 / n if mutation is None else mutation
    if population < 2 or generations < 1 or not 0 <= crossover <= 1 or not 0 <= mutation <= 1:
        raise ValueError(f"{name}: give population >= 2, generations >= 1, and crossover and mutation from 0 to 1")
    return mutation


class _judge:
    """Each selection's value, cost and money above the budget, evaluated once and kept."""

    def __init__(self, fitness, cost, budget, penalty, name):
        if budget is not None and penalty is None and name == "genetic":
            raise ValueError("genetic: with a budget, give the penalty per unit of money above it (`penalty`)")
        self.fitness, self.cost, self.budget, self.penalty = fitness, cost, budget, penalty
        self.memory, self.counts, self.name = {}, {}, name

    def over(self, selection):
        """The money above the budget (0 within it, or without a budget)."""
        spent = float(np.dot(self.cost, selection))
        return 0.0 if self.budget is None else max(0.0, spent - self.budget)

    def __call__(self, selection, generation):
        """(value, fitness with the penalty): numbers for `genetic`, a dict of objectives for `nsga2`."""
        if selection not in self.memory:
            value = self.fitness(selection)
            if self.name == "genetic":
                value = float(value)
                if not np.isfinite(value):
                    tables.warn(self.counts, "fitness_not_a_number", [_text(selection)], "selection(s) whose fitness is not a finite number: the worst")  # fmt: skip
                    value = -np.inf
                score = value - (self.penalty or 0.0) * self.over(selection)
            else:
                value = dict(value) if isinstance(value, dict) else {f"objective_{k + 1}": v for k, v in enumerate(value)}  # fmt: skip
                if len(value) < 2:
                    raise ValueError("nsga2: the fitness must give two objectives or more")
                value = {k: float(v) for k, v in value.items()}
                if not all(np.isfinite(v) for v in value.values()):
                    tables.warn(self.counts, "fitness_not_a_number", [_text(selection)], "selection(s) with an objective that is not a finite number: the worst")  # fmt: skip
                    value = {k: (v if np.isfinite(v) else -np.inf) for k, v in value.items()}
                score = value
            self.memory[selection] = (value, score, generation)
        return self.memory[selection][:2]

    def table(self, names):
        """Every selection evaluated, one row each, in the order of evaluation."""
        rows = []
        for selection, (value, score, generation) in self.memory.items():
            row = {"selection": _text(selection), "projects": ", ".join(n for n, u in zip(names, selection) if u)}
            row |= {"value": value, "fitness": score} if self.name == "genetic" else value
            row |= {"cost": float(np.dot(self.cost, selection)), "within_budget": self.over(selection) == 0,
                    "generation": generation}  # fmt: skip
            rows.append(row)
        return pd.DataFrame(rows)


def _text(selection):
    return "".join(str(u) for u in selection)


def _random(rng, n):
    """A selection, each project built with probability 1/2."""
    return tuple(int(u) for u in rng.integers(0, 2, n))


def _unique(pool):
    """The selections, each once, in their order."""
    return list(dict.fromkeys(pool))


def _tournament(rng, pool, scores, size):
    """The fittest of `size` selections drawn at random (the first drawn among equals)."""
    drawn = rng.choice(len(pool), size=min(size, len(pool)), replace=False)
    return pool[max(drawn, key=lambda i: scores[i])]


def _crossover(rng, mother, father, rate):
    """Two children: with probability `rate` the parents exchange the places between two cuts, else their copies."""
    n = len(mother)
    if n < 3 or rng.random() >= rate:
        return [mother, father]
    a, b = sorted(rng.choice(np.arange(1, n), size=2, replace=False))
    return [mother[:a] + father[a:b] + mother[b:], father[:a] + mother[a:b] + father[b:]]


def _mutate(rng, child, rate):
    """Each place flips with probability `rate`."""
    flips = rng.random(len(child)) < rate
    return tuple(int(u ^ f) for u, f in zip(child, flips))


def _beats(judge, a, b):
    """Whether selection a beats b by constrained domination: within the budget beats above it; of two above it,
    the one less above; of two within it, a is at least as good in every objective and better in one."""
    over_a, over_b = judge.over(a), judge.over(b)
    if over_a != over_b and (over_a > 0 or over_b > 0):
        return over_a < over_b
    x, y = judge.memory[a][0].values(), judge.memory[b][0].values()
    pairs = list(zip(x, y))
    return all(p >= q for p, q in pairs) and any(p > q for p, q in pairs)


def _fronts(judge, pool, generation):
    """The population's places sorted into fronts: first those no other beats, then those only the first beat, ..."""
    for selection in pool:
        judge(selection, generation)
    left, fronts = list(range(len(pool))), []
    while left:
        front = [i for i in left if not any(_beats(judge, pool[j], pool[i]) for j in left if j != i)]
        fronts.append(front)
        left = [i for i in left if i not in front]
    return fronts


def _crowding(judge, pool, front):
    """Each place of a front: the sum over the objectives of the gap between its two neighbours, each objective
    divided by its range on the front; the two ends of each objective are kept first (infinite distance)."""
    distance = dict.fromkeys(front, 0.0)
    for name in judge.memory[pool[front[0]]][0]:
        value = {i: judge.memory[pool[i]][0][name] for i in front}
        order = sorted(front, key=lambda i: value[i])
        span = value[order[-1]] - value[order[0]]
        distance[order[0]] = distance[order[-1]] = np.inf
        for k in range(1, len(order) - 1):
            if span > 0:
                distance[order[k]] += (value[order[k + 1]] - value[order[k - 1]]) / span
    return distance


def _ranks(judge, pool):
    """Each place's front number and crowding distance."""
    rank, crowd = {}, {}
    for number, front in enumerate(_fronts(judge, pool, None)):
        rank |= dict.fromkeys(front, number)
        crowd |= _crowding(judge, pool, front)
    return rank, crowd


def _crowded_tournament(rng, pool, rank, crowd):
    """Of two places drawn at random, the one on the better front, or on the same front the less crowded."""
    i, j = rng.choice(len(pool), size=2, replace=len(pool) < 2)
    return pool[i] if (rank[i], -crowd[i]) <= (rank[j], -crowd[j]) else pool[j]


def _survivors(judge, pool, size, generation):
    """The next population: whole fronts while they fit, then the least crowded of the next front."""
    kept = []
    for front in _fronts(judge, pool, generation):
        if len(kept) + len(front) <= size:
            kept += front
            continue
        crowd = _crowding(judge, pool, front)
        kept += sorted(front, key=lambda i: -crowd[i])[: size - len(kept)]
        break
    return [pool[i] for i in kept]
