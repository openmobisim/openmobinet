"""Optimisation: which projects to build, by a genetic algorithm or by NSGA-II.

An add-on for analysis, made for teaching. A design is a selection of projects: a tuple of 0 and 1, one place per
project, 1 when the project is built (binary encoding). Each selection is judged by a function the user writes,
`fitness(selection)`, which builds the network it describes, runs the model and returns what it is worth (for
example its net present value by `omn.appraisal`). That is the bi-level program: the search chooses the design
(upper level), the model gives the travellers' response (lower level). Every function here maximises: to minimise
a quantity, return it with a minus sign.

**The genetic algorithm** (Holland 1975) keeps a population of selections and makes each generation from the last:
two parents, each the winner of a tournament (the fitter of `tournament` selections drawn at random), are cut at
two points and exchange the part between the cuts (two-point crossover, with probability `crossover`); each place of
a child then flips with probability `mutation` (bit-flip mutation). The next population is the fittest of parents and
children together, each selection once: a parent stays as long as no child beats it (elitism), the scheme of
NSGA-II. A budget B is kept by a penalty on the money spent above it, with u_i = 1 when
project i is built (0 when not) and c_i its cost:

    fitness with the penalty = fitness(u) - penalty * max(0, sum_i c_i u_i - B)

**NSGA-II** (Deb et al. 2002) searches for the selections no other selection beats on every objective at once (the
Pareto front). It sorts a population into fronts (the selections no other beats, then those only the first beat,
and so on), keeps diversity along a front by the crowding distance (how far apart a selection's two neighbours on the
front are), and makes each new population from the parents and their children together, so that the best are never
lost. A budget is kept by constrained domination (Deb et al. 2002, section VI): a selection within the budget beats
every selection above it, and of two above it the one that spends less above it wins.

Each selection is evaluated once: a selection met again takes its value from memory, so the number of evaluations
(runs of the model) is that of the different selections, given in each search's `history`. Both searches are
metaheuristics: they look for good selections and usually find them, but prove no selection the best (no exact
optimisation method is used). They are the plain algorithms, written to be read; packages made for optimisation,
such as pymoo, offer more operators and algorithms.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from openmobinet import tables


@dataclass
class Search:
    """What a search found. `best`: the best selections, one row each (the genetic algorithm: the fittest; NSGA-II:
    its final front); `history`: one row per generation; `evaluated`: every selection evaluated, one row each;
    `seconds`: the run time; `warnings`: the count of each warning. Each selection is shown as a string of 0 and 1
    (`selection`) and by the names of its projects (`projects`), with its cost in euros (`cost_eur`, the sum of its
    projects' costs) and whether it is within the budget (`within_budget`)."""

    best: pd.DataFrame
    history: pd.DataFrame
    evaluated: pd.DataFrame
    seconds: float
    warnings: dict = field(default_factory=dict)


def genetic(fitness, costs, budget=None, penalty=None, population=50, generations=50, crossover=0.8, mutation=None,
            tournament=2, seed=0):  # fmt: skip
    """The selection of projects with the greatest fitness, by a genetic algorithm.

    `fitness(selection)` returns one number, the larger the better; `costs` gives each project's cost in euros (a
    list, or a dict or Series whose keys name the projects). With a `budget` (euros), a selection that costs more
    loses `penalty` times the money above it (no default: too small a penalty lets the budget be broken, too large one leaves the
    search no way through selections above it). `population` selections at most (a selection drawn twice is kept
    once), `generations` populations evaluated (the random first one included), so at most population x generations
    evaluations; `mutation` is the probability that one place flips (by default 1 / number of projects: one flip per
    child on average); with fewer than three projects there is no crossover (two cuts need three places). Seeded: the
    same arguments give the same search. Returns a `Search`; its `best` has the columns `value` (what `fitness`
    returned; minus infinity when that is not a finite number) and `penalised` (the value less the penalty)."""
    start = time.perf_counter()
    names, cost = _projects(costs)
    mutation = _check(len(names), population, generations, crossover, mutation, budget, "genetic")
    if tournament < 1:
        raise ValueError("genetic: give tournament >= 1")
    if budget is not None and (penalty is None or not penalty >= 0):
        raise ValueError("genetic: with a budget, give the penalty per unit of money above it (`penalty`, 0 or more)")
    memory = _Memory(fitness, cost, budget, "genetic", penalty)
    rng = np.random.default_rng(seed)
    pool = _first_population(rng, len(names), population)
    score = {selection: memory.evaluate(selection, 0) for selection in pool}  # each selection's fitness with the penalty
    rows = [_genetic_row(0, memory, pool, score)]
    for generation in range(1, generations):
        children = []
        while len(children) < population:
            mother = _tournament(rng, pool, score, tournament)
            father = _tournament(rng, pool, score, tournament)
            for child in _crossover(rng, mother, father, crossover):
                children.append(_mutate(rng, child, mutation))
        for child in children[:population]:
            score[child] = memory.evaluate(child, generation)
        both = _unique(pool + children[:population])
        pool = sorted(both, key=lambda selection: -score[selection])[:population]  # the fittest; ties keep their order
        rows.append(_genetic_row(generation, memory, pool, score))
    evaluated = memory.table(names)
    best = evaluated.sort_values("penalised", ascending=False, kind="stable").head(1).reset_index(drop=True)
    tables.warn(memory.counts, "best_above_budget", list(best.loc[~best["within_budget"], "selection"]), "best selection above the budget: a larger penalty keeps it")  # fmt: skip
    return memory.finish(best, rows, evaluated, start)


def nsga2(fitness, costs, budget=None, population=50, generations=50, crossover=0.8, mutation=None, seed=0):
    """The selections of projects that no other selection beats on every objective (the Pareto front), by NSGA-II.

    `fitness(selection)` returns two or more numbers, each the larger the better: a dict (its keys name the
    objectives) or a tuple (`objective_1`, `objective_2`, ...), the same objectives for every selection. `costs`,
    `budget`, `population`, `generations`, `crossover`, `mutation` and `seed` as in `genetic`; a budget is kept by
    constrained domination. A selection is at most once in a population. Returns a `Search`; its `best` is the first
    front of the last population, with one column per objective (every objective of a selection minus infinity when
    one is not a finite number)."""
    start = time.perf_counter()
    names, cost = _projects(costs)
    mutation = _check(len(names), population, generations, crossover, mutation, budget, "nsga2")
    memory = _Memory(fitness, cost, budget, "nsga2")
    rng = np.random.default_rng(seed)
    pool = _first_population(rng, len(names), population)
    for selection in pool:
        memory.evaluate(selection, 0)
    pool, rank, crowd = _survivors(memory, pool, population)  # the first population sorted into fronts
    rows = [_nsga2_row(0, memory, pool, rank)]
    for generation in range(1, generations):
        children = []
        while len(children) < population:
            mother = _crowded_tournament(rng, pool, rank, crowd)
            father = _crowded_tournament(rng, pool, rank, crowd)
            for child in _crossover(rng, mother, father, crossover):
                children.append(_mutate(rng, child, mutation))
        for child in children[:population]:
            memory.evaluate(child, generation)
        pool, rank, crowd = _survivors(memory, _unique(pool + children[:population]), population)
        rows.append(_nsga2_row(generation, memory, pool, rank))
    evaluated = memory.table(names)
    first = {_text(selection) for selection in pool if rank[selection] == 0}
    best = evaluated[evaluated["selection"].isin(first)].reset_index(drop=True)
    tables.warn(memory.counts, "best_above_budget", list(best.loc[~best["within_budget"], "selection"]), "selection(s) of the front above the budget: none within it was found")  # fmt: skip
    return memory.finish(best, rows, evaluated, start)


class _Memory:
    """Every selection evaluated, each once: what `fitness` returned (`values`), its cost (`spent`), the money above
    the budget (`over`) and the generation that first met it (`first`)."""

    def __init__(self, fitness, cost, budget, search, penalty=None):
        self.fitness, self.cost, self.budget, self.search, self.penalty = fitness, cost, budget, search, penalty
        self.values, self.spent, self.over, self.first = {}, {}, {}, {}
        self.objectives, self.not_numbers, self.counts = None, [], {}

    def evaluate(self, selection, generation):
        """The selection's score, by a call of `fitness` the first time it is met and from memory after."""
        if selection not in self.values:
            self.values[selection] = self._read(self.fitness(selection), selection)
            self.spent[selection] = float(np.dot(self.cost, selection))
            self.over[selection] = self._above(self.spent[selection])
            self.first[selection] = generation
        return self.score(selection)

    def score(self, selection):
        """The genetic algorithm's fitness less the penalty; NSGA-II's objectives (a dict)."""
        if self.search == "nsga2":
            return self.values[selection]
        return self.values[selection] - (self.penalty or 0.0) * self.over[selection]

    def _read(self, value, selection):
        """What `fitness` returned, checked: a number, or the same objectives every time. A value that is not a finite
        number makes the selection the worst: minus infinity (every objective, for NSGA-II)."""
        if self.search == "genetic":
            if np.ndim(value) != 0:
                raise ValueError("genetic: the fitness must give one number")
            if not np.isfinite(float(value)):
                self.not_numbers.append(selection)
                return -np.inf
            return float(value)
        if np.ndim(value) == 0 and not isinstance(value, dict):
            raise ValueError("nsga2: the fitness must give two objectives or more (a dict or a tuple)")
        named = dict(value) if isinstance(value, dict) else {f"objective_{k + 1}": v for k, v in enumerate(value)}
        if self.objectives is None:
            self.objectives = list(named)
        if len(named) < 2 or set(named) != set(self.objectives):
            raise ValueError(f"nsga2: the fitness must give the same two objectives or more every time, {self.objectives}; it gave {list(named)}")  # fmt: skip
        named = {name: float(named[name]) for name in self.objectives}
        if not all(np.isfinite(v) for v in named.values()):
            self.not_numbers.append(selection)
            return dict.fromkeys(self.objectives, -np.inf)
        return named

    def _above(self, spent):
        """The money above the budget: 0 within it (to a millionth of a millionth of the budget, so that 0.1 + 0.2 is
        within a budget of 0.3) or without a budget."""
        if self.budget is None:
            return 0.0
        over = spent - self.budget
        return 0.0 if over <= 1e-12 * max(1.0, abs(self.budget)) else over

    def table(self, names):
        """Every selection evaluated, one row each, in the order they were met."""
        rows = []
        for selection, value in self.values.items():
            row = {"selection": _text(selection), "projects": ", ".join(n for n, u in zip(names, selection) if u)}
            row |= {"value": value, "penalised": self.score(selection)} if self.search == "genetic" else value
            row |= {"cost_eur": self.spent[selection], "within_budget": self.over[selection] == 0,
                    "generation": self.first[selection]}  # fmt: skip
            rows.append(row)
        return pd.DataFrame(rows)

    def finish(self, best, rows, evaluated, start):
        """The search's result, with its one warning about selections whose fitness was not a number."""
        about = "selection(s) whose fitness is not a finite number: the worst"
        tables.warn(self.counts, "fitness_not_a_number", [_text(s) for s in self.not_numbers], about)
        return Search(best, pd.DataFrame(rows), evaluated, time.perf_counter() - start, self.counts)


def _projects(costs):
    """The projects' names and costs, from a list, a dict or a Series."""
    if isinstance(costs, dict):
        costs = pd.Series(costs)
    if isinstance(costs, pd.Series):
        names = [str(name) for name in costs.index]
    else:
        names = [f"project {i + 1}" for i in range(len(costs))]
    cost = np.asarray(costs, dtype=float)
    if len(cost) < 2 or not np.all(np.isfinite(cost)) or np.any(cost < 0):
        raise ValueError("give the costs of two projects or more, each a number of 0 or more")
    return names, cost


def _check(n, population, generations, crossover, mutation, budget, name):
    """The settings checked; the mutation's default, 1 / number of projects."""
    mutation = 1.0 / n if mutation is None else mutation
    if population < 2 or generations < 1 or not 0 <= crossover <= 1 or not 0 <= mutation <= 1:
        raise ValueError(f"{name}: give population >= 2, generations >= 1, and crossover and mutation from 0 to 1")
    if budget is not None and not budget >= 0:
        raise ValueError(f"{name}: the budget must be a number of 0 or more")
    return mutation


def _text(selection):
    """A selection as a string of 0 and 1, such as "0110"."""
    return "".join(str(u) for u in selection)


def _random(rng, n):
    """A selection drawn at random, each project built with probability 1/2."""
    return tuple(int(u) for u in rng.integers(0, 2, n))


def _first_population(rng, n, size):
    """`size` selections drawn at random, each kept once (so fewer when a draw repeats)."""
    return _unique([_random(rng, n) for _ in range(size)])


def _unique(pool):
    """The selections, each once, in their order."""
    return list(dict.fromkeys(pool))


def _tournament(rng, pool, score, size):
    """The fittest of `size` selections of the population drawn at random (the first drawn among equals)."""
    drawn = [pool[i] for i in rng.choice(len(pool), size=min(size, len(pool)), replace=False)]
    return max(drawn, key=lambda selection: score[selection])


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


def _genetic_row(generation, memory, pool, score):
    """One generation of the genetic algorithm: the best and the mean fitness of its population (the mean over the
    fitnesses that are numbers)."""
    scores = np.array([score[selection] for selection in pool])
    numbers = scores[np.isfinite(scores)]
    return {"generation": generation, "evaluations": len(memory.values), "best": scores.max(),
            "mean": numbers.mean() if len(numbers) else -np.inf}  # fmt: skip


def _nsga2_row(generation, memory, pool, rank):
    """One generation of NSGA-II: the size of its first front and how many of its population are within the budget."""
    return {"generation": generation, "evaluations": len(memory.values),
            "front_size": sum(rank[selection] == 0 for selection in pool),
            "n_within_budget": sum(memory.over[selection] == 0 for selection in pool)}  # fmt: skip


def _beats(memory, a, b):
    """Whether selection a beats selection b (constrained domination, Deb et al. 2002)."""
    over_a, over_b = memory.over[a], memory.over[b]
    if over_a > 0 or over_b > 0:  # one or both above the budget: the one less above it wins (equally above: neither)
        return over_a < over_b
    x, y = memory.values[a], memory.values[b]  # both within it: a is at least as good in every objective, better in one
    return all(x[name] >= y[name] for name in x) and any(x[name] > y[name] for name in x)


def _fronts(memory, pool):
    """The population sorted into fronts: first the selections no other beats, then those only the first beat, ..."""
    left, fronts = list(pool), []
    while left:
        front = [a for a in left if not any(_beats(memory, b, a) for b in left if b != a)]
        fronts.append(front)
        left = [selection for selection in left if selection not in set(front)]
    return fronts


def _crowding(memory, front):
    """Each selection of a front: the sum over the objectives of the gap between its two neighbours on the front,
    each objective divided by its range on the front; the two ends of each objective get an infinite distance."""
    distance = dict.fromkeys(front, 0.0)
    for name in memory.objectives:
        order = sorted(front, key=lambda selection: memory.values[selection][name])
        low, high = memory.values[order[0]][name], memory.values[order[-1]][name]
        distance[order[0]] = distance[order[-1]] = np.inf
        if not (np.isfinite(high - low) and high > low):
            continue
        for k in range(1, len(order) - 1):
            gap = memory.values[order[k + 1]][name] - memory.values[order[k - 1]][name]
            distance[order[k]] += gap / (high - low)
    return distance


def _survivors(memory, pool, size):
    """The next population: whole fronts while they fit, then the selections of the next front farthest from their
    neighbours; with each survivor's front number and crowding distance (computed on its whole front)."""
    kept, rank, crowd = [], {}, {}
    for number, front in enumerate(_fronts(memory, pool)):
        distance = _crowding(memory, front)
        if len(kept) + len(front) > size:
            front = sorted(front, key=lambda selection: -distance[selection])[: size - len(kept)]
        for selection in front:
            rank[selection], crowd[selection] = number, distance[selection]
        kept += front
        if len(kept) >= size:
            break
    return kept, rank, crowd


def _crowded_tournament(rng, pool, rank, crowd):
    """Of two selections of the population drawn at random, the one on the better front, or on the same front the one
    farther from its neighbours."""
    if len(pool) == 1:
        return pool[0]
    a, b = (pool[i] for i in rng.choice(len(pool), size=2, replace=False))
    return a if (rank[a], -crowd[a]) <= (rank[b], -crowd[b]) else b
