# Optimisation

```{admonition} An add-on
:class: note
This page describes an add-on: analysis built on the model's results, apart from the model itself, made for
teaching a university course on the design and optimisation of transport networks. Its two searches are the plain
algorithms of that course, written to be read: a genetic algorithm ([Holland 1975](#holland-1975)) and NSGA-II
([Deb et al. 2002](#deb-2002)). Packages made for optimisation, such as [pymoo](https://pymoo.org), offer more
operators, more algorithms and faster bookkeeping.
```

Appraisal says what one change of the network is worth (see [Appraisal](appraisal)); optimisation asks which
changes to make. With $n$ candidate projects there are $2^n$ selections of them, and each is judged by running the
model on the network it describes, since the travellers respond to the whole selection: two projects together are
seldom worth the sum of the two apart. This is the network design problem: a planner chooses the network (the upper
level), the travellers choose their modes and routes on it (the lower level), and the planner's objective depends
on their response ([Yang and Bell 1998](#yang-bell-1998); [Farahani et al. 2013](#farahani-2013)). `omn.optimize`
searches the selections without trying them all.

## A selection and its fitness

A selection is a tuple of 0 and 1, one place per project, 1 when the project is built: `(1, 0, 0, 1)` builds the
first and the fourth of four projects. The searches know nothing of networks: they call a function the user writes,
`fitness(selection)`, which builds the network the selection describes, runs the model and returns what the selection
is worth. Both searches maximise; to minimise a quantity, return it with a minus sign.

```python
import openmobinet as omn
from openmobinet import appraisal, optimize

dotnet = omn.case("dotnet")
def run(network):
    return omn.run(network, dotnet.demand, dotnet.classes, dotnet.transit, routes={"car": "shortest"}, gap=1e-4)

base = run(dotnet.network)
links = dotnet.network.links.set_index("link_id")
roads = ["car:32-26", "car:8-14", "car:25-26", "car:13-14"]                 # four congested streets
costs = {road: 2_000_000 for road in roads}                                   # euros each, 50 % more capacity

def fitness(selection):                                                       # the net present value, in euros
    built = [road for road, u in zip(roads, selection) if u]
    network = dotnet.network.update(built, capacity_veh_h=1.5 * links.loc[built, "capacity_veh_h"].to_numpy())
    yearly = appraisal.rule_of_half(base, run(network))["benefit_eur_h"].sum() * 500    # 500 hours a year
    return appraisal.net_present_value(yearly, 2_000_000 * len(built), 0.04, 30)

found = optimize.genetic(fitness, costs, budget=4_000_000, penalty=10.0, population=8, generations=4)
found.best                                                                    # the best selection and its value
```

Each selection is evaluated once: a selection met again takes its value from memory, so a search costs as many runs
of the model as it meets different selections (`evaluations` in its `history`).

## The genetic algorithm

`genetic(fitness, costs, budget=None, penalty=None, population=50, generations=50, crossover=0.8, mutation=None,
tournament=2, seed=0)` keeps a population of selections and makes each generation from the last
([Holland 1975](#holland-1975)):

1. **The first population**: `population` selections drawn at random, each project built with probability 1/2; a
   selection drawn twice is kept once, so the first population can be smaller.
2. **Selection**: each parent is the winner of a tournament, the fittest of `tournament` selections drawn at random.
3. **Crossover**: with probability `crossover`, two parents are cut at the same two places and exchange the part
   between the cuts (two-point crossover); otherwise the children are copies of the parents. With fewer than three
   projects there is no crossover: two cuts need three places.
4. **Mutation**: each place of a child flips with probability `mutation` (bit-flip mutation), by default
   $1/n$ for $n$ projects: one flip per child on average.
5. **Survival**: the next population is the fittest `population` selections of parents and children together, each
   selection once. A parent stays as long as no child beats it, so the best selection is never lost (elitism).

The search stops after `generations` populations, the first included, so it evaluates at most `population` times
`generations` selections. The same arguments give the same search (`seed`). This survival of the fittest of parents
and children together is that of NSGA-II and of pymoo's genetic algorithm; it differs from the textbook's
generational scheme, in which the children replace their parents but for a few of the best (the elites).

**A budget** $B$ is kept by a penalty on the money spent above it. With $u_i$ equal to 1 when project $i$ is built
and 0 when not, $c_i$ its cost and $\lambda$ the `penalty`:

$$F(u) = f(u) - \lambda \, \max\left(0, \; \sum_i c_i u_i - B\right).$$

There is no default penalty. Too small a penalty, and a selection above the budget can be fitter than every one
within it: the search then breaks the budget. Too large a penalty is safe only when selections within the budget are
easy to find; a penalty larger than the most a selection can gain from one unit of money above the budget keeps
every best selection within it. A best selection above the budget is warned (`best_above_budget`). A selection that
costs the budget to within a millionth of a millionth of it is within it, so that 0.1 + 0.2 is within a budget of
0.3.

## NSGA-II: several objectives

When the objectives cannot be put in one unit, or their weights are not agreed, the search returns the trade-off
instead of one best selection. A selection $u$ dominates a selection $v$ when it is at least as good in every
objective and better in one:

$$f_k(u) \ge f_k(v) \text{ for every objective } k, \quad f_k(u) > f_k(v) \text{ for at least one } k.$$

The Pareto front is the set of selections that no selection dominates: along it, one objective gains only where
another loses. `nsga2(fitness, costs, budget=None, population=50, generations=50, crossover=0.8, mutation=None,
seed=0)` searches for it ([Deb et al. 2002](#deb-2002)); `fitness(selection)` returns two numbers or more, as a
dict whose keys name the objectives or as a tuple (named `objective_1`, `objective_2`, ...), the same objectives for
every selection; they are compared by name. Each generation:

1. **Fronts**: the population is sorted into fronts, like peeling an onion: first the selections no other
   dominates, then those dominated only by the first front, and so on.
2. **Crowding distance**: on each front, the distance between each selection's two neighbours, summed over the
   objectives, each divided by its range on the front; the two ends of each objective count as infinitely far:

   $$d_i = \sum_k \frac{f_k(i_{\text{next}}) - f_k(i_{\text{previous}})}{f_k^{\max} - f_k^{\min}}.$$

3. **Children**: parents are chosen by tournaments of two, the selection on the better front winning, or on the same
   front the one farther from its neighbours (by the distance computed on its whole front when it survived);
   crossover and mutation as in the genetic algorithm.
4. **Survival**: of parents and children together, each selection once, whole fronts are kept while they fit in the
   population, and the last front that does not fit keeps its selections farthest from their neighbours.

**A budget** is kept by constrained domination ([Deb et al. 2002](#deb-2002), section VI), which needs no penalty: a
selection within the budget dominates every selection above it, and of two selections above it the one that spends
less above it dominates; two selections equally far above it do not dominate each other. A front that holds
selections above the budget (when no selection within it was found) is warned (`best_above_budget`).

## What a search returns

A `Search` with five parts:

| Part | What it holds |
|---|---|
| `best` | The best selections, one row each: for `genetic` the fittest, for `nsga2` the first front of the last population. |
| `history` | One row per generation: `generation`, `evaluations` (different selections evaluated so far), and for `genetic` the `best` and `mean` fitness with the penalty of the population (the mean over the fitnesses that are numbers), for `nsga2` the size of the population's first front (`front_size`) and how many selections of the population are `within_budget`. |
| `evaluated` | Every selection evaluated, one row each, in the order they were met. |
| `seconds` | The run time of the search. |
| `warnings` | The count of each warning (below). |

The rows of `best` and `evaluated` have `selection` (the selection as a string of 0 and 1, such as `"1001"`),
`projects` (the names of the projects built, from the keys of `costs`), the objective (`value`, what `fitness`
returned, and `penalised`, the value less the penalty, for `genetic`; one column per objective for `nsga2`), `cost`,
`within_budget` and `generation` (the generation that first met it).

## An example: DOTNET

The code of the first section searches four congested streets of DOTNET for the best selection within 4 million
euros, at most two streets. It evaluates 11 of the 16 selections in 15 s and returns `0110` (the streets `car:8-14`
and `car:25-26`) at a net present value of 5.12 million euros. Trying all 16 selections (22 s) finds the best within
the budget to be `0011` (`car:25-26` and `car:13-14`) at 5.62 million euros: four generations of at most eight
selections were too few to meet it. With four projects, trying every selection is cheaper and sure; a search pays
when the selections are too many to try. The two differ by 0.50 million euros, about 58 euros per hour over 30 years
of 500 hours, less than the noise floor of two runs at the default `mode_gap` (89 euros per hour, see
[Appraisal](appraisal)): at that precision the two selections are not told apart.

## How many evaluations

Each evaluation is a run of the model. On DOTNET a run with the cars by DUE to a gap of 0.0001 and its rule of half
take about 1.7 s, so a search of 50 selections over 50 generations (at most 2 500 evaluations) takes about an hour,
and a lecture-sized search of 100 over 50 more than two hours. Three things help:

- **A looser gap for the search.** At a gap of 0.0001 instead of 0.000001 a run takes 1.2 s instead of 5 to 7 s,
  and the benefit of a wider street on DOTNET moves from 487.5 to 482.9 euros per hour (0.9 %). Check the best
  selections again at a small gap.
- **Every selection once, when the projects are few.** Ten projects have 1 024 selections: evaluated once each (about
  half an hour on DOTNET) and kept as a table, they let the searches run in seconds with `fitness` reading the
  table, at any size, with the true optimum known.
- **The noise floor.** Two selections whose values differ by less than the noise of the runs cannot be told apart
  (see [Appraisal](appraisal)): a search ranks them by noise.

## Against pymoo

Our two searches against pymoo 0.6.2's genetic algorithm and NSGA-II, with the same operators and rates (a random
first population, two-point crossover with probability 0.8, bit-flip mutation at $1/n$, duplicates removed), on a
problem of 20 projects whose optimum and front were found by trying all 1 048 576 selections: values and costs drawn
at random, 15 pairs of projects worth more or less together than apart. The genetic algorithms keep a budget of 40 %
of the total cost, ours by a penalty larger than any gain, pymoo's by putting selections within the budget first;
NSGA-II has no budget here. Ten seeds each.

| Search | Population × generations | Optimum found (seeds of 10) | Mean shortfall from the optimum (%) | Evaluations, mean | Seconds per search, mean |
|---|---|---|---|---|---|
| `optimize.genetic` | 20 × 25 | 2 | 4.90 | 374 | 0.02 |
| pymoo `GA` | 20 × 25 | 0 | 4.66 | 500 | 0.03 |
| `optimize.genetic` | 40 × 50 | 6 | 0.61 | 1 300 | 0.07 |
| pymoo `GA` | 40 × 50 | 9 | 0.14 | 2 000 | 0.09 |
| `optimize.genetic` | 100 × 50 | 10 | 0.00 | 3 092 | 0.17 |
| pymoo `GA` | 100 × 50 | 10 | 0.00 | 5 000 | 0.20 |

| Search | Population × generations | Points of the true front found (of 78), mean | Hypervolume, share of the true front's, mean | Evaluations, mean | Seconds per search, mean |
|---|---|---|---|---|---|
| `optimize.nsga2` | 40 × 50 | 33.7 | 0.989 | 1 402 | 0.21 |
| pymoo `NSGA2` | 40 × 50 | 34.4 | 0.989 | 2 000 | 0.08 |
| `optimize.nsga2` | 100 × 100 | 77.9 | 1.000 | 4 916 | 1.87 |
| pymoo `NSGA2` | 100 × 100 | 77.7 | 1.000 | 10 000 | 0.39 |

NSGA-II finds fronts as good as pymoo's. The genetic algorithm is a little behind at the middle size (6 optima of 10
against 9) but evaluates 35 % fewer selections, since a selection met again is not run again; when an evaluation is
a run of the model, that is what counts. pymoo's bookkeeping is faster (its sorting into fronts is vectorised), which
counts only when an evaluation is cheap.

The same comparison on a problem of DOTNET: ten projects (four bike routes and six streets or roads), every one of
the 1 024 selections run once beforehand, the net present value within a budget, and its trade-off with the CO2
emitted (a front of three selections within the budget). Twenty seeds each. At the same population and generations
pymoo's searches find the optimum and the front more often, as each of their generations brings only new
selections; at the same number of runs of the model ours do as well:

| Search | Population × generations | Optimum found (seeds of 20) | Evaluations, mean |
|---|---|---|---|
| `optimize.genetic` | 20 × 15 | 13 | 170 |
| `optimize.genetic` | 20 × 30 | 18 | 250 |
| pymoo `GA` | 20 × 15 | 18 | 300 |
| `optimize.nsga2`, the whole front | 30 × 20 | 13 | 286 |
| `optimize.nsga2`, the whole front | 30 × 45 | 20 | 411 |
| pymoo `NSGA2`, the whole front | 30 × 20 | 20 | 600 |

## Warnings

| Name | When |
|---|---|
| `fitness_not_a_number` | The fitness of a selection (or one of its objectives) is not a finite number; the selection counts as the worst (minus infinity, in every objective for `nsga2`). |
| `best_above_budget` | The best selection of `genetic` is above the budget (the penalty is too small), or the front of `nsga2` holds selections above it (none within it was found). |

Refused with an error, as the work cannot be done: fewer than two projects, or a cost that is not a number of 0 or
more; a budget that is not a number of 0 or more; a budget without a penalty of 0 or more for `genetic`; a population
below 2, no generation, a tournament below 1, or a crossover or mutation probability outside 0 to 1; a fitness of
more than one number for `genetic`; for `nsga2`, a fitness of fewer than two objectives, or of other objectives for
another selection.
