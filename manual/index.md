# openmobinet

openmobinet is a static, multimodal network model for strategic planning and for teaching it: cars, bikes, walkers
and frequency-based transit are assigned to a network, and travellers choose among the modes by a nested logit
model whose costs come from those assignments. It is written for planners and for students and teachers of
transport network modelling. The methods are written in Python with numpy, so that they can be read and changed;
the searches on the graph run in a compiled core, in parallel on the processor's cores.

```
pip install openmobinet
```

## Getting started

- [Getting started](getting-started): installing the package, and a first run of the built-in case DOTNET with its
  summary, its map and a figure.

## Guides

- [Guides](guides): a path through the manual, the common tasks with the function that does each and the page that
  explains it, how to check a run, the usual mistakes and how to notice them, and how to find what you need.

## Data

- [The tables](tables): every column of the nodes, links, zones, demand, classes and transit tables, with its unit.
- [Zones, centroids and connectors](zones): where a zone's trips enter the network, and how to give zones
  centroids.
- [The built-in cases](cases): DOTNET and Delft, a case as a folder, and the converters of the TNTP and GMNS Plus
  formats.
- [Changing a network](changing-a-network): closing links, changing capacities, adding links, and comparing two
  runs.

## Models

- [Classes and costs](classes-and-costs): every cost is the sum of coefficient times attribute; the coefficients,
  tolls and the path size.
- [Assignments](assignments): all-or-nothing, the stochastic assignment, the deterministic and stochastic user
  equilibria, the system optimum, each with how it works, its settings, its advantages and disadvantages, and a
  comparison on the built-in cases.
- [Route sets](route-sets): how a pair's routes are found, and which routes the choice of mode and the map take.
- [The path-size logit](path-size-logit): why the route with the largest share is not always the cheapest.
- [The choice of mode](mode-choice): the nested logit, the logsum and the mode loop.
- [Transit](transit): optimal strategies and logit transit routes, waits and the parts of a journey.
- [Parameters](parameters): every setting with its unit, its default and where that default comes from.
- [Functions](reference): every public function, class, method and property, with its signature and its docstring.

## Results

- [Reading results](results): every table of a result, the record, saving and opening.
- [Skims](skims): the zone-to-zone costs, times and distances of each mode, from a model's result or for every
  pair of zones.
- [The interactive map](map): what it shows and how to use it.
- [Figures](figures): the figures of `omn.plot`.

## Validation and performance

- [The user equilibrium of cars](benchmarks): the three methods (successive averages, Frank-Wolfe, biconjugate
  Frank-Wolfe) on five networks whose equilibrium is known: how close each run's link flows are to the known
  flows, where each method reached the default gap and a smaller one, and how long it took.
- [The methods and their tests](tests): what the tests of each method check, and where their expected values come
  from.

## Add-ons

The add-ons are analysis built on the model's results, apart from the model itself. They were made for teaching:
each follows the methods of a university course on the design and optimisation of transport networks, and each
page gives the works its formulas come from.

- [Accessibility](accessibility): how many opportunities each zone reaches, by the contour, gravity and logsum
  measures of Geurs and van Wee (2004), and how equally they are spread, by the Lorenz curve and the Gini
  coefficient.
- [Appraisal](appraisal): what a change of the network is worth and to whom, after Rietveld (2013): the
  travellers' benefit by the rule of half, hours, kilometres and emissions, net present value and benefit-cost
  ratio, a weighted score over several criteria, and the zones that win or lose.
- [Optimisation](optimisation): which projects to build, by a genetic algorithm within a budget, or by NSGA-II for
  the trade-off between several objectives (the Pareto front), each selection judged by a run of the model.

## References

- [References](references): the works the manual cites, each with its link.

```{toctree}
:hidden:
:caption: Getting started

getting-started
```

```{toctree}
:hidden:
:caption: Guides

guides
```

```{toctree}
:hidden:
:caption: Data

tables
zones
cases
changing-a-network
```

```{toctree}
:hidden:
:caption: Models

classes-and-costs
assignments
route-sets
path-size-logit
mode-choice
transit
parameters
reference
```

```{toctree}
:hidden:
:caption: Results

results
skims
map
figures
```

```{toctree}
:hidden:
:caption: Validation and performance

benchmarks
tests
```

```{toctree}
:hidden:
:caption: Add-ons

accessibility
appraisal
optimisation
```

```{toctree}
:hidden:
:caption: References

references
```
