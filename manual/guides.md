# Guides

This page is for new users of openmobinet, students first. It gives a path through the manual, the common tasks
with the function or setting that does each and the page that explains it, how to check a run, the usual mistakes
with how to notice them, and how to find what you need in the manual when you need it.

## A path through the manual

**First, in this order.**

1. [Getting started](getting-started): install the package and run the built-in case DOTNET, with its summary, its
   map and a figure. Run the script yourself: every later page builds on such a run.
2. [The tables](tables): what a case is made of (nodes, links, zones, demand, classes of travellers and transit
   lines), every column with its unit, and how a problem in a table is refused or warned of.
3. [Classes and costs](classes-and-costs): every cost is the sum of coefficient times attribute, and a mode's routes
   are chosen by a logit model of those costs. The assignments, the skims and the choice of mode all rest on it.
4. [The choice of mode](mode-choice): how `omn.run` shares each demand row's trips among the modes the row names,
   and when its loop stops.
5. [Reading results](results): every table of a result, the record of what a run used and found, and how to save
   and open a result.

**Then by topic, as the work needs it.**

- **Network and demand.** [Zones, centroids and connectors](zones) says where a zone's trips enter the network and
  how to check a network; [The built-in cases](cases) describes DOTNET and Delft, a case as a folder of files and the
  converters of other formats; [Changing a network](changing-a-network) shows how to close a link, change a capacity
  or add a road, and how to compare two runs.
- **Assignments.** [Assignments](assignments) gives every assignment of cars, bikes and walkers with its settings,
  advantages and disadvantages, and compares them on the built-in cases; the table at its top names the settings
  that choose each. [Route sets](route-sets) says how a pair's routes are found, and
  [The path-size logit](path-size-logit) why the route with the largest share is not always the cheapest.
- **Transit.** [Transit](transit) gives the parts of a journey and its two assignments, optimal strategies and logit
  transit routes.
- **Results and skims.** [Skims](skims) gives the costs, times and distances between zones, and
  [The interactive map](map) and [Figures](figures) the two ways to look at a run.
- **The add-ons.** [Accessibility](accessibility), [Appraisal](appraisal) and [Optimisation](optimisation) analyse the
  results of runs. Read [Skims](skims) before Accessibility, [Changing a network](changing-a-network) before
  Appraisal, and Appraisal before Optimisation, whose example judges each selection of projects by the rule of half.
- **Validation.** [The user equilibrium of cars](benchmarks) shows how close the methods of the car equilibrium come
  to known flows, and [The methods and their tests](tests) where the tests' expected values come from.

## Common tasks

In this table `case` is a case read by `omn.case` or `omn.read_case`, and `result` the result of a model.

| I want to | How | Where it is explained |
|---|---|---|
| Run a built-in case | `case = omn.case("dotnet")`, then `omn.run(case.network, case.demand, case.classes, case.transit)` | [Getting started](getting-started.md#a-first-run) |
| See the main numbers of a run | `result.summary()`; everything the run used and found is in `result.record` | [Reading results](results.md#the-record) |
| Look at flows and routes on a map | `result.map("run.html")`; a network before any run: `network.map("network.html")` | [The interactive map](map) |
| See how one pair of zones chooses its modes and routes | `omn.plot.choice_tree(result, origin, destination)`, and the pair's rows of `result.modes` | [Figures](figures), [The choice of mode](mode-choice.md#what-a-run-returns) |
| Look at the demand | `case.demand.summary()`, `case.demand.matrix()`, `omn.plot.desire_lines(case.demand, case.network)` | [The tables](tables.md#demand), [Figures](figures) |
| Build a network and a demand from my own tables | `omn.Network.from_tables(nodes, links, zones)` and `omn.Demand.from_table(table, network)` | [The tables](tables.md#a-network-from-tables) |
| Give zones a centroid and connectors | `network.connect()` | [Zones, centroids and connectors](zones.md#giving-zones-a-centroid-networkconnect) |
| Find the problems of a network | `network.check()`; `network.summary()` counts its links, nodes, centroids and zones | [Zones, centroids and connectors](zones.md#checking-a-network), [The tables](tables.md#a-network-from-tables) |
| Close a link, change a capacity or add a road, and compare two runs | `network.close`, `network.update`, `network.add_links`, each giving a new network; then one run of each and their `modes` and `links` tables side by side | [Changing a network](changing-a-network.md#closing-a-link-two-runs-compared) |
| Change the demand | `demand.scale(factor)`, `demand.replace(table)` | [Changing a network](changing-a-network) |
| Put a toll or another link attribute in the cost | a link column `toll_eur`, priced by the class's coefficient `car.toll_eur`; any numeric link column by a coefficient `<mode>.<column>` | [Classes and costs](classes-and-costs.md#tolls-and-fares), [A link attribute in the cost](classes-and-costs.md#a-link-attribute-in-the-cost) |
| Write my own classes of travellers | `omn.Classes({...})`, or `omn.Classes.from_toml(path)` | [Classes and costs](classes-and-costs.md#writing-classes) |
| Choose how the cars are assigned | the settings `routes`, `congestion`, `route_set`, `objective` and `method`; in `omn.run`, `routes` is a dict by mode, for example `routes={"car": "shortest"}` for the deterministic user equilibrium (DUE) | [Assignments](assignments), [the comparison](assignments.md#the-assignments-compared-on-the-built-in-cases) |
| Assign one mode alone | `omn.assign(network, demand, classes, mode="car")`; transit `omn.assign_transit(network, transit, demand, classes)` | [Assignments](assignments), [Transit](transit) |
| List the routes of a pair of zones | `omn.routes(network, origin, destination, mode=...)` at free-flow times; after a logit assignment `result.routes`; after a DUE `result.routes_between(origin, destination)` | [Route sets](route-sets.md#a-fixed-set), [Reading results](results.md#the-routes-behind-an-assignment-to-shortest-routes) |
| Get the skims of every pair of zones | `omn.skim(network, classes, mode, link_times=...)`, or a run with `skim_pairs="all"` | [Skims](skims) |
| Compute accessibility and how equally it is spread | `omn.accessibility.contour`, `gravity` or `logsum` on skims of every pair; `omn.accessibility.gini` and `omn.plot.lorenz` | [Accessibility](accessibility.md#an-example-dotnet) |
| Appraise a project | two runs made alike, `omn.appraisal.rule_of_half(base, scenario)`, then `net_present_value` and `benefit_cost_ratio`; hours, kilometres and emissions | [Appraisal](appraisal.md#an-example-dotnet) |
| Choose projects within a budget | `omn.optimize.genetic(fitness, costs, budget=..., penalty=...)` | [Optimisation](optimisation.md#the-genetic-algorithm) |
| See the trade-off between several objectives | `omn.optimize.nsga2(fitness, costs)` | [Optimisation](optimisation.md#nsga-ii-several-objectives) |
| Draw figures | `omn.plot.flows`, `mode_shares`, `od_matrix`, `zones`, `transit_lines` and the others | [Figures](figures) |
| Check that a run converged | the summary's gaps and what stopped each loop; `result.iterations`; `omn.plot.run_convergence(result)` | [Checking a run](#checking-a-run), [Figures](figures) |
| Save a result and open it again | `result.save(folder)` and `omn.Result.open(folder)`; the map of an opened result needs its network | [Reading results](results.md#saving-and-opening-a-result) |
| Save a case as a folder of files | `omn.write_case(case, folder)` and `omn.read_case(folder)` | [The built-in cases](cases.md#a-case-as-a-folder) |
| Convert a network of the Transportation Networks for Research | `omn.convert.from_tntp(net, trips, node=..., flow=...)` | [The built-in cases](cases.md#other-formats) |
| Find a setting's unit and default | the page Parameters gives every setting's unit and default; in Python, `help(omn.assign)` lists the settings' names | [Parameters](parameters) |

## Checking a run

Before reading a run's numbers, look at its warnings and at the last rows of its summary. On Delft:

```python
import openmobinet as omn

delft = omn.case("delft")
result = omn.run(delft.network, delft.demand, delft.classes, delft.transit)
print(result.record["warnings"])
print(result.summary().tail(8).to_string(index=False))
```

```
{'rows_inside_one_zone': 114, 'stops_far_from_network': 909}
                   quantity mode     value    unit
                gap of cars       0.000051
                   mode gap       0.000672
      mode loop: iterations              2
      mode loop: stopped by       mode_gap
      trips inside one zone         1546.0 trips/h
      trips without a route            0.0 trips/h
car equilibrium: stopped by  car       gap
                   run time       1.750353       s
```

- **The warnings.** `result.record["warnings"]` counts every warning met, those of reading the case included: here
  114 demand rows inside one zone and 909 stops of the timetable too far from the walking network to be used
  ([The built-in cases](cases) explains both). Each warning is also shown once, its message starting with its name.
- **The gaps.** The car equilibrium stopped by its `gap` (0.0001 by default) and the mode loop by its `mode_gap`
  (0.001 by default). A car equilibrium stopped instead by `max_iterations` or `max_seconds` is above its gap, and
  is warned of (`gap_not_reached`); so is a mode loop stopped by `mode_iterations` or `mode_seconds`
  (`mode_gap_not_reached`).
- **The trips not assigned.** Trips inside one zone (here 1 546 trips per hour of Delft's 37 649) and trips without
  a route load no link.

The run took 1.74 seconds on the laptop of [Getting started](getting-started).

## Usual mistakes

Each of these mistakes either stops the work with an error or, worse, gives numbers that look like results but are
not what was meant. About half of them show as a warning: search the manual for a warning's name to find the page
that explains it. The others warn of nothing, and "How to notice it" gives the sign to look for.

### Leaving out the classes

**What goes wrong.** `omn.run(network, demand)` or `omn.assign(network, demand)` without classes runs one time-only
class, `everyone`. When the demand names other classes, as on both built-in cases, every demand row is of a class
the run does not have, and it is left out.

**How to notice it.** The warning `rows_of_unknown_class`. On DOTNET it counts 6 122 rows for `omn.run`, whose
summary then has no trips, and 3 196 rows for `omn.assign(..., mode="car")`, whose summary shows 0 car trips per
hour.

**What to do.** Give the case's classes: `omn.run(case.network, case.demand, case.classes, case.transit)`.

### Leaving out the transit lines

**What goes wrong.** `omn.run(case.network, case.demand, case.classes)` without the transit lines leaves transit out
of every demand row's choice of mode, and the run goes on with the other modes.

**How to notice it.** The warning `modes_removed` (on DOTNET, 6 122 rows), and no transit in the summary. On DOTNET
walking then takes 15.8 % of the trips instead of 0.3 %, the car 48.2 % instead of 44.9 % and the bike 36.0 % instead
of 30.8 %.

**What to do.** Give the case's transit lines: `omn.run(case.network, case.demand, case.classes, case.transit)`.

### Reading `omn.assign` as the traffic of a run

**What goes wrong.** `omn.assign(..., mode="car")` assigns every demand row that names the car as if all its
travellers drove; only `omn.run` shares the trips among the modes.

**How to notice it.** Nothing warns. The summary of `omn.assign` has no row of shares, and its trips are all those
of the demand rows that name the car: on DOTNET at the default settings 23 960 car trips per hour and 6 481 hours
travelled by car per hour, where `omn.run` has 17 943 car trips per hour (a share of 44.9 %) and 3 236 hours
travelled by car per hour.

**What to do.** Use `omn.run` for the traffic of every mode, and `omn.assign` to study one assignment alone.

### Changing a copy of a network's table

**What goes wrong.** `network.links` (like `network.nodes` and `network.zones`) gives a copy of the table: changing
it changes nothing in the network, and a run on the network gives the same result as before.

**How to notice it.** Nothing warns; `network.links` still shows the old values after the change.

**What to do.** Make a new network with `network.update`, `network.with_column`, `network.close`,
`network.add_links` or `network.replace` (see [Changing a network](changing-a-network)).

### A column name misspelt

**What goes wrong.** A column the package does not know is kept and carried, but no model reads it unless a class's
cost names it (a coefficient `<mode>.<column>`). A links table with `capcity_veh_h` instead of `capacity_veh_h` has
no capacities, so its car times never rise with the flow.

**How to notice it.** When the name looks like a known column, the warning `columns_unread` names it and the column
it looks like. Here, in a result, the column `volume_capacity` is empty: missing on every link.

**What to do.** Write the name as [The tables](tables) gives it.

### Other units than the package's

**What goes wrong.** The package reads trips per hour, minutes, metres, kilometres per hour, vehicles per hour and
euros. A day's trips given as trips per hour, for example, load the network many times over.

**How to notice it.** Volumes far above the capacities, trip times far above those of the place, and loops that do
not converge. On DOTNET, ten times its demand puts 116 of its 136 car links above their capacity (17 at its own
demand) and raises the mean car trip from 10.8 to 134.5 minutes. The mode loop stops at its 50 iterations with a mode
gap of 0.33, above its 0.001 (warned as `mode_gap_not_reached`), and two car equilibria stop above their gap
(`gap_not_reached`); the
run takes about 40 seconds instead of about 1 second.

**What to do.** Give the trips of the hour the model stands for, and every column in the unit of
[The tables](tables); `demand.scale(factor)` scales a demand.

### Trips inside one zone

**What goes wrong.** A demand row from a zone to itself has no route, and its trips are never assigned. By default
they are also left out of the choice of mode.

**How to notice it.** The warning `rows_inside_one_zone` when the demand is read (114 rows on Delft) and the summary's
row "trips inside one zone" (1 546 trips per hour on Delft); the run's `modes` table then holds fewer trips than the
demand (36 103 of Delft's 37 649 trips per hour).

**What to do.** With `intrazonal_trips="chosen"` the run chooses their mode too, but they still load no link
(see [The choice of mode](mode-choice.md#trips-inside-one-zone)); only smaller zones put them on the network.

### Skims that hold only the pairs with demand

**What goes wrong.** A result's `skims` hold by default the pairs of zones with demand of each class and mode, and
no zone to itself. Accessibility needs every pair: a missing pair reaches nothing, and without its zone-to-itself
row a zone's own opportunities are left out.

**How to notice it.** The accessibility functions warn `pairs_missing` (on DOTNET for the classes `bike-transit`,
`car-transit` and `transit`). For `car-bike-transit` no pair is missing, but the trips arriving within 15 minutes by car
average 37 471 trips per hour over the zones instead of 38 444, as each zone's own are left out.

**What to do.** Take the skims of `omn.skim`, or of a run with `skim_pairs="all"` (see [Skims](skims)).

### A table of several classes and modes taken as one

**What goes wrong.** A skims table has one row per pair, class and mode, and a run's `links` table one row per link
and mode. A matrix or a sum over such a table mixes the classes or the modes.

**How to notice it.** pandas's `pivot` refuses to make a matrix of a run's whole `skims` table ("Index contains
duplicate entries, cannot reshape"). Its `pivot_table` makes one without a word, each cell the mean over the classes
and modes: on DOTNET, from zone `z037` to zone `z026`, 44.73 minutes, where the car of the class `car-bike-transit`
takes 12.17 minutes.

**What to do.** Select one class and one mode first, as the examples of [Skims](skims.md#an-example-on-dotnet) do.

### Comparing runs made differently

**What goes wrong.** The difference between two runs holds every difference between them: their settings as well
as their networks.

**How to notice it.** Nothing warns when the settings differ: compare the two runs' `result.record["settings"]`
(per mode, for example `result.record["settings"]["car"]["routes"]`) and the gaps in their summaries. On DOTNET, a
base with the cars at the DUE (to a gap of 0.000001) and a scenario on the same network with the cars at the default
stochastic user equilibrium (SUE) give a benefit of -4 762.2 euros per hour by the rule of half, though nothing was
built; for scale, the street of [Appraisal](appraisal.md#an-example-dotnet) widened by 50 % gains 388.0 euros per
hour. Only two runs with different classes are warned of (`classes_differ`).

**What to do.** Make every run of a comparison by one function of the network alone, as the examples of
[Appraisal](appraisal.md#an-example-dotnet) and [Optimisation](optimisation.md#a-selection-and-its-fitness) do.

### Too loose a gap for a comparison

**What goes wrong.** A run stops at its gaps, and what is left of them differs from one run to another. The
difference between two runs holds those errors as well as the project.

**How to notice it.** Nothing warns, unless a loop stops at its most iterations or seconds (`gap_not_reached`,
`mode_gap_not_reached`).
Compare the gaps the two runs were asked for (`result.record["settings"]["car"]["gap"]` and
`result.record["settings"]["mode_gap"]`) and those they reached (the summary's rows "gap of cars" and "mode gap").
On DOTNET, a base with the cars at the DUE to a gap of 0.000001 and a scenario on the same network to a gap of 0.01
give a benefit of 137.4 euros per hour by the rule of half, though nothing was built.

**What to do.** Run both to a small gap, and take the benefit between two runs of one network, the second converged
further, as the noise floor below which a benefit cannot be told from noise (see
[Appraisal](appraisal.md#the-benefit-to-the-travellers-the-rule-of-half)).

### Comparing logsums over route sets that differ

**What goes wrong.** A logsum gets better (lower) with every route of similar cost added. Under the link-based SUE
(the cars' default), a pair's routes change from one run to another, so its logsum can get better while the cost of
its cheapest route rises. (Under the DUE there is no logsum: the choice of mode takes the cost of the cheapest
route.)

**How to notice it.** Nothing warns. The two runs' `routes` tables hold other routes for the same pair, and the
record's settings name `route_set` `grown` (`result.record["settings"]["car"]` after `omn.run`). On DOTNET, cars
alone at the link-based SUE with sets started from one route (`seed_routes=0`, `cap_routes=0`), 1 407 of the 3 196
pairs and classes have another set of routes at 1.5 times the demand, and 463 a better car logsum, 438 of them while
their cheapest route got dearer; at the defaults (sets started from three routes) 249 have another set and none a
better logsum; under the route-based SUE no set changes and no logsum gets better.

**What to do.** Compare the logsums of two runs only over the same routes: take both from runs whose cars are at the
route-based SUE (`route_set="fixed"`), whose routes stay the same for every pair with demand (see [Skims](skims)). A
logsum measure of accessibility means something only as a change between two situations, not as a level (see
[Accessibility](accessibility.md#the-three-measures)).

### Reading `nest_scale` as the scale of the logit

**What goes wrong.** `nest_scale` is $1/\mu$, the inverse of the scale $\mu$ of the choice of route: a larger value
spreads the trips more evenly over the routes, a smaller one makes the choice follow the costs more closely.

**How to notice it.** Nothing warns. In a logit's `routes` table, routes much slower than their pair's fastest
keep large probabilities, and the record's settings hold the `nest_scale` used. Of the six bike routes of DOTNET
from zone `z037` to zone `z026` (class `bike-transit`, by `omn.routes`), each of the two of 32 minutes has a probability
of 0.0 % at `nest_scale=0.1`, 4.6 % at the default 0.5 and 12.6 % at 2, beside four routes of 24 minutes.

**What to do.** Set $\mu$ through its inverse (see [Classes and costs](classes-and-costs.md#the-choice-of-route)). In
`omn.run`, keep `nest_scale` at 1 or below: the nested logit is then consistent with travellers who each choose the
option of highest utility (see [The choice of mode](mode-choice.md#the-nested-logit)).

### A budget without a fitting penalty

**What goes wrong.** `optimize.genetic` keeps a budget by a penalty on the money spent above it, and has no default
penalty. A penalty too small lets the best selection break the budget.

**How to notice it.** A budget without a penalty is refused with an error that asks for one. A best selection above
the budget is warned of (`best_above_budget`) and has `within_budget` false in the search's `best`.

**What to do.** Take a penalty larger than the most a selection can gain from one euro above the budget (see
[Optimisation](optimisation.md#the-genetic-algorithm)); `optimize.nsga2` keeps a budget without a penalty.

## Finding what you need

- **By task.** The table of [common tasks](#common-tasks) above goes from what you want to do to the function that
  does it and the page that explains it.
- **The front page** ([openmobinet](index)) groups the pages: Getting started, Guides, Data, Models, Results,
  Validation and performance, Add-ons and References, each page with a line on what it holds. The left sidebar of
  every page shows the same groups, and the right sidebar the sections of the page open.
- **The search.** The button Search at the top of every page, or the keys Ctrl and K together (Command and K on a
  Mac), searches the whole manual. It finds the names of functions, settings, columns and warnings: searching a
  warning's name finds the page that explains it.
- **[Functions](reference)** gives every public function, class, method, property and table with its call and its
  docstring, grouped as the pages, each group naming the page that explains it. In Python, `help(omn.run)` shows the
  same docstring.
- **[Parameters](parameters)** gives every setting of the models with its unit, its default and where that default
  comes from, and every coefficient of a class.
- **[The tables](tables)** gives every column of the input tables with its unit, and [Reading results](results)
  every column of a result's tables.
- **Links.** The pages link to each other wherever a term is explained on another page, and every work cited links
  to [References](references).
