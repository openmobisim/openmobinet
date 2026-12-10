# Skims

A skim is a table of the level of service between zones: for each pair of zones (an origin and a destination),
class of travellers and mode, what travelling costs, and how long it takes, how far it goes and what else it
involves ([Ortúzar and Willumsen 2011](#ortuzar-willumsen-2011)). Laid out with the origins as rows and the
destinations as columns, one value is one matrix. Studies of accessibility (how many jobs lie within 30 minutes,
a gravity or logsum measure), appraisal (the minutes a project saves between each pair) and reports of a network
rest on skims.

A skim gives each pair two costs, neither with the mode's alternative-specific constant (see
[Classes and costs](classes-and-costs)):

- **`cost`**: the cost of the pair's least-cost path found so far: at free-flow times before an assignment, at the
  times its last iteration ended with after it. `time_min`, `length_m` and the other attributes are summed along
  that same path.
- **`logsum`**: the cost of the pair's set of routes as travellers perceive it,
  $-\frac{1}{\mu}\ln\sum_r \exp(-\mu\, c_r - b\,\ln PS_r)$ (see [The choice of mode](mode-choice)). For a pair with
  demand, the set is the routes its assignment used (at most `max_routes`, those of lowest cost at the final
  times): the logsum the choice of mode takes. For a pair without demand, and before any assignment, the set is
  that of the route-set search of a fixed set (see [Route sets](route-sets)), done at the last costs. Walkers take
  their shortest path alone, so walking's logsum is its cost.

openmobinet gives skims in two ways:

- **A model's result** holds `result.skims`: by default the pairs with demand of each mode (`skim_pairs =
  "demand"`), or every pair of zones for every class (`skim_pairs = "all"`), at the costs at which its assignment
  ended. `omn.run` gives them for every mode, and makes the cars' skims of every pair once, after its mode loop.
- **`omn.skim(network, classes, mode, link_times=None, **settings)`** gives car, bike or walk skims for every pair
  of zones, at free-flow times or at the link times given (a Series of minutes by `link_id`, such as a result's
  congested car times); its logsums are those of the route-set search at those times, with the settings of
  `omn.assign` (`max_routes`, `nest_scale`, `link_penalty`, `path_size_penalty`).

| Setting | Unit | Default | Meaning |
|---|---|---|---|
| `skim_pairs` | none | `demand` | The pairs a model's skims hold: `demand`, those with demand of the mode and class; `all`, every pair of zones, each zone to itself among them, for every class. |
| `intrazonal_share` | none | 0.5 | A zone to itself, which no route joins: each value (cost, logsum, time, length, the other columns) is this share of that of the zone nearest by cost. |

## The columns

| Column | Unit | Meaning |
|---|---|---|
| `origin`, `destination`, `class_id`, `mode` | text | The pair of zones, the class and the mode. |
| `cost` | cost units | Car, bike, walk: the cost of the least-cost path (above). Transit: see below. |
| `logsum` | cost units | Car, bike, walk: the logsum over the pair's routes (above). |
| `time_min` | min | Along the least-cost path; for transit, see below. |
| `length_m` | m | As `time_min`, for the length; missing for transit. |
| other columns | the column's own | Each link column that enters the class's cost (a `<mode>.<column>` coefficient, or `toll_eur`), summed along the least-cost path. |
| `in_vehicle_min`, `wait_min`, `walk_min`, `transfers` | min, min, min, transfers | Transit only: the expected parts of a journey (see [Transit](transit)). |

## Transit's skims

Transit keeps the meaning of the way it is assigned. By optimal strategies, `cost` is the expected cost of the
optimal strategy and the parts and `time_min` are its expected values; by logit routes, `cost` is the logsum over
the pair's transit routes and the parts are the mean over its routes, each weighted by its probability. The choice
of mode prices transit by the logsum of its cheapest routes, whichever way it is assigned (see
[The choice of mode](mode-choice.md#skims-and-the-logsum-in-the-choice-of-mode)).

## An example on DOTNET

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit)
skims = result.skims
pair = skims[(skims["origin"] == "z037") & (skims["destination"] == "z026") & (skims["class_id"] == "car_and_bike")]
print(pair.round(3).to_string(index=False))
```

```
origin destination     class_id    mode   cost  logsum  time_min  length_m  in_vehicle_min  wait_min  walk_min  transfers
  z037        z026 car_and_bike     car  1.094   0.760    10.938    6000.0             NaN       NaN       NaN        NaN
  z037        z026 car_and_bike    bike  2.400   1.659    24.000    6000.0             NaN       NaN       NaN        NaN
  z037        z026 car_and_bike    walk 12.375  12.375    75.000    6000.0             NaN       NaN       NaN        NaN
  z037        z026 car_and_bike transit  7.662     NaN    50.000       NaN             7.5       5.0      37.5        0.0
```

The car's cost, 1.094, is its least-cost path at the run's final times (10.94 minutes at 0.1 per minute); its
logsum, 0.760, is over the routes its link-based SUE used (the default for cars), the value the choice of mode
took (the `modes` table's `logsum`). It lies below the cost because the set holds several routes of nearly equal
cost (see [The choice of mode](mode-choice)). Transit's skim holds the optimal strategy's expected cost, 7.662; the
choice of mode priced transit for this pair at 7.230, the logsum of its cheapest routes. The car skims of every
pair of zones, at free-flow times and at the run's congested times:

```python
car_times = result.links[result.links["mode"] == "car"].set_index("link_id")["time_min"]
free = omn.skim(dotnet.network, dotnet.classes, mode="car")
congested = omn.skim(dotnet.network, dotnet.classes, mode="car", link_times=car_times)
```

For the same pair and class, the least-cost path is 7.80 minutes at free flow (cost 0.780; logsum 0.303 over the
six routes of the search) and 10.94 minutes at the congested times (cost 1.094: the class pays 0.1 per minute;
logsum 0.645); over all 1 640 pairs of different zones, the mean is 6.63 minutes at free flow and 7.36 at the
congested times. Both skims took 0.10 seconds together, the route-set searches of the logsums among them (on the
laptop of [Getting started](getting-started)). A skim becomes a matrix with pandas, or a figure with
`omn.plot.od_matrix`:

```python
minutes = congested[congested["class_id"] == "car_and_bike"].pivot(index="origin", columns="destination", values="time_min")
omn.plot.od_matrix(congested, value="time_min", class_id="car_and_bike")
```

```{image} _static/figures/skims_car_minutes.png
:alt: DOTNET's car minutes between every pair of zones at the congested times, as a coloured matrix.
```

## What a skim leaves out

- **A zone to itself** has no route: each of its values is `intrazonal_share` (0.5) times that of the zone nearest
  to it by cost, and its logsum is its cost. Its trips are kept in the demand and never assigned.
- **A pair without a route** by the mode has an infinite cost and logsum and missing sums.
- **A class without trips** whose cost names a link column the links lack is left out of the skims of every pair,
  with the warning `classes_without_cost`.
- **The classes** each have their own skims, since each prices the same route by its own coefficients; the time
  and length of a pair's cheapest route are the same for classes with the same coefficients.

The skims are saved with a result (`result.save(folder)` writes `skims.parquet`); [Reading results](results) lists
every table of a result.
