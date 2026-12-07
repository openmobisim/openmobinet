# Skims

A skim is a table of the level of service between zones: for each pair of zones (an origin and a destination),
class of travellers and mode, what travelling costs, and how long it takes, how far it goes and what else it
involves ([Ortúzar and Willumsen 2011](#ortuzar-willumsen-2011)). Laid out with the origins as rows and the
destinations as columns, one value is one matrix. Studies of accessibility (how many jobs lie within 30 minutes,
a gravity or logsum measure), appraisal (the minutes a project saves between each pair) and reports of a network
rest on skims. The choice of mode prices the modes in the same way, with one exception: it prices transit by the
logsum of its cheapest routes, also when transit is assigned by optimal strategies, whose skim is the strategy's
expected cost (see [The choice of mode](mode-choice.md#skims-and-the-cost-in-the-choice-of-mode)).

openmobinet gives skims in two ways:

- **A model's result** holds `result.skims`: the pairs with demand of each mode, at the costs at which its
  assignment ended, with the meaning of that assignment (below). `omn.run` gives them for every mode.
- **`omn.skim(network, classes, mode, link_times=None)`** gives car, bike or walk skims for every pair of zones:
  the cheapest route's cost, time, length and other cost attributes, at free-flow times or at the link times given
  (a Series of minutes by `link_id`, such as a result's congested car times).

## The columns

| Column | Unit | Meaning |
|---|---|---|
| `origin`, `destination`, `class_id`, `mode` | text | The pair of zones, the class and the mode. |
| `cost` | cost units | The cost of the mode for the pair and class, its alternative-specific constant included (see [Classes and costs](classes-and-costs)); its meaning depends on the assignment (below). |
| `time_min` | min | The minutes of the trip: along the cheapest route, or over a pair's routes weighted by their probabilities; for transit the minutes ridden, waited and walked. |
| `length_m` | m | As `time_min`, for the length; missing for transit. |
| other columns | the column's own | Each link column that enters the class's cost (a `<mode>.<column>` coefficient, or `toll_eur`), summed along the route as `time_min` is. |
| `in_vehicle_min`, `wait_min`, `walk_min`, `transfers` | min, min, min, transfers | Transit only: the expected parts of a journey (see [Transit](transit)). |

## What a skim's cost means

A skim keeps the meaning of the assignment it comes from:

| Where the skim comes from | `cost` | `time_min`, `length_m` and the other sums |
|---|---|---|
| All-or-nothing, the DUE, the system optimum | The pair's least cost at the final times | Along that cheapest route |
| A logit assignment (the stochastic assignment, the two SUEs) | The logsum over the pair's routes, $-\frac{1}{\mu}\ln\sum_r \exp(-\mu\, c_r - b\,\ln PS_r)$: the cost of the set of routes as travellers perceive it (see [The choice of mode](mode-choice)) | The mean over the pair's routes, each weighted by its probability |
| Transit by optimal strategies | The expected cost of the optimal strategy (the choice of mode prices transit by the logsum of its cheapest routes instead) | The expected minutes and parts of the strategy |
| Transit by logit routes | The logsum over the pair's transit routes | The mean over the routes, by their probabilities |
| `omn.skim` (car, bike, walk) | The pair's least cost, at the link times given | Along that cheapest route |

So a logit skim and a least-cost skim of the same pair differ even at the same link times: the logsum counts
every route of the set, and with the path-size term it can lie below or above the cheapest route's cost.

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
origin destination     class_id    mode   cost  time_min  length_m  in_vehicle_min  wait_min  walk_min  transfers
  z037        z026 car_and_bike     car  0.760    11.060  6000.000             NaN       NaN       NaN        NaN
  z037        z026 car_and_bike    bike  1.659    24.734  6183.384             NaN       NaN       NaN        NaN
  z037        z026 car_and_bike    walk 12.875    75.000  6000.000             NaN       NaN       NaN        NaN
  z037        z026 car_and_bike  transit  7.912    50.000       NaN             7.5       5.0      37.5        0.0
```

The car's cost is the logsum over the pair's routes at the link-based SUE (the default for cars), and its time the
mean over those routes. Transit's cost, 7.912, is the optimal strategy's expected cost; the choice of mode priced
transit for this pair at 7.480, the logsum of its cheapest routes. The cheapest car route of every pair of zones, at free-flow times and at the run's
congested times:

```python
car_times = result.links[result.links["mode"] == "car"].set_index("link_id")["time_min"]
free = omn.skim(dotnet.network, dotnet.classes, mode="car")
congested = omn.skim(dotnet.network, dotnet.classes, mode="car", link_times=car_times)
```

For the same pair and class, the cheapest route is 7.80 minutes at free flow (cost 0.780) and 10.94 minutes at
the congested times (cost 1.094: the class pays 0.1 per minute); over all 1 640 pairs of different zones, the
mean is 6.63 minutes at free flow and 7.36 at the congested times. Both skims took 0.03 seconds together (on
the laptop of [Getting started](getting-started)). A skim becomes a matrix with pandas, or a figure with
`omn.plot.od_matrix`:

```python
minutes = congested[congested["class_id"] == "car_and_bike"].pivot(index="origin", columns="destination", values="time_min")
omn.plot.od_matrix(congested, value="time_min", class_id="car_and_bike")
```

```{image} _static/figures/skims_car_minutes.png
:alt: DOTNET's car minutes between every pair of zones at the congested times, as a coloured matrix.
```

## What a skim leaves out

- **A zone to itself** has no link to travel: its cost is the mode's constant, and its time and length are 0. A
  study that needs the time of trips inside a zone estimates it on its own (for example from the zone's size).
- **A pair without a route** by the mode has an infinite cost and missing sums.
- **`result.skims`** holds only the pairs with demand of each mode; **`omn.skim`** holds every pair, but for car,
  bike and walk only, and always the cheapest route (never a logsum).
- **The classes** each have their own skims, since each prices the same route by its own coefficients; the time
  and length of a pair's cheapest route are the same for classes with the same coefficients.

The skims are saved with a result (`result.save(folder)` writes `skims.parquet`); [Reading results](results) lists
every table of a result.
