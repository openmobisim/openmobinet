# Skims

A skim is a table of the level of service between zones: for each pair of zones (an origin and a destination),
class of travellers and mode, what travelling costs, and how long it takes, how far it goes and what else it
involves ([Ortúzar and Willumsen 2011](#ortuzar-willumsen-2011)). Laid out with the origins as rows and the
destinations as columns, one value is one matrix. Studies of accessibility (how many jobs lie within 30 minutes,
a gravity or logsum measure), appraisal (the minutes a project saves between each pair) and reports of a network
rest on skims.

A skim gives each pair two costs, neither with the mode's alternative-specific constant (see
[Classes and costs](classes-and-costs)):

- **`cost`**: the cost of the cheapest route of the pair's set (the routes its assignment used, or those of the
  route-set search; below): at free-flow times before an assignment, at the times its last iteration ended with
  after it. `time_min`, `length_m` and the other attributes are summed along that same route. Under a route-based
  SUE or a system optimum a cheaper path may lie outside the set, so that `cost` can lie above the least-cost path.
  For a mode by shortest routes `cost` is the value the choice of mode takes (below).
- **`logsum`**: the cost of the pair's set of routes as travellers perceive it,
  $-\frac{1}{\mu}\ln\sum_r \exp(-\mu\, c_r - b\,\ln PS_r)$, with $b$ the class's `<mode>_ln_path_size` and $PS_r$
  the route's path size (see [The choice of mode](mode-choice)), only for a mode whose routes are chosen by a logit:
  cars at the SUE or by the stochastic assignment (`routes = "logit"`), bikes by the logit, and transit. A mode by
  shortest routes (cars under the DUE or all-or-nothing, walking, bikes by `shortest`) has no logsum: its travellers
  take the cheapest route, so its `logsum` is empty (missing) and the choice of mode takes its `cost`. For a pair with
  demand, the set is the routes its assignment used (at most `max_routes`, those of lowest cost at the final
  times): the logsum the choice of mode takes. For a pair without demand, and before any assignment, the set is
  that of the route-set search of a fixed set of `route_set_size` routes (see [Route sets](route-sets)), done at
  the last costs, and of them the `max_routes` of lowest cost; after a route-based SUE the search is done at
  free-flow cost, as that SUE made the sets of the pairs with demand, and costed at the last costs.

A logsum is the expected satisfaction of a choice among routes, written as a cost: every route's cost counts, and
more routes of similar cost make it better (lower). So compare the logsums of two runs only over the same routes.
Under the route-based SUE (`route_set = "fixed"`) every pair, with demand or without, keeps the routes its set was
made with at free flow, so its logsum moves only with those routes' costs, never by a change of routes: on both
built-in cases every car logsum of a pair with demand gets worse at demand x1.5 and again at x2, none better, and on
Delft (one class choosing among the four modes) no pair's car logsum, with demand or without, gets better from
demand x0.5 to x1. Under the link-based SUE (whose sets grow with
congestion), and for a pair without demand under it (its routes searched at each run's own costs), the set
changes from one run to another: such a logsum can get better while every one of its routes gets worse.

openmobinet gives skims in two ways:

- **A model's result** holds `result.skims`: by default the pairs with demand of each mode (`skim_pairs =
  "demand"`), also each zone to itself that has trips (`skim_pairs = "demand_and_inside"`), or every pair of zones
  for every class (`skim_pairs = "all"`), at the costs at which its assignment ended. `omn.run` gives them for every
  mode, each from its last assignment.
- **`omn.skim(network, classes, mode, link_times=None, transit=None, **settings)`** gives the skims of any mode for every
  pair of zones (transit with its lines, `transit=`), at free-flow times or at the link times given (a Series of minutes by `link_id`, such as a result's
  congested car times); its logsums are those of the route-set search at those times, with the settings of
  `omn.assign` that it reads (`route_set_size`, `max_routes`, `route_cost_tolerance`, `nest_scale`, `link_penalty`,
  `path_size_penalty`, `intrazonal_factor`; walking, on its shortest path alone and without a logsum, reads
  `intrazonal_factor` only);
  for transit, with those of `omn.assign_transit` (`wait_factor`, `tie_tolerance`, `route_set_size`, `max_routes`,
  `nest_scale`, `intrazonal_factor`). It comes from no assignment: any other setting of one (`gap`, `method`,
  `routes` for cars and bikes, `skim_pairs`, and so on) is ignored and warned of once, by name
  (`settings_ignored`). `omn.run` gives the same warning for `skim_pairs="demand_and_inside"` while the trips inside
  one zone are left out (`intrazonal_trips="left_out"`): no mode then has trips from a zone to itself to skim.

| Setting | Unit | Default | Meaning |
|---|---|---|---|
| `skim_pairs` | none | `demand` | The pairs a model's skims hold, and nothing else: `demand`, those with demand of the mode and class; `demand_and_inside`, those and each zone to itself with trips of the mode and class; `all`, every pair of zones, each zone to itself among them, for every class. Whether `omn.run` chooses the mode of the trips inside one zone is `intrazonal_trips` (see [The choice of mode](mode-choice)): left out, they are no mode's trips, and `demand_and_inside` then holds the pairs of `demand` (warned, `settings_ignored`). |
| `intrazonal_factor` | none | 0.5 | A zone to itself, which no route joins: each value (cost, time, length, the other columns) is this factor times that of the zone nearest by cost, and its logsum (for a mode that has one) is its cost. |

## The columns

| Column | Unit | Meaning |
|---|---|---|
| `origin`, `destination`, `class_id`, `mode` | text | The pair of zones, the class and the mode. |
| `cost` | cost units | The cost of the cheapest route of the pair's set (above), which can lie above the least-cost path; for transit its cheapest transit route, each line with its own wait. For a mode by shortest routes, the value of the mode in the choice of mode. |
| `logsum` | cost units | The logsum over the pair's routes (above); for transit over the `max_routes` cheapest of its `route_set_size` cheapest transit routes. Empty (missing) for a mode by shortest routes, which has none. |
| `time_min` | min | The minutes along that cheapest route; for transit the minutes walked, waited and ridden along it. |
| `length_m` | m | The metres along that cheapest route; missing for transit. |
| other columns | the column's own | Each link column that enters the class's cost (a `<mode>.<column>` coefficient, a toll's `car.toll_eur` among them), summed along that cheapest route. |
| `access_walk_min`, `first_wait_min`, `in_vehicle_min`, `transfer_walk_min`, `transfer_wait_min`, `transfers`, `egress_walk_min`, `fare_eur` | min, min, min, min, min, transfers, min, euros | Transit only: the parts of a journey along the cheapest transit route, each priced by its own coefficient (see [Transit](transit)): `cost` is the sum of each part times its coefficient. |
| `strategy_cost` | cost units | Transit only: the optimal strategy's expected cost (see [Transit](transit)), what travellers who follow it pay on average. |
| `strategy_access_walk_min`, `strategy_first_wait_min`, `strategy_in_vehicle_min`, `strategy_transfer_walk_min`, `strategy_transfer_wait_min`, `strategy_transfers`, `strategy_egress_walk_min`, `strategy_fare_eur` | min, min, min, min, min, transfers, min, euros | Transit only: the optimal strategy's expected parts, the same parts as the cheapest route's, what travellers who follow it spend on average: `strategy_cost` is the sum of each part times its coefficient. |
| `strategy_time_min` | min | Transit only: the optimal strategy's expected minutes walked, waited and ridden. |

A model's skims are made when they are first read (`result.skims`, when the result is saved, or when its map or a
choice tree reads them): a run that only needs its choice of mode does not make them.

## An example on DOTNET

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit)
skims = result.skims
pair = skims[(skims["origin"] == "z037") & (skims["destination"] == "z026") & (skims["class_id"] == "car-bike-transit")]
print(pair[["mode", "cost", "logsum", "time_min", "length_m"]].round(3).to_string(index=False))
```

```
   mode   cost  logsum  time_min  length_m
    car  1.104   0.769    11.036    6000.0
   bike  2.400   1.659    24.000    6000.0
   walk 12.375     NaN    75.000    6000.0
transit  7.662   7.230    50.000       NaN
```

The car's cost, 1.104, is that of its cheapest route at the run's final times (11.04 minutes at 0.1 per minute); its
logsum, 0.769, is over the routes its link-based SUE used (the default for cars), the value the choice of mode
took (the `modes` table's `logsum`). It lies below the cost because the set holds several routes of nearly equal
cost (see [The choice of mode](mode-choice)). Walking, on its shortest path, has no logsum: its cost, 12.375, is
its value in the choice of mode. Transit's cheapest route walks 25 minutes to its stop, waits 5, rides
7.5 and walks 12.5 to the destination (its parts in the skims); its logsum, 7.230, is the choice of mode's; the
optimal strategy's expected cost, `strategy_cost`, is 7.662 here too, since its strategy boards one line. The car skims of every
pair of zones, at free-flow times and at the run's congested times:

```python
car_times = result.links[result.links["mode"] == "car"].set_index("link_id")["time_min"]
free = omn.skim(dotnet.network, dotnet.classes, mode="car")
congested = omn.skim(dotnet.network, dotnet.classes, mode="car", link_times=car_times)
```

For the same pair and class, the least-cost path is 7.80 minutes at free flow (cost 0.780; logsum 0.303 over the
six routes of the search) and 11.04 minutes at the congested times (cost 1.104: the class pays 0.1 per minute;
logsum 0.645); over all 1 640 pairs of different zones, the mean is 6.63 minutes at free flow and 7.35 at the
congested times. Both skims took 0.10 seconds together, the route-set searches of the logsums among them (on the
laptop of [Getting started](getting-started)). A skim becomes a matrix with pandas, or a figure with
`omn.plot.od_matrix`:

```python
minutes = congested[congested["class_id"] == "car-bike-transit"].pivot(index="origin", columns="destination", values="time_min")
omn.plot.od_matrix(congested, value="time_min", class_id="car-bike-transit")
```

```{image} _static/figures/skims_car_minutes.png
:alt: DOTNET's car minutes between every pair of zones at the congested times, as a coloured matrix.
```

## What a skim leaves out

- **A zone to itself** has no route: each of its values is `intrazonal_factor` (0.5) times that of the zone nearest
  to it by cost among every zone (also with `skim_pairs="demand_and_inside"`), and its logsum (for a mode that has
  one) is its cost. Its trips
  are kept in the demand and never assigned.
- **A pair without a route** by the mode has an infinite cost and logsum (no logsum for a mode by shortest routes)
  and missing sums.
- **A class without trips** whose cost names a link column the links lack is left out of the skims of every pair,
  with the warning `classes_without_cost`.
- **The classes** each have their own skims, since each prices the same route by its own coefficients; the time
  and length of a pair's cheapest route are the same for classes with the same coefficients.

The skims are saved with a result (`result.save(folder)` writes `skims.parquet`); [Reading results](results) lists
every table of a result.
