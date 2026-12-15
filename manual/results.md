# Reading results

Every model returns a `Result`: its tables, each a pandas DataFrame (None for a table the model does not make), and
its `record`, a dict of the settings used and of what the run found.

| Table | Made by | One row per |
|---|---|---|
| `links` | `omn.assign`, `omn.run` | link and mode |
| `link_classes` | `omn.assign`, `omn.run` | link, mode and class |
| `skims` | every model, made when read | pair of zones with demand (also each zone to itself with trips, `skim_pairs="demand_and_inside"`; or every pair, `skim_pairs="all"`), class and mode |
| `routes` | a logit assignment (road or transit) | route of a pair, class and mode |
| `lines` | `omn.assign_transit`, `omn.run` with transit | line and call at a stop |
| `modes` | `omn.run` | demand row and mode it may use |
| `iterations` | every model | iteration |

`omn.run` puts the tables of all its modes one after the other, each row naming its `mode`.

## The tables

**links**

| Column | Unit | Meaning |
|---|---|---|
| `link_id`, `mode` | text | The link, and the mode whose flow the row gives; connectors are included. |
| `road_class` | text | The link's road class (`connector` for a connector). |
| `flow` | vehicles per hour (cars, bikes), persons per hour (walkers) | The flow on the link. |
| `flow_car_equivalent` | car equivalents per hour | Cars only: the flow with each class's vehicles counted by its car equivalent. |
| `free_flow_min` | min | The free-flow time. |
| `time_min` | min | The time at the final flows (for bikes and walkers, the free-flow time). |
| `volume_capacity` | none | Cars only: the flow in car equivalents over the capacity; missing without a capacity. |

**link_classes**: `link_id`, `mode`, `class_id`, `flow` (that class's flow, per hour) and `cost` (the class's cost
of the link at the final times, in its cost units).

**skims**

| Column | Unit | Meaning |
|---|---|---|
| `origin`, `destination`, `class_id`, `mode` | text | The pair, the class and the mode. |
| `cost` | cost units | Car, bike, walk: the cost of the cheapest of the pair's routes at the final times (those the assignment used; for a pair without demand, those of the route-set search). Transit: the cost of its cheapest transit route, each line with its own wait, whichever way transit is assigned (the optimal strategy's expected cost is `strategy_cost`). |
| `logsum` | cost units | The logsum over the routes the assignment used for the pair (the choice of mode's), or for a pair without demand over the routes of the fixed route-set search at the final costs (after a route-based SUE, at free-flow cost, priced at the final costs); transit: over its cheapest transit routes; empty for a mode by shortest routes (cars under the DUE or all-or-nothing, walking, bikes by `shortest`), which has none (see [Skims](skims)). |
| `time_min` | min | Along the pair's cheapest route (that of `cost`); transit: the minutes ridden, waited and walked along it. |
| `length_m` | m | As `time_min`, for the length; missing for transit. |
| other columns | the column's own | Each link column that enters the class's cost (a `<mode>.<column>` coefficient, a toll's `car.toll_eur` among them), summed along the pair's cheapest route. |
| `access_walk_min`, `first_wait_min`, `in_vehicle_min`, `transfer_walk_min`, `transfer_wait_min`, `transfers`, `egress_walk_min`, `fare_eur` | min, min, min, min, min, transfers, min, euros | Transit only: the parts of a journey along the cheapest transit route (see [Skims](skims)). |
| `strategy_cost`, `strategy_access_walk_min`, `strategy_first_wait_min`, `strategy_in_vehicle_min`, `strategy_transfer_walk_min`, `strategy_transfer_wait_min`, `strategy_transfers`, `strategy_egress_walk_min`, `strategy_fare_eur`, `strategy_time_min` | cost units, min, min, min, min, min, transfers, min, euros, min | Transit only: the optimal strategy's expected cost, its expected parts (the same parts as the cheapest route's; the cost is each part times its coefficient) and its expected minutes walked, waited and ridden (see [Transit](transit)). |

The skims of a model hold the pairs with demand of the mode, also each zone to itself with trips with
`skim_pairs="demand_and_inside"`, or every pair with `skim_pairs="all"`.
`omn.skim(network, classes, mode, link_times=None, transit=None)` gives the skims of every pair of zones (transit
with its lines), at free-flow times or at the times given (a Series of minutes by
`link_id`, such as a result's car times); `omn.shortest_route(network, origin, destination, ...)` gives the
cheapest route of one pair:

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit)
car_times = result.links[result.links["mode"] == "car"].set_index("link_id")["time_min"]
skims = omn.skim(dotnet.network, dotnet.classes, mode="car", link_times=car_times)
print(omn.shortest_route(dotnet.network, "z037", "z026", classes=dotnet.classes, link_times=car_times))
```

**routes** (a logit assignment)

| Column | Unit | Meaning |
|---|---|---|
| `origin`, `destination`, `class_id`, `mode`, `route` | text, number | The pair, class and mode, and the route's number in its set (a fixed set: cheapest first at free-flow cost; a grown set: in the order found). |
| `links` | text | Road routes: the link ids, in order, joined by `;`. |
| `legs` | text | Transit routes: the rides, `line:stop boarded>stop left`, joined by `;`. |
| `length_m` | m | Road routes: the length. |
| `in_vehicle_min` | min | Transit routes: the minutes ridden. |
| `time_min` | min | At the final times (transit: ridden, waited and walked). |
| `cost` | cost units | The class's cost of the route at the final times. |
| `path_size` | none | The route's path size within its pair's set. |
| `probability` | none | The route's logit probability within its pair's set, at the final costs. |
| `flow` | trips per hour | The trips on the route. |

**lines** (transit): `line_id`, `sequence`, `stop_id`, then `boardings` and `alightings` per hour at that call and
`flow`, the riders per hour on to the next stop.

**modes** (`omn.run`): `origin`, `destination`, `class_id`, `modes` (the row's set of modes), `mode`, `cost` (the
mode's least cost, the cost of its cheapest route at the final costs), `logsum` (the mode's logsum over its routes in
the choice of mode; empty for a mode by shortest routes, whose choice takes its `cost`), `asc` (the class's
`asc_<mode>`, which the choice adds to the logsum or the cost), `share` (of the row's trips) and `trips_per_h`.

**iterations**

| Column | Unit | Meaning |
|---|---|---|
| `loop` | text | The loop the row is an iteration of: an assignment's, by its mode, or `modes` for the mode loop. |
| `iteration` | number | Its number (0 for a model of one loading). |
| `gap` | none | The relative gap (DUE, system optimum), the residual of the route flows (SUE), or the mode gap (mode loop); missing for one loading. |
| `step` | none | The step taken; missing at the iteration that stops. |
| `objective` | vehicle minutes per hour | Under the DUE, Beckmann's objective; under the system optimum, the total time; both only when every class counts as one car (missing otherwise). |
| `seconds` | s | The time since the model started. |
| `car_gap` | none | The mode loop only: the car's gap at the end of the iteration. |

## The record

`result.record` holds the package's `version`; the `model` (`assign`, `assign_transit` or `run`)
and for an assignment its `mode`; the `settings` the model used (for a run, per mode; under logit routes always
`route_set`, `fixed` or `grown`); the network's `parameters`;
the `classes` with all their coefficients; the counts of the `network`, the `demand` and the `transit` lines;
every warning met, with its count (`warnings`); what the model found (`found`); and its run time in `seconds`.
`found` holds the iterations, the gap and what stopped the loop (`stopped_by`), the mode gap of a run (whose car's
gap is `car_gap`, apart from its mode loop's; per mode, `modes.car.gap`), the trips
inside one zone and without a route, how a link-based SUE's sets grew (`route_sets`, in the record of `omn.assign`
only, not of `omn.run`), and per mode: the trips
assigned, the share, the hours and kilometres travelled per hour on links other than connectors, the mean time of
a trip (connectors included) and, for transit, the boardings.

`result.summary()` shows the main numbers of the record as a table of `quantity`, `mode`, `value` and `unit` (see
[Getting started](getting-started) for an example).

## Saving and opening a result

`result.save(folder)` writes each table as `<name>.parquet` and the record as `run_record.toml` (a result saved
into a folder that holds another replaces it: the file of a table this result does not hold is removed, and no
other file of the folder is touched); `omn.Result.open(folder)` reads them back:

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit)
result.save("dotnet_run")
opened = omn.Result.open("dotnet_run")
print(opened)
```

```
Result(links (408 rows), link_classes (1632 rows), iterations (23 rows), routes (29209 rows), skims (18680 rows), modes (18680 rows), lines (102 rows))
```

A result keeps four things in memory only, so that a result opened from a folder has none of them: the `network`
and the `transit` lines it ran on (the map of an opened result needs them: `opened.map("map.html", network,
transit)`); its `loads`: per road mode the routes its assignment used, from which they are found again (the
loadings of an assignment to shortest routes, the route sets of a logit), and after `omn.run` with transit lines
the transit routes of the choice of mode; and, of `omn.assign` and `omn.assign_transit`, the demand rows it
assigned, from which its map takes its pairs of zones.

## The routes behind an assignment to shortest routes

At a DUE (or a system optimum) the link flows are a weighted sum of the all-or-nothing loadings of the iterations,
and each loading sends a pair's trips on its shortest route at that loading's costs. `result.routes_between(origin,
destination, class_id=None, mode="car")` finds each pair's routes again, one shortest-route tree per loading, and
returns the distinct routes with the summed weights of the loadings that took them: the columns `origin`,
`destination`, `class_id`, `mode`, `route` (0 the route of most weight), `links`, `length_m`, `time_min` and `cost`
(at the final times, as the skims and `omn.shortest_route` give it), `weight` (a pair's
weights add up to 1) and `flow` (the pair's trips times the weight).
Without congestion there is one loading, at the final costs. A mode assigned by the logit has its routes in the
`routes` table instead, and asking `routes_between` for it raises an error that says so. [Assignments](assignments)
shows it on one pair of DOTNET.
