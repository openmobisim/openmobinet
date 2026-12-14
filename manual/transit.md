# Transit

Transit is modelled by frequency: a line is one direction of one sequence of stops, run at a headway, and a
traveller knows the headways but not the timetable. `omn.assign_transit(network, transit, demand, classes)` assigns
every demand row that names `transit`, in one of two ways: by optimal strategies (`routes="strategies"`, the
default) or by the logit among each pair's transit routes (`routes="logit"`). [The tables](tables) gives the three
tables of the lines and how stops are joined to the walking network.

## The parts of a journey

A transit journey is made of parts, and its cost is the sum of each part times the class's coefficient for it
(see [Classes and costs](classes-and-costs)):

| Part | Coefficient | Unit of the part |
|---|---|---|
| The walk from the origin to the first stop, the stop's gap included | `transit_access_min` | min |
| The first wait | `transit_first_wait_min` | min |
| The time in vehicles | `transit_in_vehicle_min` | min |
| The walks between two rides, the stops' gaps included | `transit_transfer_walk_min` | min |
| The later waits | `transit_transfer_wait_min` | min |
| Each boarding after the first | `transit_transfers` | transfers |
| The walk from the last stop to the destination | `transit_egress_min` | min |
| The fare of each line boarded | `transit_fare_eur` | euros |

Transit's alternative-specific constant, `asc_transit`, is not a part of the cost: only the choice of mode adds it
(see [The choice of mode](mode-choice)).

To give each walk its own coefficient, the walking network is laid out three times: before the first ride (the
access layer), between rides (the transfer layer) and after the last ride (the egress layer). A journey starts at
its origin's node in the access layer and ends at its destination's node in the egress layer, and no walk leads
from the first to the last, so a journey holds at least one ride: a journey on foot alone is the walking mode.
Walks are taken at the network's walking speed, and never through another zone's centroid.

**Waits.** The wait for vehicles that come every $h$ minutes is `wait_factor` × $h$; the default 0.5 is the mean
wait for vehicles at regular intervals ([Spiess and Florian 1989](#spiess-florian-1989)).

## Optimal strategies

**How it works** ([Spiess and Florian 1989](#spiess-florian-1989)). A traveller does not choose one itinerary but a strategy: at each stop,
a set of attractive lines, and the rule to board the first vehicle of them to come. Waiting for several lines
together shortens the wait: the combined wait at a stop is `wait_factor` over the sum of the attractive lines'
frequencies, and each line takes a share of the boardings in proportion to its frequency. Among all strategies the
one of least expected cost is found for every destination, and the trips follow it, with the lines that tie or
nearly tie taken in as well (`tie_tolerance`, below): their flows on the lines are its expected flows. The skims give the strategy's expected cost as `strategy_cost`, its expected parts split as its
cost is, the same parts as a route's (`strategy_access_walk_min`, `strategy_first_wait_min`, `strategy_in_vehicle_min`,
`strategy_transfer_walk_min`, `strategy_transfer_wait_min`, `strategy_transfers`, `strategy_egress_walk_min`,
`strategy_fare_eur`: the cost is each part times its coefficient), and its expected minutes walked, waited and ridden
as `strategy_time_min` (see [Skims](skims)).

The example network of the paper shows how. Four lines join four stops: line 1 from O to D in 25 minutes; line 2
from O by X to Y (7 and 6 minutes); line 3 from X by Y to D (4 and 4 minutes); line 4 from Y to D (10 minutes);
they come every 12, 12, 30 and 6 minutes.

```{image} _static/figures/transit_strategy_network.png
:alt: The four lines of the example network of Spiess and Florian (1989) as rows over the stops O, X, Y and D, each ride with its minutes and each line with its headway.
```

**The graph of the strategies.** Each stop is a node where a traveller waits for the lines that leave it; a
traveller riding on a line past a stop is a node of its own (on line 2 at X, on line 3 at Y), from which they stay
on board, without a wait, or alight. An arc that boards a line carries that line's headway; the wait at a stop is
found from the headways of its attractive lines together (step 1).

```{image} _static/figures/transit_strategy_graph.png
:alt: The graph of the strategies of the example: the stops O, X, Y and D, a node on line 2 at X and one on line 3 at Y, and the arcs of the four lines, each with its minutes ridden and the headway of the line it boards.
```

**Step 1, backward from D.** Each node gets its expected time to D, nodes nearer D first. At a stop, the lines are taken
in increasing order of their ride plus the expected time from where they lead; a line is attractive when that sum
is less than the stop's expected time with the lines already attractive, and the stop's expected time is then the
combined wait, `wait_factor` over the sum of the attractive lines' frequencies, plus the mean, weighted by their
frequencies, of each attractive line's ride plus the expected time from where it leads. At Y, lines 3 and 4
together come every 5 minutes: a wait of 2.5 minutes, then rides of 4 and 10 minutes taken by one sixth and five
sixths of the travellers, 11.5 minutes. On line 2 at X, staying on board (6 + 11.5 = 17.5 minutes) costs less than
alighting to wait at X (19.07 minutes), so alighting is not in the strategy (grey, dashed). At O, lines 1 (25
minutes) and 2 (7 + 17.5 minutes) together come every 6 minutes: $3 + \tfrac12\,25 + \tfrac12\,24.5 = 27.75$
minutes.

```{image} _static/figures/transit_strategy_backward.png
:alt: Step 1 of the optimal strategy: each arc with its minutes ridden plus the expected minutes from where it leads, each node with its expected minutes to D (27.75 from O, 19.07 from X, 17.5 on line 2 at X, 11.5 from Y, 4 on line 3 at Y), the two arcs that alight drawn grey and dashed.
```

**Step 2, forward from O.** The trips leave O and, at each stop, split among its attractive lines in proportion to
their frequencies: half on line 1 and half on line 2; on line 2 all stay on board at X; at Y, one sixth of them
board line 3 and five sixths line 4. The volumes on the lines are those of the result's `lines` table. The
expected time, 27.75 minutes, and the volumes are the paper's and openmobinet's (a validation test checks them).

```{image} _static/figures/transit_strategy_forward.png
:alt: Step 2 of the optimal strategy: on the graph, each arc's share of the trips from O to D (1/2 on line 1, 1/2 on line 2 to Y, 1/12 on line 3 and 5/12 on line 4 from Y); beside it, the lines with each segment as wide as its volume per traveller.
```

**Ties and lines nearly as good.** A line whose ride plus the expected cost from where it leads equals the stop's
expected cost changes that cost by nothing, so step 1 alone would board it or not by the last digit of a sum: a
weight written as 0.3 or computed as 0.1 × 3 would load different lines. After step 1, each stop therefore also takes
in every line that costs less than (1 + `tie_tolerance`) times the stop's least expected cost, 1 % above it by
default, and its boardings are shared among all its attractive lines in proportion to their frequencies (step 2). A
line is not taken in when its riders would next wait at the same stop again, or at a stop that is no nearer the
destination: one of higher least expected cost, or of two stops of equal cost the one the search of step 1 reached
later. Walks and rides keep their one cheapest continuation, so the rule leaves a tie between two of those alone
(boarding at the stop here or walking on to another, alighting or riding on): there the loads can still depend on the
last digit of a weight. The costs are compared as step 1 found them; the skims' `strategy_cost` and parts are the
expected values of the strategy the trips follow, so where a dearer line is taken in they lie above the least, by
less than `tie_tolerance` for each boarding of the journey. With `tie_tolerance=0` no line is taken in: the strategy
is the one of least expected cost, and of two lines that tie one is boarded.

A class that prices a later wait like the first and a transfer at nothing (a time-only class) has many ties:
riding another line ahead to a stop where the awaited line calls too costs as much as waiting for it here. Such
lines are then boarded too, and the boardings rise (on Delft with time-only classes by 2 %).

**Settings.** `routes="strategies"`, `wait_factor` (0.5), `tie_tolerance` (0.01), `threads`; and those its skims read:
`route_set_size` (6), `max_routes` (6) and `nest_scale` (0.5) for the logsum over the cheapest routes, `skim_pairs`
and `intrazonal_factor`.

**Advantages.** It is the classical assignment of frequency-based transit, it accounts for common lines (a
traveller served by two lines waits for whichever comes first), and it is fast: 0.02 seconds for DOTNET, 0.52
seconds for Delft (every demand row naming transit).

**Disadvantages.** Every traveller of a pair follows one strategy: but for the lines within `tie_tolerance`, no
trips spread to a dearer itinerary, even one nearly as good. There are no routes to list, so the choice of mode
prices transit by its routes (below), and the interactive map of a run draws those routes (that of
`omn.assign_transit` by optimal strategies draws none).

## Logit transit routes

**How it works.** Each pair's `route_set_size` cheapest transit routes are found, a route being a sequence of rides
(which line is boarded at which stop and left at which), never at one stop twice, every walk taken at its least
time. Each line is waited for on its own, `wait_factor` times its headway. The pair's trips spread over the routes
by the logit,

$$P_r \propto \exp(-\mu\, c_r - b\,\ln PS_r),$$

with $\mu$ the scale of [the choice of route](classes-and-costs.md#the-choice-of-route) (the setting `nest_scale`
is $1/\mu$), $b$ the class's `transit_ln_path_size` (0, the plain logit, on the built-in cases) and
$PS_r$ the route's path size by riding minutes. The skims give the logsum of the `max_routes` cheapest of them as
`logsum`, the one the choice of mode takes.

**Settings.** `routes="logit"`, `route_set_size` (6), `max_routes` (6), `nest_scale` (0.5), `wait_factor`,
`threads`.

**Advantages.** The trips spread over routes that are nearly as good, and the routes are listed in the result's
`routes` table with their rides, their time, their cost and their share. With $b = -1$, routes that share most of
their ride (the same line boarded one stop earlier) count as nearly one.

**Disadvantages.** Each line is waited for on its own, so the common-lines effect of the strategies is lost and
waits are longer. With $b = -1$ transit's logsum can lie above the cost of its cheapest route, and rise with
`max_routes`, because a poor route that shares a good route's ride lowers the good route's path size. On DOTNET it
took 0.20 seconds, on Delft 0.12 seconds.

## The two compared

Both assignments of every demand row naming transit (all 39 919 trips per hour of DOTNET; 18 186 trips per hour of
Delft between two different zones), on the laptop of [Getting started](getting-started), each run time the median of three runs after a first one:

| Case | Assignment | Run time (s) | Boardings per hour | Mean time of a trip, ridden, waited and walked (min) |
|---|---|---|---|---|
| DOTNET | Optimal strategies | 0.02 | 71 015 | 25.88 |
| DOTNET | Logit transit routes | 0.20 | 75 507 | 27.11 |
| Delft | Optimal strategies | 0.52 | 21 528 | 30.30 |
| Delft | Logit transit routes | 0.12 | 21 354 | 33.56 |

For one pair of DOTNET, from zone `z037` to zone `z026`:

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
for routes in ("strategies", "logit"):
    result = omn.assign_transit(dotnet.network, dotnet.transit, dotnet.demand, dotnet.classes, routes=routes)
    skims = result.skims
    pair = skims[(skims["origin"] == "z037") & (skims["destination"] == "z026")]
    print(pair[["class_id", "cost", "logsum", "time_min", "strategy_cost", "strategy_time_min"]].round(3).head(1).to_string(index=False))
    if routes == "logit":
        mine = result.routes[(result.routes["origin"] == "z037") & (result.routes["destination"] == "z026")
                             & (result.routes["class_id"] == "car-bike-transit")]
        print(mine[["route", "legs", "in_vehicle_min", "time_min", "cost", "probability"]].round(3).to_string(index=False))
```

```
    class_id  cost  logsum  time_min  strategy_cost  strategy_time_min
bike-transit 7.662    7.23      50.0          7.662               50.0
    class_id  cost  logsum  time_min  strategy_cost  strategy_time_min
bike-transit 7.662    7.23      50.0          7.662               50.0
 route                  legs  in_vehicle_min  time_min  cost  probability
     0            B4:2:40>29             7.5      50.0 7.662        0.421
     1            B2:2:36>34             7.5      50.0 7.662        0.421
     2 B4:2:40>23;M1:2:23>22            11.0      55.5 8.802        0.043
     3 B2:2:36>33;M2:2:33>27            11.0      55.5 8.802        0.043
     4 B4:2:40>35;B2:2:35>34             7.5      55.0 8.888        0.036
     5 B2:2:36>35;B4:2:35>29             7.5      55.0 8.888        0.036
```

The skims are the same whichever way transit is assigned: the cheapest route (`cost`, 7.662, and its parts), the
logsum over the six cheapest routes (7.23) and the optimal strategy's expected cost (7.662). The strategy of this
pair walks 37.5 minutes, waits 5 minutes for a bus that comes every 10 and rides 7.5 minutes. The logit spreads the
trips over six routes: the two best (two buses from different stops, 50 minutes each) take 42.1 % each, and the
others the rest. Its logsum, 7.23, lies below the cost of its cheapest route, as a logsum does when $b = 0$. A
route's `legs` are its rides, `line:stop boarded>stop left`, joined by `;`.

## What a transit assignment returns

- `lines`: per line and call (`line_id`, `sequence`, `stop_id`), the `boardings` and `alightings` per hour and the
  `flow` of riders per hour on to the next stop.
- `skims` (made when read; see [Skims](skims)): per pair with demand and class (also each zone to itself with
  trips with `skim_pairs="demand_and_inside"`; every pair with `skim_pairs="all"`), the cheapest route's `cost` and parts (`access_walk_min`, `first_wait_min`, `in_vehicle_min`,
  `transfer_walk_min`, `transfer_wait_min`, `transfers`, `egress_walk_min`, `fare_eur`) and its `time_min`; the
  `logsum` over the `max_routes` cheapest of its `route_set_size` cheapest routes; the optimal strategy's
  `strategy_cost` and its expected parts and
  minutes; `length_m` is missing.
- `routes` (logit only): per route its `legs`, `in_vehicle_min`, `time_min`, `cost`,
  `path_size`, `probability` and `flow`.
- The record: the boardings per hour and the mean time of a trip, among the rest. A pair that no journey with at
  least one ride joins has an infinite cost, is not assigned, and its demand row is counted under
  `rows_without_route`.

## Transit in the choice of mode

In `omn.run`, transit is priced in the choice of mode by the logsum over the `max_routes` cheapest of each pair's
`route_set_size` cheapest transit routes, to which the choice adds its ASC `asc_transit`, whichever way it is
assigned: so every mode with logit routes is priced by the logsum of at most
`max_routes` routes. Under optimal strategies its flows on the lines are still those of the strategies. Its skims
give both the strategy's expected cost (`strategy_cost`) and the logsum the choice of mode takes (`logsum`), which
differ: in the default runs of the built-in cases, `strategy_cost` minus `logsum` is, over every pair and class with transit trips, from -0.35 to +0.69 cost units on DOTNET and from -0.96 to +0.80
on Delft; for the pair above it is 7.662 - 7.23 = +0.43.
