# Route sets

The logit assignments (the stochastic assignment, the two stochastic user equilibria, and the logit among transit
routes) spread each pair's trips over a set of routes, and the choice of mode prices each mode by the routes its
assignment used. This page says how the sets are made, which settings shape them, and which routes the choice of
mode and the map take.

## The settings

| Setting | Unit | Default | Meaning |
|---|---|---|---|
| `route_set_size` | routes | 6 | The size of a fixed route set: the routes generated and loaded (also those `omn.routes` gives and those searched for a pair without demand in the skims). |
| `max_routes` | routes | 6 | For every assignment, how many of the routes it used for a pair the choice of mode prices, the skims' logsum takes and the map draws (below). |
| `route_cost_tolerance` | none | 0.0001 | When those routes are picked, costs within this share of the pair's cheapest count as equal (below). |
| `link_penalty` | none | 0.2 | How the routes of a set are made to differ: each route after the first is the cheapest loopless route at link costs raised by the routes already in the set, a link that $n$ of them take costing `link_penalty` × $n$ × its cost more. |
| `path_size_penalty` | cost | 0 | A second way to make them differ, in cost units: a link that $n$ routes of the set take costs `path_size_penalty` × (its length / the first route's length) × $n/(n+1)$ more. |
| `route_set` | none | `grown` under congestion (cars), `fixed` without it | `fixed`: each pair's `route_set_size` routes are made once, at free-flow cost (the route-based SUE). `grown`: the sets grow during the assignment (the link-based SUE). |
| `search_gap` | none | 0.001 | Under `grown`: new routes are looked for when the residual of the route flows on the present sets is at or under this number (infinity: at every iteration). |
| `search_routes` | routes | 1 | Under `grown`: the routes each pair gains at a search, its cheapest loopless routes at the costs of the iteration (1: its cheapest route). |
| `seed_routes` | routes | 3 | Under `grown`: the sets start from each pair's cheapest route at free-flow cost (0), or from the `seed_routes` routes a fixed set of that size would hold. |
| `cap_routes` | routes | 6 | Under `grown`: the most routes a pair's set may hold (0: no largest size). |
| `at_cap` | none | `keep` | Under `grown` with `cap_routes`: a new route found for a full set is left out (`keep`), or takes the place and the flow of the set's costliest route when it costs less (`replace`, an experimental option: it can end on a worse set than `keep`, below). |
| `join_rule` | none | `new` | Under `grown`: of the routes found at a search, every new one joins a set with room (`new`), or only those that cost no more than the set's costliest route (`cheaper`). |
| `route_generators` | none | `penalty` | Which generators give the candidates of a set, a list: `penalty`, `cheapest`, `draws`, `labels`, `elimination` (see [Generators and filters](#generators-and-filters)). |
| `route_candidates` | routes | 0 | How many routes `penalty` and `cheapest` each search before the filters; 0: `route_set_size`. |
| `route_labels` | none | `length_m` | Under `labels`: the link columns, each adding the route of its least sum (`time`: the mode's free-flow time). |
| `route_draws` | draws | 20 | Under `draws`: the number of draws. |
| `draw_spread` | none | 0.2 | Under `draws`: the spread $\sigma$ of the random factor of a link's cost. |
| `draw_congestion` | none | 0 | Under `draws`: how much wider the spread is on a link prone to congestion, $\gamma$. |
| `draw_congestion_column` | none | none | Under `draws`: the link column that says how prone to congestion a link is, $w_a$. |
| `route_seed` | none | 1 | Under `draws`: the seed of the random numbers. |
| `route_eliminations` | links | 5 | Under `elimination`: how many links of the pair's cheapest route are closed, one at a time. |
| `max_detour_cost` | none | infinity | A filter: no route dearer than (1 + this) times the pair's cheapest route. |
| `max_detour_length` | none | infinity | A filter: no route longer than (1 + this) times the pair's cheapest route. |
| `max_overlap` | none | 1 | A filter: no route that shares with one route already taken more than this part of that route's length. |
| `parallel_routes` | none | `kept` | `dropped`: of the routes through the same nodes only the cheapest stays. |
| `route_selection` | none | `cheapest` | The order the candidates are tried in: by cost, or `frequent`, by how often they were found. |

[Parameters](parameters) gives where each default comes from.

## A fixed set

A fixed set is made once, at the class's free-flow costs. Its first route is the pair's cheapest loopless route
(loopless routes are found by the method of [Yen 1971](#yen-1971)).
Each next route is the cheapest loopless route at raised costs that is not in the set yet: a link that $n$ routes
of the set already take costs $(1 + \lambda n)$ times its cost, plus $\pi\,(l_a / L_1)\,n/(n+1)$, with
$\lambda$ the `link_penalty`, $\pi$ the `path_size_penalty`, $l_a$ the link's length and $L_1$ the first route's
length. The raised costs only choose the routes: the routes are then costed at their own costs and listed
cheapest first. With both penalties 0 the set is the pair's `route_set_size` cheapest loopless routes; on a grid of
city streets these are nearly one route (they differ by a block here and there), which is why the default penalty
is above 0. A penalty below about 0.05 can make the search slower than none, because the routes already found then
cost little more and have to be stepped past.

`omn.routes(network, origin, destination, mode, route_set_size, ...)` gives the fixed set of one pair at free-flow times, with
each route's probability by the logit within the set. On DOTNET, the bike routes of one pair, without and with
the default penalty:

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
for penalty in (0.0, 0.2):
    routes = omn.routes(dotnet.network, "z037", "z026", mode="bike", classes=dotnet.classes,
                        class_id="bike-transit", link_penalty=penalty)
    print(routes[["route", "links", "length_m", "time_min", "path_size", "probability"]].round(3).to_string(index=False))
```

```
 route                                                             links  length_m  time_min  path_size  probability
     0                       bike:41-40;bike:40-35;bike:35-34;bike:34-28    6000.0      24.0      0.306        0.227
     1                       bike:41-40;bike:40-35;bike:35-29;bike:29-28    6000.0      24.0      0.306        0.227
     2                       bike:41-36;bike:36-35;bike:35-34;bike:34-28    6000.0      24.0      0.472        0.227
     3                       bike:41-36;bike:36-35;bike:35-29;bike:29-28    6000.0      24.0      0.472        0.227
     4 bike:41-40;bike:40-35;bike:35-34;bike:34-33;bike:33-27;bike:27-28    8000.0      32.0      0.542        0.046
     5 bike:41-40;bike:40-35;bike:35-29;bike:29-23;bike:23-22;bike:22-28    8000.0      32.0      0.542        0.046
 route                                                  links  length_m  time_min  path_size  probability
     0            bike:41-40;bike:40-35;bike:35-34;bike:34-28    6000.0      24.0      0.444        0.227
     1            bike:41-40;bike:40-35;bike:35-29;bike:29-28    6000.0      24.0      0.444        0.227
     2            bike:41-36;bike:36-35;bike:35-34;bike:34-28    6000.0      24.0      0.444        0.227
     3            bike:41-36;bike:36-35;bike:35-29;bike:29-28    6000.0      24.0      0.444        0.227
     4 bike:41-40;bike:40-39;bike:39-33;bike:33-27;bike:27-28    8000.0      32.0      0.833        0.046
     5 bike:41-36;bike:36-24;bike:24-23;bike:23-22;bike:22-28    8000.0      32.0      0.833        0.046
```

The four routes of 6 000 m (24 minutes) are the same in both sets. Without a penalty, the two routes of 8 000 m
are detours of the first two that keep half their links (path size 0.542); with the penalty they take other
streets (path size 0.833). The bike classes of DOTNET have a path-size coefficient of 0, so the probabilities
depend on the times alone: each 24-minute route gets 22.7 % and each 32-minute route 4.6 %. The sets are kept with
the network, by mode, size, penalty and cost: runs on the same network reuse them, and a changed network makes its
own.

## Generators and filters

The penalty search is one way to find routes that differ, and its result depends on the penalty: too small and the
routes leave the cheapest route for a block and join it again, too large and they go far round. No single way of
generating routes gives good sets on every network; what the comparisons advise
([Bekhor et al. 2006](#bekhor-2006), [Prato 2009](#prato-2009)) is to take the routes of several generators together
and then to drop the ones that are not reasonable. The settings below do that. At their defaults they do nothing: a
set is then the penalty search's, as above; and a setting of a generator that is not named changes nothing.

**Where they are read.** They are read by every search of a set of more than one route:

| Search | Read |
|---|---|
| A fixed set (`route_set="fixed"`: the route-based SUE, the bikes' logit loading, the stochastic assignment) | yes |
| `omn.routes`, `omn.skim`, and the skims of pairs without demand (`skim_pairs` other than `demand`) | yes |
| A set that grows: the routes it starts from (`seed_routes` above 1; the cars' default, the link-based SUE, starts from 3) | yes |
| A set that grows: the routes it gains at a search (`search_routes` above 1) | yes, within that search |
| A set that grows by each pair's cheapest route (`search_routes=1`, `seed_routes=0`) | no |
| An assignment to shortest routes (all-or-nothing, the DUE), a walker's one route, transit routes | no |

So the cars' default assignment reads them for the routes its sets start from, and not at its searches: to give
cars a set made by these settings alone, ask for `route_set="fixed"`. A run's record names them only where they are
read. In a set that grows, a search is made at the costs of one iteration, and the filters compare the candidates of that search with each
other, not with the routes the set already holds: a route found at a later search can share more than `max_overlap`
with a route found before. In such a search the generator `penalty` has no penalty (a search of a set that grows
never has): it gives the cheapest routes, as `cheapest` does.

A pair's set is made in three steps:

1. **The candidates** are the pair's cheapest route and the routes of every generator named in `route_generators`,
   all at the costs of the search (the class's free-flow costs for a fixed set). Among routes of equal cost the
   pair's cheapest route is the first route of `penalty` or `cheapest` when one of them is named.
2. **The routes are taken** from the candidates one by one, the cheapest route first, then in order of cost (or,
   with `route_selection="frequent"`, in order of how often the generators found them), each one unless a filter
   drops it, until `route_set_size` are taken.
3. **The set** is the routes taken, listed cheapest first. A set can hold fewer routes than `route_set_size`.

| Generator | The routes it gives each pair | Its settings |
|---|---|---|
| `penalty` | The penalty search of [A fixed set](#a-fixed-set). | `link_penalty`, `path_size_penalty`, `route_candidates` |
| `cheapest` | The cheapest loopless routes ([Yen 1971](#yen-1971)). | `route_candidates` |
| `draws` | Monte Carlo ([Sheffi and Powell 1982](#sheffi-powell-1982)): in each draw every link's cost is multiplied by a random factor and each pair takes its cheapest route at the drawn costs. | `route_draws`, `draw_spread`, `draw_congestion`, `draw_congestion_column`, `route_seed` |
| `labels` | Labelling ([Ben-Akiva et al. 1984](#ben-akiva-1984)): for each label the cheapest route by one link column alone, for example the shortest route. | `route_labels` |
| `elimination` | Link elimination ([Azevedo et al. 1993](#azevedo-1993)): the cheapest route when one link of the pair's cheapest route is closed, for several links spread evenly along it. | `route_eliminations` |

**Draws.** In draw $d$ the cost of link $a$ is

$$c_a^{(d)} = c_a \, e^{\sigma_a z_{a,d}}$$

$$\sigma_a = \sigma \, (1 + \gamma \, w_a)$$

with $c_a$ the link's cost, $z_{a,d}$ a standard normal number drawn for the link and the draw, $\sigma$ the
`draw_spread`, $\gamma$ the `draw_congestion` and $w_a$ the link's value in the column `draw_congestion_column`
(0 without a column). The factor has median 1; at a spread of 0.2 half of the draws lie between 0.87 and 1.14. One
tree of cheapest routes per origin and draw serves all the pairs of the origin, so a draw costs about as much as an
all-or-nothing loading. Routes around a link are found more often when the link is drawn wider, which is what
$\gamma$ and $w_a$ are for: $w_a$ says how prone to congestion the link is. Any numeric link column serves, for
example the volume over capacity of an earlier run:

```python
earlier = omn.assign(network, demand, classes, mode="car", routes="shortest", congestion=False)
ratio = earlier.links.set_index("link_id")["volume_capacity"].fillna(0.0)
network = network.with_column("earlier_volume_capacity", ratio)
result = omn.assign(network, demand, classes, mode="car", route_set="fixed", route_generators=["penalty", "draws"],
                    draw_congestion=5.0, draw_congestion_column="earlier_volume_capacity")
```

A draw's numbers depend on `route_seed` and the number of the draw alone: the sets are the same on every run and at
any number of threads.

**Labels.** `route_labels=["length_m"]` adds each pair's shortest route; `"time"` its quickest at free-flow times
(for a class that pays for more than time); any other numeric link column the route of the least sum of that column:
the link times of an earlier run, a toll, a measure of stress. A label is searched on the links the class may use.
A column that lacks a value on a link of the mode is left out for that mode, so a column written for car links
alone leaves the bikes' sets as they are; this is warned of once and counted (`labels_left_out`). A column that
the links do not have is refused.

**Elimination** searches a tree for each pair and closed link (the pairs of one origin that close the same link
share one), where the other generators search a tree per zone: it is the slowest generator.

**The filters** drop a candidate when

- its cost is more than (1 + `max_detour_cost`) times the cost of the pair's cheapest route;
- its length is more than (1 + `max_detour_length`) times the length of the pair's cheapest route;
- the length it has in common with one route already taken is more than `max_overlap` times the length of that
  route ([Chondrogiannis et al. 2020](#chondrogiannis-2020)): this is the route that leaves another for a block and
  joins it again. Taken cheapest first, no two routes of a set then share more than that part of the one taken
  first;
- with `parallel_routes="dropped"`, a cheaper candidate passes the same nodes (the two differ only by links that lie
  side by side).

The pair's cheapest route is always in the set. The filters need candidates to choose among: `route_candidates`
makes `penalty` and `cheapest` search more routes than the set holds. An example, the car sets of Delft at free-flow
times, as the penalty search makes them and with twelve candidates a pair and three filters, measured by
`omn.route_stats` (next section):

```python
import openmobinet as omn

delft = omn.case("delft")
columns = ["class_id", "pairs", "routes_mean", "cost_detour_max", "cost_over_110", "path_size_mean",
           "routes_overlapping", "routes_parallel"]
filters = {"route_candidates": 12, "max_overlap": 0.8, "max_detour_cost": 0.5, "parallel_routes": "dropped"}
for settings in ({}, filters):
    result = omn.assign(delft.network, delft.demand, delft.classes, mode="car", routes="logit", congestion=False,
                        **settings)
    print(omn.route_stats(result.routes, delft.network)[columns].round(3).to_string(index=False))
```

```
        class_id  pairs  routes_mean  cost_detour_max  cost_over_110  path_size_mean  routes_overlapping  routes_parallel
car-bike-transit    575        6.000            1.369          0.166           0.443                1906               20
     car-transit    369        6.000            1.311          0.150           0.439                1223               10
     outside-car    377        5.987            1.878          0.198           0.359                1655               38
       goods-car    311        6.000            1.311          0.138           0.437                1043                6
        class_id  pairs  routes_mean  cost_detour_max  cost_over_110  path_size_mean  routes_overlapping  routes_parallel
car-bike-transit    575        5.341            1.475          0.267           0.547                  30                0
     car-transit    369        5.341            1.457          0.245           0.543                  20                0
     outside-car    377        4.366            1.498          0.433           0.556                  15                0
       goods-car    311        5.254            1.457          0.229           0.548                  17                0
```

Of the 3 450 routes of the first class, 1 906 have more than 0.8 of their own length on one other route of their
pair before; of the 3 071 after, 30. Those that are left are routes shorter than a cheaper route they lie on: the
filter measures what two routes share against the length of the one taken first, the statistic against a route's own
length. Routes that differ more cost more: the share of routes more than 1.1 times as dear as their pair's cheapest
rises.

## The statistics of a route set

`omn.route_stats(routes, network)` takes a routes table (the `routes` of a result, or what `omn.routes` gives) and
returns one row per mode and class, to judge a set or to compare two:

| Column | Meaning |
|---|---|
| `pairs`, `routes` | The number of pairs of zones and of routes. |
| `routes_mean`, `routes_median`, `routes_max` | Routes per pair. |
| `cost_detour_mean`, `cost_detour_max` | A route's cost over the cost of its pair's cheapest route, over all routes (the cheapest counts as 1). |
| `cost_over_110`, `cost_over_125`, `cost_over_150` | The share of the routes whose cost is above 1.1, 1.25 and 1.5 times that of the pair's cheapest; `detours=(1.1, 1.25, 1.5)` names the values, one column each. |
| `length_detour_mean`, `length_detour_max`, `length_over_110`, `length_over_125`, `length_over_150` | The same for a route's length over the length of the pair's cheapest route (below 1 for a shorter route). |
| `path_size_mean` | The mean path size: 1 when no route shares a link with another of its pair. |
| `routes_overlapping` | The routes with more than `overlap` (0.8) of their length on links that one other route of the pair takes too. |
| `routes_parallel` | The routes that pass the same nodes as another route of the pair. |
| `trips_off_cheapest` | The share of the trips that are not on their pair's cheapest route. |
| `routes_tiny` | The routes with less than `tiny` (0.01) of their pair's trips. |

The costs are those of the table, so after an assignment under congestion they are at the final times. The trips
are the routes' `flow`; a pair none of whose routes has a flow (the rows of `omn.routes`) counts as one trip, spread
by `probability`. The two counts that need the links' lengths and nodes are missing without `network`, and for
transit routes, which have no `links`.

## A set that grows

Under `route_set="grown"` (the link-based SUE, the cars' default under congestion; without congestion a set never
grows, so asked then, it is warned of and each pair keeps the routes its set starts with, loaded by the logit: at the
defaults the 3 routes of `seed_routes`), each pair's set starts from `seed_routes` routes made as for a fixed set (3
at the default), or with `seed_routes=0` from its `search_routes` cheapest routes at free-flow cost (its cheapest
route at the default). Whenever the residual of the route flows
on the present sets is at or under `search_gap`, each pair's `search_routes` cheapest loopless routes at the
current link times join its set if they are new. A search finds no other route: one that is never among the
pair's `search_routes` cheapest at a search never joins, even when it is quicker than routes already in the set. A new route starts without flow and takes its share from the next
iterations; every route found keeps its flow to the end, even when it is no longer among the cheapest. A route is
numbered in the order it was found. [Assignments](assignments) compares the two kinds of set on the built-in cases.

**Starting from a few routes.** With `seed_routes` above 0 (3 by default) every set starts from that many routes,
found as for a fixed set (the pair's cheapest route at free-flow cost, then routes that differ from it by the
`link_penalty`), and then grows as above. No pair with a second route is then left on its cheapest route alone,
and fewer routes join during the assignment, so the result depends less on which routes happened to be the cheapest
along the way.

**A largest size.** With `cap_routes` above 0 (6 by default) no set holds more routes than that. A set with room
takes a new route as before. For a set that is full, `at_cap` says what happens to a new route found for it:

- `keep` (the default): the route is left out. The set keeps the routes it holds, with their flows, and the
  equilibrium is that of those routes.
- `replace` (an experimental option): when the new route costs less, at the costs of the search, than the set's
  costliest route, it takes that route's place; otherwise it is left out. The flow of the route that leaves becomes
  the new route's, the links' times are taken again at the flows so moved, and the loop goes on from there. The new
  route takes the number of the route it replaces. A route that has left a set never joins it again: under
  congestion a route that carries nothing looks cheap, so the route that left would come back at the next search and
  the two would take each other's place without end.

**`replace` can end on a worse set than `keep`.** A route found for a full set carries nothing yet, while the routes of
the set carry their trips, so it looks cheaper than it will be once it has taken a route's flow; and the route that
leaves cannot come back. Four parallel links of 10.0, 10.1, 10.2 and 10.3 minutes at free flow, 1 000 vehicles per
hour each, 3 000 vehicles per hour, sets started from three routes and held to three (`nest_scale=1`): `keep` ends on
links one, two and three. Under `replace` link four, empty and so the cheapest, takes the place of link three, the
set's costliest; link three, empty in its turn, would be the cheapest again but may not come back, and the set ends
on links one, two and four, whose logsum is 10.557 minutes against 10.517. On the built-in cases, cars alone at a gap
of 0.000001, measured by the sum over the pairs and classes of trips times the logsum of the final set (what the
travellers perceive; lower is better), in the six settings measured `replace` ends up to 2.8 % above `keep` (DOTNET, sets started from one route
and held to two: 34 589.9 against 33 646.6 cost units × trips per hour; Delft, started from two and held to three:
2.6 % above) and at best 0.15 % below it (DOTNET, started from three and held to four). Use `keep` unless the
replacement itself is what you study.

With several new routes found for one pair at a search (`search_routes` above 1), they are taken cheapest first. A set
asked to start from more routes than `cap_routes` starts from `cap_routes` routes, with a warning when `seed_routes`
was asked for and without one when it is the default (the record holds the seed used). With
`cap_routes=1` every pair keeps the one route its set starts from, its cheapest at free-flow cost: an all-or-nothing
loading, in which no route can take another's place (one route a pair always carries all the pair's trips, so there is
no equilibrium between routes to find); `at_cap="replace"` is then warned of and taken as `keep`. The record of
`omn.assign` gives, under `route_sets`, the routes the sets hold at the end (`routes_found`: every route found,
unless a largest size or the joining rule kept some out) and counts the sets that are full at the end
(`sets_at_cap`), the new routes found for a full set that did not join it, whatever the joining rule
(`routes_left_out`), and the routes that took another's place (`routes_replaced`):

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
result = omn.assign(dotnet.network, dotnet.demand, dotnet.classes, mode="car", seed_routes=3, cap_routes=4)
print(result.record["found"]["route_sets"])
```

```
{'routes_found': 9783, 'last_growth': 29, 'sets_at_cap': 195, 'routes_left_out': 30, 'routes_replaced': 0}
```

On DOTNET, cars alone, the sets started from 3 routes and held to 4 end with 9 783 routes for 3 196 pairs and classes;
195 sets are full, and 30 new routes found for them were left out. With `at_cap="replace"` 32 routes take another's
place instead, and the assignment needs 52 iterations where `keep` needs 35.

**The joining rule.** Under `join_rule="cheaper"` a route found at a search joins a set with room only when it costs
no more, at the costs of that search, than the costliest route of its pair's set; the routes a set starts from are
not under the rule. A pair's cheapest route always passes it, so with `search_routes=1` the rule changes nothing.
More generally, when a search returns the pair's cheapest routes at the current costs (as it does at the defaults
of [Generators and filters](#generators-and-filters): its `search_routes` cheapest loopless routes), the pair's
$k$-th cheapest route costs no more than the $k$-th cheapest route of its set, so the rule can hold a route back
only from a set that holds fewer routes than `search_routes`: for example a set started from one route
(`seed_routes=1`) and searched for three (`search_routes=3`). A search by other generators or filters can return
dearer routes (a filter drops a cheap route, a draw finds a dear one), and the rule can then hold a route back from
a set of any size.

## The routes an assignment keeps, and the routes the choice of mode and the map take

**An assignment keeps every route it uses, with its flow.** For a logit assignment they are its route sets, in the
result's `routes` table. For an assignment to shortest routes (all-or-nothing, the DUE, the system optimum) they are
the shortest routes of its all-or-nothing loadings, each with the weight of the loadings that took it;
`result.routes_between(origin, destination)` finds them again from the loadings, which the result keeps in memory.

**The choice of mode and the map take, of those routes, each pair's `max_routes` routes of lowest cost** at the
final times (costs within the relative `route_cost_tolerance`, 0.0001, of the pair's cheapest count as equal, as a
DUE's used routes cost the same to within its gap; of equal cost the route of more flow, then the one found first),
or all of them when the assignment used fewer. The gap of the equilibrium has no part in this. The choice of mode
prices a mode with logit routes by the logsum over those routes, with path sizes taken over them, so that every such
mode is priced over at most `max_routes` routes, and a mode by shortest routes (a DUE's cars among them) by the cost
of the cheapest of them, its least cost: it has no logsum; the map draws them, each with its trips, and says on the
pair's card when the assignment used more. **Walking** always
takes its shortest path (asked by the logit, it is warned of and replaced), so it always has that one route.

The skims give the `cost` of the cheapest of these routes and, for a mode with logit routes, the `logsum` over
them, the one the choice of mode takes (see [Skims](skims)).
