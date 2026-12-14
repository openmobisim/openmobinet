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
| `seed_routes` | routes | 0 | Under `grown`: the sets start from each pair's cheapest route at free-flow cost (0), or from the `seed_routes` routes a fixed set of that size would hold. |
| `cap_routes` | routes | 0 | Under `grown`: the most routes a pair's set may hold (0: no largest size). |
| `at_cap` | none | `keep` | Under `grown` with `cap_routes`: a new route found for a full set is left out (`keep`), or takes the place and the flow of the set's costliest route when it costs less (`replace`, an experimental option: it can end on a worse set than `keep`, below). |
| `join_rule` | none | `new` | Under `grown`: of the routes found at a search, every new one joins a set with room (`new`), or only those that cost no more than the set's costliest route (`cheaper`). |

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

## A set that grows

Under `route_set="grown"` (the link-based SUE, the cars' default under congestion; without congestion a set never
grows, so asked then, it is warned of and each pair keeps the routes its set starts with, loaded by the logit: at the
defaults its cheapest route alone), each pair's set starts from its `search_routes` cheapest routes at free-flow cost
(its cheapest route at the default; or from `seed_routes` routes made as for a fixed set). Whenever the residual of the route flows
on the present sets is at or under `search_gap`, each pair's `search_routes` cheapest loopless routes at the
current link times join its set if they are new. A search finds no other route: one that is never among the
pair's `search_routes` cheapest at a search never joins, even when it is quicker than routes already in the set. A new route starts without flow and takes its share from the next
iterations; every route found keeps its flow to the end, even when it is no longer among the cheapest. A route is
numbered in the order it was found. [Assignments](assignments) compares the two kinds of set on the built-in cases.

**Starting from a few routes.** With `seed_routes` above 0 every set starts from that many routes, found as for a
fixed set (the pair's cheapest route at free-flow cost, then routes that differ from it by the `link_penalty`), and
then grows as above. No pair with a second route is then left on its cheapest route alone, and fewer routes join
during the assignment, so the result depends less on which routes happened to be the cheapest along the way.

**A largest size.** With `cap_routes` above 0 no set holds more routes than that. A set with room takes a new route
as before. For a set that is full, `at_cap` says what happens to a new route found for it:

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
asked to start from more routes than `cap_routes` starts from `cap_routes` routes, with a warning. With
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
More generally, when a search returns the pair's cheapest routes at the current costs (as it does: its
`search_routes` cheapest loopless routes), the pair's $k$-th cheapest route costs no more than the $k$-th cheapest
route of its set, so the rule can hold a route back only from a set that holds fewer routes than `search_routes`:
for example a set started from one route (`seed_routes=1`) and searched for three (`search_routes=3`).

## The routes an assignment keeps, and the routes the choice of mode and the map take

**An assignment keeps every route it uses, with its flow.** For a logit assignment they are its route sets, in the
result's `routes` table. For an assignment to shortest routes (all-or-nothing, the DUE, the system optimum) they are
the shortest routes of its all-or-nothing loadings, each with the weight of the loadings that took it;
`result.routes_between(origin, destination)` finds them again from the loadings, which the result keeps in memory.

**The choice of mode and the map take, of those routes, each pair's `max_routes` routes of lowest cost** at the
final times (costs within the relative `route_cost_tolerance`, 0.0001, of the pair's cheapest count as equal, as a
DUE's used routes cost the same to within its gap; of equal cost the route of more flow, then the one found first),
or all of them when the assignment used fewer. The gap of the equilibrium has no part in this. The choice of mode
prices the mode by the logsum over those routes, with path sizes taken over them, so that every mode is priced over
at most `max_routes` routes and the modes compare fairly; the map draws them, each with its trips, and says on the
pair's card when the assignment used more. **Walking** always
takes its shortest path (asked by the logit, it is warned of and replaced), so it always has that one route.

The skims give both the `cost` of the cheapest of these routes and the `logsum` over them, the one the choice of
mode takes (see [Skims](skims)).
