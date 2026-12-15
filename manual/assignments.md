# Assignments

An assignment puts the trips of one mode on the network's routes. openmobinet has the classical assignments of
transport network modelling, each under its usual name. `omn.assign` assigns one mode (car, bike or walk), every
demand row that names the mode travelling by it; `omn.assign_transit` assigns transit; `omn.run` assigns every
mode inside the choice of mode, each by its own assignment. The settings `routes`, `congestion` and `route_set`
choose the assignment:

| Assignment | Settings | Modes | Default for |
|---|---|---|---|
| All-or-nothing (AON) | `routes="shortest"`, without congestion | car, bike, walk | walkers |
| Stochastic assignment (logit, without congestion) | `routes="logit"`, without congestion | car, bike | bikes |
| Deterministic user equilibrium (DUE) | `routes="shortest"`, cars with congestion | car | |
| System optimum | `routes="shortest"`, `objective="system"` | car | |
| Stochastic user equilibrium (SUE), route-based | `routes="logit"`, `route_set="fixed"`, cars with congestion | car | |
| Stochastic user equilibrium (SUE), link-based | `routes="logit"`, `route_set="grown"`, cars with congestion | car | cars |
| Optimal strategies | `omn.assign_transit(..., routes="strategies")` | transit | transit |
| Logit transit routes | `omn.assign_transit(..., routes="logit")` | transit | |

Car times rise with flow by default (`congestion=True` for cars; `congestion=False` gives cars the assignments
without congestion); bike and walking times never depend on flow. Walking never has an alternative: `routes="logit"`
for walkers is warned of once and replaced by their shortest path. In `omn.assign` the settings are keywords; in
`omn.run`, `routes` is a dict by mode and the other settings apply to every mode that reads them:

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
due = omn.assign(dotnet.network, dotnet.demand, dotnet.classes, mode="car", routes="shortest")
run = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit, routes={"car": "shortest"})
```

`omn.assign` here is the DUE of the cars alone (every demand row naming the car travels by car); `omn.run` a whole
run whose cars are at the DUE. The [transit](transit) page describes the two assignments of transit; this page
describes the others, and ends with a comparison of all of them on the two built-in cases.

## The delay function

A car link's time rises with its flow by the function of the [Bureau of Public Roads (1964)](#bpr-1964):

$$t_a(X_a) = t_{0,a} \left(1 + \alpha \left(\frac{X_a}{C_a}\right)^{\beta}\right),$$

with $t_{0,a}$ the free-flow time (minutes), $X_a$ the flow in car equivalents per hour, $C_a$ the capacity
(`capacity_veh_h`, in cars per hour, met by the flow in car equivalents), and $\alpha$ and $\beta$ the settings `bpr_alpha` (0.15) and `bpr_beta` (4), or the link's own
columns of those names. A link without a capacity keeps its free-flow time. The flow may exceed the capacity: the
time then rises steeply, but the link still carries the flow.

## All-or-nothing (AON)

**How it works.** Every pair's trips, per class, go on the pair's cheapest route at the free-flow costs. One tree
of cheapest routes from each origin zone ([Dijkstra 1959](#dijkstra-1959)) serves all its destinations.

**Settings.** `routes="shortest"`; for cars also `congestion=False`.

**Advantages.** It is the simplest assignment and the fastest (0.01 seconds for the cars of DOTNET, 0.24 seconds
for those of Delft), and it is exact. For walkers it is the default: a walker takes the shortest path, and in the
choice of mode walking has that one route, never a set of alternatives.

**Disadvantages.** It ignores congestion: on DOTNET, cars alone, its most loaded car link carries 3.6 times its
capacity. All of a pair's trips take one route, so a small change of cost can move all of them at once to another route;
among routes of equal cost the one taken is fixed but follows no rule to rely on.

## Stochastic assignment (logit, without congestion)

**How it works.** Each pair has a route set of `route_set_size` routes (6 by default), found once at free-flow costs:
its cheapest route, then routes that differ from those found before (see [Route sets](route-sets)). The pair's
trips spread over them by the logit of their costs with the path-size term (see
[Classes and costs](classes-and-costs)), in one loading:

$$P_r \propto \exp(-\mu\, c_r - b\,\ln PS_r),$$

with $\mu$ the scale of the choice of route (see [Classes and costs](classes-and-costs.md#the-choice-of-route)).

**Settings.** `routes="logit"` (for cars also `congestion=False`: their set is then made at once,
`route_set="fixed"` being the default without congestion), `route_set_size`, `nest_scale` ($1/\mu$, 0.5 cost units),
`link_penalty`, `path_size_penalty`, and the class's coefficient `<mode>_ln_path_size` ($b$). Of the routes an
assignment used, the skims and the choice of mode take each pair's `max_routes` of lowest cost (6 by default; see
[Route sets](route-sets)).

**Advantages.** Travellers who perceive costs differently spread over routes that are nearly as good, so a pair's
trips are not all on one route, and the result changes smoothly with the costs. It is the default for bikes, whose
times do not depend on flow.

**Disadvantages.** Without congestion, the shares do not respond to crowding. The result depends on the route set
and on $\mu$: every route of the set gets a share, also one much slower than the cheapest (on DOTNET, at free-flow
times, 56.5 % of the car trips would take a route more than 10 % slower than their pair's fastest).

## Deterministic user equilibrium (DUE)

**How it works.** Wardrop's first principle ([Wardrop 1952](#wardrop-1952)): at the equilibrium no traveller can lower their cost by
changing route, so every route that carries a pair's trips has the pair's least cost, and no unused route costs
less. The link flows that meet it minimise Beckmann's objective ([Beckmann, McGuire and Winsten 1956](#beckmann-1956)),

$$\min_x \; \sum_a \int_0^{X_a} t_a(u)\,du \;+\; \text{the classes' other costs},$$

and they are found by repeating all-or-nothing loadings at the current times and moving the flows a step towards
each:

1. $x$ = the all-or-nothing flows at free-flow times.
2. At iteration $n$: load all-or-nothing at the times of $x$, giving $y$; compute the relative gap
   $(\sum_a x_a m_a - \sum_a y_a m_a) / \sum_a x_a m_a$ ([Boyce, Ralevic-Dekic and Bar-Gera 2004](#boyce-2004)), with
   $m_a$ each class's cost of the link in minutes; stop
   when it is at most `gap`, or after `max_iterations` iterations or `max_seconds` seconds.
3. Move $x \leftarrow x + s\,(y - x)$ and go back to 2.

The `method` sets the step $s$ and the point moved towards:

- `msa`, the method of successive averages ([Powell and Sheffi 1982](#powell-sheffi-1982)): $s = 1/(n+1)$;
- `frank_wolfe` ([Frank and Wolfe 1956](#frank-wolfe-1956); for traffic, [LeBlanc, Morlok and Pierskalla 1975](#leblanc-1975)): the step that minimises Beckmann's objective on the line from $x$ to $y$;
- `biconjugate_frank_wolfe` ([Mitradjieva and Lindberg 2013](#mitradjieva-lindberg-2013)), the default: the best step towards a mix of $y$ and
  the points of the two iterations before, chosen so that each move is conjugate to the two moves before it; near
  the equilibrium it does not zigzag as Frank and Wolfe does, and needs far fewer iterations.

When the classes with car trips count as different numbers of cars, successive averages are used whatever `method`
asks (the record says which method ran); [Classes that count as different numbers of
cars](#classes-that-count-as-different-numbers-of-cars) explains why, and what is unique then.

**Settings.** `routes="shortest"` (with congestion), `method`, `gap` (0.0001), `max_iterations` (2 000),
`max_seconds` (3 600 s), `bpr_alpha`, `bpr_beta`. The record of the result says what stopped the loop
(`stopped_by`: `gap`, `max_iterations` or `max_seconds`); a run stopped above its gap is counted under the warning
`gap_not_reached`.

**Routes.** Because every used route has the least cost, a pair often uses one route: in a whole run of DOTNET with
its cars at the DUE (`omn.run(..., routes={"car": "shortest"})`, 1.03 seconds), 1 161 of its 1 640 pairs of zones
have one car route. The link flows of the equilibrium, all classes together in car equivalents, are unique when every link's time
rises with its flow (as on the built-in cases); how they divide among the classes need not be, and how a pair's trips split among its routes of equal cost is not: it is what the iterations leave, each all-or-nothing
loading carrying the weight the steps gave it. `result.routes_between(origin, destination)` finds those routes
again, each with its weight and flow:

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
due = omn.assign(dotnet.network, dotnet.demand, dotnet.classes, mode="car", routes="shortest", gap=1e-5, max_iterations=5000)
print(due.routes_between("z037", "z026", class_id="car-bike-transit")[["route", "links", "time_min", "weight", "flow"]])
```

For this pair of DOTNET, cars alone, the three methods give these weights to the pair's four routes of 23.14
minutes (the routes through node `n35`; route numbers as the biconjugate method numbers them):

| Method | Iterations | Relative gap at the stop | Run time (s) | Weight of route 0 | Weight of route 1 | Weight of route 2 | Weight of route 3 | Weight of other routes |
|---|---|---|---|---|---|---|---|---|
| `biconjugate_frank_wolfe` | 552 | 0.0000094 | 0.38 | 0.287 | 0.255 | 0.237 | 0.221 | 0 |
| `frank_wolfe` | 5 000 | 0.000023 | 3.06 | 0.267 | 0.260 | 0.245 | 0.228 | 0.00003 |
| `msa` | 5 000 | 0.00014 | 1.66 | 0.272 | 0.250 | 0.240 | 0.238 | 0.0004 |

(The runs asked a gap of 0.00001 within 5 000 iterations; only the biconjugate method reached it.)

**Advantages.** It is the classical equilibrium, and its link flows (all classes together, in car equivalents) are unique when every
link's time rises with its flow; the biconjugate method finds them
fast (0.17 seconds to a gap of 0.0001 for the cars of DOTNET, 0.41 seconds for Delft's).

**Disadvantages.** No trips spread over routes that are nearly as cheap as the cheapest: a route 1 % dearer
carries nothing. The shares of a pair's routes of equal cost depend on the method and on where it stopped.

## System optimum

**How it works.** The flows that minimise the total time on the links in car-equivalent minutes,
$\sum_a X_a\, t_a(X_a)$, with $X_a$ the link's flow in car equivalents (plus the classes' other costs, each class's
weighted by its car equivalent). When every class counts as one car, this is the total time of all vehicles; a
class that counts as two cars weighs its minutes twice, so with different car equivalents the system optimum is
not the least total time of the vehicles, nor of their travellers ([Classes that count as different numbers of
cars](#classes-that-count-as-different-numbers-of-cars)). It is the same loop as the DUE, with each
traveller choosing routes on the time they add to all, the marginal time $t_a(X_a) + X_a\, t_a'(X_a)$, instead of
their own; the times reported are the real ones.

**Settings.** `routes="shortest"`, `objective="system"`, and the settings of the DUE.

**Use.** It is the benchmark the DUE is compared with: the difference is the cost of each traveller choosing for
themselves (on DOTNET, cars alone, the system optimum's vehicle hours are 0.4 % below the DUE's; on Delft 2.2 %).
It is not meant for skims or logsums. Its skims are still made as for every assignment, from the routes it used at
the real times, but they are not what its travellers pay. There is no system optimum under logit routes.

## Stochastic user equilibrium (SUE)

The SUE is the logit of the stochastic assignment under congestion ([Daganzo and Sheffi 1977](#daganzo-sheffi-1977); [Sheffi 1985](#sheffi-1985)): no traveller can
lower the cost they perceive by changing route. Its route flows $f$ minimise Fisk's objective ([Fisk 1980](#fisk-1980)),

$$\sum_a \int_0^{X_a} t_a(u)\,du \;+\; \text{the other costs} \;+\; \sum_c \frac{1}{\mu\, k_c} \sum_{r} f_r \left(\ln f_r - 1 + b_c \ln PS_r\right),$$

with $k_c$ the class's coefficient on car time and $b_c$ its path-size coefficient, and they are found by the loop
of the DUE on route flows: at each iteration the point $y$ is the logit's shares of each pair's trips at the
current times, and the gap is the residual $\sum_r |f_r - y_r| / \sum$ trips, which stops the loop at `gap`. Under
`biconjugate_frank_wolfe` (the default) and `frank_wolfe` the step is the best on Fisk's objective; under `msa`
the step is $1/(n+1)^{e}$, with $e$ the setting `step_exponent` (0.75; 1 is successive averages, a smaller value
takes larger steps). openmobinet has two SUEs, which differ in where each pair's routes come from.

### Route-based SUE

**How it works.** Each pair's `route_set_size` routes are found before the loading, at free-flow costs (the cheapest,
then routes that differ by the `link_penalty`), and stay fixed; the trips spread over them by the path-size logit,
$P_r \propto \exp(-\mu\, c_r - b\,\ln PS_r)$, at the congested costs.

**Settings.** `routes="logit"`, `route_set="fixed"`, and those of the stochastic assignment and of the loop.

**Advantages.** The result is smooth: on the cars alone, more demand moves the link flow in proportion to the
increase, about 0.16 % (DOTNET) and 0.068 % (Delft) beyond each 1 % of demand added (see the comparison below).
Every pair has several routes, so every pair spreads its trips.

**Disadvantages.** The set is fixed before congestion, and can hold routes far slower than the fastest at the
congested times: on DOTNET, cars alone, the slowest route of a pair takes a median 225 % longer than its fastest,
and 37.8 % of the trips take a route more than 10 % slower than their pair's fastest (Delft: 12.0 % longer, and
18.3 % of the trips).

### Link-based SUE

**How it works.** Each pair's set starts from routes found at free-flow costs (by default three, as for a fixed
set: `seed_routes`, below; with `seed_routes=0` its cheapest route alone) and grows during the assignment, by
column generation ([Damberg, Lundgren and Patriksson 1996](#damberg-1996)): whenever the residual of the route flows on the present sets is at or under
`search_gap` (0.001 by default, so when the flows have settled), each pair's cheapest route at the current times
joins its set if it is new. A search finds that one route per pair and no other (with `search_routes` above 1, that
many of its cheapest): a route never the cheapest at a search is never found, so it never joins, even when it is
quicker than routes already in the set. Every route found keeps its flow, and the trips spread over the routes found by the
path-size logit. With the default method, the step is the biconjugate Frank-Wolfe step on Fisk's objective.

**Settings.** `routes="logit"`, `route_set="grown"` (the cars' default under congestion; a set grows only under
congestion, so asked without it, it is warned of and each pair keeps the routes its set starts with: at the defaults
the 3 routes of `seed_routes`, loaded by the logit),
`search_gap`, `search_routes` (the routes
each pair gains at a search: 1, its cheapest; more, its cheapest loopless routes at those costs), `seed_routes`
(3 by default: the sets start from that many routes found as for a fixed set; 0: from the cheapest route),
`cap_routes` (the most routes a set may hold; 6 by default; 0: no largest size), `at_cap` (a new route found for a
full set is left out, `keep`, or takes the place and the flow of the set's costliest route, `replace`, an experimental option that can end
on a worse set), `join_rule` (of the routes found at a
search every new one joins, `new`, or only those that cost no more than the set's costliest route, `cheaper`;
[Route sets](route-sets) describes the three), and those of
the stochastic assignment and of the loop. The record of the result says, under `route_sets`, how many routes the sets
hold at the end (`routes_found`: every route found, unless a largest size or the joining rule kept some out) and at
which iteration the sets last grew (in the record of `omn.assign`; that of `omn.run` does not hold it).

The advantages and disadvantages that follow are those of sets started from one route without a largest size
(`seed_routes=0`, `cap_routes=0`); the defaults, sets started from three routes, are the paragraph after them.

**Advantages.** Its routes are the cheapest at some congested state, so few trips take a route much slower than
their pair's fastest (cars alone: 14.7 % of the trips on DOTNET and 3.3 % on Delft take a route more than 10 %
slower, against 37.8 % and 18.3 % in the route-based SUE). It is fast (0.23 seconds on DOTNET, 0.36 on Delft).

**Disadvantages.** A pair whose cheapest route never changes keeps that one route, and for it the result is the
all-or-nothing (cars alone: 30.6 % of DOTNET's trips and 43.1 % of Delft's are in such pairs). The result moves in
steps with the demand: a route nearly as cheap as the cheapest joins a set only when it becomes the cheapest, and
then takes a large share at once, so a small change of demand that makes some routes join changes the sets of
those pairs. On Delft, 0.5 % more demand moves 0.18 % of the link flow beyond the 0.5 %, but 1 % more moves 2.2 %
(36 pairs and classes, with 8.0 % of the trips, end with another route set); on DOTNET, 1 % more moves 0.077 %, but
2 % more moves 3.4 % (315 pairs and classes, 22.5 % of the trips). `search_routes=2` adds each pair's two cheapest
routes at each search: its steps are smaller where those of one route a search are large (Delft 0.075 % at 1 %,
DOTNET 1.8 % at 2 %), but on DOTNET it moves more at small increases (0.31 % at 0.5 % and 0.40 % at 1 %, against 0.038 % and
0.077 %), and it puts more trips on slower routes (19.1 % on routes more than 10 % slower on DOTNET) and takes longer
(0.39 seconds against 0.23).

**Sets started from a few routes (the defaults).** `seed_routes=3` starts every pair's set from three routes found
as for a fixed set, and `cap_routes=6` holds every set to six routes; the sets grow as above in between. This removes both
disadvantages. No pair with a second route is left on one route (cars alone: 0 % of DOTNET's trips are in pairs with one route and
0.7 % of Delft's, the pairs that have no second route). And the result moves smoothly with the demand, because few
routes join during the assignment (on DOTNET 223, beside the 9 588 the sets start from; on Delft 161, beside 4 894):
2 % more demand moves 0.21 % of the link flow beyond the 2 % on DOTNET and 0.32 % on Delft, against 3.4 % and 2.4 %.
The price is part of the route-based SUE's: the routes a set starts from are chosen at free-flow cost and stay in
it, so more trips take a slow route (18.3 % on a route more than 10 % slower on DOTNET and 10.4 % on Delft, against
14.7 % and 3.3 %) and the mean trip takes longer (16.23 against 15.85 minutes on DOTNET, 10.76 against 10.38 on
Delft). The result is close to that of a route-based SUE on three routes a pair (`route_set="fixed"`,
`route_set_size=3`: 16.24 and 10.78 minutes). With these values the largest size is hardly met (2 of DOTNET's 3 196
pairs and classes end with six routes, none of Delft's 1 632, and no new route is left out), so `at_cap` makes no
difference to these results.

## Classes that count as different numbers of cars

When the classes with car trips have different car equivalents $e_c$ (a lorry that counts as two cars, say), a
link's time is one function of its flow in car equivalents, $t_a(X_a)$ with $X_a = \sum_c e_c\, x_{a,c}$, and every
class meets that time. The link costs are then asymmetric: one more vehicle of class $k$ changes the time of every
class by $e_k\, t_a'$, so class $k$'s effect on class $c$ ($e_k\, t_a'$) differs from class $c$'s effect on class
$k$ ($e_c\, t_a'$). For asymmetric costs in general no objective of Beckmann's kind, whose slope is the link costs, has the
equilibrium as its minimum: the equilibrium is the solution of a variational inequality, unique when the costs are
strictly monotone and not necessarily otherwise ([Dafermos 1972](#dafermos-1972); [Dafermos 1980](#dafermos-1980)).
These costs are not even monotone: on one link with two classes, the symmetric part of their derivatives has the
determinant $-(e_1 - e_2)^2\, t_a'^2 / 4 < 0$, so that general result does not apply. This case is a special one, because every
class meets the same time: weighting each class's costs by its car equivalent makes the effects symmetric
($e_c\, e_k\, t_a'$), which gives the following.

- **DUE.** The equilibrium minimises Beckmann's objective with each class's other costs weighted by its car
  equivalent, $\sum_a \int_0^{X_a} t_a(u)\,du + \sum_c e_c \sum_a o_{a,c}\, x_{a,c}$ ($o_{a,c}$ the class's other costs of the
  link, in minutes), which is convex. The link
  flows in car equivalents, all classes together, are unique when every link's time rises with its flow; each
  class's link flows in general are not, as many divisions of the same total among the classes are equilibria
  ([Boyce and Xie 2013](#boyce-xie-2013); [Florian and Morosan 2014](#florian-morosan-2014)). openmobinet finds it by successive averages, whatever
  `method` asks: its steps need no objective, and its loadings (each class on its cheapest routes at its own
  costs) are those of the weighted objective, so it converges to that equilibrium as it does for one class. A line
  search on the weighted objective would serve too; openmobinet does not use one for this case.
- **SUE.** Likewise, Fisk's objective with each class's terms weighted by its car equivalent has the equilibrium as
  its minimum, and it is strictly convex in the route flows: on given route sets the route flows are unique.
  openmobinet finds it by successive averages too.
- **System optimum.** openmobinet minimises the total time in car-equivalent minutes, $\sum_a X_a\, t_a(X_a)$, plus
  the other costs weighted by the car equivalents: an objective that is convex, so its link flows in car
  equivalents are unique when every link's time rises with its flow, and found. The total time of the vehicles, $\sum_a N_a\, t_a(X_a)$ with
  $N_a = \sum_c x_{a,c}$ the link's vehicles, is a different objective, and it is not convex when the car
  equivalents differ: with two classes, its second derivatives on one link have the determinant
  $-(e_1 - e_2)^2\, t_a'^2 < 0$. It may have several local minima, a method that follows its slope stops at one of
  them with no guarantee that it is the least, and openmobinet does not compute it.

## The assignments compared on the built-in cases

Every car assignment of this page, run with `omn.assign` on the cars alone of each built-in case (every demand row
naming the car travels by car: 23 960 trips per hour on DOTNET, 23 751 on Delft), at the default settings but
those named, each on a freshly read network. The gap at the stop is the relative gap for the DUE and the system
optimum, the residual of the route flows for the SUE. The run times are those of the laptop of [Getting started](getting-started),
each the median of three runs after a first one.

**DOTNET, cars alone**

| Assignment | Iterations | Gap at the stop | Stopped by | Run time (s) | Mean car trip time (min) | Car hours travelled per hour (h/h) |
|---|---|---|---|---|---|---|
| All-or-nothing (at free-flow times) | 1 | | | 0.01 | 7.40 | 2 956 |
| Stochastic assignment (logit, at free-flow times) | 1 | | | 0.06 | 9.16 | 3 657 |
| DUE, `msa` | 2 000 | 0.00035 | `max_iterations` | 0.67 | 14.92 | 5 957 |
| DUE, `frank_wolfe` | 1 308 | 0.000097 | `gap` | 0.86 | 14.91 | 5 956 |
| DUE, `biconjugate_frank_wolfe` | 229 | 0.000099 | `gap` | 0.17 | 14.91 | 5 955 |
| System optimum, `biconjugate_frank_wolfe` | 500 | 0.000093 | `gap` | 0.36 | 14.85 | 5 932 |
| SUE route-based, `msa` | 145 | 0.000098 | `gap` | 0.23 | 17.75 | 7 088 |
| SUE route-based, `biconjugate_frank_wolfe` | 21 | 0.000058 | `gap` | 0.19 | 17.75 | 7 088 |
| SUE link-based, `seed_routes=0`, `cap_routes=0`, `msa` | 417 | 0.000098 | `gap` | 0.27 | 15.85 | 6 329 |
| SUE link-based, `seed_routes=0`, `cap_routes=0`, `biconjugate_frank_wolfe` | 75 | 0.000059 | `gap` | 0.23 | 15.85 | 6 330 |
| SUE link-based, `seed_routes=0`, `cap_routes=0`, `search_routes=2` | 65 | 0.000091 | `gap` | 0.39 | 16.15 | 6 448 |
| SUE link-based (the defaults: `seed_routes=3`, `cap_routes=6`) | 37 | 0.000098 | `gap` | 0.23 | 16.23 | 6 481 |

**Delft, cars alone**

| Assignment | Iterations | Gap at the stop | Stopped by | Run time (s) | Mean car trip time (min) | Car hours travelled per hour (h/h) |
|---|---|---|---|---|---|---|
| All-or-nothing (at free-flow times) | 1 | | | 0.24 | 9.95 | 2 206 |
| Stochastic assignment (logit, at free-flow times) | 1 | | | 0.66 | 10.53 | 2 438 |
| DUE, `msa` | 165 | 0.000098 | `gap` | 2.44 | 10.39 | 2 381 |
| DUE, `frank_wolfe` | 10 | 0.000076 | `gap` | 0.41 | 10.39 | 2 382 |
| DUE, `biconjugate_frank_wolfe` | 10 | 0.000054 | `gap` | 0.41 | 10.39 | 2 380 |
| System optimum, `biconjugate_frank_wolfe` | 29 | 0.000060 | `gap` | 0.75 | 10.26 | 2 328 |
| SUE route-based, `msa` | 20 | 0.000091 | `gap` | 0.76 | 10.89 | 2 578 |
| SUE route-based, `biconjugate_frank_wolfe` | 3 | 0.000030 | `gap` | 0.67 | 10.89 | 2 578 |
| SUE link-based, `seed_routes=0`, `cap_routes=0`, `msa` | 64 | 0.000095 | `gap` | 0.72 | 10.38 | 2 376 |
| SUE link-based, `seed_routes=0`, `cap_routes=0`, `biconjugate_frank_wolfe` | 5 | 0.000051 | `gap` | 0.36 | 10.38 | 2 376 |
| SUE link-based, `seed_routes=0`, `cap_routes=0`, `search_routes=2` | 6 | 0.000069 | `gap` | 1.23 | 10.38 | 2 376 |
| SUE link-based (the defaults: `seed_routes=3`, `cap_routes=6`) | 4 | 0.000050 | `gap` | 0.47 | 10.76 | 2 530 |

The mean trip time counts the connectors; the hours travelled leave them out (Delft has connectors, DOTNET none).
The route-based runs include the search of the route sets; on Delft it takes 0.50 of their 0.67 seconds.

The routes each assignment used, per pair of zones and class (3 196 pairs and classes on DOTNET, 1 632 on Delft).
For the DUE, its routes are those `routes_between` finds again.

**DOTNET, cars alone**

| Assignment | Routes per pair and class (mean) | Routes of the pair and class with the most | Trips in pairs and classes with one route (%) | Trips on a route more than 10 % slower than the pair's fastest (%) | Slowest route over fastest, median over pairs and classes (% longer) |
|---|---|---|---|---|---|
| Stochastic assignment (logit, at free-flow times) | 6.0 | 6 | 0 | 56.5 | 66.7 |
| DUE, `biconjugate_frank_wolfe` | 1.4 | 9 | 48.3 | 0 | 0 |
| SUE route-based | 6.0 | 6 | 0 | 37.8 | 224.7 |
| SUE link-based, `seed_routes=0`, `cap_routes=0` | 1.9 | 7 | 30.6 | 14.7 | 0 |
| SUE link-based, `seed_routes=0`, `cap_routes=0`, `search_routes=2` | 3.0 | 8 | 0 | 19.1 | 24.0 |
| SUE link-based (the defaults: `seed_routes=3`, `cap_routes=6`) | 3.1 | 6 | 0 | 18.3 | 42.4 |

**Delft, cars alone**

| Assignment | Routes per pair and class (mean) | Routes of the pair and class with the most | Trips in pairs and classes with one route (%) | Trips on a route more than 10 % slower than the pair's fastest (%) | Slowest route over fastest, median over pairs and classes (% longer) |
|---|---|---|---|---|---|
| Stochastic assignment (logit, at free-flow times) | 6.0 | 6 | 0.7 | 19.8 | 12.1 |
| DUE, `biconjugate_frank_wolfe` | 1.2 | 4 | 61.1 | 0 | 0 |
| SUE route-based | 6.0 | 6 | 0.7 | 18.3 | 12.0 |
| SUE link-based, `seed_routes=0`, `cap_routes=0` | 1.3 | 3 | 43.1 | 3.3 | 0 |
| SUE link-based, `seed_routes=0`, `cap_routes=0`, `search_routes=2` | 2.4 | 6 | 0.7 | 5.0 | 0.3 |
| SUE link-based (the defaults: `seed_routes=3`, `cap_routes=6`) | 3.1 | 4 | 0.7 | 10.4 | 6.5 |

How much more demand moves the link flows: the sum over the car links (connectors included) of $|x'_a - f\,x_a|$ over the sum of
$f\,x_a$, with $x$ the flows at the demand and $x'$ those at $f$ times it, for 0.5 %, 1 % and 2 % more demand
($f$ = 1.005, 1.01 and 1.02). An assignment whose shares follow the costs smoothly moves flow in proportion to the
increase; one whose route sets change with the demand moves it in steps. Each run stopped at the default gap, and
the DUE also at a gap of 0.000001, since the gap itself leaves differences of this order. For the logit
assignments, the last column counts the pairs and classes whose route set differs at 2 % more demand.

| Case | Assignment | Link flow moved beyond 0.5 % by 0.5 % more demand (%) | Link flow moved beyond 1 % by 1 % more demand (%) | Link flow moved beyond 2 % by 2 % more demand (%) | Pairs and classes with another route set at 2 % more demand |
|---|---|---|---|---|---|
| DOTNET | Stochastic assignment (logit, at free-flow times) | 0 | 0 | 0 | 0 |
| DOTNET | DUE, `biconjugate_frank_wolfe` | 0.36 | 0.39 | 0.60 | |
| DOTNET | DUE, `biconjugate_frank_wolfe`, gap 0.000001 | 0.14 | 0.27 | 0.53 | |
| DOTNET | SUE route-based | 0.081 | 0.16 | 0.32 | 0 |
| DOTNET | SUE link-based, `seed_routes=0`, `cap_routes=0` | 0.038 | 0.077 | 3.4 | 315 |
| DOTNET | SUE link-based, `seed_routes=0`, `cap_routes=0`, `search_routes=2` | 0.31 | 0.40 | 1.8 | 265 |
| DOTNET | SUE link-based (the defaults: `seed_routes=3`, `cap_routes=6`) | 0.14 | 0.14 | 0.21 | 2 |
| Delft | Stochastic assignment (logit, at free-flow times) | 0 | 0 | 0 | 0 |
| Delft | DUE, `biconjugate_frank_wolfe` | 0.79 | 0.68 | 0.90 | |
| Delft | DUE, `biconjugate_frank_wolfe`, gap 0.000001 | 0.19 | 0.28 | 0.38 | |
| Delft | SUE route-based | 0.034 | 0.068 | 0.14 | 0 |
| Delft | SUE link-based, `seed_routes=0`, `cap_routes=0` | 0.18 | 2.2 | 2.4 | 41 |
| Delft | SUE link-based, `seed_routes=0`, `cap_routes=0`, `search_routes=2` | 0.024 | 0.075 | 0.66 | 33 |
| Delft | SUE link-based (the defaults: `seed_routes=3`, `cap_routes=6`) | 0.052 | 0.095 | 0.32 | 15 |

What the tables show:

- **Spread against realism.** The route-based SUE spreads every pair's trips but keeps routes chosen before
  congestion, many of them slow; the link-based SUE started from one route keeps only routes that were the cheapest
  at some congested state, but leaves many pairs on one route. The DUE leaves most pairs on one route by its principle.
- **Smoothness.** Under congestion more demand does not scale every link's flow by the same factor: the busiest routes
  grow dearer and some trips move to others, so some flow moves in every equilibrium. The route-based SUE moves it in
  proportion to the increase (about 0.16 % per 1 % on DOTNET and 0.068 % on Delft). On DOTNET the DUE does so too once
  its gap is small (at 0.000001: 0.27 % at 1 %, in 1 390 and 1 488 iterations and 0.94 and 1.00 seconds); on Delft, at
  the same gap, it does not: it moves 0.19 % at 0.5 %, 0.28 % at 1 % (in 26 and 29 iterations and 0.68 and 0.73
  seconds) and 0.38 % at 2 %. At the default gap part of the DUE's figure is the error the gap leaves. The link-based SUE
  started from one route moves in steps: little until a change of demand makes routes join the sets, then much
  (DOTNET 3.4 % at 2 %, Delft 2.2 % at 1 %). So one increase of demand alone can make the link-based SUE look smooth or not, depending on where
  its steps fall. `search_routes=2` makes the large steps smaller, but on DOTNET it moves more than one route a
  search at small increases. Sets started from three routes (`seed_routes=3`, the defaults) leave few routes to
  join, and the steps nearly go: 0.21 % at 2 % on DOTNET and 0.32 % on Delft, with another route set in 2 and 15 pairs and classes.
- **Speed.** The biconjugate method needs the fewest iterations for every equilibrium (for Delft's DUE, Frank and
  Wolfe's method needs as few, 10); on Delft the DUE by successive averages takes 5.9 times as long as by the
  biconjugate method. On DOTNET Frank and Wolfe's method needs
  1 308 iterations for the DUE where the biconjugate method needs 229, and successive averages stop at
  `max_iterations` (2 000) with a gap of 0.00035, above the default `gap` of 0.0001.
