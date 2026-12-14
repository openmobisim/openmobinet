# The choice of mode

`omn.run(network, demand, classes, transit, **settings)` shares each demand row's trips among the modes the row
names, and assigns each mode its share by its own assignment. Car times depend on the car flows, so the shares
and the car flows are found together, by a loop that moves the trips of each mode a step at a time towards the
shares at the costs found.

## The nested logit

The choice is a nested logit ([McFadden 1978](#mcfadden-1978); [Ben-Akiva and Lerman 1985](#ben-akiva-lerman-1985)): the modes are the nests, and each mode's routes are the options
inside its nest. A traveller of a demand row chooses one of the modes the row names, and within that mode one
route. Within mode $m$, route $r$ has the utility of [the choice of route](classes-and-costs.md#the-choice-of-route),

$$U_{r \mid m} = -\mu\, c_r - b_m \ln PS_r + \varepsilon_r,$$

and the mode itself has the utility

$$U_m = -\text{ASC}_m - L_m + \varepsilon_m, \qquad L_m = -\frac{1}{\mu} \ln \sum_{r} \exp\!\left(-\mu\, c_r - b_m \ln PS_r\right),$$

with $c_r$ the cost of route $r$ by the mode (see [Classes and costs](classes-and-costs)), $\mu$ the scale of the
route choice (the setting `nest_scale` is $1/\mu$: 0.5 cost units by default, so $\mu = 2$ per cost unit), $b_m$ the
class's path-size coefficient for the mode, and $\varepsilon_r$ and $\varepsilon_m$ random terms, independent
across routes, modes and travellers, Gumbel distributed with location 0 and scale 1. $\text{ASC}_m$ is the mode's
**alternative-specific constant**, in the code the class's coefficient `asc_<mode>` (`asc_car`, `asc_bike`,
`asc_walk`, `asc_transit`). It is not a cost: no route cost and no logsum holds it. It is added only here, in the
choice of mode, for a preference for the mode that the route costs leave out (comfort, reliability, the need to own
and park a vehicle, and so on). It has the sign of a cost: a positive ASC makes the mode less attractive, and only
the differences between the modes' ASCs matter. $L_m$ is the mode's logsum ([Williams 1977](#williams-1977)) for
the pair and class, the cost of the whole set of routes as travellers perceive it, each choosing the route that is
best for them. With $b_m = 0$ it is at most the cost of the cheapest route, and falls with every route added; with
one route it is that route's cost. A logsum belongs to a choice of route by a logit, so only a mode whose routes are
chosen by a logit has one: cars at the SUE or by the stochastic assignment (`routes = "logit"`), bikes by the logit,
and transit. A mode by shortest routes (cars under the DUE or all-or-nothing, walking, bikes by `shortest`) has no
logsum: its travellers take the cheapest route, so $L_m$ is its least cost, the cost of its cheapest route at the
final times (its skim's `cost`). Each traveller takes the mode of highest utility, so the share of each mode the
row names is the logit

$$P_m = \frac{\exp(-\text{ASC}_m - L_m)}{\sum_{k} \exp(-\text{ASC}_k - L_k)},$$

the sum over the row's modes. The scale of the choice among modes is 1 per cost unit and that of the routes within
a mode is $\mu$. In the theory of the nested logit ([McFadden 1978](#mcfadden-1978)), the scale of the options inside a nest is at
least that of the choice above it, $\mu \ge 1$ (here `nest_scale` $\le 1$), as $\mu = 2$ is. This keeps the model
consistent with travellers who each choose the option of highest utility.

## Which routes a mode is priced by

- **A road mode** (car, bike, walk) is priced by the routes its assignment used, and of them each pair's
  `max_routes` routes of lowest cost at the final times (or all, when it used fewer; costs within
  `route_cost_tolerance`, 0.0001, of the cheapest count as equal, and of equal cost the route of more flow comes
  first), path sizes taken over those:
  a DUE's routes of its loadings, a logit's route set, made at once or grown (see [Route sets](route-sets)). A mode
  with logit routes is priced by its logsum over them; a mode by shortest routes by its least cost, the cost of the
  cheapest of them (under the DUE every route it uses costs that much, to its gap). Walkers always take their
  shortest path (asked by the logit, it is warned of and replaced), so walking is priced by the cost of the
  shortest walk. Before its first assignment, the car is priced by the routes its assignment starts from at
  free-flow times.
- **Transit** is priced by the logsum over the `max_routes` cheapest of each pair's `route_set_size` cheapest
  transit routes, whichever way it is
  assigned; under optimal strategies, its flows on the lines are the strategies' (see [Transit](transit)).

So every mode with logit routes is priced by the logsum of at most `max_routes` routes, and every mode by shortest
routes by its cheapest route.

## Trips inside one zone

A demand row from a zone to itself has no route. By default (`intrazonal_trips="left_out"`) its trips are left out
of the choice of mode, the `modes` table and every assignment, and counted in the record
(`trips_inside_one_zone_per_h`). With `intrazonal_trips="chosen"` their mode is chosen: each mode's cost of a zone
to itself (its logsum too, for a mode that has one) is as its skim gives it, `intrazonal_factor` (0.5) times the cost of the zone nearest by the mode's cost
(see [Skims](skims)); the car's follows the times of each mode iteration. Their trips then count in the shares and
the `modes` table, but no mode assigns them: they load no link. Which pairs the skims hold is `skim_pairs`, a
setting of its own: with `"demand_and_inside"` (or `"all"`) a zone to itself with chosen trips has its row there
(`"demand_and_inside"` with the trips left out holds the pairs of `"demand"`, and is warned of: `settings_ignored`).
In the record, the run's `trips_per_h` then includes `trips_inside_one_zone_per_h`, each mode's `share` counts them,
and each mode's `trips_assigned_per_h` leaves them out.

## The mode loop

The loop works on the mode demands $D$: the trips of each row by each mode.

1. $D$ = the trips times the shares at free-flow costs.
2. At iteration $n$: assign each mode its trips $D$ (cars to their own gap); price every mode at the costs found;
   take the target $T$ = the trips times the shares at those costs.
3. The mode gap is $\sum |D - T| / Q$, the sum over the rows and their modes divided by $Q$, the trips that have a
   choice of mode: those of the rows with at least two modes that have a route (it is 0 when there are none). It
   counts each trip that would change mode twice, once in the mode it leaves and once in the mode it joins: a gap
   of 0.005 means that about 0.25 % of the trips that have a choice would change mode. Stop when it is at most
   `mode_gap`, after `mode_iterations` iterations, or after `mode_seconds` seconds; the iteration that stops takes
   no step.
4. Move $D \leftarrow D + a_n (T - D)$ and go back to 2. The step $a_n$ is `mode_step`: with `"msa"`, successive
   averages, $a_n = 1/(n+1)$; with a number in $(0, 1]$, that constant step at every iteration.

**The step.** A fixed point always exists here: the target is a continuous function of the mode demands, which stay
between zero and each row's trips. Near it the error $e$ of the mode demands follows

$$e_{n+1} = e_n \left(1 - a_n (1 - \lambda)\right),$$

with $a_n$ the step and $\lambda$ the response of the target to the mode demands at the fixed point (at most 0 for
the car, whose cost rises with its trips; for one pair of zones $\lambda = -P(1-P)\, dc/ds$, $s$ the car's share). A
constant step $a$ forgets the start, and the loop settles when $|1 - a(1 - \lambda)| < 1$: every step in $(0, 1]$
when $-1 < \lambda \le 0$, and with strong feedback ($\lambda < -1$) a step of 1, which takes the target whole, swings
between two states for ever while a step of 0.5 settles as long as $\lambda > -3$. Successive averages settle near
the fixed point however strong the car's feedback is, but slowly: once $1/(n+1)$ is below $2/(1 - \lambda)$ every
factor is below 1 in size, and the steps add up without bound, so the error vanishes; yet $D$ after $n$ iterations is
an average in which the start, the shares at free-flow costs, keeps its weight $1/(n+1)$. Far from the fixed point
neither step is sure to reach it for every response.

Bike, walking and transit times do not depend on flow: their costs are found once, and they are assigned once,
with the last $D$ (their loadings are in proportion to the trips, so assigning them at every iteration would change
nothing).

| Setting | Unit | Default | Meaning |
|---|---|---|---|
| `routes` | a dict by mode | car `logit` (link-based SUE), bike `logit`, walk `shortest`, transit `strategies` | How each mode is assigned, for example `routes={"car": "shortest"}` for cars at the DUE; the modes not named keep their default. |
| `mode_gap` | none | 0.001 | The mode gap at which the loop stops (about 0.05 % of the trips that have a choice of mode would change mode). |
| `mode_step` | none | 0.5 | The loop's step: a number above 0 and at most 1, the same at every iteration, or `"msa"`, successive averages ($1/(n+1)$). |
| `mode_iterations` | iterations | 50 | The most iterations of the loop. |
| `mode_seconds` | s | 3 600 | The most seconds of the loop, from the run's start (each car equilibrium has its own limit, `max_seconds`). |
| `intrazonal_trips` | none | `left_out` | Whether the trips inside one zone enter the choice of mode: `left_out` or `chosen` (above). |

**How far to converge.** The default `mode_gap` stops the loop where run times stay reasonable, not where the
shares stop moving. A result read on its own, such as the mode shares or the flows, changes little below it (the
table below); a result that compares two runs, such as the benefit of a project by the rule of half (see
[Appraisal](appraisal)), is more exact at a lower `mode_gap`, since what is left of each run's convergence enters the
difference between them. In practice, for large networks, a much looser convergence of the choice of mode is
commonly accepted; tighter gaps are reachable at the price of more computation, each mode iteration being one more
car equilibrium. With a constant step (the default) a lower gap costs few mode iterations more; by successive
averages (`mode_step="msa"`) it costs many.

Every other setting of `omn.assign` and `omn.assign_transit` is passed to the assignments that read it (for
example `route_set_size`, `max_routes`, `nest_scale` and `threads` to all; `gap`, `max_seconds` and `method` to the
cars').

On the two built-in cases at the defaults, the loop stops after few iterations, and more iterations change the
mode shares little:

| Case | Mode iterations | Mode gap at the stop | Run time (s) | Largest difference of a mode's share from the run of 100 iterations (percentage points) |
|---|---|---|---|---|
| DOTNET, defaults | 5 | 0.00064 | 1.26 | 0.023 (car) |
| DOTNET, `mode_gap=0`, `mode_iterations=100` | 100 | below 0.000000000001 (rounding) | 17.01 | |
| Delft, defaults | 2 | 0.00067 | 1.73 | 0.010 (car) |
| Delft, `mode_gap=0`, `mode_iterations=100` | 100 | below 0.0000000000000001 (rounding) | 24.73 | |

With successive averages (`mode_step="msa"`) DOTNET's loop stops at the default `mode_gap` after 17 iterations, and
its mode gap is 0.000092 after 100; Delft's stops after 2 iterations either way (the first step of successive
averages is 1/2, the default's).

(Run times on the laptop of [Getting started](getting-started): at the defaults the median of three runs after a
first one; with 100 iterations one run.)

## What a run returns

A run's result holds every mode's tables (see [Reading results](results)) and two of its own:

- `modes`: one row per demand row and mode it may use, with the mode's `cost` (its least cost, the cost of its
  cheapest route at the final costs) and `logsum` (empty for a mode by shortest routes, which has none), its `asc`
  ($\text{ASC}_m$), its `share` of the row's trips and its `trips_per_h`. $L_m$ in the choice is the `logsum` where
  there is one, else the `cost`. The shares are those of the loop's last $D$, within the mode gap of the logit at the
  final costs.
- `iterations`: the rows of the mode loop (`loop = "modes"`), each with its mode gap (`gap`), its step and the
  car's relative gap at its end (`car_gap`); then the rows of the last car assignment.

For one pair of DOTNET at the defaults:

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit)
pair = result.modes[(result.modes["origin"] == "z037") & (result.modes["destination"] == "z026")]
print(pair.round(3).to_string(index=False))
```

```
origin destination         class_id                 modes    mode   cost  logsum  asc  share  trips_per_h
  z037        z026     bike-transit     bike;walk;transit    bike  2.400   1.659 0.00  0.997       58.825
  z037        z026     bike-transit     bike;walk;transit    walk 12.375     NaN 0.50  0.000        0.001
  z037        z026     bike-transit     bike;walk;transit transit  7.662   7.230 0.25  0.003        0.174
  z037        z026 car-bike-transit car;bike;walk;transit     car  1.217   0.879 0.00  0.686       41.142
  z037        z026 car-bike-transit car;bike;walk;transit    bike  2.400   1.659 0.00  0.313       18.802
  z037        z026 car-bike-transit car;bike;walk;transit    walk 12.375     NaN 0.50  0.000        0.000
  z037        z026 car-bike-transit car;bike;walk;transit transit  7.662   7.230 0.25  0.001        0.056
  z037        z026      car-transit      car;walk;transit     car  1.217   0.879 0.00  0.999       29.959
  z037        z026      car-transit      car;walk;transit    walk 12.375     NaN 0.50  0.000        0.000
  z037        z026      car-transit      car;walk;transit transit  7.662   7.230 0.25  0.001        0.041
```

The walk of 75 minutes costs 75 × 0.165 = 12.375, walking's value in the choice (it has no logsum), to which the
choice of mode adds walking's ASC of 0.5; the car, at 0.1 per minute and with an ASC of 0, has a logsum of 0.879 over
its routes, below the 1.217 of its cheapest route; the bike 1.659; transit 7.230, to which the choice adds its ASC of
0.25. The travellers of `car-bike-transit` take the car for 68.6 % of their
trips and the bike for 31.3 %; those of `bike-transit` ride for 99.7 %.

## Skims and the logsum in the choice of mode

Every mode's skim holds its `cost`, that of the pair's cheapest route at the final times, and a mode with logit
routes also its `logsum`, which for a pair with demand is the logsum the choice of mode takes (see [Skims](skims));
for a mode by shortest routes the choice takes the `cost`. The two differ wherever the assignment used several routes
for a pair. In a run of DOTNET at the defaults (cars at the link-based SUE), all 3 196 car pairs and
classes have several routes in their sets, and their logsum differs from their cost by up to 0.55 cost units (5.5
minutes of driving). With the cars at the DUE (`routes={"car": "shortest"}`) the car has no logsum, and the choice
of mode takes its `cost`.

**Transit by optimal strategies**: see [Transit](transit); for the pair above, the skim's `strategy_cost` is 7.662
and transit's logsum in the choice of mode 7.230.
