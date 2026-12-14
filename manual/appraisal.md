# Appraisal

```{admonition} An add-on
:class: note
This page describes an add-on: analysis built on the model's results, apart from the model itself, made for
teaching a university course on the design and optimisation of transport networks. Its methods follow
[Rietveld (2013)](#rietveld-2013), a chapter on the appraisal methods for transport policy.
```

An appraisal asks what a change of the network is worth, and to whom. Social cost-benefit analysis compares the
benefits of a project with its costs, both in money and both discounted to one year; multi-criteria analysis ranks
alternatives over several criteria by weights that express political priorities; and a look at the winners and
losers shows what a total hides ([Rietveld 2013](#rietveld-2013)). `omn.appraisal` holds the pieces of each, from
two runs of `omn.run`: the base, and a scenario on a changed network (see [Changing a network](changing-a-network)).
It is plain Python with pandas and numpy, short enough to read in a few minutes.

## The benefit to the travellers: the rule of half

Take one transport service: "a bus trip from A to B, or making use of the road to drive from C to D"
([Rietveld 2013](#rietveld-2013)). When its price falls from $p_0$ to $p_1$, the $N_0$ users who travelled before gain
the whole fall, and the $N_1 - N_0$ new users gain half of it on average, since each valued the trip somewhere between
the two prices:

$$\Delta CS = N_0 \, (p_0 - p_1) + \tfrac{1}{2} \, (N_1 - N_0)(p_0 - p_1) = \tfrac{1}{2} \, (N_0 + N_1)(p_0 - p_1).$$

The rule is exact for a demand curve that is a straight line, and close for modest changes. A rise of the price is
the same with the signs turned: those who stay lose more than those who leave.

`rule_of_half(base, scenario, network=None)` applies it to every origin-destination pair, class and mode of a run:
one origin zone $i$, one destination zone $j$, one class $k$ and one mode $m$, with $T$ their trips per hour (the
`modes` table of each run) and $c$ their price:

$$\Delta CS = \sum_{i \ne j} \sum_k \sum_m \tfrac{1}{2} \left(T^0_{ijkm} + T^1_{ijkm}\right)\left(c^0_{ijkm} - c^1_{ijkm}\right) / \beta_k ,$$

$\beta_k$ the class's coefficient `cost_per_eur` (the cost units a euro is worth to the class), so that the benefit is
in euros per hour; every part of the cost (minutes driven, waited, walked; euros paid) is turned into euros by the
class's own trade-offs.
The total trips of a pair are fixed in `omn.run`, so the new users of a pair, class and mode are travellers who left
another mode of the same pair: they count once as leaving the one mode and once as joining the other.

**The price of an origin-destination pair, class and mode** is the mean generalised cost of its trips over the
routes its travellers use, without the alternative-specific constant (which is no cost, and would cancel in
$c^0 - c^1$ anyway):

- a mode on logit routes (the SUE, or bikes by default): $c = \sum_r P_r \, c_r$, the costs of the pair's routes
  weighted by their probabilities, from the result's `routes`; its benefit is reckoned per route (below);
- a mode on shortest routes (all-or-nothing, the DUE): the cost of the cheapest route at the final times, which every
  route a DUE uses costs;
- transit by optimal strategies: the strategy's expected cost (`strategy_cost` of the skims).

A run at the system optimum (`objective="system"`) is refused: the routes it gives one pair cost differently and are
not kept, so its trips have no price.

**Logit routes: the rule of half per route.** Under logit routes the travellers of one pair, class and mode spread
over routes of different costs, and their mean cost can rise although no route became dearer. A route that becomes
cheaper draws travellers to it from the others; with $P_r \propto \exp(-\mu c_r)$,

$$\frac{\partial \bar c}{\partial c_r} = P_r \left(1 - \mu \, (c_r - \bar c)\right),$$

where $\bar c = \sum_s P_s \, c_s$ is the mean cost, $P_r$ and $c_r$ are route $r$'s probability and cost, and
$\mu = 1 / $ `nest_scale` (the plain logit; the path-size term changes the probabilities, not the point). When the
route costs more than the mean by more than `nest_scale`, the derivative is negative: making it cheaper raises the
mean cost. The travellers who move to it choose it for reasons the model does not see (the random part of their
utility), so the mean of the costs it does see does not measure what they gain. Each route is therefore an
alternative with its own price, priced and counted apart as each mode is:

$$\Delta CS_{ijkm} = \sum_r \tfrac{1}{2} \left(T^0 P^0_r + T^1 P^1_r\right)\left(c^0_r - c^1_r\right) / \beta_k ,$$

over the routes of either run (a road route known by its links, a transit route by its legs), with $P_r = 0$ in a
run whose set lacks route $r$. A route is priced in each run by its cost there: from that run's `routes` where its
set holds it, otherwise summed over its links at that run's final times with the class's coefficients (car, bike and
walk, on the network the run kept). A route a run cannot price (through a link added or closed, a transit route
outside its set) takes the mean cost of its pair, class and mode in that run, bounded by its own cost in the other
run: a route of the scenario only is priced in the base at no less than its scenario cost, so it brings no loss by
appearing, and a route of the base only is priced in the scenario at no less than its base cost, so it brings no
gain by disappearing. A new route cheaper than the base's mean cost thus gains half its saving on that mean, the rule
of half for a new alternative. No pair, class and mode then loses unless a link became dearer, a route was closed,
or a route left the set of a run that cannot price it by its links. A result opened
from a folder keeps no network: give it its own (`result.network = network`), or its routes are priced by the bound
alone (warning `routes_without_network`). The columns `cost_base` and `cost_scenario` keep the mean costs.

On DOTNET, with the ten bike links `bike:21-15`, `bike:15-21`, `bike:15-9`, `bike:9-15`, `bike:9-3`, `bike:3-9`,
`bike:3-4`, `bike:4-3`, `bike:4-5` and `bike:5-4` (from z039 towards z020) at 20 km/h instead of 15, and the runs made
as below (cars by DUE to a gap of 0.000001), the rule of half on the mean costs made 660 of the 3 240 bike
origin-destination pairs and classes lose, 28.0 euros per hour in all; per route none loses, and the bikes gain
1 488.4 euros per hour instead of 1 639.8.

It is not the logsum: a logsum over $n$ routes of equal cost is that cost less up to `nest_scale` $\ln n$, a bonus for
having several routes that no traveller pays (see [The choice of mode](mode-choice)).

**Which trips count.** Only trips between two different zones inside the study area: a zone of kind `outside` (a
gateway) and the trips inside one zone are left out. The zones' kinds are read from `network`, by default the
base's own (a result opened from a folder holds none, so give it there).

**How the runs are made.** Run the base and the scenario alike, the cars by DUE (`routes={"car": "shortest"}`) to a
small gap: every route a pair uses then costs the same, so each pair, class and mode has one price that does not
depend on the scale of a route choice. The difference between two runs holds their errors of convergence as well as
the project ([Boyce, Ralevic-Dekic and Bar-Gera 2004](#boyce-2004)), and in `omn.run` two loops converge: the cars'
equilibrium (`gap`) and the choice of mode (`mode_gap`). Run the base twice, the second time with both converged
further, and take the benefit between those two runs of one network as the **floor**: a scenario's benefit near it
cannot be told from noise. On DOTNET the mode loop holds most of it (the example below).

## Hours, kilometres and emissions

| Function | What it gives | Unit |
|---|---|---|
| `vehicle_hours(result, mode="car", connectors=False)` | $\sum_a x_a t_a$ over the mode's links | vehicle hours per hour |
| `vehicle_km(result, network=None, mode="car", connectors=False)` | $\sum_a x_a l_a$ | vehicle kilometres per hour |
| `emissions(result, factor, network=None, mode="car", connectors=False)` | $\sum_a x_a l_a f_a$ | kilograms per hour |

$x_a$ is the flow on link $a$, $t_a$ its time at the final flows, $l_a$ its length and $f_a$ the emission factor in
grams per vehicle kilometre: one number, or a function of the links' speeds at the final times ($l_a / t_a$, in
km/h, given as a numpy array), since a car emits more per kilometre in slow traffic. Connectors are left out unless
asked for, as in `Result.summary()`, whose hours and kilometres these are. There is no default factor: it depends on
the fleet, the pollutant and the year.

## Net present value and benefit-cost ratio

A project costs $I$ in year 0 and $M_t$ a year to keep up; it brings $B_t$ a year (the benefit per hour times the
hours of a year the model's hour stands for, plus any other benefit in money, such as emissions avoided at a price
per tonne) for $N$ years, and is worth $R$ at their end. At the discount rate $r$ per year:

$$\mathrm{NPV} = -I + \sum_{t=1}^{N} \frac{B_t - M_t}{(1 + r)^t} + \frac{R}{(1 + r)^N},
\qquad
\mathrm{BCR} = \frac{\sum_{t=1}^{N} B_t / (1 + r)^t + R / (1 + r)^N}{I + \sum_{t=1}^{N} M_t / (1 + r)^t}.$$

`net_present_value(benefits, investment, rate, years, upkeep=0.0, residual=0.0)` and
`benefit_cost_ratio(...)` (the same arguments) take each yearly amount as one number for every year or as a list of
$N$ numbers. There is no default rate or period: "in most countries this discount rate is about 3 or 4 per cent per
year" ([Rietveld 2013](#rietveld-2013)), and the period is a country's convention. For one project against the
base, a positive NPV and a BCR above 1 say the same; for several projects they can rank differently, and the BCR
moves when a cost is counted as a negative benefit (here the upkeep is a cost and the residual value a benefit),
the NPV does not.

## Several criteria: the weighted score

`weighted_score(table, weights, better)` ranks alternatives by weighted summation, one of many methods of
multi-criteria analysis ([Rietveld 2013](#rietveld-2013)). `table` has one row per alternative (the base among
them) and one column per criterion: a net present value, the emissions avoided, an accessibility, a Gini
coefficient. Each criterion $q$ is scaled from its worst alternative to its best, so that criteria in different
units can be added:

$$s_{aq} = \frac{x_{aq} - \min_a x_{aq}}{\max_a x_{aq} - \min_a x_{aq}} \text{ when more is better}, \qquad
s_{aq} = \frac{\max_a x_{aq} - x_{aq}}{\max_a x_{aq} - \min_a x_{aq}} \text{ when less is better},$$

$$S_a = \sum_q w_q \, s_{aq}.$$

`weights` gives each criterion's weight $w_q$ and `better` says for each whether `"more"` or `"less"` is better. A
criterion equal for every alternative separates none and scales to 0.5 for each (warned). The scaled values depend
on which alternatives are compared, and the ranking on the weights: try other weights before trusting it.

## Winners and losers

A total benefit can hide a group that loses. `winners_losers(before, after, threshold, relative=True)` compares any
value per zone in two situations (an accessibility, a benefit per traveller of the trips leaving each zone), given as
Series indexed by `zone_id`, and labels each zone a `winner`, a `loser` or `unchanged` by whether its change passes
`threshold`: in per cent of its value before (the default; a zone at 0 before and above 0 after is
`newly reached`), or with `relative=False` in the value's own unit. `omn.plot.zones(network, values,
cmap="openmobinet_change", center=0)` draws a change with losses in red and gains in blue, the scale as far below zero
as above.

## An example: DOTNET

```python
import openmobinet as omn
from openmobinet import appraisal

dotnet = omn.case("dotnet")
def run(network, **settings):
    return omn.run(network, dotnet.demand, dotnet.classes, dotnet.transit, routes={"car": "shortest"}, gap=1e-6, **settings)

base = run(dotnet.network)
again = run(dotnet.network, mode_gap=0.0002, mode_iterations=100)        # the base, its mode loop converged further
appraisal.rule_of_half(base, again)["benefit_eur_h"].sum()               # the floor: 13.3 euros per hour

wider = dotnet.network.update(["car:32-26"], capacity_veh_h=465)          # the most congested car link, 310 veh/h, +50 %
road = run(wider)
benefit = appraisal.rule_of_half(base, road)
benefit.groupby("mode")["benefit_eur_h"].sum()                            # car 388.0 euros per hour, the other modes 0
yearly = benefit["benefit_eur_h"].sum() * 500                             # 500 hours a year: 194 012 euros
appraisal.net_present_value(yearly, 2_000_000, 0.04, 30, upkeep=200_000)  # -2 103 536 euros
appraisal.benefit_cost_ratio(yearly, 2_000_000, 0.04, 30, upkeep=200_000) # 0.61
```

The base stops its mode loop after 5 iterations at the default `mode_gap` of 0.001 (about 6 s); the second run needs
7 mode iterations for 0.0002 (about 8 s). Their floor, 13.3 euros per hour, comes almost all from the mode loop:
a car gap ten times smaller moves it by less than 0.1 euros per hour. Most of the error is common to two runs made
alike and cancels in their difference: the wider road gains 388.0 euros per hour at the default `mode_gap`, 387.9
when both runs are asked for 0.0005 and 388.0 for 0.0002. The floor is the larger error of one run; a benefit, the
difference of two runs, is nearer than that to the benefit of the converged loop.

The street `car:32-26` is a residential street of 1 km at 30 km/h, loaded to 1.83 times its capacity. With 50 % more
capacity it draws 257 more cars an hour (568 to 825 veh/h) and its time falls from 5.39 to 4.97 minutes. The car's
hours fall from 2 640.7 to 2 613.7 per hour (`appraisal.vehicle_hours`), its kilometres rise from 111 521 to 111 741
per hour (`appraisal.vehicle_km`) and its CO2 from 16 728 to 16 761 kg per hour at 150 g per kilometre
(`appraisal.emissions`): drivers come to the faster street from longer routes. With the illustrative values above (a
discount rate of 4 %, 30 years, an investment of 2 M€ and 200 k€ a year of upkeep) the project is not worth its cost.
Not every origin-destination pair and class gains: 1 401 of 18 680 lose, 4.6 euros per hour in all against 392.6
gained, most of them from the zone at the street's downstream end.

```{figure} _static/figures/appraisal_dotnet.png
:alt: DOTNET's zones coloured by the benefit per trip departing each zone when the street car:32-26 gets 50 % more capacity.

The benefit per trip of the trips departing each DOTNET zone when the street `car:32-26`, south-west of the centre,
gets 50 % more capacity, in euro cents: gains in blue, losses in red. The long car trips from the edge gain most;
z015, at the street's downstream end, and z019 lose a little.
```

## Warnings

Each is counted under its name and shown once per call, and the work goes on (see [The tables](tables)):

| Name | When |
|---|---|
| `rows_without_a_price` | An origin-destination pair, class and mode has trips in one run but no route in one of them; the rule of half needs a price in both, so it is left out. |
| `links_not_in_network` | A link of the result is not in the network given for the kilometres or the emissions; it counts as 0 km. |
| `missing_factors` | The emission factor of a used link is not a number; the link counts as emitting nothing. |
| `no_cost_per_eur` | A class has no `cost_per_eur`; its benefit in euros is missing. |
| `routes_without_network` | A run opened from a folder keeps no network, so a route it lacks is priced by the bound on the mean cost of its pair, class and mode, not by its links; give the result its network (`result.network = network`). |
| `classes_differ` | The two runs have different classes; their costs are not comparable. |
| `zero_costs` | A project has neither investment nor upkeep; it has no benefit-cost ratio. |
| `criteria_without_spread` | A criterion of `weighted_score` is equal for every alternative; it scales to 0.5. |
| `missing_values` | A criterion's value is missing (the alternative has no score), or a zone of `winners_losers` has a missing or infinite value before or after (it is left out). |

Refused with an error, as the work cannot be done: a run that is not of `omn.run` (no `modes` table), or a run at the
system optimum, given to `rule_of_half`; a result opened from a folder without its network, for the kilometres, the
emissions and the zones' kinds; a mode the result has no links of; a discount rate at or below $-1$, or a period
that is not a whole number of years of at least one; a list of yearly amounts of another length than the period; a
weighted criterion that is not a column of the table, or without its direction.
