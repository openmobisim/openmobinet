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

A transport service is a market: "a bus trip from A to B, or making use of the road to drive from C to D"
([Rietveld 2013](#rietveld-2013)). When its price falls from $p_0$ to $p_1$, the $N_0$ users who travelled before gain
the whole fall, and the $N_1 - N_0$ new users gain half of it on average, since each valued the trip somewhere between
the two prices:

$$\Delta CS = N_0 \, (p_0 - p_1) + \tfrac{1}{2} \, (N_1 - N_0)(p_0 - p_1) = \tfrac{1}{2} \, (N_0 + N_1)(p_0 - p_1).$$

The rule is exact for a demand curve that is a straight line, and close for modest changes. A rise of the price is
the same with the signs turned: those who stay lose more than those who leave.

`rule_of_half(base, scenario, network=None)` applies it to every market of a run: one origin zone $i$, one
destination zone $j$, one class $k$ and one mode $m$, with $T$ its trips per hour (the `modes` table of each run)
and $c$ its price:

$$\Delta CS = \sum_{i \ne j} \sum_k \sum_m \tfrac{1}{2} \left(T^0_{ijkm} + T^1_{ijkm}\right)\left(c^0_{ijkm} - c^1_{ijkm}\right) / \beta_k ,$$

$\beta_k$ the class's coefficient `money_eur` (cost units per euro), so that the benefit is in euros per hour; every
part of the cost (minutes driven, waited, walked; euros paid) is turned into euros by the class's own trade-offs.
The total trips of a pair are fixed in `omn.run`, so a market's new users are travellers who left another mode of
the same pair: they count once as leaving one market and once as joining the other.

**The price of a market** is the mean generalised cost of its trips over the routes its travellers use, without the
alternative-specific constant (which is no cost, and would cancel in $c^0 - c^1$ anyway):

- a mode on logit routes (the SUE, or bikes by default): $c = \sum_r P_r \, c_r$, the costs of the pair's routes
  weighted by their probabilities, from the result's `routes`;
- a mode on shortest routes (all-or-nothing, the DUE): the cost of the cheapest route at the final times, which every
  route a DUE uses costs;
- transit by optimal strategies: the strategy's expected cost (`strategy_cost` of the skims).

It is not the logsum: a logsum over $n$ routes of equal cost is that cost less up to `nest_scale` $\ln n$, a bonus for
having several routes that no traveller pays (see [The choice of mode](mode-choice)).

**Which trips count.** Only trips between two different zones inside the study area: a zone of kind `outside` (a
gateway) and the trips inside one zone are left out. The zones' kinds are read from `network`, by default the
base's own (a result opened from a folder holds none, so give it there).

**How the runs are made.** Run the base and the scenario alike, the cars by DUE (`routes={"car": "shortest"}`) to a
small gap: every route a pair uses then costs the same, so each market has one price that does not depend on the
scale of a route choice. The difference between two runs holds their errors of convergence as well as the project
([Boyce, Ralevic-Dekic and Bar-Gera 2004](#boyce-2004)); run the base twice, at its gap and at a smaller one, and
take the benefit between those two runs as the floor below which a scenario's benefit means nothing.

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

EXAMPLE

## Warnings

Each is counted under its name and shown once per call, and the work goes on (see [The tables](tables)):

| Name | When |
|---|---|
| `markets_without_a_price` | A market has trips in one run but no route in one of them; the rule of half needs a price in both, so it is left out. |
| `no_money_coefficient` | A class has no `money_eur`; its benefit in euros is missing. |
| `classes_differ` | The two runs have different classes; their costs are not comparable. |
| `zero_costs` | A project has neither investment nor upkeep; it has no benefit-cost ratio. |
| `criteria_without_spread` | A criterion of `weighted_score` is equal for every alternative; it scales to 0.5. |
| `missing_values` | A criterion's value is missing (the alternative has no score), or a zone of `winners_losers` has no value before or after (it is left out). |

Refused with an error, as the work cannot be done: a run that is not of `omn.run` (no `modes` table) given to
`rule_of_half`; a result opened from a folder without its network, for the kilometres, the emissions and the zones'
kinds; a discount rate at or below $-1$ or a period below one year; a list of yearly amounts of another length than
the period; a weighted criterion that is not a column of the table, or without its direction.
