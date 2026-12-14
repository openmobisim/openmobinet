# Accessibility

```{admonition} An add-on
:class: note
This page describes an add-on: analysis built on the model's results, apart from the model itself, made for
teaching a university course on the design and optimisation of transport networks. Its formulas follow the works
cited below, chiefly [Geurs and van Wee (2004)](#geurs-van-wee-2004).
```

Accessibility is "the extent to which land-use and transport systems enable (groups of) individuals to reach
activities or destinations by means of a (combination of) transport mode(s)"
([Geurs and van Wee 2004](#geurs-van-wee-2004)). It is not mobility: a fast road to nowhere moves people quickly
but brings them to nothing. A measure of accessibility therefore joins two things: where the opportunities are
(jobs, shops, schools: the land use) and how hard they are to reach (time or cost: the transport). Geurs and van
Wee name two more components, temporal (when the activities and the services are available) and individual (who
can use which mode); here they enter through the skims chosen (a period's congested times) and through the classes
of travellers (each with its own modes and coefficients).

`omn.accessibility` computes three location-based and utility-based measures of each zone from a skims table, and
the Lorenz curve and Gini coefficient of how equally a value is spread over the zones. It is plain Python with
pandas and numpy, short enough to read in a few minutes.

## What it needs

- **Skims of every pair of zones**: `omn.skim(network, classes, mode=...)` (at free-flow times, or at the times
  given in `link_times`), or the `skims` of a result run with `skim_pairs="all"` (see [Skims](skims)). Each class
  and mode is measured apart. Every zone of origin in the skims should have a row to every other zone they hold: when
  pairs are missing (the default `skims` of a result hold only the pairs with demand), a warning says so and a
  missing pair reaches nothing. A pair given twice is counted once (warned).
- **Opportunities**: a Series (or a dict) of each zone's opportunities, indexed by `zone_id`: jobs, shops,
  residents, or, as a proxy where the case has none, the trips arriving at each zone. A zone it does not give has
  none (warned), and so has a zone whose opportunities are missing, infinite or negative (warned).
- **The value that separates zones**, the argument `column`: by default the minutes (`time_min`) for the contour
  and gravity measures, and the logsum over a pair's routes (`logsum`, in the class's cost units) for the logsum
  measure. Any column of the skims can be taken instead: `cost`, `length_m`, a transit part, an attribute.

Each measure returns one row per zone of origin, class and mode: `zone_id`, `class_id`, `mode` and
`accessibility`. The sums run over every zone of destination, the zone itself included at its zone-to-itself value
(`intrazonal_factor` times the value to its nearest zone; see [Skims](skims)) when the skims hold that row; a pair
without a route reaches nothing. No threshold and no decay has a default: their values depend on the mode, the purpose of the trips and
the place, and are estimated from travel behaviour ([Geurs and van Wee 2004](#geurs-van-wee-2004)).

## Your own inputs

Nothing in the add-on assumes what the opportunities, the weights or the costs are: they are inputs, as in Geurs
and van Wee's measures. The example below takes the trips arriving at each zone as a stand-in for its opportunities
only because the built-in cases hold no jobs or residents; a study gives its own.

- **Skims from elsewhere.** Any table with `origin`, `destination` and the column to measure works (`class_id` and
  `mode` are optional): a travel-time matrix of another model, written one pair per row.
- **A zone's own opportunities.** They count when the skims hold the zone-to-itself row. To leave them out, leave
  those rows out.
- **Another impedance function.** The gravity measure decays by the negative exponential, the form most used
  ([Geurs and van Wee 2004](#geurs-van-wee-2004)). Others follow from a column made for them: the power function
  $D_j\, c_{ij}^{-\beta}$ is the gravity measure of a column holding $\ln c_{ij}$, and the Gaussian
  $D_j\, e^{-\beta c_{ij}^2}$ that of a column holding $c_{ij}^2$.
- **Your own attractiveness.** When a destination choice model gives each zone an attractiveness $a_j$ (its utility
  apart from the cost of getting there), its logsum is the logsum measure with $D_j = e^{a_j}$ as the
  opportunities.

Not in the add-on: the contour's other form (the time needed to reach a given number of opportunities) and the
measures with competition (below).

## The three measures

With $i$ the zone of origin, $j$ a zone of destination, $D_j$ the opportunities of zone $j$ and $c_{ij}$ the
skims' value in `column`:

| Function | Measure | Formula | Unit |
|---|---|---|---|
| `contour(skims, opportunities, threshold, column="time_min")` | Contour (cumulative opportunities, isochrone) | $A_i = \sum_j D_j \, \mathbb{1}(c_{ij} \le T)$ | opportunities |
| `gravity(skims, opportunities, decay, column="time_min")` | Gravity (potential), Geurs and van Wee's eq. 1 | $A_i = \sum_j D_j \, e^{-\beta c_{ij}}$ | opportunities |
| `logsum(skims, opportunities, decay, column="logsum")` | Logsum (utility-based), their eqs. 4 and 5 | $A_i = \frac{1}{\beta} \ln \sum_j D_j \, e^{-\beta c_{ij}}$ | the unit of $c$ |

**Contour.** It counts the opportunities a zone reaches within a threshold $T$, in the unit of `column`
(minutes by default); a pair exactly at the threshold counts. It is easy to explain ("jobs within 30 minutes by
transit"), but every opportunity within the threshold counts fully, whether 2 or 29 minutes away, and none beyond
it: a change of a minute across the threshold moves the measure by a whole zone's opportunities (the cliff
effect).

**Gravity.** Each opportunity counts less the farther it is, by the negative exponential of the cost with the
decay $\beta$ per unit of `column` (per minute by default). A larger $\beta$ means that travellers are more
sensitive to distance; at $\beta = 0$ the measure counts every opportunity reached. Its value comes from a study
of travel behaviour in the place, by mode and purpose.

**Logsum.** Geurs and van Wee's utility-based measure is the logsum of a choice of destination,
$A_i = \ln \sum_k e^{V_k}$ (their eq. 4), turned into the unit of cost by dividing by the coefficient of cost
(their eq. 5; their $\lambda$ is that coefficient as it enters a utility, negative, so that $-1/\lambda = 1/\beta$
here). The utility of destination $j$ holds both a transport and a land-use component:
$V_{ij} = \ln D_j - \beta \, c_{ij}$, so that a zone with twice the opportunities counts as two zones. Then
$A_i = \frac{1}{\beta} \ln \sum_j D_j e^{-\beta c_{ij}}$, which is $\frac{1}{\beta}$ times the logarithm of the
gravity measure at the same $\beta$: "a monotone increasing function of the potential accessibility measure", as
Geurs and van Wee note. Passing 1 as every zone's opportunities gives the form without land use,
$\frac{1}{\beta} \ln \sum_j e^{-\beta c_{ij}}$, in which every zone counts alike whatever it holds.

By default $c_{ij}$ is the pair's logsum over its routes (see [Skims](skims)), in the class's cost units, and
$\beta$ is per cost unit. Only a mode whose routes are chosen by a logit has a logsum; the skims of a mode by
shortest routes (cars under the DUE or all-or-nothing, walking, bikes by `shortest`) hold none, and a measure of
their `logsum` is refused with an error that says why and what to do: run the mode with `routes="logit"`, measure by
its least cost (`column="cost"`), or leave its rows out of the skims. Larger is better. Divide by the class's time coefficient (for example `car_drive_min`)
to read it in minutes, or by its `cost_per_eur` to read it in euros: the consumer surplus of
[Ben-Akiva and Lerman (1985)](#ben-akiva-lerman-1985). Take the route logsums of both situations from the
route-based SUE (`route_set = "fixed"`), whose route sets stay the same for every pair, with demand or without (a
pair without demand takes the routes searched at free-flow cost; see [Skims](skims)). Only differences
between two situations mean something:
the level moves with the unit of $D$ (counting opportunities in thousands moves every zone's value by
$\frac{1}{\beta}\ln 1000$). So compare a zone's logsum before and after a project, not two zones' levels, and do
not take a Gini coefficient of it. A zone that reaches no opportunity has minus infinity.

Over the routes' logsum the measure is a nested logit: the routes nest inside the choice of destination, with the
nest parameter $\beta / \mu$, $\mu$ the scale of the choice of route (`nest_scale` is $1/\mu$; see
[The choice of mode](mode-choice)). It agrees with random utility only when $\beta / \mu \le 1$
([Ben-Akiva and Lerman 1985](#ben-akiva-lerman-1985)): at the default `nest_scale` of 0.5, $\beta$ at most 2 per
cost unit, 0.2 per car minute at the built-in classes' 0.1 per minute.

Geurs and van Wee also describe measures with competition (the balancing factors of a doubly constrained model,
their eqs. 2, 3 and 6 to 8), for opportunities that many seek at once, such as jobs or school places; they are not
in this add-on.

## How equally it is spread: the Lorenz curve and the Gini coefficient

`lorenz(values, weights=None)` takes the values and the weights as Series or dicts by `zone_id`, matched zone by
zone (a zone without a weight is left out), or as lists of the same length, matched by position. It sorts the zones from the least value and returns, from (0, 0) to (1, 1), the
cumulative share of the zones (or of their weights, such as the residents or the trips each zone sends) in
`weight_share` against the cumulative share of the value (each value times its weight) in `value_share`
([Lorenz 1905](#lorenz-1905)). On the line of equality every zone has the same value; the farther the curve sags
below it, the more unequal the spread. `omn.plot.lorenz(values, weights=None, ax=None, label=None)` draws it with
the line of equality and the Gini coefficient in the legend; several calls on one `ax` draw several curves, one
colour each.

`gini(values, weights=None)` is the Gini coefficient ([Gini 1912](#gini-1912); in English,
[Ceriani and Verme 2012](#ceriani-verme-2012)): one minus twice the area under the Lorenz curve, drawn as straight
lines between its points,

$$G = 1 - \sum_k (X_k - X_{k-1})(Y_k + Y_{k-1}),$$

$X_k$ and $Y_k$ the weight's and the value's cumulative shares. Without weights it is

$$G = \frac{\sum_{i=1}^n (2i - n - 1)\, A_{(i)}}{n \sum_{i=1}^n A_i},$$

$A_{(i)}$ the values sorted from the least; with weights, Gini's mean absolute difference over all pairs of zones,
each pair weighed by the product of their weights, over twice the weighted mean. It is 0 when every zone has the
same value and $(n-1)/n$ when one zone of $n$ holds it all (0.976 for 41 zones of equal weight). Weights by people
(the residents, or the trips sent) measure the inequality among people rather than among zones of different sizes
([Delbosc and Currie 2011](#delbosc-currie-2011) do so for the supply of public transport). A missing value or
weight, or an infinite one, leaves its zone out, as does a negative weight (each warned); with negative values the
coefficient is no longer between 0 and 1 (warned). When every value is 0 the coefficient is 0; when the values sum
to 0 without being all 0 it does not exist (a difference over twice a mean of 0) and is missing (warned).

## An example: DOTNET

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit, skim_pairs="all")
trips = dotnet.demand.table
arriving = trips.groupby("destination")["trips_per_h"].sum()    # opportunities: the trips arriving at each zone
produced = trips.groupby("origin")["trips_per_h"].sum()         # weights: the trips each zone sends
skims = result.skims[result.skims["class_id"] == "car-bike-transit"]

within_15 = omn.accessibility.contour(skims, arriving, threshold=15)
bike = within_15[within_15["mode"] == "bike"].set_index("zone_id")["accessibility"]
omn.accessibility.gini(bike, weights=produced)                   # 0.507
omn.plot.zones(dotnet.network, bike, cmap="openmobinet_bike", label="trips arriving within 15 min by bike")
```

The run (its car times congested) takes about a second, the measures a few hundredths of a second. DOTNET's 41
zones attract 39 919 trips per hour in all. For the class `car-bike-transit`, with illustrative decays per minute for
the gravity measure (0.08 by car, 0.10 by transit, 0.15 by bike, 0.30 on foot); the means, least and greatest are
over the zones alike, and the Gini coefficients weigh each zone by the trips it sends:

| Mode | Trips arriving within 15 min, mean over the zones (trips/h) | Least zone (trips/h) | Greatest zone (trips/h) | Gini of the contour | Gravity, mean over the zones | Gini of the gravity |
|---|---|---|---|---|---|---|
| car | 39 195.5 | 32 831 | 39 919 | 0.030 | 23 064.3 | 0.069 |
| bike | 15 544.6 | 596 | 32 459 | 0.507 | 6 053.9 | 0.391 |
| walk | 4 031.5 | 183 | 10 643 | 0.728 | 214.2 | 0.796 |
| transit | 15 085.2 | 0 | 33 172 | 0.536 | 8 608.2 | 0.395 |

By car almost every zone reaches the whole city within 15 minutes, so the car's spread is nearly equal; on foot
and by bike the centre reaches far more than the edges. By transit four zones reach nothing within 15 minutes,
not even their own opportunities: a transit journey holds a ride, and a zone's skim to itself is half its journey to
the nearest zone (17.5 minutes for each of the four).

```{figure} _static/figures/accessibility_dotnet.png
:alt: DOTNET's zones filled by the trips arriving within 15 minutes by bike, and the Lorenz curves of that measure for car, transit, bike and walk.

Left: the trips arriving at the zones that each DOTNET zone reaches within 15 minutes by bike. Right: the Lorenz curves of the
same measure for four modes, each zone weighed by the trips it sends, with their Gini coefficients.
```

## Warnings

Each is counted under its name and shown once per call, and the work goes on (see [The tables](tables)):

| Name | When |
|---|---|
| `pairs_missing` | A class's and mode's skims lack a pair of a zone of origin they hold with a zone they hold; a missing pair reaches nothing. |
| `duplicate_pairs` | A pair is given twice in one class's and mode's skims; the first is kept. |
| `zones_without_opportunities` | A zone of destination is not in the opportunities; it has none. |
| `invalid_opportunities` | A zone's opportunities are missing, infinite or negative; it has none. |
| `negative_decay` | The decay is below zero, so that farther opportunities weigh more. |
| `no_opportunity_reached` | A zone of origin reaches no opportunity; its logsum is minus infinity. |
| `missing_values`, `negative_weights` | A value or weight of `gini` or `lorenz` is missing or infinite, or a weight negative; the zone is left out. |
| `negative_values` | A value of `gini` or `lorenz` is negative; the coefficient is no longer between 0 and 1. |
| `zero_total` | The values of `gini` or `lorenz` sum to 0 without being all 0; the shares and the coefficient are missing. |

Refused with an error, as the work cannot be done: a threshold that is not a number; a decay that is not a finite
number, or for the logsum a decay of 0 (it divides by it); skims without the column asked for; the `logsum` of a
mode by shortest routes, which has none (above); opportunities that
give one zone twice; for `gini` and `lorenz`, weights in a list of another length than the values, or no zone with
a value and a positive weight.
