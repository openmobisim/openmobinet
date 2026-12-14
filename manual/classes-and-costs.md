# Classes and costs

## Every cost is a sum of coefficient times attribute

Travellers are grouped in classes, and each class has its own coefficients. The cost of a link for a class and a
mode is the sum, over the attributes of the link, of the class's coefficient times the attribute:

$$c_a = \beta_{\text{time}}\, t_a + \sum_k \beta_k\, z_{a,k},$$

with $t_a$ the mode's time on the link in minutes (for cars, at the current flows), $z_{a,k}$ any other numeric
column of the link, and $\beta$ the class's coefficients. The cost of a route is the sum of its links' costs; a
positive cost is worse, and utility is minus cost. The mode's alternative-specific constant (ASC, the coefficient
`asc_<mode>`) is part of no cost: only the choice of mode adds it (see [The choice of mode](mode-choice)). A class that gives no coefficient at all
is time-only: its coefficient on every time is 1 and on everything else 0, so that its cost is minutes. The units
of a cost are those its coefficients make: on the built-in cases one unit is worth 10 minutes of driving (a
coefficient of 0.1 per minute).

The same rule holds everywhere: the assignments choose routes by these costs, the skims report them, the logit
of the routes and of the modes takes them, and transit sums its parts of a journey by them.

## The coefficients

| Coefficient | Multiplies | Unit of the attribute |
|---|---|---|
| `car_drive_min` | the time driven, at the current flows | min |
| `bike_ride_min` | the time on a bike | min |
| `walk_min` | the time walked (the walking mode) | min |
| `transit_in_vehicle_min` | the time in transit vehicles | min |
| `transit_access_min` | the walk to the first stop, the stop's gap included | min |
| `transit_egress_min` | the walk from the last stop | min |
| `transit_first_wait_min` | the first wait | min |
| `transit_transfer_wait_min` | each later wait | min |
| `transit_transfer_walk_min` | the walks between two rides | min |
| `transit_transfers` | each boarding after the first | transfers |
| `transit_fare_eur` | the fare of a transit line, paid at each boarding (`fare_eur`) | euros |
| `cost_per_eur` | nothing in a cost: the cost units a euro is worth to the class, which the appraisal divides by to give a benefit in euros | euros |
| `car_ln_path_size`, `bike_ln_path_size`, `walk_ln_path_size`, `transit_ln_path_size` | the natural logarithm of a route's path size, in the logit among a mode's routes (see below) | none |
| `asc_car`, `asc_bike`, `asc_walk`, `asc_transit` | the mode's alternative-specific constant (ASC): part of no cost; the choice of mode adds it to the mode's logsum (to its least cost for a mode by shortest routes) | none |
| `<mode>.<column>` (mode `car`, `bike` or `walk`) | the link column of that name, for example `bike.secondary_m` | the column's own |

The names are openmobisim's, so that a class reads nearly the same in both models, with three differences: the
path-size coefficients of bikes, walkers and transit are openmobinet's own; openmobisim's one coefficient on euros
is two here, each with one job (`transit_fare_eur` prices a fare, `cost_per_eur` turns cost units into euros); and
its constants are named `asc_<mode>`. A coefficient not given is 0.

## Tolls and fares

A link column `toll_eur` is a toll paid by car, in euros. Like any other link column it enters a class's cost only
through the class's coefficient on it, `car.toll_eur` (see [A link attribute in the cost](#a-link-attribute-in-the-cost)):
a class with `car.toll_eur = 0.6` pays 1.2 for a toll of 2 euros, and a class without it pays no toll. A run, an
assignment of cars or the skims of cars warn once of the classes priced by car without it on links that carry a
toll (`tolls_not_priced`). Cyclists and walkers pay no toll. A transit line's `fare_eur` is paid at each boarding
of the line, at the class's `transit_fare_eur`.

The coefficient `cost_per_eur` prices nothing: it is the number of cost units a euro is worth to the class, and the
appraisal divides a benefit by it to give it in euros (see [Appraisal](appraisal)), as a logsum divided by it is in
euros. On the built-in cases `transit_fare_eur` and `cost_per_eur` are both 0.6, the value of openmobisim's one
coefficient on euros; their classes give no `car.toll_eur`, and their links carry no toll.

## Car equivalents and barred links

- `car_equivalent` (default 1) is how many cars one vehicle of the class counts as. A link's time depends on the
  flow of all classes in car equivalents, $X_a = \sum_c e_c\, x_{a,c}$, and the result's `links` table gives the
  flow in vehicles (`flow`) and in car equivalents (`flow_car_equivalent`). When the classes with car trips count
  as different numbers of cars, a link's cost for one class depends on another class's flow through that
  class's car equivalent, and the car equilibrium is found by successive averages whatever `method` asks (the record
  says which method ran). The system optimum then minimises the total time in car-equivalent minutes, not the
  vehicles'. [Assignments](assignments.md#classes-that-count-as-different-numbers-of-cars) explains the asymmetric
  costs, what is unique, and why the vehicles' total time is not computed.
- `barred` names a true/false link column: the links where it is true cost infinity for the class, which never
  uses them (lorries on residential streets, for example), by any mode: a link barred to the class is not walked
  to, between or from transit stops either (steps for travellers in a wheelchair, for example).
- Under congestion the deterministic user equilibrium needs a coefficient on car time above zero; a part of a
  transit journey may not cost less than zero.

## Path size

Routes of one pair that share links are not independent options: two routes that differ only on a short street
are nearly one route. The path size of a route $r$ among its pair's routes $R$ measures how much of it is its
own ([Ben-Akiva and Bierlaire 1999](#ben-akiva-bierlaire-1999)):

$$PS_r = \sum_{a \in r} \frac{l_a}{L_r}\, \frac{1}{N_a},$$

with $l_a$ the length of link $a$, $L_r$ the length of the route and $N_a$ the number of the pair's routes that use
link $a$. A route that shares no link has a path size of 1; $n$ copies of one route have $1/n$ each.

## The choice of route

A mode's routes are chosen by a logit model ([Ben-Akiva and Lerman 1985](#ben-akiva-lerman-1985)). A traveller of the class perceives the utility of route $r$ of their
pair as

$$U_r = -\mu\, c_r - b\,\ln PS_r + \varepsilon_r,$$

with $c_r$ the route's cost, $\mu$ the scale of the route choice (per cost unit), $b$ the class's coefficient
`<mode>_ln_path_size`, and $\varepsilon_r$ a random term: independent across routes and travellers, and Gumbel
distributed with location 0 and scale 1. It stands for what the model does not see: each traveller's own tastes and
knowledge of the routes. Each traveller takes the route of highest utility, and the share of route $r$ among its
pair's routes $R$ is then the logit

$$P_r = \frac{\exp(-\mu\, c_r - b\,\ln PS_r)}{\sum_{s \in R} \exp(-\mu\, c_s - b\,\ln PS_s)}.$$

The larger $\mu$, the more the cost decides: as $\mu$ grows, every traveller takes the cheapest route; as $\mu$
falls to 0 the costs stop mattering, and the shares tend to be equal ($b = 0$) or in proportion to the path sizes
($b = -1$). **In the code the scale is set by its inverse:** the setting
`nest_scale` is $1/\mu$, in cost units (0.5 by default, so $\mu = 2$ per cost unit; for a class whose cost is
minutes, 2 per minute). Textbooks often write $\theta$ for $\mu$. With $b = 0$ it is the plain logit; with $b = -1$
the path-size logit, in which routes that overlap share the weight of their common part. On the built-in cases $b$ is -1 for cars and 0 for the
other modes. For transit routes the path size is taken over riding minutes instead of metres. [The path-size
logit](path-size-logit) shows its effect on one pair of DOTNET.

## Writing classes

`omn.Classes` takes a dict, one entry per class (or `omn.Classes.from_toml(path)` reads the `[classes]` table of a
TOML file, laid out as in a case's `case.toml`):

```python
import openmobinet as omn

classes = omn.Classes({
    "commuter": {"coefficients": {"car_drive_min": 0.1, "bike_ride_min": 0.12, "walk_min": 0.165,
                                  "car.toll_eur": 0.6, "transit_fare_eur": 0.6, "cost_per_eur": 0.6,
                                  "car_ln_path_size": -1.0, "asc_car": 0.3}},
    "lorry": {"coefficients": {"car_drive_min": 0.2, "car.toll_eur": 0.3, "cost_per_eur": 0.3},
              "car_equivalent": 2.5, "barred": "no_lorries"},
})
print(classes.table().T)
```

`classes.table()` shows every class with every coefficient (0 where not given), its car equivalent and its barred
column; `classes.to_dict()` gives the dict back, so that a copy can be changed and made into new classes.

## A link attribute in the cost

Any numeric link column can enter a class's cost. This example adds to DOTNET a column `secondary_m`, the metres
of each link on a secondary road, and makes the cyclists of every class pay 0.0002 per metre on it (0.2 per
kilometre, as much as 2 minutes of riding at 0.1 per minute); it then assigns the bikes alone, by the default
stochastic assignment, with and without that coefficient:

```python
import numpy as np
import openmobinet as omn

dotnet = omn.case("dotnet")
links = dotnet.network.links
on_secondary = np.where(links["road_class"] == "secondary", links["length_m"], 0.0)
network = dotnet.network.with_column("secondary_m", on_secondary)

d = dotnet.classes.to_dict()
for c in d:
    d[c]["coefficients"]["bike.secondary_m"] = 0.0002
averse = omn.Classes(d)

for name, classes in (("as given", dotnet.classes), ("secondary roads avoided", averse)):
    result = omn.assign(network, dotnet.demand, classes, mode="bike")
    bikes = result.links.merge(network.links[["link_id", "length_m", "road_class"]], on=["link_id", "road_class"])
    km = bikes["flow"] * bikes["length_m"] / 1000
    share = km[bikes["road_class"] == "secondary"].sum() / km.sum()
    print(f"{name}: {100 * share:.1f} % of the bike kilometres on secondary roads")
```

```
as given: 46.0 % of the bike kilometres on secondary roads
secondary roads avoided: 41.1 % of the bike kilometres on secondary roads
```

`omn.assign(..., mode="bike")` assigns every demand row that names the bike, as if all those travellers rode; the
skims of the second result give, per pair, the metres on secondary roads along its cheapest route under the column
`secondary_m`.
