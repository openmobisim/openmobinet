# Parameters

Every parameter of openmobinet, with its unit, its default value, where that value comes from and the test that reads it.

| Parameter | Unit | Default | Source | Test |
|---|---|---|---|---|
| bike_speed | km/h | 15 | openmobisim's default speed of a bike on a link without its own | tests/test_costs.py |
| walk_speed | km/h | 4.8 | openmobisim's default walking speed | tests/test_costs.py |
| routes | none | car and bike `logit`, walk `shortest`, transit `strategies` | car, bike, walk: all of a pair's trips on its shortest route (`shortest`), or spread over its routes by a logit model (`logit`; never for walkers, who always take their shortest path: asked, it is warned of and replaced). Transit: optimal strategies (`strategies`), or the logit among the pair's routes (`logit`) | tests/test_assign.py, tests/test_transit_routes.py |
| congestion | true/false | true for cars | whether car link times rise with flow; bike and walk times never do | tests/test_assign.py |
| threads | threads | 0 (one per core) | a run uses at most one thread per core, whatever is asked; results are identical at any number | tests/test_assign.py |
| method | none | `biconjugate_frank_wolfe` | how the equilibrium of cars is found: `biconjugate_frank_wolfe`, the best step towards a conjugate point ([Mitradjieva and Lindberg 2013](#mitradjieva-lindberg-2013)), which reaches a gap of 0.0001 on both built-in cases where `frank_wolfe`, Frank and Wolfe's best step on the line, does not on one of them in 500 iterations; or `msa`, successive averages, which is always used when classes count as different numbers of cars. Under logit routes (SUE) the best steps are on Fisk's objective ([Fisk 1980](#fisk-1980)), and `msa` moves the route flows by `step_exponent`; on the built-in cases, route-based at the default gap, the biconjugate method takes 21 and 3 iterations where `msa` takes 145 and 20 | tests/test_equilibrium.py |
| objective | none | `user` | the user equilibrium, or `system`: the system optimum | tests/test_equilibrium.py |
| bpr_alpha | none | 0.15 | [Bureau of Public Roads (1964)](#bpr-1964); a link's own `bpr_alpha` wins | tests/test_equilibrium.py |
| bpr_beta | none | 4 | [Bureau of Public Roads (1964)](#bpr-1964); a link's own `bpr_beta` wins | tests/test_equilibrium.py |
| max_iterations | iterations | 2 000 | the most iterations of an equilibrium | tests/test_equilibrium.py |
| max_seconds | s | 3 600 | the most seconds of an equilibrium. Its loop stops at the first of three: the gap reached, `max_iterations`, `max_seconds`; the record says which (`stopped_by`). A run stopped by its time depends on the machine | tests/test_equilibrium.py |
| gap | none | 0.0001 | the relative gap at which an equilibrium stops; under logit routes the residual of the route flows | tests/test_equilibrium.py |
| nest_scale | cost | 0.5 | the inverse of the route logit's scale mu (often written theta): mu = 1 / `nest_scale`, so 0.5 gives mu = 2 per cost unit; openmobisim's value. A smaller value makes the choice follow the costs more closely | tests/test_logit.py, tests/test_transit_routes.py |
| max_routes | routes | 6 | the size of a pair's fixed route set at free-flow cost (`route_set = "fixed"`): its cheapest loopless route, then routes that differ by `link_penalty` and `path_size_penalty` (both 0: its cheapest loopless routes; among routes of equal cost at the last place the choice is then fixed but follows no rule to rely on). For every road assignment, how many of the routes it used (a DUE's loads, an SUE's set) the choice of mode prices and the map draws per pair and class: those of lowest cost at the final times (of equal cost the one of more flow, then the one found first), or all when it used fewer; the assignment keeps every route with its flow. In `run`, walkers on their shortest path (the default) have that one route. The skims' `logsum` of a pair with demand is over these routes. Transit: its `max_routes` cheapest routes at the class's costs, none of them at one stop twice, which its logsum (the choice of mode's and the skims') is over however transit is assigned, and which `routes = "logit"` assigns | tests/test_logit.py, tests/test_transit_routes.py |
| link_penalty | none | 0.2 | how the routes of a pair's set (car, bike, walk) are made to differ: each route after the first is the cheapest loopless route at link costs raised by the routes already in the set, a link that n of them take costing `link_penalty` x n x its cost more; the routes are then costed at their own costs. 0 gives the `max_routes` cheapest routes, which on a city's streets are nearly one route (on Delft, routes 2 to 6 of a bike set lie 91 % on the cheapest, median). 0.2 is where the routes stop growing apart fast on Delft: 24 % on the cheapest for bikes and 58 % for cars, the slowest route of a set taking 18 % and 19 % longer than its first route (medians; cars at the equilibrium's times). A value below about 0.05 can make the search slower than 0 (at 0.001 on Delft the search of the route sets takes 2.1 times as long for bikes and 2.4 times for cars); 0.2 makes it faster | tests/test_route_penalty.py |
| path_size_penalty | cost | 0 | a second way to make the routes differ, in cost units: a link that n routes of the set take costs `path_size_penalty` x (its length / the first route's length) x n / (n + 1) more, which adds up to `path_size_penalty` x (1 - the route's path size) for a route as long as the first. On the two built-in cases it reaches the same spread as `link_penalty` with longer detours, because its raise does not shrink with the trip | tests/test_route_penalty.py |
| step_exponent | none | 0.75 | the route flows of a stochastic equilibrium move by 1 / (n + 1) to this power: 1 is successive averages, a smaller value takes larger steps, above 1 the steps die out before the equilibrium is reached. 0.75 is openmobisim's value; on the two built-in cases it reaches a residual of 0.0001 in 145 and 20 iterations (143 and 21 with `link_penalty` 0), where 1 needs more than 2 000 and 146. Any value above 0.5 and up to 1 converges (the steps sum to infinity, their squares do not) | tests/test_logit.py |
| route_set | none | `grown` under congestion (cars), `fixed` without it | the route sets of a stochastic user equilibrium (cars under `routes = "logit"`); a set grows only under congestion, so `grown` asked without it is warned of and each pair keeps the routes its set starts with (`search_routes`, `seed_routes`), loaded by the logit (at the defaults one route: all-or-nothing): `fixed`, each pair's `max_routes` routes made once at free-flow cost (the route-based SUE), or `grown`, sets that take each pair's `search_routes` cheapest routes at the costs of an iteration when they are new (the link-based SUE); every route found keeps its flow. On DOTNET at the defaults the grown sets hold 1.9 routes a pair and class (the largest 7), the fixed sets 6, and the mean trip takes 15.9 min against 17.7 | tests/test_sue_link_based.py |
| search_gap | none | 0.001 | under `route_set = "grown"`: new routes are looked for when the residual of the route flows on the present sets is at or under this number (or `gap`, when larger); infinity: at every iteration. With successive averages the steps are counted again from each growth. On DOTNET, by the biconjugate method, 0.001 takes 75 iterations and 0.23 s to the default gap, infinity 29 and 0.17 s | tests/test_sue_link_based.py |
| search_routes | routes | 1 | under `route_set = "grown"`: the routes each pair gains at a search, its cheapest loopless routes at the costs of the iteration (1: its cheapest route; more: `logit.route_set` at those costs, without a penalty). On DOTNET 2 gives 3.0 routes a pair and class and takes 0.39 s, against 1.9 and 0.23 s | tests/test_sue_link_based.py |
| seed_routes | routes | 0 | under `route_set = "grown"`: the sets start from each pair's `search_routes` cheapest routes at free-flow cost (0), or from the `seed_routes` routes the route-set search finds for the pair at free-flow cost, as for a fixed set of that size (`link_penalty`, `path_size_penalty`) | tests/test_sue_link_based.py |
| skim_pairs | none | `demand` | the pairs a model's `skims` hold: `demand`, those with demand of the mode and class; `demand_and_inside`, those and each zone to itself with trips of the mode and class; `all`, every pair of zones (each zone to itself among them) for every class. With `demand_and_inside` or `all`, `run` also chooses the mode of the trips inside one zone (left out with `demand`), at each mode's cost of a zone to itself (`intrazonal_share`), and assigns them to no link. A pair with demand has the logsum over the routes its assignment used; a pair without demand the logsum over the routes of the search of `route_set = "fixed"` done at the last costs. On Delft (the median of three runs on the laptop of the manual's Getting started) the run takes 1.37 s and its first reading of the skims 0.20 s with `demand`, 2.10 s and 1.23 s with `demand_and_inside`, 2.09 s and 2.69 s with `all` | tests/test_skims.py, tests/test_run.py |
| intrazonal_share | none | 0.5 | a zone to itself in the skims (which no route joins): each value (cost, time, length and the other columns) is this share of that of the zone nearest by cost, among every zone, and its logsum is its cost; in `run`, with the trips inside one zone chosen (`skim_pairs`), each mode's logsum of their zone to itself | tests/test_skims.py, tests/test_run.py |
| wait_factor | none | 0.5 | the wait at a stop is this times the combined headway of the lines waited for (optimal strategies), or times the headway of the line boarded (the logit among routes): 0.5 for vehicles at regular intervals ([Spiess and Florian 1989](#spiess-florian-1989)) | tests/test_transit.py, tests/test_transit_routes.py |
| tie_tolerance | none | 0.01 | under optimal strategies: at a stop, a line whose cost from there (its fare and ride and the expected cost from where it leads) is less than this share above the stop's least expected cost is boarded too, and the stop's boardings are shared among its lines by frequency; a line is left out when its riders would next wait at that stop again or at a stop no nearer the destination. Without it, of two lines that tie one is boarded, by the last digit of a cost: a weight written as 0.3 or computed as 0.1 x 3 loads different lines. The skims' `strategy_cost` and parts are those of the strategy the trips follow, above the least by less than this share per boarding. 1 % is far wider than rounding, so lines up to 1 % dearer are boarded as well. 0: the strategies of least expected cost alone ([Spiess and Florian 1989](#spiess-florian-1989)) | tests/test_transit_ties.py |
| mode_iterations | iterations | 50 | the most iterations of the mode loop of `run` | tests/test_run.py |
| mode_gap | none | 0.005 | the mode gap at which the mode loop of `run` stops: the sum over the rows and their modes of the difference between the trips the loop gives the mode and those the shares at its costs would, divided by the trips that have a choice of mode (those of the rows with at least two modes that have a route); it counts each trip that would change mode twice, once in the mode it leaves and once in the mode it joins, so 0.005 means that about 0.25 % of those trips would change mode. Chosen where the gap stops falling fast on the two built-in cases, after 1 to 5 iterations, the mode shares then within 0.03 percentage points of those after 100 iterations (DOTNET 0.024, Delft 0.008); a smaller gap and more iterations go further, slowly (successive averages): DOTNET's mode gap is 0.00036 after 50 iterations and 0.00018 after 100 | tests/test_run.py |
| stop_gap_max | m | 1 500 | a stop farther than this from every node of a walk link is not joined to the network: vehicles pass it, nobody boards or alights there. the value of openmobisim's limit on the walk to a stop ([El-Geneidy and others 2014](#el-geneidy-2014): 85 % of walks to commuter rail are under 1 259 m) | tests/test_transit.py |

## The coefficients of a class

A class's cost of a route is the sum over its links of coefficient times attribute (see the manual's page Classes
and costs); positive is worse. The mode's alternative-specific constant (`is_<mode>`) is part of no cost: only the
choice of mode adds it. A class that gives no coefficient at all is time-only:
1 on each time coefficient below and 0 on every other, so its cost is minutes. A class that gives some coefficients
has 0 on those it leaves out. The names and the time-only default are openmobisim's; the built-in cases give every
class the values of the last column but one, openmobisim's values for its example cases.

| Coefficient | Unit | Default (time-only class) | Built-in cases | Meaning | Test |
|---|---|---|---|---|---|
| car_drive_min | cost per min | 1 | 0.1 | a minute driving a car link | tests/test_classes.py, tests/test_assign.py |
| bike_ride_min | cost per min | 1 | 0.1 | a minute riding a bike link | tests/test_classes.py, tests/test_costs.py |
| walk_min | cost per min | 1 | 0.165 | a minute walking a walk link | tests/test_classes.py, tests/test_run.py |
| transit_in_vehicle_min | cost per min | 1 | 0.1 | a minute on board a transit vehicle | tests/test_classes.py, tests/test_transit_parts.py |
| transit_access_min | cost per min | 1 | 0.165 | a minute walking from the zone to the first stop | tests/test_classes.py, tests/test_transit.py |
| transit_egress_min | cost per min | 1 | 0.165 | a minute walking from the last stop to the zone | tests/test_classes.py, tests/test_transit.py |
| transit_first_wait_min | cost per min | 1 | 0.145 | a minute waiting at the first stop | tests/test_classes.py, tests/test_transit_parts.py |
| transit_transfer_wait_min | cost per min | 1 | 0.145 | a minute waiting at a stop of transfer | tests/test_classes.py, tests/test_transit.py |
| transit_transfer_walk_min | cost per min | 1 | 0.165 | a minute walking between two stops at a transfer | tests/test_classes.py, tests/test_transit.py |
| transit_transfers | cost per transfer | 0 | 0.5 | each boarding after the first | tests/test_classes.py, tests/test_transit_parts.py |
| money_eur | cost per euro | 0 | 0.6 | a euro paid: the toll of a car link (its column `toll_eur`) and the fare of a transit line | tests/test_classes.py, tests/test_classes_complete.py |
| car_ln_path_size | none | 0 | -1 | b in the choice of car routes, $-\mu c_r - b \ln PS_r$: 0 the plain logit, -1 the path-size logit | tests/test_classes.py, tests/test_logit.py |
| bike_ln_path_size | none | 0 | 0 | b in the choice of bike routes | tests/test_classes.py, tests/test_logit.py |
| walk_ln_path_size | none | 0 | 0 | b in the choice of walking routes (walkers take their shortest path in `run`) | tests/test_classes.py |
| transit_ln_path_size | none | 0 | 0 | b in the choice of transit routes, the path size by riding minutes | tests/test_classes.py, tests/test_transit_routes.py |
| is_car | cost | 0 | 0 | the car's alternative-specific constant (ASC), part of no cost: the choice of mode adds it to the car's logsum | tests/test_classes.py, tests/test_classes_complete.py |
| is_bike | cost | 0 | 0 | the bike's alternative-specific constant | tests/test_classes.py, tests/test_logit.py |
| is_walk | cost | 0 | 0.5 | walking's alternative-specific constant | tests/test_classes.py, tests/test_run.py |
| is_transit | cost | 0 | 0.25 | transit's alternative-specific constant | tests/test_classes.py, tests/test_run.py |
| `<mode>.<column>` | cost per unit of the column | 0 | none | any numeric link column as an attribute of the cost of `<mode>` (car, bike or walk), for example `bike.stress_m` or `car.toll_eur` (a class's own `car.toll_eur` replaces `money_eur` on tolls) | tests/test_classes.py, tests/test_costs.py |

Each class also has:

| Setting | Unit | Default | Built-in cases | Meaning | Test |
|---|---|---|---|---|---|
| car_equivalent | cars | 1 | 1 | how many cars a vehicle of the class counts as in the delay function | tests/test_classes_complete.py, tests/test_assign.py |
| barred | a link column | none | none | the name of a true/false link column: the links where it is true cost infinity for the class, by any mode, the walks of a transit journey among them | tests/test_classes.py, tests/test_costs.py |

## Centroids and connectors: `network.connect`

The settings of `network.connect`, which gives a zone without a node a centroid and connectors (see the manual's
page Zones, centroids and connectors).

| Setting | Unit | Default | Meaning | Test |
|---|---|---|---|---|
| k | connectors | 3 | the most street nodes a centroid is joined to, per mode | tests/test_connect.py |
| modes | modes | car, bike, walk | the modes the connectors serve | tests/test_connect.py |
| min_gap_m | m | 100 | a node taken after the first is at least this far from every node already taken | tests/test_connect.py |
| max_length_m | m | 250 | a node taken after the first is at most this far from the centroid | tests/test_connect.py |
| car_speed_km_h | km/h | 30 | the car speed of a connector | tests/test_connect.py |
| capacity_veh_h | vehicles per hour | 99 999 | the capacity of a connector, so high that it never congests | tests/test_connect.py |
| not_on | road classes | motorway, motorway_link, trunk, trunk_link | for cars, a node is taken only where a car link of another road class ends: a node reached only by such links is never taken | tests/test_connect.py |
