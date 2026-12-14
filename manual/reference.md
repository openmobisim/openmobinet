# Functions

Every public function, class, method, property and table of openmobinet, with its call and its docstring (the text
`help()` shows), grouped as the manual's pages; each group names the pages that explain it. A method is called on an
object of its class, written in lower case (`network.close(link_ids)` on a network made by `omn.Network` or
`omn.case(...).network`); a class's own functions on the class (`omn.Result.open(folder)`). The settings of the
models (`assign`, `assign_transit`, `run`, `skim`) are on the page [Parameters](parameters), each with its unit, its
default and its source; the columns of the input tables on [The tables](tables), those of the results on
[Reading results](results). This page is written from the docstrings by `manual/make/reference.py`.

## Cases

Explained on the page [The built-in cases](cases).

### `omn.case`

```python
omn.case(name)
```

A built-in case: `dotnet` (a synthetic city) or `delft` (the city of Delft), each with its transit lines.

Each is made from the openmobisim example case of the same name (Zenodo, doi:10.5281/zenodo.24585967), its
trip-end points grouped into at most 50 zones; its sources and licences are in `case.source` and in the file
`LICENCE.md` of its folder.

### `omn.read_case`

```python
omn.read_case(folder)
```

The case stored in `folder`: its four Parquet tables and `case.toml`, its transit lines when the folder
holds their three tables, and `zone_points.parquet` when there is one. Other files of the folder are not read.

### `omn.write_case`

```python
omn.write_case(case, folder)
```

Write `case` into `folder` (made when missing): its four tables as Parquet files and `case.toml`, and its
`zone_points` and its transit lines when it has them (of the lines, the stops joined to the network). A case
without zone points or without transit lines has no file of them: a `zone_points.parquet`, or a
`lines.parquet`, `line_stops.parquet` and `stops.parquet`, that the folder holds from before (a case written
there earlier) are removed, so that the folder reads back as this case. No other file of the folder is
touched.

### `omn.Case` (a class)

```python
omn.Case(name, network, demand, classes=None, transit=None, settings=None, source=None, zone_points=None)
```

A network with its demand and classes.

`name` is the case's name; `network` a `Network`; `demand` a `Demand` on that network; `classes` a `Classes`
(default: one time-only class, `everyone`); `transit` the transit lines (a `Transit`, or None); `settings` a dict of the
run settings the case fixes; `source` a dict with a sentence per table saying where it comes from;
`zone_points` a table (`lon_deg`, `lat_deg`, `zone_id`, `trip_ends`) of the points where the trips of the
case's source start or end, each with its zone, or None. `warnings` adds up the network's and the demand's,
and counts the demand rows of a class that `classes` does not know (warning `rows_of_unknown_class`: those rows
are left out of a run).

## Networks

Explained on the pages [The tables](tables), [Zones, centroids and connectors](zones), [Changing a network](changing-a-network), [The interactive map](map).

### `omn.Network` (a class)

```python
omn.Network(nodes, links, zones=None, *, bike_speed=15.0, walk_speed=4.8, credit=None)
```

Nodes, links and zones, with the network's parameters `bike_speed` and `walk_speed` (km/h).

Build one with `Network.from_tables`. `warnings` holds the count of each warning met while reading the tables.
`credit` is the credit its data's licence asks of every map drawn from it (for example "© OpenStreetMap
contributors"), or None: a built-in case gives its own, every changed copy of the network keeps it, and the
interactive map shows it in its footer unless its `source` is given.

#### `omn.Network.from_tables`

```python
omn.Network.from_tables(nodes, links, zones=None, **parameters)
```

A network from its nodes, links and (optionally) zones: DataFrames or paths of Parquet or CSV files.

The parameters are `bike_speed` (default 15 km/h) and `walk_speed` (default 4.8 km/h), the speeds of a link
without its own `bike_speed_km_h` or `walk_speed_km_h`; `credit` is the credit the data's licence asks of
a map (default None). Without zones, nothing can be assigned yet.

#### `omn.Network.nodes` (a property)

The nodes table (a copy), with `through` filled (true where it was missing).

#### `omn.Network.links` (a property)

The links table (a copy), with `length_m` filled by the straight line between its ends where missing.

#### `omn.Network.zones` (a property)

The zones table (a copy); `node_id` is missing for a zone that names no node.

#### `omn.Network.connectors` (a property)

The links whose `road_class` is `connector` (a copy).

#### `omn.Network.centroids` (a property)

The nodes that are a zone's node with `through = false` (a copy).

#### `omn.Network.parameters` (a property)

The network's parameters as a dict: `bike_speed` and `walk_speed` in km/h.

#### `omn.Network.close`

```python
network.close(link_ids)
```

A new network without the links `link_ids` (a closure). An id that is not a link raises a ValueError.

#### `omn.Network.update`

```python
network.update(link_ids, **columns)
```

A new network whose links `link_ids` take the given values, for example `capacity_veh_h=1800`.

A value is one for all those links, or a list with one value per link id. A new column is added, missing
on the other links.

#### `omn.Network.add_links`

```python
network.add_links(table)
```

A new network with the rows of `table` (a links table, or its path) appended to the links.

#### `omn.Network.with_column`

```python
network.with_column(name, values)
```

A new network whose links have the column `name`, added or replaced.

`values` is a list or array with one value per link in table order, or a Series whose index is `link_id`
(a link the Series does not name gets a missing value).

#### `omn.Network.replace`

```python
network.replace(nodes=None, links=None, zones=None)
```

A new network with the tables given replaced, the others kept.

#### `omn.Network.summary`

```python
network.summary()
```

A table of counts: per mode the links, their length (km) and the connectors apart, for car the range of
capacity (veh/h); then the nodes, centroids and zones (all, drawn as areas, on a network node).

#### `omn.Network.map`

```python
network.map(path, color=None, width=None, mode=None, transit=None, title=None, source=None)
```

Write an interactive map of the network: one self-contained HTML page at `path` (opened from disk in a
browser; it loads nothing). Prints the page's address as a clickable link and returns its path.

The links are drawn by their road class; with `color` or `width` (a link column's name) each link of `mode`
(`car`, `bike`, `walk`; default all) is a ribbon coloured and as wide as its value, and the page lets any
column be chosen. Zones are outlines, centroids stars with their connectors (which can be hidden), zones on
network nodes squares; with `transit`, its lines (width: vehicles per hour). Pointing at a link or a zone
shows its row. `title` defaults to the file's name; `source` is the footer's credit, by default the
network's `credit` ("" for none).

#### `omn.Network.check`

```python
network.check(max_connector_m=500.0)
```

A table of the network's problems, one row each: `kind`, `id` (a zone, node or link), `mode`, `what`.

Kinds: a zone without a node; a zone whose node no link of a mode reaches; a zone that cannot reach some
other zones by a mode (one row per zone and mode, with the count; no route passes through a node with
`through = false` unless it starts or ends there); a dead end (a node of a mode with no link of the mode
leaving or arriving); a link with a missing value; a connector longer than `max_connector_m` metres; a
centroid on a node (a connector of length 0 leaving a centroid: the centroid stands on the node it joins,
one row per such connector).
An empty table: no problem found. It never raises.

#### `omn.Network.connect`

```python
network.connect(k=3, modes=('car', 'bike', 'walk'), min_gap_m=100, max_length_m=250, car_speed_km_h=30, capacity_veh_h=99999, not_on=('motorway', 'motorway_link', 'trunk', 'trunk_link'))
```

A new network in which every zone that names no node has a centroid and connectors; other zones are
left alone.

The centroid is a node `centroid_<zone_id>` at the zone's point, with `through = false`. Per mode, the
candidates are the ends of the mode's links (for car, not of a link whose `road_class` is in `not_on`),
never a centroid. The nearest candidate is taken (ties to the node earlier in the nodes table), even when
it is farther than `max_length_m` (warning `long_connectors`); then, going outwards, each candidate at
least `min_gap_m` from every node already taken and at most `max_length_m` from the centroid, until `k`
are taken. A node taken for several modes makes one connector serving those modes: two links,
`connector_<zone_id>_<n>_out` from the centroid and `connector_<zone_id>_<n>_in` to it, n = 1, 2, ... by
length, with `length_m` the distance, `lanes` 1, `road_class` `connector`, and for cars `car_speed_km_h`
and `capacity_veh_h` as given. A zone without a point is left without a node.

## Demand

Explained on the pages [The tables](tables), [Changing a network](changing-a-network).

### `omn.Demand` (a class)

```python
omn.Demand(table, network)
```

The demand table of a network: one row per origin, destination, class and set of modes.

Build one with `Demand.from_table`. `warnings` holds the count of each warning met while reading the table.

#### `omn.Demand.from_table`

```python
omn.Demand.from_table(table, network)
```

The demand of `table` (a DataFrame or the path of a Parquet or CSV file) on the zones of `network`.

A row from or to a zone the network does not have is left out (warning `rows_of_unknown_zone`); so is a
row whose trips per hour are negative, missing or not finite (warning `rows_with_invalid_trips`), while a row
of zero trips is kept; a row from a zone to itself is kept, never assigned, and counted (warning
`rows_inside_one_zone`; `run` chooses its mode only with `intrazonal_trips = "chosen"`).

#### `omn.Demand.table` (a property)

The demand table (a copy).

#### `omn.Demand.summary`

```python
demand.summary()
```

A table with one row per class and set of modes, then one for all rows: the rows, the trips per hour,
the zones with trips (as origin or destination), and the trips per hour inside one zone.

#### `omn.Demand.matrix`

```python
demand.matrix(*, class_id=None)
```

The trips per hour as a zones-by-zones table (origins as rows, destinations as columns), of all classes
or of one, every zone of the network in its table order.

#### `omn.Demand.scale`

```python
demand.scale(factor)
```

A new demand with every row's trips per hour multiplied by `factor`. Its rows are the original's, already
read: with a factor of zero or more it keeps the counts of the original's warnings and does not show them
again. Any other factor gives rows that are not trips per hour, so the table is read again, as `from_table`
reads one (warning `rows_with_invalid_trips`).

#### `omn.Demand.replace`

```python
demand.replace(table)
```

A new demand on the same network from another table (read as `from_table` reads a table).

#### `omn.Demand.unknown_classes`

```python
demand.unknown_classes(class_ids)
```

The class of each row whose `class_id` is not in `class_ids`, one entry per row (empty: none).

## Classes of travellers

Explained on the page [Classes and costs](classes-and-costs).

### `omn.Classes` (a class)

```python
omn.Classes(classes=None)
```

The classes of travellers, each with its coefficients, its car equivalent and its barred links.

`Classes()` is one class, `everyone`, time-only. `Classes({"<class_id>": {...}, ...})` takes per class
`coefficients` (a dict of the names of `COEFFICIENTS` or `<mode>.<link column>`; a name not given is 0; none
given at all: time-only), `car_equivalent` (default 1: a vehicle of the class counts as this many cars) and
`barred` (the name of a true/false link column: the links the class may not use).

#### `omn.Classes.from_toml`

```python
omn.Classes.from_toml(path)
```

The classes of the `[classes]` table of a TOML file, laid out as in a case's `case.toml`.

#### `omn.Classes.ids` (a property)

The class identifiers, in the order given.

#### `omn.Classes.table`

```python
classes.table()
```

The classes as a table: one row per class, its car equivalent, its barred column, every coefficient.

#### `omn.Classes.to_dict`

```python
classes.to_dict()
```

The classes as the dict `Classes(...)` takes; `barred` is left out where it is none.

## Transit

Explained on the pages [Transit](transit), [The tables](tables).

### `omn.Transit` (a class)

```python
omn.Transit(lines, line_stops, stops, network, stop_gap_max=1500.0)
```

The transit lines of a network, by frequency. Build one with `Transit.from_tables`. Its three tables:

- `stops`: `stop_id`, the stop's place in the network's own coordinates (`x_m`, `y_m` or `lon_deg`, `lat_deg`).
- `lines`: `line_id` (one direction of one sequence of stops), `headway_min` (the minutes between two
  vehicles), and optionally `fare_eur` (paid at each boarding of the line).
- `line_stops`: `line_id`, `sequence` (whole numbers, the calls in rising order), `stop_id`, and
  `time_to_next_min` (the riding minutes to the next call, the dwell there included; none on the last call).

Each stop is joined to the nearest node of a walk link that routes may pass through; the gap between them is
walked. A stop farther than `stop_gap_max` metres from every such node is not joined: the lines' vehicles
still pass it, in the time the table gives, and nobody boards or alights there. `warnings` counts the stops
not joined (`stops_far_from_network`, and `stops_without_walk_node` where the network has no walk link or the
stop no place); `stops` holds the others.

A line may be back at a stop at a later call. A model by frequency takes the vehicles of every call as coming
on their own, and here they are the same vehicles; so who boards at the earlier call rides at most until the
vehicle is back at that stop (riding on is what boarding at the later call stands for). The wait for one
vehicle is then counted once, in minutes. The cost is still not exact in three cases: where waiting is priced
above riding (too high, by at most the difference times the minutes round the loop); where a transfer costs
less than its wait is worth, or two stops both come again (too low: the vehicle can be left and boarded
again). Such lines are counted in `warnings` (`lines_back_at_a_stop`).

The lines can be assigned on the network they were made for or on a changed copy of it (other times, closed
links) that still has the nodes the stops are joined to.

#### `omn.Transit.from_tables`

```python
omn.Transit.from_tables(lines, line_stops, stops, network, stop_gap_max=1500.0)
```

The transit lines of `network` from the three tables: DataFrames or paths of Parquet or CSV files.

#### `omn.Transit.stops` (a property)

The stops (a copy), each with its `node_id` and the `gap_m` walked between the two.

#### `omn.Transit.lines` (a property)

The lines (a copy).

#### `omn.Transit.line_stops` (a property)

Each line's stops in order (a copy).

### `omn.assign_transit`

```python
omn.assign_transit(network, transit, demand, classes=None, **settings)
```

Assign the demand rows naming `transit` to the lines: by optimal strategies (`routes = "strategies"`, the
default) or by the logit among each pair's cheapest routes (`routes = "logit"`).

Returns a `Result` with the tables `lines` (per line and stop: `boardings`, `alightings` and the `flow` of
riders per hour on to the next stop), `skims` (per pair with demand and class, also each zone to itself with
trips with `skim_pairs = "demand_and_inside"`, or every pair with `skim_pairs = "all"`, made when first read,
whichever way transit is assigned: the `cost` of the pair's cheapest transit route, the parts of a journey along
it (`transit_routes.ROUTE_PARTS`) and its `time_min`, the minutes walked, waited and ridden; the `logsum` over its
`max_routes` cheapest of its `route_set_size` cheapest transit routes; and the optimal strategy's expected cost
`strategy_cost`, its expected parts split as its cost is (`strategy_access_walk_min`, `strategy_first_wait_min`, `strategy_in_vehicle_min`,
`strategy_transfer_walk_min`, `strategy_transfer_wait_min`, `strategy_transfers`, `strategy_egress_walk_min`,
`strategy_fare_eur`) and its minutes ridden, waited and walked, `strategy_time_min`; all without the ASC),
`routes` (under the logit: each route of each pair's route set, its rides, minutes ridden and in all, cost, path
size, probability and flow),
`iterations` (one row) and the record. A pair that no journey with at least one ride joins has an infinite cost
and no parts, is not assigned, and is counted (`rows_without_route`).

## Assignment and the choice of mode

Explained on the pages [Assignments](assignments), [The choice of mode](mode-choice).

### `omn.assign`

```python
omn.assign(network, demand, classes=None, mode='car', **settings)
```

Assign the demand of one mode: every demand row naming `mode` travels by it.

Settings (see `settings_of`): `routes`, `congestion`, `method`, `objective`, `bpr_alpha`, `bpr_beta`,
`max_iterations`, `max_seconds`, `gap`, `nest_scale`, `route_set_size`, `max_routes`, `route_cost_tolerance`,
`link_penalty`, `path_size_penalty`, `step_exponent`, `route_set`, `search_gap`, `search_routes`, `seed_routes`,
`cap_routes`, `at_cap`, `join_rule`, `skim_pairs`, `intrazonal_factor`, `threads`, and those that make a route
set by other generators and filters (`route_generators`, `route_candidates`, `route_labels`, `route_draws`,
`draw_spread`, `draw_congestion`, `draw_congestion_column`, `route_seed`, `route_eliminations`,
`max_detour_cost`, `max_detour_length`, `max_overlap`, `parallel_routes`, `route_selection`). With shortest
routes and without congestion this is the all-or-nothing assignment
at free-flow times; with congestion (cars) the deterministic user equilibrium (DUE), or the system optimum.
With logit routes the trips of a pair spread over its route set: one loading without congestion, the
stochastic user equilibrium (SUE) with it, route-based or link-based (`route_set`; the record of a
link-based SUE says, under `route_sets`, how its sets grew). Returns a `Result` with the tables
`links` (per link: flow and time), `link_classes` (per link and class: flow and cost), `skims` (per pair with
demand and class, also each zone to itself with trips with `skim_pairs = "demand_and_inside"`, or every pair with
`skim_pairs = "all"`, made when first read: the cost, time and length of its
cheapest route at the final times, and under logit routes its `logsum` over the routes the assignment used (its
`max_routes` of lowest cost), or for a pair without demand over those of the routes of the search of `route_set =
"fixed"` at the final costs, after a route-based SUE at free-flow cost; on shortest routes no logsum: a traveller
takes the cheapest route), `routes` (under logit routes: every route with
its probability and flow), `iterations` (per iteration: the relative gap, or under logit routes the residual
of the route flows; the step; the objective), and the record.

A system optimum is not meant for skims: its `skims` give, for consistency, each pair's cheapest route among those
it used, at the real times. Its travellers' mean time is in the record.

### `omn.run`

```python
omn.run(network, demand, classes=None, transit=None, **settings)
```

The choice of mode and the assignment of every mode (see the module's description).

Each demand row's trips are shared among the modes it names by the nested logit of their costs; each mode is
assigned its share by its own method (`routes` per mode: by default cars at the link-based SUE, bikes by the
logit on a route set made once, walkers on their shortest path (all-or-nothing), transit by optimal
strategies); the loop on the shares steps by `mode_step` (a constant step, 0.5 by default, or successive
averages, `"msa"`) until the mode gap is `mode_gap` or `mode_iterations` have passed (or `mode_seconds`). Settings: those of
`omn.assign` and of `omn.assign_transit` (`routes` a dict per mode), and `mode_iterations`, `mode_gap`,
`mode_seconds`, `mode_step` and `intrazonal_trips` (`"left_out"` or `"chosen"`: whether the trips inside one
zone enter the choice of mode).

Returns a `Result` with the tables of every mode (`links`, `link_classes`, `skims`, `routes`, `lines`), `modes`
(per demand row and mode: its least cost, its logsum where its routes are chosen by a logit, its ASC, its share
and its trips per hour) and `iterations` (the rows of the mode
loop, `loop = "modes"`, with the car's relative gap of each, `car_gap`; then those of the last car
assignment). Its record holds the car's relative gap (`found.car_gap`) and the mode gap (`found.mode_gap`).

## Routes and skims

Explained on the pages [Route sets](route-sets), [Skims](skims), [Reading results](results).

### `omn.skim`

```python
omn.skim(network, classes=None, mode='car', link_times=None, transit=None, threads=0, **settings)
```

The skims of `mode` for every pair of zones (a zone to itself among them) and class (`skims_of`): `cost`,
the cost of the pair's least-cost path (the cheapest route of its set; the ASC is no cost), `logsum` over the
pair's routes, and `time_min`, `length_m` and the class's other cost attributes summed along that path.

The times are the free-flow times, or `link_times` (a Series of minutes by `link_id`, such as a run's congested
car times) where given. A pair's routes are those of the search of `route_set = "fixed"` at those times: its
`route_set_size` routes, which differ by `link_penalty` and `path_size_penalty`, of which the `max_routes` of
lowest cost (`loads.picked`, at `route_cost_tolerance`), at `nest_scale` and the class's `<mode>_ln_path_size`
(walking: its shortest path alone, and no logsum: a walker takes the cheapest route). A zone to itself: each value is `intrazonal_factor` times that of the zone
nearest by cost. A pair without a route has an infinite cost and missing sums. Zones without a node are left out,
and classes whose cost cannot be made (`costed_classes`). `threads`: 0 for one per core. The settings are those
of `omn.assign` that these read (`ROAD_SETTINGS`; walking, `WALK_SETTINGS`: its one route sets no route set and
no logit), at its defaults; any other setting of an assignment is warned of once and ignored
(`settings_ignored`): the skims of every pair come from no assignment.

Transit (`mode="transit"`, with its lines `transit`): `cost` and the parts of a journey along the pair's cheapest
transit route, `logsum` over the `max_routes` cheapest of its `route_set_size` cheapest transit routes, and the
optimal strategy's expected cost and parts (`transit.transit_skims`); the settings are those of
`omn.assign_transit` that these read (`TRANSIT_SETTINGS`), the others warned of and ignored.

### `omn.routes`

```python
omn.routes(network, origin, destination, mode='car', route_set_size=6, classes=None, class_id=None, nest_scale=0.5, threads=0, link_penalty=None, path_size_penalty=None, **recipe)
```

The route set of `route_set_size` routes from zone `origin` to zone `destination` by `mode` at free-flow times (the cheapest
loopless route, then routes that differ by the penalties; see `route_set`), as a routes table: per route its
`links`, `length_m`, `time_min`, `cost`, `path_size` and the `probability` the logit model gives it within this set
(`nest_scale` the inverse of its scale). The costs are those of `class_id` in `classes` (default: the first class;
without classes, time-only). No row when there is no route, or from a zone to itself.

The routes come cheapest first, routes of equal cost in the order of their links in the links table. Without
a penalty, when several routes of equal cost compete for the last place, which of them is taken is fixed (the same on every
run) but follows no rule a user can rely on; the routes for `route_set_size` are always among the routes for
`route_set_size + 1`.
`link_penalty` and `path_size_penalty` (default: those of an assignment, 0.2 and 0) make the routes after the
first differ (see `route_set`); with both 0 the routes are the `route_set_size` cheapest. `recipe` takes the
settings that make the set by other generators and filters (`route_generators`, `max_overlap` and the others of
the manual's page Route sets), as an assignment takes them.

### `omn.route_stats`

```python
omn.route_stats(routes, network=None, overlap=0.8, tiny=0.01, detours=(1.1, 1.25, 1.5))
```

What a routes table holds, per mode and class: one row each, to judge a route set or to compare two.

`routes` is the `routes` table of a result, or what `omn.routes` gives. A pair is an origin and a destination of
one class and mode; its cheapest route is its route of least `cost` (the first of equal ones). The columns:

- `pairs`, `routes`: how many pairs and routes; `routes_mean`, `routes_median`, `routes_max`: routes per pair.
- `cost_detour_mean`, `cost_detour_max`: a route's cost over that of its pair's cheapest route, over all routes
  (the cheapest counts as 1); `cost_over_110`, `cost_over_125`, `cost_over_150`: the share of the routes above
  1.1, 1.25 and 1.5 times (one column per value of `detours`, named by its hundredths). `length_detour_mean`,
  `length_detour_max`, `length_over_110`, ...: the same for a route's length over the length of the pair's
  cheapest route (below 1 for a shorter route). A pair whose cheapest route costs nothing or has no length is
  left out of these.
- `path_size_mean`: the mean path size of the routes (1: a route shares no link with another of its pair).
- `routes_overlapping`: the routes with more than `overlap` (0.8) of their length on links that one other route
  of the pair takes too, for example a route that leaves another for one block.
- `routes_parallel`: the routes that pass the same nodes as another route of the pair (they differ only by
  parallel links).
- `trips_off_cheapest`: the share of the trips that are not on their pair's cheapest route.
- `routes_tiny`: the routes with less than `tiny` (0.01) of their pair's trips.

The trips are the routes' `flow`; a pair none of whose routes has a flow (the rows of `omn.routes`) counts as one
trip, spread by `probability`. `routes_overlapping` and `routes_parallel` need the links' lengths and nodes: they
are missing without `network`, and for a mode and class with a route whose `links` are missing or are not links
of the network (transit routes).

### `omn.shortest_route`

```python
omn.shortest_route(network, origin, destination, mode='car', classes=None, class_id=None, link_times=None)
```

The shortest (cheapest) route from zone `origin` to zone `destination` by `mode`, as a routes table of one row
(no row when there is no route, or from a zone to itself): its `links` (ids joined by `;`), `length_m`, `time_min` and `cost`.

The cost is that of `class_id` in `classes` (default: the first class; without classes, time-only): the sum
over the route's links (the ASC is no cost).

## Results

Explained on the pages [Reading results](results), [The interactive map](map).

### `omn.Result` (a class)

```python
omn.Result(record, **tables)
```

The tables of a run (`links`, `link_classes`, `iterations`, `routes`, `skims`, `modes`, `lines`; None for
a table the model does not make) and its `record`: the version, the settings the run used, the classes, the
counts of the network and the demand, every warning with its count, then what the run found and its run time.

Kept in memory only, so that a result opened from a folder has none of them: `network` and `transit`, what
the model ran on, and `loads`, per mode what its routes are found again from (`openmobinet.loads`): for a
mode assigned to shortest routes (all-or-nothing, DUE, system optimum) the loads its flows are made of
(`routes_between`), for a mode assigned by the logit its route sets, and after `omn.run` with transit lines the
transit routes of the choice of mode.

#### `omn.Result.summary`

```python
result.summary()
```

A table of what the run found (`quantity`, `mode`, `value`, `unit`), read from its record: per mode the
trips assigned, the mode's share, the hours and kilometres travelled on links other than connectors and the
mean time of a trip; the gap of cars (the relative gap; under logit routes the residual of the route flows);
the mode gap; the iterations and what stopped them, the trips inside one zone, the trips without a route and the run time.

#### `omn.Result.routes_between`

```python
result.routes_between(origin, destination, class_id=None, mode='car')
```

The routes the trips of a mode assigned to shortest routes take from zone `origin` to zone
`destination`, per class with trips (or of the class `class_id` alone), the default mode car.

At a user equilibrium (or a system optimum) the flows are a weighted sum of the all-or-nothing loads of
the iterations; each load sends the pair's trips on its shortest route at the costs of that load. The
pair's route is found again for each load (one shortest-route tree from the origin), and the distinct routes
are returned with the summed weights of the loads that took them. Without congestion there is one load,
at the final costs. Columns: `origin`, `destination`, `class_id`, `mode`, `route` (0 the route of most
weight), `links` (ids joined by `;`), `length_m`, `time_min` and `cost` (the class's cost at the final
times, without the ASC, as `omn.shortest_route` and the skims give it), `weight` (a pair's
weights add up to 1) and `flow` (the pair's trips times the weight; they add up to the pair's trips). A pair
without trips of the mode has no rows.

The loads are kept in memory only: a result opened from a folder has none. A mode assigned by the logit
has its routes in the `routes` table.

#### `omn.Result.map`

```python
result.map(path, network=None, transit=None, mode=None, color=None, width=None, title=None, source=None, max_pairs=2000)
```

Write an interactive map of the result: one self-contained HTML page at `path`. Prints the page's
address as a clickable link and returns its path. It is drawn on the network and the transit lines the
model ran on; a result opened from a folder keeps neither, so `network` (and `transit`) are given then.

On the page a mode is chosen (default the first of car, bike, walk in the `links` table) and its links are
ribbons by flow, volume over capacity, time or any link column (default: cars by volume over capacity,
width by flow); `mode`, `color` and `width` set what it opens on. With transit lines, they are drawn
with their riders per hour (the `lines` table). Zones, centroids and connectors can be hidden; pointing at
a link or a zone shows its row and the pairs whose routes use it. The `max_pairs` busiest pairs of zones
are held with their trips per mode and every mode's routes drawn on the map: of the routes a road mode's
assignment used (a DUE's found again from the result's `loads`, as `routes_between` finds them; a logit's
route set), the pair's `max_routes` of lowest cost at the final times, each with its trips, the pair's card
saying when the assignment used more; and transit's: under the logit its routes, under optimal strategies
the cheapest routes whose logsum is transit's in the choice of mode (`omn.assign_transit` by optimal
strategies draws none), each ride along its line's stops. The pairs and their trips are a run's (its `modes`
table) or an assignment's (the demand rows `omn.assign` or `omn.assign_transit` assigned, each mode's logsum
and time from its skims). A result opened from a folder keeps no loads (a logit's routes are in its `routes`
table): the page says so; that of an assignment holds no pairs. The footer shows the network's `credit`
unless `source` is given.

#### `omn.Result.save`

```python
result.save(folder)
```

Write each table as `<name>.parquet` and the record as `run_record.toml` into `folder` (made when
missing). A table the result does not hold has no file: a `<name>.parquet` of such a table that the folder
holds from before (a result saved there earlier) is removed, so that the folder opens as this result. No
other file of the folder is touched.

#### `omn.Result.open`

```python
omn.Result.open(folder)
```

The result saved in `folder`.

#### `omn.Result.links` (a table)

The table `links` of a result; its columns are on the page [Reading results](results).

#### `omn.Result.link_classes` (a table)

The table `link_classes` of a result; its columns are on the page [Reading results](results).

#### `omn.Result.iterations` (a table)

The table `iterations` of a result; its columns are on the page [Reading results](results).

#### `omn.Result.routes` (a table)

The table `routes` of a result; its columns are on the page [Reading results](results).

#### `omn.Result.skims` (a table)

The table `skims` of a result; its columns are on the page [Reading results](results).

#### `omn.Result.modes` (a table)

The table `modes` of a result; its columns are on the page [Reading results](results).

#### `omn.Result.lines` (a table)

The table `lines` of a result; its columns are on the page [Reading results](results).

## Warnings

Explained on the page [The tables](tables).

### `omn.TableWarning` (a class)

```python
omn.TableWarning
```

A problem in an input table that does not stop the work: it is counted, shown once, and the work goes on.

## Converters

Explained on the page [The built-in cases](cases).

### `omn.convert.from_tntp`

```python
omn.convert.from_tntp(net, trips, node=None, flow=None, time_unit='min', length_unit='mi')
```

A case from TNTP files: the network file `net`, the trips file `trips`, and optionally the node file `node`
(positions in longitude and latitude; positions that cannot be degrees are taken as plane coordinates as they
stand) and the flow file `flow` (best-known flows).

Nodes are 1 to the file's number of nodes; a node below the first through node gets `through = false`. Without
a node file the nodes are placed on a circle (in metres; for drawing only). Each link gets `car_time_min` (the
file's free-flow time, in `time_unit`: min, h or s), `capacity_veh_h`, `bpr_alpha` (b), `bpr_beta` (power),
`length_m` (the file's length in `length_unit`: mi, km, m or ft), and `toll` and `link_type` as read (the toll
in the file's own unit, kept as the column `toll`: no cost reads it unless a class gives a coefficient on it,
`car.toll`); with a flow file, `reference_flow` (vehicles per hour). Each TNTP zone is a zone whose node is the node of the same
number. The demand is class `everyone`, mode `car`, in trips per hour.

### `omn.convert.from_gmns`

```python
omn.convert.from_gmns(folder)
```

A case from a GMNS Plus folder holding `node.csv`, `link.csv` and `demand.csv`.

Nodes: `node_id`, `x_coord` and `y_coord` (longitude and latitude; positions that cannot be degrees are taken
as plane coordinates as they stand). A node whose `zone_id` is not empty is that
zone's node. Links: `link_id`, `from_node_id`, `to_node_id`, `length` (m), `lanes`, `capacity` (veh/h),
`free_speed` (km/h), `vdf_alpha`, `vdf_beta`, `vdf_fftt` (min, the car's free-flow time), `vdf_toll` (as
`toll`, which no cost reads unless a class gives a coefficient on it, `car.toll`), `geometry` (a WKT LINESTRING;
its inner points become `shape`) and `link_type`. Demand: `o_zone_id`,
`d_zone_id`, `volume` (trips per hour). Every other column is carried.

## Figures

Explained on the page [Figures](figures).

### `omn.plot.theme`

```python
omn.plot.theme()
```

Give every matplotlib figure drawn after this call the look of openmobinet's own (openmobisim's light theme,
"paper"): its surface behind the figure and the axes, its ink for text, softer labels, muted ticks, the
network's grey for the axis lines and the grid, the top and right axis lines hidden, no frame round a legend,
and the colours of `CATEGORIES` in turn for lines and bars. For figures drawn with matplotlib beside those of
`omn.plot`; `matplotlib.rcdefaults()` undoes it.

### `omn.plot.network`

```python
omn.plot.network(network, color=None, width=None, mode=None, values=None, zones=False, connectors=True, ax=None, cmap=None, max_width=0.012, label=None, path=None)
```

Draw a network's links, each beside its own centre line so that the two directions lie side by side.

`color` and `width` are each a link column's name or a Series whose index is `link_id` (for example a result's
flows); a name is looked up first in `values`, a table with `link_id` such as a result's `links`. With
`width` each link is a band whose width is its value, the widest `max_width` of the map's size. `mode` keeps
the links of one mode. Connectors are thin dashed lines of their own colour (`connectors=False`: left out).
With `zones`, each zone's outline is drawn as an area, a centroid as a star and a zone on a network node as a
square. Numbers are coloured by `cmap`: by default `openmobinet_delay` for `volume_capacity` and
`openmobinet_volume` for any other column; links without a value, and all links without `color`, are grey.

### `omn.plot.zones`

```python
omn.plot.zones(network, values, ax=None, cmap='openmobinet_volume', label=None, center=None, path=None)
```

Fill each zone's outline by a value; a zone without an outline is a coloured square at its point.

`values` is a Series whose index is `zone_id`, or the name of a column of the zones table. `cmap` is a colour
map or its name; `openmobinet_delay` draws openmobisim's ramp for ratios. For a change between two situations,
give `center=0` with `cmap="openmobinet_change"`: losses red, gains blue, no change pale, the scale as far below
zero as above.

### `omn.plot.desire_lines`

```python
omn.plot.desire_lines(demand, network, ax=None, max_width=8.0, color='#057da9', path=None)
```

One straight line per pair of zones with trips, both directions added, its width in proportion to the
trips per hour (the widest `max_width` points); trips inside one zone are not drawn.

### `omn.plot.routes`

```python
omn.plot.routes(network, routes, ax=None, path=None)
```

Draw the routes of a routes table (its `links` column: link ids joined by `;`) over the network in grey,
one colour per route (openmobisim's colours of kinds, in order).

### `omn.plot.convergence`

```python
omn.plot.convergence(result, ax=None, path=None)
```

The gap of a run against its iterations, on a logarithmic axis, one line per loop of the `iterations` table
(a mode's in its colour; `modes`, the mode loop of `omn.run`).

### `omn.plot.volume_capacity`

```python
omn.plot.volume_capacity(result, ax=None, bins=20, path=None)
```

How many car links carry each ratio of volume over capacity, connectors left out; a line marks 1. (For
the map of the same ratio: `plot.network(network, color="volume_capacity", values=result.links)`.)

### `omn.plot.flows`

```python
omn.plot.flows(result, network, mode='car', color=None, width=None, ax=None, cmap=None, max_width=0.012, path=None)
```

One mode's links of a run as bands, each direction beside its street's centre line, coloured by `color`: a
column of the result's links table, `volume_capacity` by default for cars with a capacity and `flow` otherwise,
or of the network's links table. Each band is as wide as `width` (a column of either table; the widest
`max_width` of the map's size): by default its capacity (`capacity_veh_h`) for cars with a capacity, at least 0.3
of the widest so that every street shows, otherwise the same for every link; `width="flow"` draws each
band as wide as its flow. The mode's other links are grey lines beneath; connectors thin dashed lines.

### `omn.plot.transit_lines`

```python
omn.plot.transit_lines(transit, result=None, network=None, width='kind', color='kind', ax=None, cmap=None, max_width=0.012, path=None)
```

The transit lines from stop to stop, as bands: the two directions between two stops side by side, one on
each side of the straight line through the stops (a small gap and a thin outline between them). With
`width="kind"` (the default) each band is as wide as its kind of service (`KIND_WIDTHS`: rail and metro the
widest, then tram, then bus); with `width="riders"` as its riders per hour after a run (the `lines` table), or
its vehicles per hour before one (60 over the headway, added over the lines); the widest `max_width` of the
map's size. With `color="kind"` (the default) each kind of service takes its colour (openmobisim's colours of
kinds); with `color="riders"` each band is coloured by its riders per hour after a run (or vehicles per hour
before one) on `cmap` (`openmobinet_volume` by default). Several kinds between the same two stops are drawn
widest first. Stops are rings (sized by boardings after a run); the network, when given, grey beneath.

### `omn.plot.od_matrix`

```python
omn.plot.od_matrix(table, value=None, mode=None, class_id=None, zones=None, ax=None, cmap='openmobinet_volume', path=None)
```

An origin-destination matrix as a coloured grid, origins as rows and destinations as columns: the trips per
hour of a `Demand` (with `mode`, of its rows that name the mode), or `value` of a table with `origin` and
`destination`, such as a run's `skims` (by default `time_min`) or `modes` (by default `trips_per_h`), of its
rows of `mode` and `class_id` when given. Trips are added over a pair's rows, any other value is their mean
(the classes of a skim); a pair without a value is left blank. `zones` gives the order (default: the
network's for a Demand, else sorted).

### `omn.plot.mode_shares`

```python
omn.plot.mode_shares(result, by=None, ax=None, path=None)
```

The share of the trips per hour taken by each mode, from a run's `modes` table: one bar of all trips, or one
bar per value of `by` (a column of the modes table, such as `class_id` or `origin`), split by mode in the mode's
colour, each part labelled with its percentage and each bar with its trips per hour.

### `omn.plot.choice_tree`

```python
omn.plot.choice_tree(result, origin, destination, class_id=None, shown_routes=6, ax=None, path=None)
```

The choice of one pair of zones as a tree: its trips per hour, split by mode (each mode's share of the trips
and its logsum, or its least cost for a mode by shortest routes, which has no logsum, and its ASC when it is not 0
and the same for every class, "ASC differs by class" when the classes
added have different ones, from the `modes` table), then, for the modes with routes in the
`routes` table, by route (each route's probability within its mode and its time; the `shown_routes` likeliest,
the others together). A mode without routes there shows its time from the `skims` (for transit by optimal
strategies, the strategy's expected minutes ridden, waited and walked). The classes are added (the logsum and the
time trip-weighted means) unless `class_id` names one. A branch is as thick as its trips.

### `omn.plot.run_convergence`

```python
omn.plot.run_convergence(result, axes=None, path=None)
```

The convergence of `omn.run`, two panels side by side: the mode loop (the mode gap at each mode iteration,
and the car's relative gap at its end) and the car's relative gap over the iterations of its last assignment;
each stopping gap of the record as a dashed line. Returns the two axes.

### `omn.plot.lorenz`

```python
omn.plot.lorenz(values, weights=None, ax=None, label=None, path=None)
```

The Lorenz curve of `values` over zones (`omn.accessibility.lorenz`: the zones sorted from the least value,
the cumulative share of zones, or of their `weights`, against the cumulative share of the value), with the line
of equality and the curve's Gini coefficient in the legend. Several calls on one `ax` draw several curves, each
in the next colour, for example one per mode (a curve whose `label` is a mode takes its mode's colour).

## Accessibility (an add-on)

Explained on the page [Accessibility](accessibility).

### `omn.accessibility.contour`

```python
omn.accessibility.contour(skims, opportunities, threshold, column='time_min')
```

The opportunities each zone reaches within `threshold` (in the unit of `column`: minutes by default):
A_i = sum_j D_j 1(c_ij <= T). A pair exactly at the threshold counts.

`opportunities` is a Series (or a dict) of each zone's opportunities, indexed by `zone_id`; a zone it does not
give has none. There is no default threshold: its value depends on the mode, the purpose and the place.

### `omn.accessibility.gravity`

```python
omn.accessibility.gravity(skims, opportunities, decay, column='time_min')
```

The opportunities each zone reaches, each weighed by how far it is: A_i = sum_j D_j exp(-beta c_ij), beta the
`decay` per unit of `column` (per minute by default). At no decay it counts every opportunity reached.
There is no default decay: its value depends on the mode, the purpose and the place.

### `omn.accessibility.logsum`

```python
omn.accessibility.logsum(skims, opportunities, decay, column='logsum')
```

The expected benefit of a destination choice among the zones: A_i = (1 / beta) ln sum_j D_j exp(-beta c_ij),
beta the `decay` per unit of `column` (by default each pair's logsum over its routes, in the class's cost units:
divide by the class's time coefficient for minutes, by its `cost_per_eur` for euros). Larger is better. A zone that
reaches no opportunity has minus infinity.

It is a nested logit whose nest parameter is beta times the route choice's `nest_scale` when `column` is the
route logsum; that is consistent with random utility only when the product is at most 1.

### `omn.accessibility.lorenz`

```python
omn.accessibility.lorenz(values, weights=None)
```

The Lorenz curve of `values` over zones: the zones sorted from the least value, the cumulative share of their
weight (`weight_share`; with no weights, each zone counts once) against the cumulative share of the value
(`value_share`, the value times the weight), from (0, 0) to (1, 1).

`values` and `weights` are Series or dicts by `zone_id` (matched by zone, a zone without a weight left out), or
lists of the same length (matched by position). A missing or infinite value or weight leaves its zone out, as
does a negative weight (each warned). When every value is 0 the curve is the line of equality; when the values
sum to 0 without being all 0, the value's shares do not exist and are missing (warned).

### `omn.accessibility.gini`

```python
omn.accessibility.gini(values, weights=None)
```

The Gini coefficient of `values` over zones: 0 when every zone has the same value, (n - 1) / n when one zone
of n holds it all. It is one minus twice the area under the Lorenz curve, taken as straight lines between its
points: G = 1 - sum_k (X_k - X_(k-1)) (Y_k + Y_(k-1)), X the weight's and Y the value's cumulative share. Without
weights it is G = sum_i (2i - n - 1) A_(i) / (n sum A), A sorted from the least; with weights, Gini's mean
absolute difference over pairs of zones, each pair weighed by the product of their weights, over twice the
mean. With negative values it is no longer between 0 and 1 (warned); when the values sum to 0 without being all
0 it does not exist and is missing (warned). Values and weights are matched as `lorenz` matches them.

## Appraisal (an add-on)

Explained on the page [Appraisal](appraisal).

### `omn.appraisal.vehicle_hours`

```python
omn.appraisal.vehicle_hours(result, mode='car', connectors=False)
```

The hours travelled per hour by the mode's vehicles (travellers for bike and walk): the sum over the mode's
links of flow times time. Connectors are left out unless `connectors` is true (as in `Result.summary`).

### `omn.appraisal.vehicle_km`

```python
omn.appraisal.vehicle_km(result, network=None, mode='car', connectors=False)
```

The kilometres travelled per hour by the mode's vehicles: the sum over the mode's links of flow times length.
`network` is the network the run was made on (by default the result's own, kept in memory).

### `omn.appraisal.emissions`

```python
omn.appraisal.emissions(result, factor, network=None, mode='car', connectors=False)
```

The kilograms emitted per hour by the mode's vehicles: the sum over its links of flow times length times the
emission factor, in grams per vehicle kilometre. `factor` is one number, or a function that takes the links'
speeds at the final times (km/h, a numpy array) and gives each link's factor: emissions per kilometre change
with speed, and so with congestion. There is no default factor: it depends on the fleet, the pollutant and the
year.

### `omn.appraisal.rule_of_half`

```python
omn.appraisal.rule_of_half(base, scenario, network=None)
```

The benefit of `scenario` against `base` (two results of `omn.run` on the same zones and classes) to the
travellers of each origin-destination pair, class and mode, by the rule of half (see the module's text).

One row per origin-destination pair, class and mode with trips in either run: `origin`, `destination`,
`class_id`, `mode`, `trips_base_per_h`, `trips_scenario_per_h`, `cost_base`, `cost_scenario` (the row's price,
in the class's cost units), `benefit` (cost units per hour; for a mode on logit routes summed over the row's
routes, each priced in both runs) and `benefit_eur_h` (euros per hour: divided by the class's `cost_per_eur`,
the cost units a euro is worth to it). The zones' kinds are read from `network` (by default the base's
network): only pairs of two different inside zones count. A pair, class and mode without a price in one of the
runs (no route) is left out, counted and warned.

### `omn.appraisal.net_present_value`

```python
omn.appraisal.net_present_value(benefits, investment, rate, years, upkeep=0.0, residual=0.0)
```

The net present value of a project: NPV = -I + sum over t = 1..N of (B_t - M_t) / (1 + r)^t + R / (1 + r)^N.

`benefits` (B) and `upkeep` (M) are one amount for each year 1 to N, or a list of N amounts; `investment` (I) is
paid in year 0; `residual` (R) is the project's value left at year N; `rate` (r) the discount rate per year, for
example 0.04; `years` (N) the appraisal period. There is no default rate or period: both are a country's choice.

### `omn.appraisal.benefit_cost_ratio`

```python
omn.appraisal.benefit_cost_ratio(benefits, investment, rate, years, upkeep=0.0, residual=0.0)
```

The benefit-cost ratio of a project: the present value of the benefits and the residual value over the
investment and the present value of the upkeep (the arguments as `net_present_value`). Where the upkeep and the
residual value are put moves the ratio, not the net present value. Missing (warned) when the costs are 0.

### `omn.appraisal.weighted_score`

```python
omn.appraisal.weighted_score(table, weights, better)
```

A weighted score of alternatives over criteria (multi-criteria analysis, by weighted summation).

`table` has one row per alternative (the base among them) and one column per criterion; `weights` gives each
criterion's weight (a dict); `better` says for each weighted criterion whether `"more"` or `"less"` is better.
Each criterion is scaled from 0 (the worst alternative) to 1 (the best), s = (x - worst) / (best - worst); the
score is the sum over the criteria of weight times s. A criterion equal for every alternative separates none:
each gets 0.5 (warned). Returns the scaled criteria and `score`, one row per alternative.

### `omn.appraisal.winners_losers`

```python
omn.appraisal.winners_losers(before, after, threshold, relative=True)
```

The zones that win, lose or stay as they were between two situations, by any value per zone (an
accessibility, a benefit per traveller): `before` and `after` are Series (or dicts) indexed by `zone_id`.

One row per zone: `zone_id`, `before`, `after`, `change` (after - before), `change_pct` (100 change / |before|;
missing where before is 0) and `label`: `winner` when the change is above `threshold`, `loser` when below
minus `threshold`, `unchanged` otherwise; with `relative` (the default) the threshold is in per cent of the
value before, and a zone at 0 before and above 0 after is `newly reached`; without, it is in the value's unit.
There is no default threshold. A zone whose value is missing or infinite before or after is left out (warned).

## Optimisation (an add-on)

Explained on the page [Optimisation](optimisation).

### `omn.optimize.Search` (a class)

```python
omn.optimize.Search(best, history, evaluated, seconds, warnings)
```

What a search found. `best`: the best selections, one row each (the genetic algorithm: the fittest; NSGA-II:
its final front); `history`: one row per generation; `evaluated`: every selection evaluated, one row each;
`seconds`: the run time; `warnings`: the count of each warning. Each selection is shown as a string of 0 and 1
(`selection`) and by the names of its projects (`projects`), with its cost in euros (`cost_eur`, the sum of its
projects' costs) and whether it is within the budget (`within_budget`).

### `omn.optimize.genetic`

```python
omn.optimize.genetic(fitness, costs, budget=None, penalty=None, population=50, generations=50, crossover=0.8, mutation=None, tournament=2, seed=0)
```

The selection of projects with the greatest fitness, by a genetic algorithm.

`fitness(selection)` returns one number, the larger the better; `costs` gives each project's cost in euros (a
list, or a dict or Series whose keys name the projects). With a `budget` (euros), a selection that costs more
loses `penalty` times the money above it (no default: too small a penalty lets the budget be broken, too large one leaves the
search no way through selections above it). `population` selections at most (a selection drawn twice is kept
once), `generations` populations evaluated (the random first one included), so at most population x generations
evaluations; `mutation` is the probability that one place flips (by default 1 / number of projects: one flip per
child on average); with fewer than three projects there is no crossover (two cuts need three places). Seeded: the
same arguments give the same search. Returns a `Search`; its `best` has the columns `value` (what `fitness`
returned; minus infinity when that is not a finite number) and `penalised` (the value less the penalty).

### `omn.optimize.nsga2`

```python
omn.optimize.nsga2(fitness, costs, budget=None, population=50, generations=50, crossover=0.8, mutation=None, seed=0)
```

The selections of projects that no other selection beats on every objective (the Pareto front), by NSGA-II.

`fitness(selection)` returns two or more numbers, each the larger the better: a dict (its keys name the
objectives) or a tuple (`objective_1`, `objective_2`, ...), the same objectives for every selection. `costs`,
`budget`, `population`, `generations`, `crossover`, `mutation` and `seed` as in `genetic`; a budget is kept by
constrained domination. A selection is at most once in a population. Returns a `Search`; its `best` is the first
front of the last population, with one column per objective (every objective of a selection minus infinity when
one is not a finite number).
