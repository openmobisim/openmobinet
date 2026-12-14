# The tables

A case is made of tables: the network's nodes, links and zones, the demand, the classes of travellers, and the
transit lines with their stops. Every table is a pandas DataFrame or the path of a Parquet or CSV file. This page
gives every column the package reads, with its unit and meaning; a column it does not know is kept and carried,
and any numeric link column can enter a cost (see [Classes and costs](classes-and-costs)).

Units are metric throughout: metres, kilometres per hour, minutes, vehicles or trips per hour, euros. A link has an
upstream end and a downstream end: it is one direction of a street, so a two-way street is two links.

## How the tables are read

- **Identifiers are text.** `node_id`, `link_id`, `zone_id`, `class_id`, `stop_id` and `line_id` are read as text,
  so that "007" stays "007" in a CSV file and a whole number written as a real number (1.0) becomes "1". An
  identifier must not repeat within its table.
- **A problem that makes the work impossible stops it** with a `ValueError` that names the table and the column: a
  required column missing, an identifier repeated, a value that is not a number, a capacity of zero or less.
- **Any other problem is counted and the work goes on.** It is shown once as a warning (`omn.TableWarning`) whose
  message starts with its name, gives the count and a first example, and it is counted under its name in the
  object's `warnings` and in every result's record. A column whose name looks like a known column misspelt (for
  example `capcity_veh_h`) is reported as `columns_unread`.

## Nodes

One row per node.

| Column | Unit | Required | Meaning |
|---|---|---|---|
| `node_id` | text | yes | The node's identifier. |
| `lon_deg`, `lat_deg` | degrees | one pair of the two | The node's longitude and latitude (WGS 84). |
| `x_m`, `y_m` | metres | one pair of the two | The node's position on a plane, in metres. A table gives degrees or metres, not both. |
| `through` | true/false | no (default true) | Whether routes may pass through the node. A centroid has `through = false`: a route may start or end there but never passes through it. |

## Links

One row per link, from its upstream node to its downstream node.

| Column | Unit | Required | Meaning |
|---|---|---|---|
| `link_id` | text | yes | The link's identifier. |
| `upstream`, `downstream` | text | yes | The nodes at the link's two ends; a link with an end that is not a node is left out (warning `links_of_unknown_node`). |
| `modes` | text | yes | The modes the link serves, separated by `;`, for example `car;bike;walk`. |
| `length_m` | m | no | The link's length; where missing, the straight line between its two ends (on the sphere for degrees). |
| `car_time_min` | min | for car, this or `car_speed_km_h` | The car's free-flow time. |
| `car_speed_km_h` | km/h | for car, this or `car_time_min` | The car's free-flow speed; the free-flow time is then `length_m` divided by it. A car link with neither is left out for cars (warning `links_without_time`). |
| `capacity_veh_h` | vehicles per hour | no | The link's capacity, above zero. Where missing, the car time does not rise with flow. |
| `bpr_alpha`, `bpr_beta` | none | no | The link's own parameters of the delay function; where missing, the run's (0.15 and 4). |
| `bike_time_min`, `walk_time_min` | min | no | The bike's or walker's time on the link. |
| `bike_speed_km_h`, `walk_speed_km_h` | km/h | no | The link's own bike or walking speed; where both the time and the speed are missing, the network's `bike_speed` (15 km/h) or `walk_speed` (4.8 km/h). |
| `toll_eur` | euros | no | A toll paid by car on the link, priced by a class's coefficient `car.toll_eur` alone (a class priced by car without it is warned of, `tolls_not_priced`). |
| `road_class` | text | no | openmobisim's road classes (`motorway`, `trunk`, `primary`, `secondary`, `tertiary`, `residential`, `footway`, `cycleway` and others). `connector` marks a connector; the maps draw the links by their class. |
| `lanes` | lanes | no | Carried and shown on the map; no model reads it. |
| `shape` | as the nodes | no | The link's inner points for drawing, `x y;x y;...` in the nodes' coordinates (longitude and latitude, or metres). |

A link's time by each mode is its own time column when given, else its length over its speed. Car times rise
with flow on links with a capacity (see [Assignments](assignments)); bike and walking times never do.

## Zones

One row per zone. A zone is where trips start and end; its node is a network node or a centroid joined to the
network by connectors (see [Zones, centroids and connectors](zones)).

| Column | Unit | Required | Meaning |
|---|---|---|---|
| `zone_id` | text | yes | The zone's identifier. |
| `node_id` | text | no | The node where the zone's trips start and end. Two zones never share a node: a zones table in which two zones name the same node of the network is refused. Where it is missing or names no node, the zone has no node yet (warning `zones_without_node`); `network.connect()` gives it a centroid. |
| `lon_deg`, `lat_deg` or `x_m`, `y_m` | as the nodes | no | The zone's point, for its centroid and for drawing. |
| `shape` | as the nodes | no | The zone's outline, `x y;x y;...` (at least three points), for the maps. |
| `kind` | text | no | `inside`, or `outside` for a zone at the edge of the study area (a road or a station through which trips enter or leave); the interactive map draws an outside zone on a node apart. |
| `name` | text | no | A name, shown with the identifier on the map. |

## Demand

One row per origin, destination, class and set of modes.

| Column | Unit | Required | Meaning |
|---|---|---|---|
| `origin`, `destination` | text | yes | Zone identifiers; a row from or to a zone the network does not have is left out (warning `rows_of_unknown_zone`). A row from a zone to itself is kept but never assigned (warning `rows_inside_one_zone`). |
| `class_id` | text | yes | The class of the travellers; a row of a class the classes do not have is left out of a run (warning `rows_of_unknown_class`). |
| `modes` | text | yes | The modes these travellers may use, separated by `;`, from `car`, `bike`, `walk` and `transit`. `omn.assign` assigns every row naming its mode; `omn.run` shares the row's trips among its modes. |
| `trips_per_h` | trips per hour | yes | The trips in the hour, zero or more; a row whose trips are negative, missing or not finite is left out (warning `rows_with_invalid_trips`). |

`demand.summary()` counts the rows and trips per class and set of modes, `demand.matrix()` gives the trips as a
zones-by-zones table, `demand.scale(factor)` a demand with every row multiplied by `factor`.

## Classes

Classes are not a table of the network but a dict (or the `[classes]` table of a TOML file, read by
`omn.Classes.from_toml`), one entry per class:

| Key | Unit | Default | Meaning |
|---|---|---|---|
| `coefficients` | cost per unit of each attribute | time-only | The coefficient of each attribute of the class's cost: the named coefficients (`car_drive_min`, `transit_fare_eur` and the others; `cost_per_eur`, which prices nothing, turns cost units into euros) and `<mode>.<link column>` for any numeric link column, and the ASCs `asc_<mode>`, which are part of no cost. A coefficient not given is 0; a class that gives none is time-only (1 on every time, so that its cost is minutes). |
| `car_equivalent` | cars | 1 | How many cars one vehicle of the class counts as on the links' capacity. |
| `barred` | text | none | The name of a true/false link column: the links the class may not use. |

`omn.Classes()` is one time-only class, `everyone`. `classes.table()` shows every class with every coefficient.
[Classes and costs](classes-and-costs) gives the meaning of every coefficient.

## Transit lines and stops

Three tables, read by `omn.Transit.from_tables(lines, line_stops, stops, network)`. A line is one direction of one
sequence of stops, run at a headway.

**stops**

| Column | Unit | Required | Meaning |
|---|---|---|---|
| `stop_id` | text | yes | The stop's identifier. |
| `lon_deg`, `lat_deg` or `x_m`, `y_m` | as the nodes | yes | The stop's position, in the network's own kind of coordinates. |
| `name` | text | no | A name, shown on the map. |

Each stop is joined to the nearest node of a walk link that routes may pass through, and the gap between them is
walked at the network's walking speed. A stop farther than `stop_gap_max` (default 1 500 m) from every such node
is not joined: the vehicles pass it in the time the table gives, and nobody boards or alights there (warning
`stops_far_from_network`). `transit.stops` gives each joined stop with its `node_id` and its `gap_m`, in metres.

**lines**

| Column | Unit | Required | Meaning |
|---|---|---|---|
| `line_id` | text | yes | The line's identifier: one direction of one sequence of stops. |
| `headway_min` | min | yes | The minutes between two vehicles of the line, above zero. |
| `fare_eur` | euros | no (default 0) | The fare paid at each boarding of the line. |
| `name` | text | no | A name, shown on the map. |
| `kind` | text | no | The kind of service, one of `rail`, `metro`, `tram`, `bus`, `ferry` and `other`; the maps colour a line by its kind. |

**line_stops**

| Column | Unit | Required | Meaning |
|---|---|---|---|
| `line_id` | text | yes | The line. |
| `sequence` | whole number | yes | The order of the calls, rising along the line. |
| `stop_id` | text | yes | The stop called at. |
| `time_to_next_min` | min | yes, but on the last call | The riding minutes to the next call, the dwell there included. |

A line may come back to a stop at a later call; such lines are counted (warning `lines_back_at_a_stop`) because
the cost of a journey from that stop is then not exact in a few cases, which the docstring of `omn.Transit`
describes.

## A network from tables

This example builds a network of four nodes in metres: two zones, `west` and `east`, joined by a straight road of
two links (2 000 m at 50 km/h, free-flow 2.4 minutes) and a road by the north of two car links (2 561 m at
60 km/h, free-flow 2.56 minutes). It assigns 2 000 car trips per hour at the deterministic user equilibrium (DUE),
`routes="shortest"`:

```python
import pandas as pd
import openmobinet as omn

nodes = pd.DataFrame({
    "node_id": ["a", "b", "c", "d"],
    "x_m": [0.0, 1000.0, 2000.0, 1000.0],
    "y_m": [0.0, 0.0, 0.0, 800.0],
})
links = pd.DataFrame({
    "link_id": ["ab", "ba", "bc", "cb", "ad", "dc"],
    "upstream": ["a", "b", "b", "c", "a", "d"],
    "downstream": ["b", "a", "c", "b", "d", "c"],
    "modes": ["car;bike;walk", "car;bike;walk", "car;bike;walk", "car;bike;walk", "car", "car"],
    "car_speed_km_h": [50, 50, 50, 50, 60, 60],
    "capacity_veh_h": [1000, 1000, 1000, 1000, 2000, 2000],
})
zones = pd.DataFrame({"zone_id": ["west", "east"], "node_id": ["a", "c"]})
network = omn.Network.from_tables(nodes, links, zones)
demand = omn.Demand.from_table(
    pd.DataFrame({"origin": ["west"], "destination": ["east"], "class_id": ["everyone"],
                  "modes": ["car"], "trips_per_h": [2000.0]}),
    network,
)
result = omn.assign(network, demand, routes="shortest")
print(result.links[["link_id", "flow", "time_min", "volume_capacity"]])
```

```
  link_id         flow  time_min  volume_capacity
0      ab   864.584888  1.300578         0.864585
1      ba     0.000000  1.200000         0.000000
2      bc   864.584888  1.300578         0.864585
3      cb     0.000000  1.200000         0.000000
4      ad  1135.415112  1.300578         0.567708
5      dc  1135.415112  1.300578         0.567708
```

The lengths were left out, so each link takes the straight line between its ends (1 281 m for `ad` and `dc`). The
classes were left out, so the one class `everyone` is time-only: its cost is minutes. At the equilibrium both roads
take 2.60 minutes, and 865 of the 2 000 trips per hour take the straight road: each road's time,
$2.4\,(1 + 0.15\,(865/1000)^4)$ and $2.56\,(1 + 0.15\,(1135/2000)^4)$ minutes, is the same, as Wardrop's first
principle asks ([Wardrop 1952](#wardrop-1952)).

`network.summary()` counts the links, their length and the connectors per mode, the capacities, the nodes,
centroids and zones; `network.check()` lists the network's problems (zones that cannot reach others, dead ends,
missing values, long connectors), one row each, and never raises.
