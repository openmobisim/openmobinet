# Zones, centroids and connectors

A zone is an area whose trips are counted together: every trip of the demand starts in one zone and ends in
another. In the network a zone is a single node, where all its trips start and end; two zones never share a node
(a network whose zones table names one node for two zones is refused when it is read). That node is one of two
kinds:

- **A network node.** The zone's `node_id` names a node of the street network, and its trips enter the streets
  there. This suits a zone that is small, or a point such as a station or a road at the edge of the study area.
- **A centroid.** An artificial node at the zone's point, off the street network, joined to it by connectors:
  artificial links from the centroid to a few street nodes and back. A centroid has `through = false`, so a route
  may start or end there but never passes through it: no trip takes a short cut through another zone's centroid.

**Zones on network nodes: external and through traffic.** A study area is cut out of a larger region, and many of
its trips start or end beyond its boundary. Such a trip enters the model at an *external zone* (also called a
gateway or cordon zone; [Ortúzar and Willumsen 2011](#ortuzar-willumsen-2011)): a zone placed on the network node where a road or a line crosses the boundary, with no
centroid and no connector, since its trips arrive on that road. The trips of an area are then of three kinds:
*internal* trips have both ends inside the area; *external* trips have one end at an external zone (traffic into or
out of the area); *through* trips have both ends at external zones, and cross the area without stopping in it while
loading its roads all the same. An external zone's node keeps `through = true`, since it lies on a road that
traffic continues along. Delft has 16 external zones (`kind` is `outside`): 22 958 of its 37 649 trips per hour
have an end at one of them, and 10 179 have both ends at one, its through traffic. The zones of DOTNET and of the
TNTP networks are network nodes for another reason: their data place each zone at a node.

`network.centroids` gives the nodes that are a zone's node with `through = false`, and `network.connectors` the
links whose `road_class` is `connector`. A connector is a link like any other: its time counts in a trip's time,
and its flow is in the result's `links` table. The hours and kilometres travelled of a result's summary leave the
connectors out; the mean time of a trip counts them.

A connector's time can also hold what the network does not. A static network has no junctions and no parking: a car
drives every link at its speed limit and stops nowhere. Such models account for the delay of junctions either by
lower speeds on urban links or by time added where trips enter and leave the network. The built-in Delft does the
latter: a connector that serves cars takes 5 minutes by car (its `car_time_min`), the time to park and to walk
between the car and the trip's end, at each end of a car trip; speeds and capacities stay as the data give them,
and bikes and walkers take the connector at their own speeds. Its car trips between its own zones then average
16.2 km/h door to door (3.92 km in 14.5 minutes, at the default run) instead of about 47 km/h without the
connectors' time.

## Giving zones a centroid: `network.connect`

A zone whose `node_id` is missing (or names no node) has no node yet, and its trips cannot be assigned. When the
zone has a point (`lon_deg`, `lat_deg` or `x_m`, `y_m`), `network.connect()` returns a new network in which it has
a centroid and connectors; zones that already have a node are left alone. Its settings, with their defaults
(`network.connect(k=3, modes=("car", "bike", "walk"), min_gap_m=100, max_length_m=250, car_speed_km_h=30,
capacity_veh_h=99_999, not_on=("motorway", "motorway_link", "trunk", "trunk_link"))`):

| Setting | Unit | Default | Meaning |
|---|---|---|---|
| `k` | connectors | 3 | The most street nodes a centroid is joined to, per mode. |
| `modes` | modes | car, bike, walk | The modes the connectors serve. |
| `min_gap_m` | m | 100 | A node taken after the first is at least this far from every node already taken. |
| `max_length_m` | m | 250 | A node taken after the first is at most this far from the centroid. |
| `car_speed_km_h` | km/h | 30 | The car speed of a connector. |
| `capacity_veh_h` | vehicles per hour | 99 999 | The capacity of a connector, so high that it does not congest. |
| `not_on` | road classes | motorway, motorway_link, trunk, trunk_link | For cars, a node is taken only where a car link of another road class ends: a node reached only by such links is never taken. |

For each zone and mode the nearest node of the mode's links is taken, however far (a connector longer than
`max_length_m` is counted under the warning `long_connectors`); then, going outwards, each node at least
`min_gap_m` from the nodes already taken and at most `max_length_m` from the centroid, until `k` are taken. A node
taken for several modes gets one connector serving all of them. Each connector is two links, from the centroid
(`connector_<zone_id>_<n>_out`) and to it (`connector_<zone_id>_<n>_in`), with the straight distance as its length,
1 lane and the road class `connector`. The centroid is the node `centroid_<zone_id>`.

On the small network of [The tables](tables), two zones given by their points alone:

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
zones = pd.DataFrame({"zone_id": ["west", "east"], "x_m": [-150.0, 2100.0], "y_m": [50.0, 120.0]})
network = omn.Network.from_tables(nodes, links, zones)
connected = network.connect()
print(connected.centroids)
print(connected.connectors[["link_id", "upstream", "downstream", "modes", "length_m"]].to_string())
```

Reading the zones warns once that two zones name no node (`zones_without_node`). Then:

```
         node_id     x_m    y_m  through
4  centroid_west  -150.0   50.0    False
5  centroid_east  2100.0  120.0    False
                link_id       upstream     downstream          modes    length_m
6  connector_west_1_out  centroid_west              a  car;bike;walk  158.113883
7   connector_west_1_in              a  centroid_west  car;bike;walk  158.113883
8  connector_east_1_out  centroid_east              c  car;bike;walk  156.204994
9   connector_east_1_in              c  centroid_east  car;bike;walk  156.204994
```

Each centroid has one connector here: the nearest node is about 160 m away, and the next nearest is more than
250 m from the centroid.

## Checking a network

`network.check(max_connector_m=500)` returns a table of the network's problems, one row each, with the columns
`kind`, `id` (a zone, node or link), `mode` and `what`; an empty table means none was found. The kinds:

| Kind | What it means |
|---|---|
| `zone without node` | The zone names no node of the nodes table. |
| `zone off mode` | No link of the mode arrives at the zone's node. |
| `zones not reached` | The zone cannot reach some other zones by the mode (one row per zone and mode, with the count); no route passes through a node with `through = false`. |
| `dead end` | A node of the mode that no link of the mode leaves, or that none arrives at. |
| `missing value` | A link without modes, with an end that is not a node, without a length that can be found, or a car link with neither a time nor a speed. |
| `long connector` | A connector longer than `max_connector_m` metres. |
| `centroid on a node` | A connector of length 0 leaving a centroid: the centroid stands on the node it joins. |

On the built-in case DOTNET it is empty. On Delft it has 179 rows: 29 `zone off mode`, each an outside zone that
one mode does not reach (13 by bike, 13 on foot, 3 by car), and 150 `zones not reached`, one for each of the 50
zones and each of the three road modes, each zone unable to reach between 3 and 49 of the others by that mode
(those outside zones among them). A demand row between two zones that a mode does not join has no route by that
mode: a run counts it under `trips_without_route` and leaves the mode out of the row's choice.

## The zones of the built-in cases

**DOTNET** has 41 zones, each on a network node, with no centroid and no connector:

```{image} _static/figures/case_dotnet.png
:alt: The 41 zones of DOTNET, each on a node of its grid of streets.
```

**Delft** has 50 zones: 34 with a centroid and connectors made by `network.connect` (per mode the nearest node,
then at most 2 more, each at least 100 m from those taken and at most 250 m from the centroid), and 16 outside
zones on network nodes, the roads and stations through which trips enter or leave the study area:

```{image} _static/figures/case_delft.png
:alt: The car links of Delft, its 34 centroids with their connectors and its 16 outside zones on nodes.
```

`case.source["zones"]` says how each case's zones were made from the trip ends of its source.
