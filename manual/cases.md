# The built-in cases

A case is a network with its demand, its classes of travellers and, when it has them, its transit lines.
`omn.case(name)` reads one of the two cases that come with the package; `omn.read_case(folder)` and
`omn.write_case(case, folder)` read and write any case as a folder of files; `omn.convert` makes a case from the
files of other formats.

## DOTNET and Delft

Both cases are made from the example cases of openmobisim, version 2 (Zenodo,
[doi:10.5281/zenodo.24585967](https://doi.org/10.5281/zenodo.24585967)). The points where trips start and end are
grouped into at most 50 zones; the trips that depart within one hour are counted per pair of zones, class and set
of modes; and each transit line's headway is the timetable's mean over two hours.

| Quantity | DOTNET | Delft |
|---|---|---|
| Nodes (centroids among them) | 41 (0) | 21 600 (34) |
| Links | 408 | 88 878 |
| Car links, without connectors | 136 | 12 460 |
| Length of the car links, without connectors (km) | 192 | 912 |
| Zones (outside zones on a node among them) | 41 (0) | 50 (16) |
| Transit lines | 14 | 96 |
| Stops joined to the network | 37 | 385 |
| Classes of travellers | 4 | 7 |
| Demand rows | 6 122 | 2 869 |
| Trips per hour | 39 919 | 37 649 |
| Trips per hour inside one zone (never assigned) | 0 | 1 546 |

- **DOTNET**, a synthetic city: a grid of streets of 1 000 m and 2 000 m links (car speeds 30, 50 and 60 km/h), with
  car, bike and walking links apart (136 each). Its network, timetable, trips and settings were made for the example cases; licence CC BY 4.0. Credit:
  "DOTNET, a synthetic city, CC BY 4.0". Its four classes are `bike-transit`, `car-bike-transit`, `car-transit` and
  `transit`.
- **Delft**, the city in the Netherlands. Its network is from OpenStreetMap (ODbL 1.0, © OpenStreetMap
  contributors) and its timetable from the Dutch national GTFS feed (CC0 1.0); its trips, made from the Global
  Human Settlement Layer and the motorway counts of Rijkswaterstaat, and its settings were made for the example
  cases (CC BY 4.0). Credit: "© OpenStreetMap contributors", shown in the footer of its interactive maps. Besides
  the four classes of DOTNET it has three: `goods-car`, goods vehicles inside the study area, and `outside-car` and
  `outside-transit`, trips that enter or leave the study area through its 16 outside zones. Its connectors that
  serve cars take 5 minutes each by car, the time to park and to walk to the car (see
  [Zones, centroids and connectors](zones)).

**The names of the classes.** A class is named by the modes its trips may use other than walking, in the order
car, bike, transit, joined by hyphens: the trips of `car-bike-transit` may drive, ride a bike, walk or ride transit,
and those of `transit` may walk or ride transit. Walking is open to every class, which is why it is not in the name.
In Delft it is open to every class but the three that come from outside the area or carry goods, which cannot walk:
they are named by where they come from or what they carry, then their mode. The trips of `outside-car` and
`goods-car` go by car; those of `outside-transit` go by transit, and 89 of its 6 414 trips per hour may also ride a
bike. Each demand row names the modes its trips may use, separated by semicolons (for example
`car;bike;walk;transit` for `car-bike-transit`).

Reading Delft warns about 909 stops of the national timetable that are more than 1 500 m from every node of its
walking network (`stops_far_from_network`: the lines' vehicles pass them, nobody boards or alights there) and about
114 demand rows inside one zone (`rows_inside_one_zone`). The classes of both cases have openmobisim's coefficients (0.1
per minute of driving, riding a bike or in a vehicle, 0.165 per minute walked, 0.145 per minute waited, 0.5 per
transfer, 0.6 per euro, its one coefficient on euros given here as two of that value: `transit_fare_eur` for a fare
and `cost_per_eur` for the appraisal; see [Classes and costs](classes-and-costs)).

```python
import openmobinet as omn

delft = omn.case("delft")
print(delft)
print(delft.demand.summary().to_string())
```

```
Case('delft': Network(21600 nodes, 88878 links, 50 zones), Demand(2869 rows, 37649 trips per hour), Classes(bike-transit, car-bike-transit, car-transit, outside-car, outside-transit, goods-car, transit))
           class_id                  modes  rows  trips_per_h  zones_with_trips  intrazonal_trips_per_h
0      bike-transit      bike;walk;transit   501       2663.0                34                   279.0
1  car-bike-transit  car;bike;walk;transit   600       5261.0                34                   552.0
2           transit           walk;transit   573       3998.0                33                   444.0
3       car-transit       car;walk;transit   392       1264.0                34                   139.0
4         goods-car                    car   327       1505.0                29                   132.0
5       outside-car                    car   377      16544.0                47                     0.0
6   outside-transit                transit    87       6325.0                33                     0.0
7   outside-transit           transit;bike    12         89.0                10                     0.0
8               all                    all  2869      37649.0                50                  1546.0
```

A case read by `omn.case` holds `network`, `demand`, `classes`, `transit` (the transit lines), `settings` (the run
settings the case fixes; none on the two built-in cases), `source` (a sentence per table saying where it comes
from), `zone_points` (the points where the trips of the case's source start or end, each with its zone; read by no
model) and `warnings`. The file `LICENCE.md` in each case's folder under `openmobinet/data/cases/` gives the
licences in full. [Zones, centroids and connectors](zones) shows the zones of both cases.

## A case as a folder

`omn.write_case(case, folder)` writes a case into a folder, and `omn.read_case(folder)` reads it back:

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
omn.write_case(dotnet, "my_dotnet")
again = omn.read_case("my_dotnet")
print(again)
```

The folder holds `nodes.parquet`, `links.parquet`, `zones.parquet`, `demand.parquet` and `case.toml`; the transit
lines as `stops.parquet`, `lines.parquet` and `line_stops.parquet` (the three together); and `zone_points.parquet`
when the case has them. Other files of the folder, such as a licence, are not read. A case written into a folder
that holds another case replaces it: the zone points or transit tables of the earlier case are removed when this
case has none, and no other file of the folder is touched. `case.toml` holds:

| Entry | Meaning |
|---|---|
| `format = 1` | The version of the folder's layout. |
| `name` | The case's name. |
| `credit` | The credit the data's licence asks of every map drawn from it (optional). |
| `[parameters]` | The network's `bike_speed` and `walk_speed` (km/h), the transit lines' `stop_gap_max` (m), and any run setting the case fixes. |
| `[classes."<class_id>"]` | One table per class, with its `coefficients` (and its `car_equivalent` and `barred` when it has them). |
| `[source]` | A sentence per table saying where it comes from. |

## Other formats

`omn.convert` makes a case from the files of two public collections of networks. Both give car networks whose
zones are network nodes, with no centroid and no connector, and one class, `everyone`, by car.

- **TNTP**, the format of the [Transportation Networks for Research](#tntp)
  ([github.com/bstabler/TransportationNetworks](https://github.com/bstabler/TransportationNetworks)):
  `omn.convert.from_tntp(net, trips, node=None, flow=None, time_unit="min", length_unit="mi")` reads the network
  file, the trips file and, when given, the node file (positions) and the flow file (best-known flows, kept as the
  link column `reference_flow`, in vehicles per hour). Each link gets `car_time_min` (the file's free-flow time,
  in `time_unit`: `min`, `h` or `s`), `capacity_veh_h`, `bpr_alpha` (the file's `b`), `bpr_beta` (its `power`),
  `length_m` (the file's length in `length_unit`: `mi`, `km`, `m` or `ft`), and `toll` and `link_type` as read. A
  node below the file's first through node gets `through = false`. The trips are read as trips per hour.
- **GMNS Plus** ([github.com/HanZhengIntelliTransport/GMNS_Plus_Dataset](https://github.com/HanZhengIntelliTransport/GMNS_Plus_Dataset)):
  `omn.convert.from_gmns(folder)` reads a folder's `node.csv`, `link.csv` and `demand.csv`; the docstring of
  `from_gmns` gives how each column is read.

The toll of either format (TNTP's `toll`, GMNS's `vdf_toll`) is kept as the link column `toll`, in the file's own
unit. No cost reads it unless a class gives a coefficient on it, `car.toll` (see
[Classes and costs](classes-and-costs)): the converted case's one class, time-only, pays no toll.

The terms of the Transportation Networks for Research: its data sets are for academic research purposes only,
users are responsible for any result or conclusion obtained with them, and a publication that relies on one names
its source. This example fetches the four files of Sioux Falls at one commit of that repository, solves the
deterministic user equilibrium (DUE) of its cars to a relative gap of 1e-6, and compares the link flows with the
published ones:

```python
import urllib.request
import openmobinet as omn

commit = "d1639b4ef218c17928ba573e806ddf8ba5e7ae6d"
base = f"https://raw.githubusercontent.com/bstabler/TransportationNetworks/{commit}/SiouxFalls/"
for kind in ("net", "trips", "node", "flow"):
    urllib.request.urlretrieve(base + f"SiouxFalls_{kind}.tntp", f"SiouxFalls_{kind}.tntp")

sioux_falls = omn.convert.from_tntp("SiouxFalls_net.tntp", "SiouxFalls_trips.tntp",
                                    node="SiouxFalls_node.tntp", flow="SiouxFalls_flow.tntp")
print(sioux_falls)
result = omn.assign(sioux_falls.network, sioux_falls.demand, routes="shortest", gap=1e-6, max_iterations=2000)
found = result.record["found"]
print(f"{found['iterations']} iterations, relative gap {found['gap']:.1e}, {result.record['seconds']:.2f} s")
links = result.links.merge(sioux_falls.network.links[["link_id", "reference_flow"]], on="link_id")
difference = (links["flow"] - links["reference_flow"]).abs() / links["reference_flow"]
print(f"largest difference from the published flows: {100 * difference.max():.3f} %")
```

```
Case('SiouxFalls': Network(24 nodes, 76 links, 24 zones), Demand(576 rows, 360600 trips per hour), Classes(everyone))
508 iterations, relative gap 9.5e-07, 0.20 s
largest difference from the published flows: 0.053 %
```

Sioux Falls' times are read as minutes and its trips as trips per hour, as is usual; the repository's notes on the
network say that its free-flow times are in units of 0.01 hour, that its lengths are set equal to its free-flow
times (they are not distances), and that its trips are 0.1 of the original daily trips. Scaling every time by one
factor leaves the equilibrium flows and the relative gap as they are, but scales every time and the objective: Sioux
Falls' times are minutes by convention only, and a length on it is not a distance.

[The user equilibrium of cars](benchmarks) runs the three methods of the DUE on five networks of that repository
in the same way.
