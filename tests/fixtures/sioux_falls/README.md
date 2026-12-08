# Sioux Falls in TNTP format

Source: Transportation Networks for Research Core Team, *Transportation Networks for Research*,
github.com/bstabler/TransportationNetworks (folder `SiouxFalls`). The files are copied unchanged.

| File | What it holds |
|---|---|
| `SiouxFalls_net.tntp` | the network: 24 zones, 24 nodes, 76 links (one per direction), each with its capacity (in the trips' unit), length, free-flow time and delay parameters b and power |
| `SiouxFalls_node.tntp` | the position of each node, as longitude and latitude in degrees |
| `SiouxFalls_trips.tntp` | the demand: trips from each zone to each zone, 360 600 in all |
| `SiouxFalls_flow.tntp` | the best-known equilibrium: the flow and the time of each link |

**Units.** The repository's notes on the network say that the free-flow times are in units of 0.01 hour, but are
often read as minutes; that the lengths are set equal to the free-flow times (they are not distances); and that
the trips are 0.1 of the original daily trips, so that they may be read as approximate trips per hour. The tests
read the times as minutes and the trips as trips per hour, as is usual. Scaling every time by one factor leaves
the equilibrium flows and the relative gap as they are, but scales every time and the objective by that factor:
the published objective is in the units the tests read, and agreement with it does not tell the physical units.
