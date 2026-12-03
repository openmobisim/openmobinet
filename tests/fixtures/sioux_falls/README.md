# Sioux Falls in TNTP format

Source: Transportation Networks for Research Core Team, *Transportation Networks for Research*,
github.com/bstabler/TransportationNetworks (folder `SiouxFalls`). The files are copied unchanged.

| File | What it holds |
|---|---|
| `SiouxFalls_net.tntp` | the network: 24 zones, 24 nodes, 76 links (one per direction), each with its capacity (vehicles per hour), length, free-flow time (minutes) and delay parameters b and power |
| `SiouxFalls_node.tntp` | the position of each node, as longitude and latitude in degrees |
| `SiouxFalls_trips.tntp` | the demand: trips per hour from each zone to each zone, 360 600 in all |
| `SiouxFalls_flow.tntp` | the best-known equilibrium: the flow (vehicles per hour) and the time of each link |
