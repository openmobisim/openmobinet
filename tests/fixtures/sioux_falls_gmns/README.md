# Sioux Falls in GMNS Plus format

Source: the GMNS Plus Dataset, github.com/HanZhengIntelliTransport/GMNS_Plus_Dataset, folder `17_Sioux_Falls`,
downloaded unchanged. Licence: Apache License 2.0 (the repository's `LICENSE` file).

| File | What it holds |
|---|---|
| `node.csv` | the 24 nodes: `node_id`, `zone_id` (each node is a zone's node), `x_coord` and `y_coord` (longitude and latitude in degrees) |
| `link.csv` | the 76 links: `from_node_id`, `to_node_id`, `length` (metres), `lanes`, `capacity` (vehicles per hour), `free_speed` (kilometres per hour), `vdf_alpha`, `vdf_beta`, `vdf_fftt` (free-flow time, minutes), `geometry` (WKT), and other columns |
| `demand.csv` | the demand: `o_zone_id`, `d_zone_id`, `volume` (trips per hour) |
