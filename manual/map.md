# The interactive map

`result.map(path)` writes the interactive map of a run, and `network.map(path)` that of a network before any run.
The map is one HTML file that holds its data, its style and its script: it opens from disk in any current browser,
with no server and no network connection, loads nothing, and names no file or folder of the machine that wrote it,
so it can be sent as it is. Writing it prints its address as a link (in a notebook, also a link below the cell).

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit)
result.map("dotnet.html")
dotnet.network.map("dotnet_network.html", transit=dotnet.transit)
```

The map of the DOTNET run is about 0.7 megabytes.

## What it shows

```{image} _static/figures/map_overview.png
:alt: The map of the DOTNET run as it opens: the car links as ribbons by flow and volume over capacity.
```

- **The links.** Each link of the mode shown is a ribbon beside its own centre line, so that the two directions of
  a street lie side by side; its width and its colour each show a quantity. A run's map opens on the car links,
  each as wide as its flow and coloured by its volume over capacity in four bands (0 to 0.6, 0.6 to 0.8, 0.8 to
  1.0, above 1.0); a network's map draws the links by their road class.
- **The legend** (left) gives each layer's colours and widths, and, for a run, how each mode was assigned, named as
  the assignments are named here: for cars "stochastic user equilibrium, link-based (SUE)" or "route-based",
  "deterministic user equilibrium (DUE)" or "system optimum"; "stochastic assignment (logit)"; "all-or-nothing
  (shortest path)"; for transit "optimal strategies" or "stochastic assignment (logit)". A compass and a scale bar
  sit at its foot.
- **The footer** gives the package's version, the model, each mode's assignment, the mode gap, the car's gap, the
  run time, the data's credit (the network's `credit`, or the map's `source`) and the size of the page.

## The panel

The panel on the right has four parts.

- **Layers**: the links of the mode shown; the cyclists' and the walkers' flows over them; the transit lines (as
  wide as their riders per hour, or before a run their vehicles per hour, and coloured by their kind of service);
  the zones (outlines, zones on network nodes and the zones' identifiers); and the centroids and connectors.
- **Links**: the **mode** shown (car, bike, walk, or all), and what the ribbons' **colour** and **width** show: the
  flow, the volume over capacity, the delay over free flow (cars), the time, the free-flow time, the flow in car
  equivalents, the road capacity (width), or any column of the links table (for the width, a numeric one). The map opens on what `mode`,
  `color` and `width` ask: `result.map("dotnet.html", mode="bike", color="time_min")`.
- **Trips between two zones**: pick a pair of zones in the list (the pairs with the most trips first), step
  through them with the arrows, or press **Pick on map** and click an origin zone, then a destination. The pair's
  card gives its trips per hour, the share of each mode (each a box that draws the mode's journeys or not, with the
  name of its assignment), and each journey on one line: its colour, its share of the pair's trips, its time, and
  the share of its length on its mode's first route ("on 1st"). Pointing at a journey draws it alone; clicking it
  zooms to it. **Clear** (or the Escape key) clears the pair.
- **Link analysis**: click a link or a zone to see its whole row (every column of its table and every mode's
  results on it) and the pairs whose journeys use it, the busiest first.

```{image} _static/figures/map_pair.png
:alt: The map with the busiest pair of DOTNET picked: its car routes drawn, and its card listing every mode's journeys.
```

## Which routes it draws

The map holds the `max_pairs` busiest pairs of zones (2 000 by default), with every mode's routes between them.
The pairs and their trips are those of a run (its `modes` table), or of an assignment (`omn.assign`,
`omn.assign_transit`): the demand rows it assigned, with the logsum and time of its skims. A pair's card gives each
mode's logsum, or for a mode by shortest routes, which has none, its least cost.

- **A road mode**: of the routes its assignment used, the pair's `max_routes` routes of lowest cost at the final
  times (costs within `route_cost_tolerance` counting as equal), each with its trips; the card says when the
  assignment used more. For a DUE (or a system optimum) the
  routes are found again from the result's loadings, as `routes_between` finds them; for a logit, they are its
  route set. Walking, on its shortest path, has that one route.
- **Transit**: under the logit, the `max_routes` cheapest of its routes, each with its trips; under optimal
  strategies, the cheapest routes whose logsum is transit's logsum in the choice of mode, each with its logit share
  (the lines' flows are the strategies'). Rides are drawn
  along their lines' stops, walks dotted. The map of `omn.assign_transit` by optimal strategies draws no transit
  route: a strategy is a rule at each stop, not one route.

A result opened from a folder keeps no loadings: its map needs the network (`opened.map("map.html", network,
transit)`), draws a logit's routes from the `routes` table, and says on the card of a DUE that its routes are not
kept. An assignment opened from a folder holds no pairs.

## Exports and views

- **PNG** saves an image of the view at twice the screen's resolution; **SVG** saves it as vector graphics, for
  print and editing. Both draw the legend with it.
- **Night** switches to the dark theme, and back.
- **Overview**, **Region**, **District**, **Street** and **Detail** zoom to set scales; **-**, **+** and **Fit**
  zoom out, in, and to the whole network. The mouse wheel zooms, a drag moves the map.
- The view (theme, mode, colour, width, layers, the pair, the link or zone picked, and the zoom) is kept after
  `#` in the page's address, so a view can be bookmarked or sent with the file.
