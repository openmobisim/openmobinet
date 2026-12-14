# Figures

`omn.plot` draws matplotlib figures of a network, of a demand and of a run's results. Each function draws on the
axes `ax` (new axes when none is given) and returns them, so that several can be drawn on one set of axes; with
`path` the figure is also saved there, its suffix giving the format (`.png`, `.svg`, `.pdf`), and the file's
address is printed. In a Jupyter notebook each figure shows below its cell; in a script, they show when it calls
`matplotlib.pyplot.show()`.

Positions in longitude and latitude are drawn so that a metre is as long east as north; positions in metres with
equal axes. A map shows no coordinates on its axes, which tell a reader nothing, and a scale bar instead, in a thin
margin below the map's lower right corner: a round length (1, 2 or 5 times a power of ten metres) of at most a fifth
of the map's longer side and nine tenths of its width, drawn again when the map is zoomed (a map with no width has
none). The colours are openmobisim's: numbers by two ramps, `openmobinet_volume` (light to dark blue) for
flows and other volumes and `openmobinet_delay` (teal, gold, red, dark red) for ratios such as volume over
capacity; and one ramp per mode, `openmobinet_car`, `openmobinet_bike`, `openmobinet_walk` and `openmobinet_transit`
(a pale tint to the mode's colour to a dark shade), for maps of several modes side by side; and `openmobinet_change`
(dark red, red, pale, blue, dark blue) for a change between two situations, losses red and gains blue. Every `cmap` argument
takes these names or any matplotlib colour map. Each mode has its colour (car red, bike teal, walk gold, transit
blue). Where links or lines are bands, each direction lies beside its street's centre line, with a small gap and a
thin outline between the two.

| Function | What it draws |
|---|---|
| `network(network, color=None, width=None, mode=None, values=None, zones=False, ...)` | A network's links, each beside its centre line so that the two directions lie side by side, coloured and as wide as a link column or a Series by `link_id` (looked up first in `values`, such as a result's `links`); with `zones=True`, the zones' outlines, centroids and zones on nodes. |
| `zones(network, values, cmap="openmobinet_volume", label=None, center=None, ...)` | Each zone filled by a value: a Series by `zone_id` or a column of the zones table. With `center` (for example `center=0` and `cmap="openmobinet_change"`), the scale reaches as far below the centre as above, so that the centre takes the ramp's middle colour. |
| `desire_lines(demand, network, ...)` | One straight line per pair of zones with trips, both directions added, as wide as its trips per hour. |
| `routes(network, routes, ...)` | The routes of a routes table (its `links` column), one colour each, over the network in grey. |
| `flows(result, network, mode="car", color=None, width=None, ...)` | One mode's links of a run as bands: for cars as wide as their capacity (at least 0.3 of the widest, so that every street shows), for the other modes all alike, or as wide as `width` (`width="flow"`: their flow); coloured by volume over capacity (cars with a capacity) or flow, or by `color`. |
| `volume_capacity(result, ...)` | How many car links carry each ratio of volume over capacity, connectors left out, with a line at 1. |
| `transit_lines(transit, result=None, network=None, width="kind", color="kind", ...)` | The transit lines as bands, the two directions between two stops on either side of the line through them: as wide as their kind of service (rail and metro the widest, then tram, then bus) or, with `width="riders"`, as their riders per hour after a run (before one, their vehicles per hour); each kind in its colour or, with `color="riders"`, coloured by riders per hour; stops sized by their boardings. |
| `od_matrix(table, value=None, mode=None, class_id=None, ...)` | An origin-destination matrix as a coloured grid: the trips of a `Demand`, or a value of a table with `origin` and `destination` such as a run's `skims` (by default `time_min`) or `modes` (by default `trips_per_h`). |
| `mode_shares(result, by=None, ...)` | The share of the trips of each mode: one bar, or one bar per value of `by` (a column of the `modes` table, such as `class_id` or `origin`). |
| `choice_tree(result, origin, destination, class_id=None, shown_routes=6, ...)` | The choice of one pair of zones as a tree: its trips, split by mode (each with its share, its logsum (its least cost for a mode by shortest routes, which has none) and its ASC when not 0; "ASC differs by class" when the classes added differ), then by route (each with its probability and time; the `shown_routes` likeliest, the others together), every branch as thick as its trips. |
| `convergence(result, ...)` | The gap of a run against its iterations, on a logarithmic axis, one line per loop of its `iterations` table (a mode's, or `modes`, the mode loop). |
| `run_convergence(result, ...)` | The convergence of `omn.run`: the mode loop (the mode gap and the car's gap at each mode iteration) beside the car's gap over the iterations of its last assignment, each stopping gap as a dashed line. |
| `lorenz(values, weights=None, ...)` | The Lorenz curve of a value over zones (`omn.accessibility.lorenz`) with the line of equality and its Gini coefficient in the legend; several calls on one `ax` draw several curves (see [Accessibility](accessibility)). |
| `theme()` | Gives every matplotlib figure drawn after it the look of these figures (the paper theme), for figures drawn beside them. |

## Examples from a run of DOTNET

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit, route_set="fixed")

omn.plot.flows(result, dotnet.network, mode="car", path="flows_car.png")
omn.plot.transit_lines(dotnet.transit, result, dotnet.network, color="riders", path="transit_lines.png")
omn.plot.choice_tree(result, "z037", "z026", path="choice_tree.png")
omn.plot.run_convergence(result, path="run_convergence.png")
```

The run takes the route-based SUE for cars (`route_set="fixed"`: each pair's routes made once, at free-flow
times), so that its convergence below falls without the jumps of routes joining a set. The car flows: each
direction of a street a band as wide as its capacity and coloured by its volume over capacity:

```{image} _static/figures/plot_flows_car.png
:alt: The car flows of the DOTNET run, as bands by capacity coloured by volume over capacity.
```

The transit lines, each as wide as its kind of service and coloured by its riders per hour (the most on a stretch
between two stops 1 475):

```{image} _static/figures/plot_transit_lines.png
:alt: The transit lines of DOTNET after the run, by riders per hour.
```

The choice of one pair, from zone `z037` to zone `z026`: of its 149 trips per hour, 48.2 % by car and 51.6 % by
bike, each over six routes:

```{image} _static/figures/plot_choice_tree.png
:alt: The choice tree of the pair z037 to z026: modes by share and logsum or least cost, then routes by probability.
```

The convergence of the run: the mode gap fell under 0.005 at the fourth mode iteration. On the right, the
residual of the car route flows over the iterations of the last car assignment, the route-based SUE: it falls
steadily and stops under 0.0001. (Under the link-based SUE, the default, it jumps up at the iterations where new
routes join the sets, each time the residual has fallen under `search_gap`.)

```{image} _static/figures/plot_run_convergence.png
:alt: The convergence of the DOTNET run: the mode loop, and the car assignment of its last iteration.
```
