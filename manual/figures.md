# Figures

`omn.plot` draws matplotlib figures of a network, of a demand and of a run's results. Each function draws on the
axes `ax` (new axes when none is given) and returns them, so that several can be drawn on one set of axes; with
`path` the figure is also saved there, its suffix giving the format (`.png`, `.svg`, `.pdf`), and the file's
address is printed. In a Jupyter notebook each figure shows below its cell; in a script, they show when it calls
`matplotlib.pyplot.show()`.

Positions in longitude and latitude are drawn so that a metre is as long east as north; positions in metres with
equal axes. The colours are openmobisim's: numbers by two ramps, `openmobinet_volume` (light to dark blue) for
flows and other volumes and `openmobinet_delay` (teal, gold, red, dark red) for ratios such as volume over
capacity; every `cmap` argument takes these two names or any matplotlib colour map. Each mode has its colour (car
red, bike teal, walk gold, transit blue).

| Function | What it draws |
|---|---|
| `network(network, color=None, width=None, mode=None, values=None, zones=False, ...)` | A network's links, each beside its centre line so that the two directions lie side by side, coloured and as wide as a link column or a Series by `link_id` (looked up first in `values`, such as a result's `links`); with `zones=True`, the zones' outlines, centroids and zones on nodes. |
| `zones(network, values, ...)` | Each zone filled by a value: a Series by `zone_id` or a column of the zones table. |
| `desire_lines(demand, network, ...)` | One straight line per pair of zones with trips, both directions added, as wide as its trips per hour. |
| `routes(network, routes, ...)` | The routes of a routes table (its `links` column), one colour each, over the network in grey. |
| `flows(result, network, mode="car", color=None, ...)` | One mode's links of a run as bands as wide as their flow, coloured by volume over capacity (cars with a capacity) or flow, or by `color`. |
| `volume_capacity(result, ...)` | How many car links carry each ratio of volume over capacity, connectors left out, with a line at 1. |
| `transit_lines(transit, result=None, network=None, ...)` | The transit lines, each kind of service in its colour, each stretch between two stops as wide as its riders per hour after a run (before one, its vehicles per hour); stops sized by their boardings. |
| `od_matrix(table, value=None, mode=None, class_id=None, ...)` | An origin-destination matrix as a coloured grid: the trips of a `Demand`, or a value of a table with `origin` and `destination` such as a run's `skims` (by default `time_min`) or `modes` (by default `trips_per_h`). |
| `mode_shares(result, by=None, ...)` | The share of the trips of each mode: one bar, or one bar per value of `by` (a column of the `modes` table, such as `class_id` or `origin`). |
| `choice_tree(result, origin, destination, class_id=None, max_routes=6, ...)` | The choice of one pair of zones as a tree: its trips, split by mode (each with its share, its logsum and its ASC when not 0; "ASC differs by class" when the classes added differ), then by route (each with its probability and time), every branch as thick as its trips. |
| `convergence(result, ...)` | The gap of a run against its iterations, on a logarithmic axis, one line per model. |
| `run_convergence(result, ...)` | The convergence of `omn.run`: the mode loop (the mode gap and the car's gap at each mode iteration) beside the car's gap over the iterations of its last assignment, each stopping gap as a dashed line. |
| `lorenz(values, weights=None, ...)` | The Lorenz curve of a value over zones (`omn.accessibility.lorenz`) with the line of equality and its Gini coefficient in the legend; several calls on one `ax` draw several curves (see [Accessibility](accessibility)). |
| `theme()` | Gives every matplotlib figure drawn after it the look of these figures (the paper theme), for figures drawn beside them. |

## Examples from a run of DOTNET

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit)

omn.plot.flows(result, dotnet.network, mode="car", path="flows_car.png")
omn.plot.transit_lines(dotnet.transit, result, dotnet.network, path="transit_lines.png")
omn.plot.choice_tree(result, "z037", "z026", path="choice_tree.png")
omn.plot.run_convergence(result, path="run_convergence.png")
```

The car flows: each link a band as wide as its flow (the widest 2 481 vehicles per hour) and coloured by its
volume over capacity:

```{image} _static/figures/plot_flows_car.png
:alt: The car flows of the DOTNET run, as bands by flow coloured by volume over capacity.
```

The transit lines, by kind of service, each as wide as its riders per hour (the widest 1 485):

```{image} _static/figures/plot_transit_lines.png
:alt: The transit lines of DOTNET after the run, by riders per hour.
```

The choice of one pair, from zone `z037` to zone `z026`: of its 149 trips per hour, 48.5 % by car over three
routes and 51.3 % by bike over six:

```{image} _static/figures/plot_choice_tree.png
:alt: The choice tree of the pair z037 to z026: modes by share and logsum, then routes by probability.
```

The convergence of the run: the mode gap fell under 0.005 at the fifth mode iteration. On the right, the residual
of the car route flows over the iterations of the last car assignment, the link-based SUE: it jumps up at the
iterations where new routes joined the sets (each time the residual had fallen under `search_gap`, 0.001; the plot
shows the residual after they joined), and stops under 0.0001:

```{image} _static/figures/plot_run_convergence.png
:alt: The convergence of the DOTNET run: the mode loop, and the car assignment of its last iteration.
```
