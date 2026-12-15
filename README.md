# openmobinet

openmobinet is a static, multimodal network model for strategic transport planning and for teaching it. Cars,
bikes, walkers and frequency-based transit are assigned to a network, and travellers choose among the modes by a
nested logit model whose costs come from those assignments. It is written for planners and for students and
teachers of transport network modelling. The methods are written in Python with numpy, so that they can be read and
changed; the searches on the graph (trees of shortest routes, the cheapest routes of a pair of zones, the optimal strategies
of transit) run in a compiled core written in Rust, in parallel on the processor's cores. Its manual is at
https://openmobinet.github.io.

## Install

```
pip install openmobinet
```

Wheels are published for Linux, macOS and Windows. openmobinet needs Python 3.11 or later.

## A first run

This script runs the built-in case DOTNET, a synthetic city, with its own classes of travellers, its transit lines
and the default settings, then writes an interactive map and a figure of the mode shares:

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit)
print(result.summary())
result.map("dotnet.html")
omn.plot.mode_shares(result, by="class_id", path="dotnet_mode_shares.png")
```

It prints what the run found (shortened here), then the address of each file it wrote:

```
                       quantity     mode          value         unit
0                         trips      car   17942.703374      trips/h
1                         share      car      44.947778            %
2               hours travelled      car    3235.831806          h/h
3          kilometres travelled      car  121330.684544         km/h
4           mean time of a trip      car      10.820549          min
...
16                        share  transit       23.95344            %
...
19                  gap of cars                 0.00007
20                     mode gap                0.000636
21        mode loop: iterations                       5
22        mode loop: stopped by                mode_gap
...
26                     run time                  1.2556            s
Map written: file:///.../dotnet.html
Figure saved: file:///.../dotnet_mode_shares.png
```

As an example of the time it takes: on a MacBook Pro (16-inch, 2023) with an Apple M2 Pro processor of 12 cores
and 32 GB of memory, the run itself took 1.3 seconds and the whole script, with the import, the map and the figure,
3.0 seconds. On other machines the times differ somewhat; similar machines should give similar times. The map is one HTML file
that opens from disk in any current browser, with no server and no network connection. In a Jupyter notebook the
figure shows below its cell; in a script, call `matplotlib.pyplot.show()`.

## What is in it

- **Assignment of cars, bikes and walkers** (`omn.assign`): all-or-nothing; the deterministic user equilibrium (DUE) of cars, with
  link times that rise with flow by the Bureau of Public Roads function, found by the method of successive
  averages, by Frank-Wolfe or by biconjugate Frank-Wolfe (the default); the system optimum; and logit route choice
  (the plain or the path-size logit) among each pair's routes, made to differ by a penalty on the links that the
  routes found before take, which under congestion is the stochastic user equilibrium (SUE): route-based, on each
  pair's routes found once at free-flow costs, or link-based, on sets that start from a few routes found at
  free-flow costs and gain each pair's cheapest route at the costs of the iterations. By default cars are at the link-based SUE, bikes spread over their routes by the logit,
  walkers take their shortest path (all-or-nothing) and transit is assigned by optimal strategies.
- **Transit by frequency** (`omn.assign_transit`): optimal strategies (the default), or the logit among each pair's
  transit routes. The cost of a journey is the sum of its parts: the access walk, the first wait, the time in
  vehicles, the transfer walks and waits, the transfers, the egress walk and the fares.
- **The choice of mode** (`omn.run`): a nested logit in which each mode whose routes are chosen by a logit is priced
  by the logsum of its routes' costs, and a mode by shortest routes (cars under the DUE, walking) by the cost of its
  cheapest route, to which the choice adds the mode's alternative-specific constant; the mode shares and the car
  equilibrium are found together by a loop of steps (`mode_step`: a constant step, or successive averages).
- **Costs** per class of travellers (`omn.Classes`): the sum of coefficient times attribute, with times in minutes
  and money in euros. Skims (`omn.skim`) give the cost, the logsum, the time and the length between every two zones.
  Converters (`omn.convert`) read the TNTP files of the Transportation Networks for Research and GMNS Plus folders.
- **Analysis add-ons**, made for teaching: accessibility (`omn.accessibility`: the contour, gravity and logsum
  measures, the Lorenz curve and the Gini coefficient), appraisal (`omn.appraisal`: the rule of half, the hours,
  kilometres and emissions of a run, net present value and benefit-cost ratio, a weighted score over several
  criteria, the zones that win or lose) and optimisation (`omn.optimize`: which projects to build, by a genetic
  algorithm within a budget or by NSGA-II over several objectives; both are metaheuristics over any fitness the user
  writes).

A run returns a `Result` whose tables are pandas data frames: `links` (per link and mode: the flow, the time and
the volume over capacity), `link_classes` (the flow and cost per link and class), `skims` (per pair of zones, class
and mode: the cost of the cheapest route and the logsum over the routes, the time, and the length by road, or by
transit the parts of a journey and the optimal strategy's expected cost and parts), `routes` (the routes of a logit,
each with its probability and flow), `lines` (per transit line and stop: the boardings, the alightings and the riders
per hour to the next stop), `modes` (per demand row and mode: the logsum, the ASC, the share and the trips per
hour) and `iterations` (the gap at each iteration). Its `record` holds
the settings used, every warning with its count and what the run found; `summary()` shows the main numbers, and
`save(folder)` writes the tables as Parquet files and the record as a TOML file.

`result.map(path)` writes the interactive map: each mode's links as ribbons by flow, volume over capacity, time or
any link column, the transit lines with their riders per hour, the zones, and the routes of every mode between the
busiest pairs of zones. `network.map(path)` draws a network before a run. `omn.plot` draws matplotlib figures: a
network by any column as colour and width, zones filled by a value, desire lines, routes, one mode's flows, the
transit lines, an origin-destination matrix, the mode shares, the choice of one pair of zones as a tree, volume
over capacity, and the convergence of a run.

## The built-in cases

`omn.case("dotnet")` and `omn.case("delft")` are made from the example cases of openmobisim, version 2 (Zenodo,
[doi:10.5281/zenodo.24585967](https://doi.org/10.5281/zenodo.24585967)): the points where trips start and end are
grouped into at most 50 zones, the trips that depart within one hour are counted per pair of zones, class and set of
modes, and each transit line's headway is the timetable's mean over two hours. `case.source` says where each table
comes from, and the file `LICENCE.md` in each case's folder under `openmobinet/data/cases/` gives the licences.

- **DOTNET**, a synthetic city: 408 links, 41 zones, 14 transit lines, 4 classes and 39 919 trips per hour. Its
  network, timetable, trips and settings were made for the example cases; licence CC BY 4.0. Credit: "DOTNET, a
  synthetic city, CC BY 4.0".
- **Delft**, the city in the Netherlands: 88 878 links, 50 zones, 96 transit lines, 7 classes and 37 649 trips per
  hour. Its network is from OpenStreetMap (ODbL 1.0, © OpenStreetMap contributors) and its timetable from the
  Dutch national GTFS feed (CC0 1.0); its trips, made from the Global Human Settlement Layer and the motorway counts
  of Rijkswaterstaat, and its settings were made for the example cases (CC BY 4.0). Credit: "© OpenStreetMap
  contributors", shown in the footer of its interactive maps.

## openmobisim and further reading

openmobinet is the static sibling of the dynamic simulator [openmobisim](https://github.com/bahmanmdd/openmobisim).
It shares openmobisim's table names, parameter names and classes of travellers, but none of its code, and it does
not need openmobisim to run.

- [PARAMETERS.md](https://github.com/openmobisim/openmobinet/blob/main/PARAMETERS.md) lists every parameter with
  its unit, its default value and where that value comes from.
- The [manual](https://openmobinet.github.io) explains every method, its settings and its tests, and compares the
  three methods of user equilibrium on five networks whose equilibrium is known.
- The manual's [guides](https://openmobinet.github.io/guides.html) give a path through it, the common tasks and the
  usual mistakes; its page [Functions](https://openmobinet.github.io/reference.html) lists every public function.
- The docstrings of the functions (for example `help(omn.run)`) give their settings and the columns of their tables.

## Licence

openmobinet is licensed under the Apache License, Version 2.0: see `LICENSE` and `NOTICE`.
