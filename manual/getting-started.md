# Getting started

## Install

openmobinet is installed from the Python Package Index with one line:

```
pip install openmobinet
```

It needs Python 3.11 or later. Wheels are published for Linux, macOS and Windows, so nothing is compiled on the
user's machine. The package brings its own dependencies (numpy, pandas, pyarrow, networkx and matplotlib) and the two
built-in cases, DOTNET and Delft.

## A first run

This script runs the built-in case DOTNET, a synthetic city, with its own classes of travellers, its transit lines
and the default settings; it prints what the run found, writes an interactive map and saves a figure of the mode
shares:

```python
import openmobinet as omn

dotnet = omn.case("dotnet")
result = omn.run(dotnet.network, dotnet.demand, dotnet.classes, dotnet.transit)
print(result.summary())
result.map("dotnet.html")
omn.plot.mode_shares(result, by="class_id", path="dotnet_mode_shares.png")
```

`omn.case("dotnet")` reads the case: its network (nodes, links and zones), its demand (trips per hour between
zones, per class of travellers and set of modes they may use), its classes (the cost coefficients of each class) and
its transit lines. `omn.run` shares each demand row's trips among the modes it names by a nested logit model and
assigns each mode its trips: by default cars at the link-based stochastic user equilibrium (SUE), bikes by the
stochastic assignment (logit, without congestion), walkers on their shortest path (all-or-nothing) and transit by
optimal strategies. The page [The choice of mode](mode-choice) explains the loop, and [Assignments](assignments)
each way of assigning a mode.

**The run times in this manual.** Every run time this manual gives was measured on one laptop: a MacBook Pro
(16-inch, 2023) with an Apple M2 Pro processor of 12 cores (8 performance and 4 efficiency cores) and 32 GB of
memory, under macOS 27, with Python 3.13 and the default `threads` setting (one thread per core). They are given
for context and for comparisons between runs: on your machine the times will differ, and similar machines should
give similar times.

### What it prints

The run prints its summary (shortened here; the full table has 27 rows), then the address of each file it wrote:

```
                       quantity     mode          value         unit
0                         trips      car   17942.703374      trips/h
1                         share      car      44.947778            %
2               hours travelled      car    3235.831806          h/h
3          kilometres travelled      car  121330.684544         km/h
4           mean time of a trip      car      10.820549          min
...
15                        trips  transit    9561.973729      trips/h
16                        share  transit       23.95344            %
17          mean time of a trip  transit       18.05306          min
18                    boardings  transit   16773.801304  boardings/h
19                  gap of cars                 0.00007
20                     mode gap                0.000636
21        mode loop: iterations                       5
22        mode loop: stopped by                mode_gap
23        trips inside one zone                     0.0      trips/h
24        trips without a route                     0.0      trips/h
25  car equilibrium: stopped by      car            gap
26                     run time                  1.2556            s
Map written: file:///.../dotnet.html
Figure saved: file:///.../dotnet_mode_shares.png
```

Of the 39 919 trips per hour of DOTNET, 17 943 go by car (44.9 %), 12 282 by bike (30.8 %), 132 on foot (0.3 %)
and 9 562 by transit (24.0 %). The hours travelled per hour are the vehicle hours (for walkers the person hours)
spent on the links in one hour; the mean time of a trip is in minutes. The gap of cars is the residual of the car
route flows when the last car assignment stopped (0.000070, under the default 0.0001); the mode gap is the sum over
the demand rows and their modes of the trips the mode loop would still move, divided by the trips that have a choice
of mode, so that each trip that would change mode counts twice (0.000636, under the default 0.001: about 0.03 % of
those trips would change mode); the loop stopped after 5 iterations because it reached that gap. [Reading results](results) explains every row.

As an example of the time it takes: on the laptop named above, the run itself took 1.3 seconds and the whole script, with the import, the map and the figure, 3.0 seconds.

### The figure

`omn.plot.mode_shares` draws a result of the model: the choice of mode, here one bar per class of travellers. A
class is a group of travellers with cost coefficients and trips of their own (the trips per hour are at the right
of each bar); the modes a trip may use are given by its demand row. In DOTNET every trip of a class has the same
modes available, and the class is named by them, all but walking, which is open to every class: `bike-transit` may
bike, walk or ride transit; `car-transit` may drive, walk or ride transit; `car-bike-transit` may use all four;
`transit` may only walk or ride transit. The bar splits the class's trips by the mode the nested logit sends them
by, at the costs the run found: of the 9 700 trips per hour of `bike-transit`, 84.7 % go by bike. So the figure
shows not which modes a class may use (its name says that) but how it uses them; with other costs or coefficients
the bars change:

```{image} _static/figures/first_run_mode_shares.png
:alt: The mode shares of the DOTNET run, one bar per class of travellers.
```

In a Jupyter notebook the figure shows below its cell. In a script it is saved at `path`, and it shows on the
screen when the script calls `matplotlib.pyplot.show()`. [Figures](figures) lists every figure of `omn.plot`.

### The map

`result.map("dotnet.html")` writes the interactive map: one HTML file of about 0.7 megabytes that holds its data,
its style and its script, and opens from disk in any current browser, with no server and no network connection.
To open it, click the address printed after `Map written:` (many terminals and every notebook make it a link), or
open the file from the file manager or with the browser's own "Open File". It opens on the car links, each a
ribbon as wide as its flow and coloured by its volume over capacity; the panel on the right chooses the mode, the
colour and the width, picks two zones to see the routes of every mode between them, and shows the row of any link
or zone clicked. [The interactive map](map) describes it in full.

## Where to go next

- [Guides](guides) gives a path through the manual, the common tasks with the page that explains each, and the
  usual mistakes with how to notice them.
- [The tables](tables) gives every column of the input tables, and [The built-in cases](cases) the two cases that
  come with the package and the converters of other formats.
- [Classes and costs](classes-and-costs) explains how every cost is made, and [Assignments](assignments) how each
  mode is assigned, with the advantages and disadvantages of each assignment.
- [Changing a network](changing-a-network) shows how to close a link or change a capacity and compare two runs.
- [Parameters](parameters) lists every setting with its unit and default value.
- The docstrings of the functions (for example `help(omn.run)`) give their settings and the columns of their
  tables.
