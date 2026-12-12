# The methods and their tests

openmobinet's test suite, in the folder `tests/` of the repository, holds 43 files of 1 124 test functions, run with
`pytest`. Its rule is that no expected value is the package's own output: every value a test compares with comes
from theory, from a derivation by hand, from a published result, from another tool (networkx, or a brute force
written in the test), or from a property that must hold (conservation of flow, a bound, the same result at any
number of threads). There are two kinds:

- **Tests** check one rule of the code, mostly on small networks whose answer is worked out by hand or found by
  another tool.
- **Validation tests** check a method against a benchmark network with a published or known result: the Braess
  example, Sioux Falls, and the example network of [Spiess and Florian (1989)](#spiess-florian-1989); and, for the routes of the car
  equilibria, Sioux Falls and the two built-in cases against networkx's shortest routes. They carry the pytest marker
  `validation` (`pytest -m validation` runs them alone). The page [The user equilibrium of cars](benchmarks) adds
  five networks of the Transportation Networks for Research, run in full.

## Validation tests

| Method | Benchmark | What is compared | Tolerance |
|---|---|---|---|
| DUE (`frank_wolfe`, `biconjugate_frank_wolfe`) | The Braess example ([Braess 1968](#braess-1968)): two routes, each of a link of cost $1 + 10x$ and a link of cost $50 + x$, joined by a bridge of cost $10 + x$; 6 vehicles per hour | Without the bridge: 3 vehicles per hour on each route at a cost of 84. With it: link flows $51/13$, $27/13$, $27/13$, $51/13$ and $24/13$ on the bridge, at a cost of $1200/13 = 92.31$ for every pair; equilibria derived by hand in the test | relative $10^{-6}$ |
| Routes of the DUE (`routes_between`), all three methods | The Braess example | Route flows $27/13$, $27/13$, $24/13$, each route at $1200/13$ | relative $10^{-6}$ |
| System optimum | The Braess example | The two outer routes carry 3 each, the bridge none, a total of 504 vehicle minutes; the ratio of the equilibrium's total to the optimum's is $100/91$ | relative $10^{-6}$ to $10^{-4}$ |
| DUE, `frank_wolfe` | Sioux Falls ([Transportation Networks for Research](#tntp)) | Beckmann's objective at the published flows equals the published optimum, 42.313 352 871 074 4 hundred thousand vehicle minutes (the file's times read as minutes, as is usual; [The built-in cases](cases) says more); the objective of every iteration stays above it and the iteration's lower bound below it; the largest relative difference of a link's flow from the published flow is under 0.25 % after 1 000 iterations and under 0.01 % after 30 000 | relative $10^{-9}$ for the objective |
| DUE, `biconjugate_frank_wolfe` | Sioux Falls | Its largest link difference from the published flows is below Frank and Wolfe's after 1 000 and 10 000 iterations, and under 0.01 % after 10 000; it needs fewer iterations than Frank and Wolfe to a gap of 0.0001 | as stated |
| DUE, `msa` | Sioux Falls | In two tiers: the gap after 5 000 iterations is below the gap of the first, and under 0.001 | as stated |
| SUE, route-based, all three methods | Sioux Falls | The three methods' link flows agree more closely at a residual of $10^{-7}$ than at $10^{-3}$, within $10^{-6}$ of the largest flow | as stated |
| Routes of the DUE (`biconjugate_frank_wolfe`) and of the link-based SUE | Sioux Falls, DOTNET and Delft | Every pair and class whose car trips all take one route takes a shortest route, by networkx's Dijkstra, at the link times its route was chosen at: for the DUE those of the iteration before the last (whose load was the last to get a weight), for the link-based SUE the final times (its last search); each run stopped by its gap | relative $10^{-12}$ |
| Optimal strategies (the compiled search) | The example network of [Spiess and Florian (1989)](#spiess-florian-1989), four lines | The expected time from O to D, 27.75 minutes, from Y to D, 11.5 minutes, and from line 2 at X, 17.5 minutes; the volume on each of the six line segments per traveller (0.5, 0.5, 0.5, 0, 1/12, 5/12), the paper's | times relative $10^{-12}$, volumes absolute $10^{-12}$ |
| Optimal strategies (`omn.assign_transit`) | The same network, as tables | The skims' `strategy_cost`, 27.75 minutes, and the lines' flows | relative $10^{-12}$ |
| Parts of a transit journey | The same network | The strategy's expected parts: 0 minutes walked to the first stop, 3 waited for the first line, 23.5 in vehicles, 0 walked between rides, 1.25 waited for later lines, 0.5 transfers, 0 walked from the last stop, no fare, 27.75 minutes in all: the paper's time, split into parts by hand from the paper's strategy | relative $10^{-12}$ |

## Tests, by method

| Method | What the tests check | Where the expected values come from |
|---|---|---|
| Reading the tables | Errors that name the table and column; identifiers as text; lengths filled by the straight line or the great circle; every warning counted under its name and shown once; copies and changes of a network; `check()` and `summary()` | Hand values on networks of two to four nodes |
| Classes | The coefficients' names, the time-only default, the TOML reader, refusals | The names of openmobisim's coefficients; hand values |
| Centroids and connectors (`connect`) | The nodes taken, the 250 m limit, no motorway node for cars, one connector for several modes | Distances worked out by hand on a 7 by 7 grid |
| Converters (TNTP, GMNS Plus) | Counts, units (miles to metres), first and through nodes, positions, demand | The TNTP files' own headers and lines of Sioux Falls; the GMNS Plus copy of Sioux Falls against the TNTP converter |
| Link costs | Free-flow times from speeds and times, the delay function, the class's sum of coefficient times attribute, tolls, barred links | Hand values on a network of two nodes |
| Trees of cheapest routes, skims | Least costs, the routes loaded, routes arc by arc, no route through a closed node | networkx (Dijkstra) on 20 random graphs; networkx on Sioux Falls, and on DOTNET for car, bike and walk; hand values on small networks; conservation of flow |
| All-or-nothing | Link flows, trips without a route, classes, the record | Hand values; on Sioux Falls, the vehicle minutes against networkx's least times, and conservation at every node |
| DUE (`msa`, `frank_wolfe`, `biconjugate_frank_wolfe`) | The equilibrium of two parallel links, the gap, tolls, classes of different car equivalents, links without a capacity, the stopping rules | Hand values and roots of the equilibrium condition found by bisection in the test; successive averages in two tiers (the error after 10 000 iterations below that after 100, and small); for the biconjugate method, the conjugacy its definition asks ([Mitradjieva and Lindberg 2013](#mitradjieva-lindberg-2013)) |
| System optimum | Two links at equal marginal times; the objective is the total time; the total is below the equilibrium's | Bisection roots; hand formulas |
| Routes behind a DUE | The weights of the loadings, route flows that add up to the trips and give back the link flows | Hand values; properties |
| Route sets (`max_routes`, `link_penalty`, `path_size_penalty`) | The cheapest loopless routes; which route a penalty takes | networkx's `shortest_simple_paths` on 20 random graphs; a network made so that the penalty's choice is known by hand; a brute force over every loopless route of a 4 by 4 grid |
| Logit loading and path size | Path sizes, shares, logsums, the plain and the path-size logit | Closed forms: three routes of 6 km (path sizes 5/6, 5/6, 1; shares 5/16, 5/16, 6/16), the binary logit |
| SUE, route-based | The fixed point of two links, the steps of successive averages, the residual, Fisk's objective | A bisection root; the slope of Fisk's objective against its derivative by finite differences; Fisk's objective never rises under Frank and Wolfe |
| SUE, link-based (`search_gap`, `search_routes`, `seed_routes`) | The fixed point, the routes that join and when, every route found keeping its flow | A nested bisection root; hand values; on Sioux Falls, each pair's cheapest route at the final times is in its set (against networkx) |
| Optimal strategies | Expected costs and volumes, common lines, the wait factor, a class's barred links on its walks | A brute force written in the test (every subset of lines at every stop) on 30 random sets of lines; closed forms of common lines; hand values of one-transfer journeys with every part priced |
| Logit transit routes | The cheapest routes, never at one stop twice; shares and logsums; a class's barred links on its walks | Closed forms on two lines; a brute force that lists every route on small random networks; hand sums |
| The choice of mode (`omn.run`) | The fixed point of the mode loop, the mode gap and the steps, the nested logit, which routes price each mode | A bisection root; closed forms of the logit and the nested logit; a loop worked by hand |
| The interactive map | The page's data read back: positions, flows, zones, journeys, the names of the assignments; a self-contained file | Hand values and the tables the page was written from |
| Figures | What is drawn, sizes and colours | Counts and areas by hand; openmobisim's colours |
| Accessibility (an add-on) | The contour, gravity and logsum measures (a pair at the threshold, a zone's own opportunities, a pair without a route, the opportunities in the logsum, its unit, zones far away), each class and mode apart, the warnings; the Gini coefficient and the Lorenz curve, with and without weights | Hand values on three zones; on DOTNET, the contour against networkx's least times; the Gini coefficient against its sorted formula and against the mean difference over every pair written in the test, and twice the area under the Lorenz curve by trapezoids |
| Appraisal (an add-on) | Vehicle hours, kilometres and emissions (one factor, a factor by speed, connectors apart, a link the network lacks, a factor that is not a number); the rule of half per market (its benefit, in euros by the class's money coefficient, a price rise, only pairs of two different inside zones, a market without a route, the system optimum refused); the price of a market on a run: cars and bikes on logit routes, transit by optimal strategies; net present value and benefit-cost ratio (constant amounts, year by year, residual value, a rate of zero); the weighted score; winners and losers | Hand values; on a run of four modes, the route costs weighted by the logit's closed-form probabilities and the optimal strategy's expected cost of two common lines; the rule of half of two runs against the two-zone fixed points of car and bike found by bisection in the test, in two tiers of the mode loop's iterations; a run against itself gains nothing; the present value of an annuity by its closed form; the weighted score on Rietveld's (2013) Table 14.4 |
| Optimisation (an add-on) | The genetic algorithm finds the best selection of 12 projects within a budget, with synergies between projects, without a budget, and with a penalty too small to keep the budget; the penalty; a selection on the budget within it; elitism; each selection evaluated once; the first population, crossover, mutation and the tournament each by what they must or must not produce; the history and the columns of the tables; the seed; NSGA-II finds the Pareto front of 8 projects with and without a budget, and of 16 projects from 1.4 % of the selections; constrained domination, objectives by name, the fronts, the crowding distance, the survivors and the crowded tournament; a missing objective the worst; the warnings and the refusals | The best selection and the front by brute force in the test (every selection, with itertools); the penalty, constrained domination, the fronts, the crowding distance and the survivors by hand; the columns against their definitions computed in the test; a front of nine points worked out by hand |
| The manual's page Functions | The page is what the script writes from the docstrings now, and it names every public function, class, method and property | The docstrings themselves, read by `inspect` |
| The built-in cases | Zones, demand and transit lines | Recounted from the published trips and timetables of openmobisim's example cases (Zenodo), with readers written in the tests; file checksums |

Some tests compare one output of the package with another where that is the property to check: the GMNS Plus
converter with the TNTP converter on the same network, a transit skim's cost with the sum of its parts times the
coefficients, results saved and opened again, and every table at 1, 2 and 8 threads (results are identical at any
number of threads).
