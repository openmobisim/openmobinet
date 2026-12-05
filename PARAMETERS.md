# Parameters

Every parameter of openmobinet, with its unit, its default value, where that value comes from and the test that reads it.

| Parameter | Unit | Default | Source | Test |
|---|---|---|---|---|
| bike_speed | km/h | 15 | openmobisim's default speed of a bike on a link without its own | tests/test_costs.py |
| walk_speed | km/h | 4.8 | openmobisim's default walking speed | tests/test_costs.py |
| routes | none | car and walk `least_cost`, bike `logit`, transit `strategies` | car, bike, walk: all of a pair's trips on its least-cost route (`least_cost`), or spread over its routes by a logit model (`logit`). Transit: optimal strategies (`strategies`), or the logit among the pair's routes (`logit`) | tests/test_assign.py, tests/test_transit_routes.py |
| congestion | true/false | true for cars | whether car link times rise with flow; bike and walk times never do | tests/test_assign.py |
| threads | threads | 0 (one per core) | a run uses at most one thread per core, whatever is asked; results are identical at any number | tests/test_assign.py |
| method | none | `biconjugate_frank_wolfe` | how the equilibrium of cars is found: `biconjugate_frank_wolfe`, the best step towards a conjugate point (Mitradjieva and Lindberg 2013), which reaches a gap of 0.0001 on both built-in cases where `frank_wolfe`, Frank and Wolfe's best step on the line, does not on one of them in 500 iterations; or `msa`, successive averages, which is always used when classes count as different numbers of cars | tests/test_equilibrium.py |
| objective | none | `user` | the user equilibrium, or `system`: the system optimum | tests/test_equilibrium.py |
| bpr_alpha | none | 0.15 | Bureau of Public Roads (1964); a link's own `bpr_alpha` wins | tests/test_equilibrium.py |
| bpr_beta | none | 4 | Bureau of Public Roads (1964); a link's own `bpr_beta` wins | tests/test_equilibrium.py |
| max_iterations | iterations | 500 | the most iterations of an equilibrium | tests/test_equilibrium.py |
| max_seconds | s | 3 600 | the most seconds of an equilibrium. Its loop stops at the first of three: the gap reached, `max_iterations`, `max_seconds`; the record says which (`stopped_by`). A run stopped by its time depends on the machine | tests/test_equilibrium.py |
| gap | none | 0.0001 | the relative gap at which an equilibrium stops; under logit routes the residual of the route flows | tests/test_equilibrium.py |
| nest_scale | cost | 0.5 | openmobisim's scale of the route logit, mu; 1 / mu is often written theta | tests/test_logit.py, tests/test_transit_routes.py |
| max_routes | routes | 6 | the size of a pair's route set, its cheapest loopless routes at free-flow cost; among routes of equal cost at the last place the choice is fixed but follows no rule to rely on. Transit under `routes = "logit"`: its cheapest routes at the class's costs, none of them at one stop twice | tests/test_logit.py, tests/test_transit_routes.py |
| step_exponent | none | 0.75 | the route flows of a stochastic equilibrium move by 1 / (n + 1) to this power: 1 is successive averages, a smaller value takes larger steps, above 1 the steps die out before the equilibrium is reached. 0.75 is openmobisim's value; on the two built-in cases it reaches a residual of 0.0001 in 143 and 21 iterations, where 1 needs more than 2 000 and 146. Any value above 0.5 and up to 1 converges (the steps sum to infinity, their squares do not) | tests/test_logit.py |
| wait_factor | none | 0.5 | the wait at a stop is this times the combined headway of the lines waited for (optimal strategies), or times the headway of the line boarded (the logit among routes): 0.5 for vehicles at regular intervals (Spiess and Florian 1989) | tests/test_transit.py, tests/test_transit_routes.py |
| mode_iterations | iterations | 50 | the most iterations of the mode loop of `run` | tests/test_run.py |
| mode_gap | none | 0.005 | the mode gap at which the mode loop of `run` stops: the trips its shares leave in another mode than the shares at its costs would, over all trips (0.005: half a percent). Chosen where the gap stops falling fast on the two built-in cases, after 1 to 5 iterations, the mode shares then within 0.2 percentage points of those after 100 iterations; a smaller gap and more iterations go further, slowly (successive averages). Where a class prices the path size of car routes (`car_ln_path_size`), the cheapest routes of a pair can change from one iteration to the next and the gap then stops falling near 0.0005 (the built-in case DOTNET) | tests/test_run.py |
| stop_gap_max | m | 1 500 | a stop farther than this from every node of a walk link is not joined to the network: vehicles pass it, nobody boards or alights there. the value of openmobisim's limit on the walk to a stop (El-Geneidy and others 2014: 85 % of walks to commuter rail are under 1 259 m) | tests/test_transit.py |
