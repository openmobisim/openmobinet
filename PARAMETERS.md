# Parameters

Every parameter of openmobinet, with its unit, its default value, where that value comes from and the test that reads it.

| Parameter | Unit | Default | Source | Test |
|---|---|---|---|---|
| bike_speed | km/h | 15 | openmobisim's default speed of a bike on a link without its own | tests/test_costs.py |
| walk_speed | km/h | 4.8 | openmobisim's default walking speed | tests/test_costs.py |
| routes | none | car and walk `least_cost`, bike `logit` | all of a pair's trips on its least-cost route, or spread over its routes by a logit model | tests/test_assign.py |
| congestion | true/false | true for cars | whether car link times rise with flow; bike and walk times never do | tests/test_assign.py |
| threads | threads | 0 (one per core) | a run uses at most one thread per core, whatever is asked; results are identical at any number | tests/test_assign.py |
| method | none | `frank_wolfe` | how the equilibrium of cars is found: Frank and Wolfe's best step on the line; `biconjugate_frank_wolfe`, the same towards a conjugate point (Mitradjieva and Lindberg 2013); or `msa`, successive averages, which is always used when classes count as different numbers of cars | tests/test_equilibrium.py |
| objective | none | `user` | the user equilibrium, or `system`: the system optimum | tests/test_equilibrium.py |
| bpr_alpha | none | 0.15 | Bureau of Public Roads (1964); a link's own `bpr_alpha` wins | tests/test_equilibrium.py |
| bpr_beta | none | 4 | Bureau of Public Roads (1964); a link's own `bpr_beta` wins | tests/test_equilibrium.py |
| max_iterations | iterations | 500 | the most iterations of an equilibrium | tests/test_equilibrium.py |
| gap | none | 0.0001 | the relative gap at which an equilibrium stops | tests/test_equilibrium.py |
