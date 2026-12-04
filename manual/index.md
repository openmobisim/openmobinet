# openmobinet

openmobinet is a static, multimodal network model for strategic planning and for teaching it: cars, bikes, walkers
and frequency-based transit are assigned to a network, modes are chosen by a logit model, and the results feed
accessibility, appraisal, resilience and network design studies. It is in development, and this manual will grow
with it.

## Validation and performance

- [The user equilibrium of cars](benchmarks): the three methods (successive averages, Frank-Wolfe, biconjugate
  Frank-Wolfe) on five networks whose equilibrium is known: how close each run's link flows are to the known
  flows when it stops, what stopped it, and how long it took.

```{toctree}
:hidden:
:caption: Validation and performance

benchmarks
```
