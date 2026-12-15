"""The step of a stochastic user equilibrium (SUE) on Fisk's objective: Frank and Wolfe's line search and the
biconjugate point, for the route-based and the link-based SUE. Each expected value is theory, a root found in the
test, or Fisk's objective written out in the test.
"""

import math

import numpy as np
import pytest
from test_sue_link_based import TWO_LINKS, by_links, logit_root, parallel, run, shared_links

import openmobinet as omn
from openmobinet.assign import Problem, curvature, demand_rows, equilibrium, fixed_routes, logit_point, objective_slope, on_links, settings_of, whole
from openmobinet.graph import mode_graph


def test_frank_wolfe_reaches_the_sue_of_two_links_in_one_step():
    # The grown set starts with all 2 000 trips on link one; at the first iteration link two joins, and the
    # logit's target at those times (34 and 12 min) puts all but 1e-6 of the trips on it. The line from the flows
    # to the target is then the whole line of the pair's two flows, and the least of Fisk's objective on it is the
    # SUE (theory). The second iteration starts from the flows after that one step, and stops.
    result = run(parallel(TWO_LINKS, 2000.0), nest_scale=1.0, method="frank_wolfe", gap=0.0, max_iterations=2, seed_routes=0, cap_routes=0)
    assert by_links(result.routes, "flow")["one"] == pytest.approx(logit_root(TWO_LINKS, 2000.0, 1.0)["one"], rel=1e-9)


# Fisk's objective written out for the routes of `shared_links` (O -> A then ad1 or ad2, or the direct link od),
# with a toll of 2 euros on od, for two classes: `a` pays 1 per minute and weighs path sizes (b = -1); `b` pays 0.5
# per minute and 0.3 per euro, so the toll costs it 0.3 * 2 / 0.5 = 1.2 min. nest_scale = 0.7.
FREE_FLOW = {"oa": 4.0, "ad1": 8.0, "ad2": 8.5, "od": 13.0}
CAPACITY = {"ad1": 500.0, "ad2": 500.0}
PATH_SIZE = {"oa;ad1": 5 / 6, "oa;ad2": 5 / 6, "od": 1.0}  # (2 / 6) / 2 + 4 / 6 for the two routes by A
PER_MINUTE, LN_PATH_SIZE, TOLL_MIN = {"a": 1.0, "b": 0.5}, {"a": -1.0, "b": 0.0}, {"a": 0.0, "b": 1.2}
NEST_SCALE = 0.7
CLASSES = omn.Classes({"a": {"coefficients": {"car_drive_min": 1.0, "car_ln_path_size": -1.0}}, "b": {"coefficients": {"car_drive_min": 0.5, "car.toll": 0.3}}})


def fisk(flows, names, w=1.0):
    """Fisk's objective in minutes at the route flows `flows` (per class; `names` gives each route's links), every
    class counting as `w` cars: the sum over the links of the integral of their time from 0 to their flow in car
    equivalents X, t0 * X * (1 + 0.15 / 5 * (X / c) ** 4) (t0 * X without a capacity), over w; plus per class c
    its toll in minutes on the routes by od and (nest_scale / k_c) * sum over its routes of f * (ln f - 1 + b_c * ln
    PS)."""
    on_link = {link: 0.0 for link in FREE_FLOW}
    for c in flows:
        for name, f in zip(names[c], flows[c]):
            for link in name.split(";"):
                on_link[link] += w * f
    value = sum(FREE_FLOW[link] * x * (1 + 0.15 / 5 * (x / CAPACITY[link]) ** 4 if link in CAPACITY else 1.0) for link, x in on_link.items()) / w
    for c in flows:
        for name, f in zip(names[c], flows[c]):
            value += f * TOLL_MIN[c] * ("od" in name.split(";")) + NEST_SCALE / PER_MINUTE[c] * f * (math.log(f) - 1 + LN_PATH_SIZE[c] * math.log(PATH_SIZE[name]))
    return value


def two_classes(classes=CLASSES):
    """The case: 1 200 veh/h of class a and 800 of class b from O to D, and its graph and demand rows."""
    case = shared_links()
    network = case.network.with_column("toll", [0.0, 0.0, 0.0, 2.0])
    table = case.demand.table.iloc[[0, 0]].assign(class_id=["a", "b"], trips_per_h=[1200.0, 800.0])
    demand = omn.Demand.from_table(table, network)
    graph = mode_graph(network, "car")
    rows, _, _ = demand_rows(demand, classes, "car", graph, {})
    return network, graph, rows


def route_names(graph, sets):
    return {c: [";".join(graph.link_ids[sets[c].links_of(r)]) for r in range(sets[c].n_routes)] for c in sets}


def test_the_slope_of_fisks_objective_is_its_derivative_along_the_move():
    # From the logit's flows at free-flow times towards those at three times the free-flow times; the derivative
    # of the objective written out above at a step of 0.4, by central differences of 1e-5.
    network, graph, rows = two_classes()
    p = Problem(network, CLASSES, graph, rows, settings_of("car", {"routes": "logit", "method": "frank_wolfe", "nest_scale": NEST_SCALE}))
    sets, _ = fixed_routes(p, None, None)
    flows, point = logit_point(p, sets, p.free_flow), logit_point(p, sets, 3.0 * p.free_flow)
    slope = objective_slope(p, sets, flows, point, p.car_equivalents(on_links(sets, flows)))
    names = route_names(graph, sets)

    def along(s):
        return fisk({c: flows[c] + s * (point[c] - flows[c]) for c in flows}, names)

    assert slope(0.4) == pytest.approx((along(0.4 + 1e-5) - along(0.4 - 1e-5)) / 2e-5, rel=1e-6)


def test_the_conjugate_products_are_second_derivatives_of_fisks_objective():
    # Both classes count as 2 cars. From the logit's flows at free-flow times, the moves a and b towards those at
    # three and at 1.7 times the free-flow times: the product the conjugate point takes, whole(a) * curvature *
    # whole(b) summed, against the mixed second derivative of the objective written out above, by central
    # differences of 1e-4 of each move (measured: within 1.5e-8 of the product, 2.9e-7 at 1e-3).
    classes = omn.Classes({c: {**CLASSES[c], "car_equivalent": 2.0} for c in CLASSES.ids})
    network, graph, rows = two_classes(classes)
    p = Problem(network, classes, graph, rows, settings_of("car", {"routes": "logit", "method": "biconjugate_frank_wolfe", "nest_scale": NEST_SCALE}))
    sets, _ = fixed_routes(p, None, None)
    flows = logit_point(p, sets, p.free_flow)
    a, b = ({c: one[c] - flows[c] for c in flows} for one in (logit_point(p, sets, 3.0 * p.free_flow), logit_point(p, sets, 1.7 * p.free_flow)))
    product = float(np.sum(whole(p, sets, a) * curvature(p, sets, flows, p.car_equivalents(on_links(sets, flows))) * whole(p, sets, b)))
    names, h = route_names(graph, sets), 1e-4

    def at(s, t):
        return fisk({c: flows[c] + s * a[c] + t * b[c] for c in flows}, names, w=2.0)

    assert product == pytest.approx((at(h, h) - at(h, -h) - at(-h, h) + at(-h, -h)) / (4 * h * h), rel=1e-6)


def test_fisks_objective_never_rises_from_one_iteration_to_the_next_under_frank_wolfe():
    # The line search takes the least of the objective on the line from the flows: it cannot rise (theory). The
    # route-based set of the two classes, 30 iterations.
    network, graph, rows = two_classes()
    seen = []
    run_settings = settings_of("car", {"routes": "logit", "route_set": "fixed", "method": "frank_wolfe", "nest_scale": NEST_SCALE, "gap": 0.0, "max_iterations": 30})
    found = equilibrium(network, CLASSES, graph, rows, run_settings, lambda n, flows, numbers: seen.append({c: f.copy() for c, f in flows.items()}))
    names = route_names(graph, {c: one["set"] for c, one in found.routes.items()})
    objective = np.array([fisk(flows, names) for flows in seen])
    print(f"Fisk's objective over 30 iterations: from {objective[0]:.6f} to {objective[-1]:.6f}, largest rise {np.diff(objective).max():.2e}")
    assert (np.diff(objective) <= 0.0).all()
