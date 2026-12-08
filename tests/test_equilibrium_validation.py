"""Validation tests of the car equilibrium: the benchmark cases against their known or published results.

The network of Braess (1968): the paradox's flows and costs, worked out by hand below. Sioux Falls: the best-known
flows and objective published with the network (Transportation Networks for Research).
"""

import time
import warnings

import numpy as np
import pytest

import openmobinet as omn
from openmobinet import costs
from test_equilibrium import TIME_BUDGETS, case_of, flows, run, sioux_falls, total_minutes, watched  # noqa: F401 (sioux_falls is a fixture)

pytestmark = pytest.mark.validation

#: The published objective of Sioux Falls's user equilibrium, times in minutes, in 100 000 vehicle minutes.
PUBLISHED_OBJECTIVE = 42.31335287107440


# The network of Braess (1968) with affine costs, through the delay function with alpha = 1, beta = 1 and
# capacity = free-flow time / slope: s -> a and b -> t cost 1 + 10 x, a -> t and s -> b cost 50 + x, the bridge
# a -> b costs 10 + x; 6 vehicles per hour from s to t.
#
# Without the bridge: 3 on each route, each costing 1 + 30 + 50 + 3 = 84.
# With the bridge, routes s-a-t and s-b-t carry f each and s-a-b-t carries g = 6 - 2 f. Their costs are
# 51 + 11 f + 10 g and 12 + 20 f + 21 g; equal when 39 = 9 f + 11 g = 66 - 13 f: f = 27 / 13, g = 24 / 13, and the
# cost is 51 + (297 + 240) / 13 = 1 200 / 13 = 92.31, worse for everyone than 84.
# System optimum with the bridge: at f = 3, g = 0 a vehicle more on an outer route adds (1 + 20 * 3) + (50 + 2 * 3)
# = 117 and one on the bridge route adds 61 + 10 + 61 = 132, so the bridge stays unused and the total is 6 * 84 = 504.
BRAESS = [
    ("s-a", "s", "a", 1.0, 0.1, 1.0, 1.0),
    ("a-t", "a", "t", 50.0, 50.0, 1.0, 1.0),
    ("s-b", "s", "b", 50.0, 50.0, 1.0, 1.0),
    ("b-t", "b", "t", 1.0, 0.1, 1.0, 1.0),
    ("bridge", "a", "b", 10.0, 10.0, 1.0, 1.0),
]


def braess(bridge=True, **settings):
    case = case_of(BRAESS, [("s", "t", 6.0)])
    network = case.network if bridge else case.network.close("bridge")
    settings = {"gap": 1e-12, "max_iterations": 5000, **settings}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign(network, omn.Demand.from_table(case.demand.table, network), mode="car", **{"routes": "shortest", **settings})


def test_braess_without_the_bridge_splits_in_two():
    assert flows(braess(bridge=False)).to_dict() == pytest.approx({"s-a": 3.0, "a-t": 3.0, "s-b": 3.0, "b-t": 3.0}, rel=1e-6)


def test_braess_without_the_bridge_costs_84():
    assert braess(bridge=False).skims["cost"].tolist() == pytest.approx([84.0], rel=1e-6)


@pytest.mark.parametrize("method", ["frank_wolfe", "biconjugate_frank_wolfe"])
def test_braess_with_the_bridge_puts_24_thirteenths_on_it(method):
    expected = {"s-a": 51 / 13, "a-t": 27 / 13, "s-b": 27 / 13, "b-t": 51 / 13, "bridge": 24 / 13}
    assert flows(braess(method=method)).to_dict() == pytest.approx(expected, rel=1e-6)


def test_braess_with_the_bridge_costs_1200_thirteenths():
    assert braess().skims["cost"].tolist() == pytest.approx([1200 / 13], rel=1e-6)


# The routes behind the equilibrium (`Result.routes_between`): the same hand values, route by route. Each method makes
# the equilibrium from its own loads (successive averages from 26 of them, whose weights are 9, 9 and 8 of 26).
@pytest.mark.parametrize("method", ["msa", "frank_wolfe", "biconjugate_frank_wolfe"])
def test_braess_routes_carry_27_27_and_24_thirteenths(method):
    routes = braess(method=method, gap=1e-10, max_iterations=20_000).routes_between("s", "t")
    expected = {"s-a;a-t": 27 / 13, "s-b;b-t": 27 / 13, "s-a;bridge;b-t": 24 / 13}
    assert routes.set_index("links")["flow"].to_dict() == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("method", ["msa", "frank_wolfe", "biconjugate_frank_wolfe"])
def test_braess_routes_each_cost_1200_thirteenths(method):
    routes = braess(method=method, gap=1e-10, max_iterations=20_000).routes_between("s", "t")
    assert routes["cost"].tolist() == pytest.approx([1200 / 13] * 3, rel=1e-6)


def test_braess_routes_at_the_system_optimum_are_the_outer_two_with_3_each():
    """At the system optimum the loads are made at the time a vehicle adds to all, on which the bridge's route costs
    132 against 117 (above): its routes are the outer two. At the real times the bridge's route would be the
    cheapest (72 against 84), so routes found at the real times would be wrong."""
    routes = braess(objective="system", method="biconjugate_frank_wolfe").routes_between("s", "t")
    flows = routes.set_index("links")["flow"]
    assert flows[["s-a;a-t", "s-b;b-t"]].tolist() == pytest.approx([3.0, 3.0], rel=1e-6)


# At the system optimum the bridge ends unused, but the first loading (at the times a vehicle adds on empty links:
# 1 + 10 + 1 = 12 by the bridge) puts everything on it, and neither method ever takes a flow fully off a link: a
# step s leaves (1 - s) of it. The bridge's flow falls as one over the number of iterations (measured with Frank
# and Wolfe's method: 0.10 veh/h after 100, 0.0013 after 10 000; with successive averages it is 6 / n exactly).
# So these tests have two tiers: nearer after 10 000 iterations than after 100, and near enough.
@pytest.fixture(scope="module")
def system_optimum():
    return {n: braess(objective="system", method="frank_wolfe", gap=0.0, max_iterations=n) for n in (100, 10_000)}


def test_the_system_optimum_of_braess_empties_the_bridge_with_more_iterations(system_optimum):
    after_100, after_10000 = (flows(system_optimum[n])["bridge"] for n in (100, 10_000))
    print(f"Braess, system optimum, flow on the bridge: {after_100:.2e} after 100, {after_10000:.2e} after 10 000 iterations (of 6 veh/h)")
    assert after_10000 < after_100 and after_10000 < 0.005


def test_the_system_optimum_of_braess_nears_504_vehicle_minutes(system_optimum):
    after_100, after_10000 = (abs(total_minutes(system_optimum[n]) - 504.0) / 504.0 for n in (100, 10_000))
    print(f"Braess, system optimum, total time above 504 vehicle minutes: {after_100:.2e} after 100, {after_10000:.2e} after 10 000 iterations")
    assert after_10000 < after_100 and after_10000 < 1e-4


def test_the_system_optimum_reports_the_real_times_not_the_marginal_ones(system_optimum):
    # At 3 vehicles per hour s -> a takes 1 + 10 * 3 = 31 min; its marginal time would be 1 + 20 * 3 = 61.
    times = system_optimum[10_000].links.set_index("link_id")["time_min"]
    assert times["s-a"] == pytest.approx(31.0, rel=1e-3)


def test_the_biconjugate_method_empties_the_bridge_at_the_system_optimum_of_braess():
    """Its mixed moves can take a flow fully off a link, which neither plain method does: no tiers are needed."""
    result = braess(objective="system", method="biconjugate_frank_wolfe")
    assert flows(result)["bridge"] == pytest.approx(0.0, abs=1e-6)


def test_the_biconjugate_method_reaches_504_vehicle_minutes_at_the_system_optimum_of_braess():
    assert total_minutes(braess(objective="system", method="biconjugate_frank_wolfe")) == pytest.approx(504.0, rel=1e-6)


def test_the_equilibrium_of_braess_costs_1_0989_times_its_system_optimum(system_optimum):
    # 6 * 1 200 / 13 = 553.85 against 504: the ratio is 100 / 91.
    assert total_minutes(braess()) / total_minutes(system_optimum[10_000]) == pytest.approx(100 / 91, rel=1e-4)


# Sioux Falls against its published objective and flows.

def test_the_objective_at_the_published_flows_is_the_published_objective(sioux_falls):
    """The published objective is in the file's units, read here as minutes and vehicles per hour (the times are in
    0.01 h in the original network, but are usually read as minutes; fixtures/sioux_falls/README.md): it is in
    100 000 of those vehicle minutes."""
    links = sioux_falls.network.links
    integral = costs.time_integral(links["car_time_min"], links["reference_flow"], links["capacity_veh_h"], links["bpr_alpha"], links["bpr_beta"])
    assert integral.sum() / 1e5 == pytest.approx(PUBLISHED_OBJECTIVE, rel=1e-9)


@pytest.fixture(scope="module")
def first_200(sioux_falls):
    return watched(sioux_falls, 200)


def test_the_objective_never_falls_below_the_published_optimum(first_200):
    assert all(one["objective"] / 1e5 >= PUBLISHED_OBJECTIVE - 1e-9 for one in first_200)


def test_the_objective_less_the_gap_never_rises_above_the_published_optimum(first_200):
    """The objective at the flows less (sum x * m - sum y * m) is a lower bound of the optimum at every iteration."""
    bounds = [(one["objective"] - (one["cost_of_flows"] - one["cost_of_least"])) / 1e5 for one in first_200]
    assert all(bound <= PUBLISHED_OBJECTIVE + 1e-9 for bound in bounds)


@pytest.fixture(scope="module")
def link_errors(sioux_falls):
    """Frank and Wolfe's method for 30 000 iterations: the largest error of a link's flow against its published
    flow, |flow - published| / published over the 76 links, at 100, 1 000, 10 000 and 30 000 iterations."""
    published = sioux_falls.network.links["reference_flow"].to_numpy()
    errors = {}
    for one in watched(sioux_falls, 30_000):
        if one["iteration"] in (100, 1_000, 10_000, 30_000):
            error = np.abs(one["flow"] - published) / published
            errors[one["iteration"]] = float(error.max())
            print(
                f"Sioux Falls, Frank-Wolfe, iteration {one['iteration']:6d}: gap {one['gap']:.2e}, largest link error "
                f"{100 * error.max():.4f} %, mean {100 * error.mean():.4f} %, {one['seconds']:.1f} s"
            )
    return errors


def test_every_link_is_within_a_quarter_percent_of_its_published_flow_after_1000_iterations(link_errors):
    assert link_errors[1_000] < 0.0025


def test_every_link_is_within_a_hundredth_of_a_percent_of_its_published_flow_after_30000_iterations(link_errors):
    assert link_errors[30_000] < 0.0001


@pytest.fixture(scope="module")
def biconjugate_errors(sioux_falls):
    """The biconjugate method for 10 000 iterations: the largest link error against the published flows at 100,
    1 000 and 10 000 iterations."""
    published = sioux_falls.network.links["reference_flow"].to_numpy()
    errors = {}
    for one in watched(sioux_falls, 10_000, method="biconjugate_frank_wolfe"):
        if one["iteration"] in (100, 1_000, 10_000):
            error = np.abs(one["flow"] - published) / published
            errors[one["iteration"]] = float(error.max())
            print(
                f"Sioux Falls, biconjugate Frank-Wolfe, iteration {one['iteration']:6d}: gap {one['gap']:.2e}, largest link "
                f"error {100 * error.max():.4f} %, mean {100 * error.mean():.4f} %, {one['seconds']:.1f} s"
            )
    return errors


@pytest.mark.parametrize("iterations", [1_000, 10_000])
def test_the_biconjugate_method_is_nearer_the_published_flows_than_frank_wolfe_after_as_many_iterations(biconjugate_errors, link_errors, iterations):
    assert biconjugate_errors[iterations] < link_errors[iterations]


def test_the_biconjugate_method_is_within_a_hundredth_of_a_percent_of_the_published_flows_after_10000_iterations(biconjugate_errors):
    """Frank and Wolfe's own method needs 30 000 iterations for this bound."""
    assert biconjugate_errors[10_000] < 0.0001


def test_the_biconjugate_objective_stays_between_its_bound_and_the_published_optimum(sioux_falls):
    seen = watched(sioux_falls, 200, method="biconjugate_frank_wolfe")
    assert all(
        (one["objective"] - (one["cost_of_flows"] - one["cost_of_least"])) / 1e5 - 1e-9 <= PUBLISHED_OBJECTIVE <= one["objective"] / 1e5 + 1e-9
        for one in seen
    )


def test_the_biconjugate_method_reaches_the_gap_in_fewer_iterations_than_frank_wolfe(sioux_falls):
    counts = {m: len(run(sioux_falls, method=m, gap=1e-4, max_iterations=5000).iterations) for m in ("frank_wolfe", "biconjugate_frank_wolfe")}
    print(f"Sioux Falls, iterations to a gap of 1e-4: Frank-Wolfe {counts['frank_wolfe']}, biconjugate {counts['biconjugate_frank_wolfe']}")
    assert counts["biconjugate_frank_wolfe"] < counts["frank_wolfe"]


def test_frank_wolfe_reaches_a_gap_of_one_in_ten_thousand_within_5000_iterations(sioux_falls):
    started = time.perf_counter()
    result = run(sioux_falls, method="frank_wolfe", gap=1e-4, max_iterations=5000)
    seconds = time.perf_counter() - started
    print(f"Sioux Falls, Frank-Wolfe to a gap of 1e-4: {len(result.iterations)} iterations, {seconds:.2f} s")
    assert result.iterations["gap"].iloc[-1] <= 1e-4
    if TIME_BUDGETS:
        assert seconds < 2.0


def test_the_gap_of_successive_averages_falls_over_5000_iterations(sioux_falls):
    gaps = run(sioux_falls, method="msa", gap=1e-4, max_iterations=5000).iterations["gap"]
    print(f"Sioux Falls, successive averages: gap {gaps.iloc[0]:.2e} at iteration 1, {gaps.iloc[-1]:.2e} at iteration {len(gaps)}")
    # Two tiers: smaller than at iteration 1, and under 1e-3 (measured 1.86e-4 at iteration 5 000).
    assert gaps.iloc[-1] < gaps.iloc[0] and gaps.iloc[-1] < 1e-3


# The stochastic user equilibrium (SUE) of Sioux Falls on its route-based sets: the route flows have one fixed point
# on a set (theory), so successive averages, Frank and Wolfe's line search on Fisk's objective and its biconjugate
# form end nearer one another the smaller the gap. Measured: the largest difference of a link's flow between two
# of them is 7.5 veh/h at a residual of 1e-3 and 0.0009 at 1e-7 (the largest link carries 23 000).
def test_the_three_methods_of_the_route_based_sue_of_sioux_falls_meet_as_the_gap_shrinks(sioux_falls):
    def spread(gap):
        found = [run(sioux_falls, routes="logit", route_set="fixed", method=m, gap=gap, max_iterations=5000).links["flow"].to_numpy() for m in ("msa", "frank_wolfe", "biconjugate_frank_wolfe")]
        return max(np.abs(a - b).max() for a in found for b in found) / max(one.max() for one in found)

    loose, tight = spread(1e-3), spread(1e-7)
    print(f"Sioux Falls SUE: the three methods' largest link difference over the largest flow, {loose:.1e} at 1e-3, {tight:.1e} at 1e-7")
    assert tight < loose and tight < 1e-6
