"""The link-based stochastic user equilibrium (SUE, `route_set = "grown"`): route sets that grow by each pair's
cheapest route at the costs of each iteration, trimmed at the end to `max_routes` routes. Every expected value is
worked out by hand, found by bisection in the test, given by networkx, or a property.
"""

import math
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import openmobinet as omn
from openmobinet.assign import demand_rows, equilibrium, settings_of
from openmobinet.graph import mode_graph

SIOUX_FALLS = Path(__file__).parent / "fixtures" / "sioux_falls"


def parallel(links, trips):
    """A case of car links side by side from O to D, each (id, free-flow minutes, capacity), with `trips` per hour
    from O to D of the default class (time only)."""
    nodes = pd.DataFrame({"node_id": ["O", "D"], "x_m": [0.0, 5000.0], "y_m": [0.0, 0.0]})
    table = pd.DataFrame(
        {"link_id": [one[0] for one in links], "upstream": "O", "downstream": "D", "modes": "car", "car_time_min": [one[1] for one in links], "capacity_veh_h": [one[2] for one in links]}
    )
    network = omn.Network.from_tables(nodes, table, pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]}))
    demand = pd.DataFrame([("O", "D", "everyone", "car", trips)], columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    return omn.Case("parallel", network, omn.Demand.from_table(demand, network))


def run(case, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign(case.network, case.demand, case.classes, mode="car", routes="logit", route_set="grown", **settings)


def run_all(case, **settings):
    """The choice of mode with cars at a link-based SUE."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.run(case.network, case.demand, case.classes, routes={"car": "logit"}, route_set="grown", **settings)


def by_links(table, column):
    return table.set_index("links")[column].to_dict()


def bpr(free_flow, flow, capacity):
    """The delay function at its default parameters; a link without a capacity keeps its free-flow time."""
    return free_flow if np.isnan(capacity) else free_flow * (1 + 0.15 * (flow / capacity) ** 4)


def bisect(rising, low, high):
    """The zero of the rising function `rising` between `low` and `high` (an end when it has none between)."""
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if rising(middle) > 0 else (middle, high)
    return 0.5 * (low + high)


def logit_root(links, trips, mu):
    """The SUE of parallel links (id, free-flow minutes, capacity) at the scale `mu`, time only: the flows x_i at
    which t_i(x_i) + mu * ln x_i is one number L for every link (x_i is then proportional to exp(-t_i / mu), the
    logit's share) and adds up to `trips`. For a given L each x_i is found by bisection on ln x_i, and L by
    bisection on the sum."""

    def flows(level):
        return {name: math.exp(bisect(lambda u: bpr(t0, math.exp(u), c) + mu * u - level, -700.0, math.log(trips))) for name, t0, c in links}

    return flows(bisect(lambda level: sum(flows(level).values()) - trips, -1e4, 1e4))


# Two parallel links: free-flow 10 and 12 min, capacities 1 000 and 2 000, 2 000 veh/h, mu 1. The set starts with
# link one alone; all 2 000 on it take 10 * (1 + 0.15 * 2 ** 4) = 34 min, so link two (12 min) joins at once.
TWO_LINKS = [("one", 10.0, 1000.0), ("two", 12.0, 2000.0)]


def test_the_link_based_sue_of_two_links_nears_the_root_with_more_iterations():
    """Two tiers: the difference from the root after 5 iterations, and a smaller one after 50 under 1e-9 of it."""
    root = logit_root(TWO_LINKS, 2000.0, 1.0)["one"]
    after_5, after_50 = (abs(by_links(run(parallel(TWO_LINKS, 2000.0), nest_scale=1.0, gap=0.0, max_iterations=n).routes, "flow")["one"] - root) / root for n in (5, 50))
    print(f"link-based SUE, relative error of link one: {after_5:.2e} after 5, {after_50:.2e} after 50 iterations")
    assert after_50 < after_5 and after_50 < 1e-9


@pytest.mark.parametrize("route_set", ["fixed", "grown"])
def test_the_sue_of_two_links_is_the_root_whether_the_set_is_fixed_or_grown(route_set):
    # On a set of the same two routes both forms find the one fixed point.
    case = parallel(TWO_LINKS, 2000.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign(case.network, case.demand, mode="car", routes="logit", route_set=route_set, max_routes=2, nest_scale=1.0, gap=1e-11, max_iterations=2000)
    assert by_links(result.routes, "flow") == pytest.approx(logit_root(TWO_LINKS, 2000.0, 1.0), rel=1e-9)


def test_a_route_that_is_never_the_cheapest_never_joins_the_set():
    # Links of 10 and 13 min, 4 000 veh/h each: all 2 000 trips on link one take 10 * (1 + 0.15 / 16) = 10.09 min,
    # under 13, so link two is never the cheapest: one route, which carries every trip.
    result = run(parallel([("one", 10.0, 4000.0), ("two", 13.0, 4000.0)], 2000.0))
    assert by_links(result.routes, "flow") == {"one": 2000.0}


def shared_links(minutes=(4.0, 8.0, 8.5, 13.0), classes=None):
    """Car routes from O to D that share a link: O -> A (2 km, 4 min) then one of two links to D (4 km each, 8 and
    8.5 min, 500 veh/h each), or the direct link (6 km, 13 min); `minutes` the links' free-flow times in that
    order. Neither O -> A nor the direct link has a capacity. 2 000 veh/h from O to D."""
    nodes = pd.DataFrame({"node_id": ["O", "A", "D"], "x_m": [0.0, 2000.0, 6000.0], "y_m": [0.0, 0.0, 0.0]})
    links = pd.DataFrame(
        {
            "link_id": ["oa", "ad1", "ad2", "od"], "upstream": ["O", "A", "A", "O"], "downstream": ["A", "D", "D", "D"], "modes": "car",
            "length_m": [2000.0, 4000.0, 4000.0, 6000.0], "car_time_min": list(minutes), "capacity_veh_h": [np.nan, 500.0, 500.0, np.nan],
        }
    )  # fmt: skip
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]}))
    class_id = "everyone" if classes is None else classes.ids[0]
    demand = pd.DataFrame([("O", "D", class_id, "car", 2000.0)], columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    return omn.Case("shared", network, omn.Demand.from_table(demand, network), classes)


def test_the_routes_are_numbered_in_the_order_they_are_found():
    # At free flow the cheapest is oa;ad1 (12 min). With all 2 000 on it, ad1 takes 8 * (1 + 0.15 * 4 ** 4) = 315
    # min, and the cheapest is oa;ad2 (12.5 min, against 13 by od). The two then share the trips, and however
    # they share them both take more than 9 min on their second link, so od (13 min) is the cheapest in its turn.
    assert by_links(run(shared_links()).routes, "route") == {"oa;ad1": 0, "oa;ad2": 1, "od": 2}


def test_the_path_sizes_are_taken_over_the_set_grown():
    # The two routes by A share O -> A (2 of their 6 km): (2 / 6) / 2 + 4 / 6 = 5 / 6. The direct route: 1.
    assert by_links(run(shared_links()).routes, "path_size") == pytest.approx({"oa;ad1": 5 / 6, "oa;ad2": 5 / 6, "od": 1.0}, rel=1e-12)


@pytest.fixture(scope="module")
def sioux_falls():
    return omn.convert.from_tntp(SIOUX_FALLS / "SiouxFalls_net.tntp", SIOUX_FALLS / "SiouxFalls_trips.tntp", SIOUX_FALLS / "SiouxFalls_node.tntp")


def trips_of(case):
    """Each pair's trips per hour (of two different zones, with trips)."""
    trips = case.demand.table.groupby(["origin", "destination"])["trips_per_h"].sum()
    return trips[(trips > 0) & (trips.index.get_level_values(0) != trips.index.get_level_values(1))]


def least_times(case, link_times):
    """networkx's least time of each pair of zones with trips, at the times `link_times` (by link id)."""
    graph = nx.DiGraph()
    for link, upstream, downstream in zip(case.network.links["link_id"], case.network.links["upstream"], case.network.links["downstream"]):
        graph.add_edge(upstream, downstream, weight=link_times[link])
    node = dict(zip(case.network.zones["zone_id"], case.network.zones["node_id"]))
    return {(o, d): nx.dijkstra_path_length(graph, node[o], node[d]) for o, d in trips_of(case).index}


@pytest.mark.parametrize("iterations", [1, 3, 30])
def test_a_pairs_route_flows_add_up_to_its_trips_at_every_stop(sioux_falls, iterations):
    result = run(sioux_falls, gap=0.0, max_iterations=iterations)
    assert result.routes.groupby(["origin", "destination"])["flow"].sum().to_dict() == pytest.approx(trips_of(sioux_falls).to_dict(), rel=1e-12)


def test_the_links_carry_the_sum_of_the_flows_of_the_routes_that_use_them(sioux_falls):
    result = run(sioux_falls, gap=0.0, max_iterations=30)
    summed = {}
    for links, flow in zip(result.routes["links"], result.routes["flow"]):
        for link in links.split(";"):
            summed[link] = summed.get(link, 0.0) + flow
    expected = {link: summed.get(link, 0.0) for link in result.links["link_id"]}
    assert result.links.set_index("link_id")["flow"].to_dict() == pytest.approx(expected, rel=1e-12, abs=1e-9)


# The trim: links one (10 min, 1 000 veh/h), two (11 min, 800 veh/h) and three (12 min, 2 000 veh/h), 3 000 veh/h,
# mu 1, at most 2 routes. The set takes them in that order: all 3 000 on link one take 10 * (1 + 0.15 * 3 ** 4) =
# 131 min, so link two (11 min) comes next, and link three once both carry enough. Link two carries the least at
# the SUE of the three (the root in the test): the set keeps links one and three, found first and last.
THREE_LINKS = [("one", 10.0, 1000.0), ("two", 11.0, 800.0), ("three", 12.0, 2000.0)]


@pytest.fixture(scope="module")
def trimmed():
    return run(parallel(THREE_LINKS, 3000.0), nest_scale=1.0, max_routes=2, gap=1e-11, max_iterations=3000)


def kept_by_hand():
    """The links of the two routes of most flow at the SUE of the three links."""
    root = logit_root(THREE_LINKS, 3000.0, 1.0)
    return sorted(sorted(root, key=root.get)[1:])


def test_the_trim_keeps_each_pairs_routes_of_most_flow(trimmed):
    assert sorted(trimmed.routes["links"]) == kept_by_hand()


def test_the_record_counts_the_pairs_trimmed(trimmed):
    # One pair, three routes, two kept.
    assert trimmed.record["found"]["route_sets"]["pairs_trimmed"] == 1


def test_after_the_trim_the_flows_are_the_sue_of_the_routes_kept(trimmed):
    kept = [one for one in THREE_LINKS if one[0] in kept_by_hand()]
    assert by_links(trimmed.routes, "flow") == pytest.approx(logit_root(kept, 3000.0, 1.0), rel=1e-9)


def test_after_the_trim_a_pair_is_costed_by_the_logsum_of_the_routes_kept(trimmed):
    # The cost of the set: -mu * ln of the sum over the routes in the routes table of exp(-cost / mu), mu = 1.
    logsum = -math.log(sum(math.exp(-cost) for cost in trimmed.routes["cost"]))
    assert trimmed.skims["cost"].tolist() == pytest.approx([logsum], rel=1e-12)


def test_after_the_trim_the_links_carry_the_routes_kept_and_nothing_on_a_route_dropped(trimmed):
    expected = {name: by_links(trimmed.routes, "flow").get(name, 0.0) for name, _, _ in THREE_LINKS}
    assert trimmed.links.set_index("link_id")["flow"].to_dict() == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_the_record_counts_a_pair_whose_cheapest_route_was_dropped(trimmed):
    # Link two (11 min at no flow) is outside the set kept; at the SUE of links one and three both take more than
    # 11 min when the root says so, and then link two is the pair's cheapest route.
    root = logit_root([one for one in THREE_LINKS if one[0] != "two"], 3000.0, 1.0)
    cheaper_outside = 11.0 < min(bpr(10.0, root["one"], 1000.0), bpr(12.0, root["three"], 2000.0))
    assert trimmed.record["found"]["route_sets"]["pairs_cheapest_route_outside_set"] == int(cheaper_outside)


@pytest.fixture(scope="module")
def untrimmed(sioux_falls):
    """Sioux Falls at a link-based SUE with at most 100 routes a pair: nothing is trimmed."""
    return run(sioux_falls, max_routes=100)


def test_the_loop_after_the_trim_has_its_own_budget_of_iterations():
    # The two loops take k1 and k2 iterations with room enough; with max_iterations at the larger of them, under
    # their sum, the run still ends at its gap.
    case = parallel(THREE_LINKS, 3000.0)
    roomy = run(case, nest_scale=1.0, max_routes=2, gap=1e-11, max_iterations=3000)
    k2 = roomy.record["found"]["route_sets"]["iterations_after_trim"]
    k1 = len(roomy.iterations) - k2
    assert run(case, nest_scale=1.0, max_routes=2, gap=1e-11, max_iterations=max(k1, k2)).record["found"]["stopped_by"] == "gap"


def test_without_congestion_the_flows_after_a_trim_are_the_logits_shares_of_the_routes_kept():
    # Links of 4 min (O -> A), 8 and 9.5 (A -> D) and 12.5 (O -> D), no congestion, the path-size logit (b = -1),
    # mu 0.5. The set starts from the three routes, 12, 13.5 and 12.5 min, with path sizes 5/6, 5/6 and 1: their
    # weights exp(-c / mu) * PS are, against oa;ad1's, 1, exp(-3) and exp(-1) * 6 / 5. At most 2 routes: oa;ad1
    # and od are kept, now with path size 1 each, and P(oa;ad1) = 1 / (1 + exp(-(12.5 - 12) / 0.5)).
    classes = omn.Classes({"everyone": {"coefficients": {"car_drive_min": 1.0, "car_ln_path_size": -1.0}}})
    result = run(shared_links((4.0, 8.0, 9.5, 12.5), classes), congestion=False, seed_routes=3, max_routes=2)
    share = 1 / (1 + math.exp(-1.0))
    assert by_links(result.routes, "flow") == pytest.approx({"oa;ad1": 2000.0 * share, "od": 2000.0 * (1 - share)}, rel=1e-12)


def test_at_a_stop_without_trim_every_pairs_cheapest_route_is_in_its_set(sioux_falls, untrimmed):
    # At the final link times, networkx's least time of each pair is the least time among the pair's routes.
    least = untrimmed.routes.groupby(["origin", "destination"])["time_min"].min()
    assert least.to_dict() == pytest.approx(least_times(sioux_falls, untrimmed.links.set_index("link_id")["time_min"]), rel=1e-12)


def test_the_record_counts_no_pair_whose_cheapest_route_is_outside_its_set_at_a_stop_without_trim(untrimmed):
    # The stop's iteration looked for each pair's cheapest route at the final costs and found none new (theory:
    # a new route would have raised the residual above the gap).
    assert untrimmed.record["found"]["route_sets"]["pairs_cheapest_route_outside_set"] == 0


def test_without_congestion_the_link_based_sue_is_all_or_nothing(sioux_falls):
    # Each pair's trips all on one route, whose time at free flow is networkx's least time.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        result = omn.assign(sioux_falls.network, sioux_falls.demand, mode="car", routes="logit", route_set="grown", congestion=False)
    least, trips = least_times(sioux_falls, sioux_falls.network.links.set_index("link_id")["car_time_min"]), trips_of(sioux_falls)
    expected = {(*pair, name): value for pair in least for name, value in (("routes", 1), ("time_min", least[pair]), ("flow", trips[pair]))}
    found = {(*pair, name): value for pair, group in result.routes.groupby(["origin", "destination"]) for name, value in (("routes", len(group)), ("time_min", group["time_min"].iloc[0]), ("flow", group["flow"].iloc[0]))}
    assert found == pytest.approx(expected, rel=1e-12)


def numbers(table):
    table = table.drop(columns=["seconds"], errors="ignore")
    numeric = table.select_dtypes("number")
    return numeric.to_numpy(dtype=float).tobytes(), table.drop(columns=numeric.columns).to_numpy().tolist()


@pytest.mark.parametrize("threads", [2, 8])
def test_a_link_based_sue_is_identical_at_any_number_of_threads(sioux_falls, threads):
    one, other = (run(sioux_falls, max_iterations=20, threads=t) for t in (1, threads))
    assert all(numbers(getattr(one, name)) == numbers(getattr(other, name)) for name in ("links", "link_classes", "routes", "skims", "iterations"))


# The settings of a set that grows.

def test_a_set_seeded_with_two_routes_without_congestion_splits_by_the_binary_logit():
    # Links of 10 and 13 min, no congestion: the set is the route-based set's first two routes, both links, and
    # P(link one) = 1 / (1 + exp(-3 / mu)), mu = 0.5.
    result = run(parallel([("one", 10.0, np.nan), ("two", 13.0, np.nan)], 2000.0), congestion=False, seed_routes=2)
    assert by_links(result.routes, "probability")["one"] == pytest.approx(1 / (1 + math.exp(-3.0 / 0.5)), rel=1e-12)


def watched(case, **settings):
    """A link-based SUE with what each iteration saw: its number, its route flows and its residual; and its rows."""
    graph = mode_graph(case.network, "car")
    rows, _, _ = demand_rows(case.demand, omn.Classes(), "car", graph, {})
    seen = []
    run = settings_of("car", {"routes": "logit", "route_set": "grown", **settings})
    found = equilibrium(case.network, omn.Classes(), graph, rows, run, lambda n, f, numbers: seen.append((n, f["everyone"].copy(), numbers["gap"])))
    return seen, found.iterations


def test_with_a_search_gap_a_route_is_looked_for_only_when_the_flows_are_settled():
    # At each iteration that adds a route (to the three links), the residual of the flows on the routes there
    # before, at the times of those flows, is at or under the search gap: by hand, the links' times, the logit's
    # target over those routes (mu 1) and sum |f - target| / 3 000.
    # (Without a growth after the first iteration there is no residual, and `max` refuses.)
    seen, _ = watched(parallel(THREE_LINKS, 3000.0), nest_scale=1.0, search_gap=1e-3)
    residuals = []
    for (_, before, _), (n, flows, _) in zip(seen, seen[1:]):
        if len(flows) > len(before):
            times = np.array([bpr(t0, f, c) for (_, t0, c), f in zip(THREE_LINKS, flows)])[: len(before)]
            target = 3000.0 * np.exp(-times) / np.exp(-times).sum()
            residuals.append(np.abs(flows[: len(before)] - target).sum() / 3000.0)
    assert max(residuals) <= 1e-3


def test_with_a_search_gap_successive_averages_count_their_steps_again_from_each_growth():
    # An iteration after the first that adds a route takes the first step again, 1 / 2 ** 0.75. (Without such a
    # growth there is no step to judge, and `max` refuses.)
    seen, iterations = watched(parallel(THREE_LINKS, 3000.0), nest_scale=1.0, search_gap=1e-3)
    grew = [n for (_, before, _), (n, flows, _) in zip(seen, seen[1:]) if len(flows) > len(before)]
    assert max(abs(iterations[n - 1]["step"] / 2**-0.75 - 1) for n in grew) < 1e-12


def test_the_record_of_a_link_based_sue_holds_the_settings_of_its_sets():
    settings = run(parallel(TWO_LINKS, 2000.0), seed_routes=1, search_gap=1e-3).record["settings"]
    assert {name: settings[name] for name in ("route_set", "seed_routes", "search_gap")} == {"route_set": "grown", "seed_routes": 1, "search_gap": 1e-3}


@pytest.mark.parametrize("setting", [{"route_set": "random"}, {"seed_routes": -1}, {"seed_routes": 1.5}, {"search_gap": -1.0}])
def test_a_setting_of_the_sets_out_of_its_range_is_refused(setting):
    with pytest.raises(ValueError, match=next(iter(setting))):
        omn.assign(parallel(TWO_LINKS, 2000.0).network, parallel(TWO_LINKS, 2000.0).demand, mode="car", routes="logit", **setting)


# The choice of mode with cars at a link-based SUE.

def test_a_row_whose_pair_cars_cannot_join_costs_car_infinity_in_the_mode_loop():
    # Zone W is reached on foot only; its row names car and walk.
    nodes = pd.DataFrame({"node_id": ["O", "D", "W"], "x_m": [0.0, 5000.0, 300.0], "y_m": [0.0, 0.0, 0.0]})
    links = pd.DataFrame(
        {"link_id": ["one", "two", "walkway"], "upstream": ["O", "O", "O"], "downstream": ["D", "D", "W"], "modes": ["car;walk", "car", "walk"],
         "car_time_min": [10.0, 12.0, np.nan], "capacity_veh_h": [1000.0, 2000.0, np.nan]}
    )  # fmt: skip
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["O", "D", "W"], "node_id": ["O", "D", "W"]}))
    rows = [("O", "D", "everyone", "car;walk", 2000.0), ("O", "W", "everyone", "car;walk", 100.0)]
    demand = omn.Demand.from_table(pd.DataFrame(rows, columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), network)
    modes = run_all(omn.Case("walk zone", network, demand)).modes.set_index(["destination", "mode"])
    assert modes.loc[("W", "car"), "cost"] == np.inf


def test_the_mode_loop_costs_a_link_based_sue_by_the_logsum_of_the_routes_it_loaded():
    # The three links, at most 2 routes: links one and three, not the two cheapest at free flow. The cost of car:
    # -mu * ln of the sum over the routes table's routes of exp(-cost / mu), mu = 1.
    result = run_all(parallel(THREE_LINKS, 3000.0), nest_scale=1.0, max_routes=2)
    logsum = -math.log(sum(math.exp(-cost) for cost in result.routes["cost"]))
    assert result.modes.set_index("mode").loc["car", "cost"] == pytest.approx(logsum, rel=1e-12)
