"""The link-based stochastic user equilibrium (SUE) on route sets of a largest size: `cap_routes`, what happens to a
new route found for a full set (`at_cap`: left out, or it takes the place of the set's costliest route), and the rule a
route found at a search joins by (`join_rule`). Every expected value is worked out by hand, found by bisection in the
test, given by a search written in the test with networkx, or a property.
"""

import math
import warnings
from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from test_sue_link_based import THREE_LINKS, bisect, bpr, by_links, logit_root, numbers, parallel, run, sioux_falls, watched  # noqa: F401 (a fixture)

import openmobinet as omn
from openmobinet.logit import RouteSet

# Five links side by side, 10 to 14 min, 1 000 veh/h each, 6 000 veh/h, nest_scale 1. Without a largest size the set
# takes them all, in that order: all 6 000 on link one take 10 * (1 + 0.15 * 6 ** 4) = 1 954 min, so link two (11
# min) is the cheapest; two links at about 3 000 each take more than 10 * (1 + 0.15 * 3 ** 4) = 131 min; three at
# about 2 000 each more than 10 * (1 + 0.15 * 2 ** 4) = 34 min; four at about 1 500 each more than 10 * (1 + 0.15 *
# 1.5 ** 4) = 17.6 min: each time the next link, still empty, is the cheapest.
# Where three routes share the trips the fixed point is found by successive averages: their steps reach the root to
# 1e-9, where the best step on the line stops moving at a residual near 1e-8 (the sign of its slope is then lost in
# the rounding of the logit's shares).
FIVE_LINKS = [("one", 10.0, 1000.0), ("two", 11.0, 1000.0), ("three", 12.0, 1000.0), ("four", 13.0, 1000.0), ("five", 14.0, 1000.0)]


@pytest.mark.parametrize("at_cap", ["keep", "replace"])
def test_no_set_ever_holds_more_routes_than_the_cap(at_cap):
    # At every iteration, the number of route flows of the one pair.
    seen, _ = watched(parallel(FIVE_LINKS, 6000.0), nest_scale=1.0, cap_routes=3, at_cap=at_cap, seed_routes=0)
    assert max(len(flows) for _, flows, _ in seen) == 3


def test_a_set_that_is_full_keeps_its_routes_and_their_flows_are_the_fixed_point_over_them():
    # The first three links found (above) are held; link four, found next, is left out. The SUE of the three links
    # by bisection in the test.
    result = run(parallel(FIVE_LINKS, 6000.0), method="msa", nest_scale=1.0, cap_routes=3, gap=1e-11, max_iterations=3000, seed_routes=0)
    assert by_links(result.routes, "flow") == pytest.approx(logit_root(FIVE_LINKS[:3], 6000.0, 1.0), rel=1e-9)


def test_a_cap_no_set_reaches_changes_nothing():
    # The three links, all found: a largest size of 3 or more is never in the way (a property).
    free, capped = (run(parallel(THREE_LINKS, 3000.0), nest_scale=1.0, cap_routes=cap, seed_routes=0) for cap in (0, 3))
    assert numbers(free.routes) == numbers(capped.routes)


# A detour and a side street. O -> M (`om`, 5 min) then M -> D by `m1` (5 min, 1 000 veh/h) or by `m2` (5.5 min);
# or the detour O -> D (`od`, 14 min). Only `m1` has a capacity. 1 500 veh/h from O to D, nest_scale 1.
# The sets start from two routes found with a link penalty of 2: `om;m1` (10 min), then the cheapest at costs raised
# on its links to 5 * (1 + 2) = 15 min each: `om;m2` then costs 20.5 min, so the second route is `od` (14 min).
# On that set `om;m1` settles under 14 min (about 12.1). A search for the two cheapest routes then finds `om;m1` and
# `om;m2` (10.5 min, whatever the flows): `om;m2` is new, and cheaper than the set's costliest route, `od`.
DETOUR_TRIPS = 1500.0


def detour():
    nodes = pd.DataFrame({"node_id": ["O", "M", "D"], "x_m": [0.0, 2500.0, 5000.0], "y_m": [0.0, 0.0, 0.0]})
    links = pd.DataFrame(
        {"link_id": ["om", "m1", "m2", "od"], "upstream": ["O", "M", "M", "O"], "downstream": ["M", "D", "D", "D"], "modes": "car",
         "car_time_min": [5.0, 5.0, 5.5, 14.0], "capacity_veh_h": [np.nan, 1000.0, np.nan, np.nan]}
    )  # fmt: skip
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]}))
    demand = pd.DataFrame([("O", "D", "everyone", "car", DETOUR_TRIPS)], columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    return omn.Case("detour", network, omn.Demand.from_table(demand, network))


def detour_run(**settings):
    return run(detour(), nest_scale=1.0, seed_routes=2, link_penalty=2.0, search_routes=2, cap_routes=2, **settings)


def split_with(other_min):
    """The SUE between `om;m1` and a route of the constant time `other_min`, nest_scale 1: the flow f on `om;m1` at
    which 5 + t_m1(f) + ln f = other_min + ln(1 500 - f), by bisection."""
    return bisect(lambda f: 5.0 + bpr(5.0, f, 1000.0) + math.log(f) - other_min - math.log(DETOUR_TRIPS - f), 1e-9, DETOUR_TRIPS - 1e-9)


def test_with_keep_a_cheaper_route_found_for_a_full_set_is_left_out():
    # The set stays `om;m1` and `od` (14 min): the fixed point between those two, by bisection in the test.
    on_m1 = split_with(14.0)
    result = detour_run(at_cap="keep", gap=1e-11, max_iterations=3000)
    assert by_links(result.routes, "flow") == pytest.approx({"om;m1": on_m1, "od": DETOUR_TRIPS - on_m1}, rel=1e-9)


def test_with_replace_the_set_ends_with_the_cheapest_routes_found_at_their_fixed_point():
    # `om;m2` (10.5 min) takes the place of `od` (14 min). Of the three routes found, the two cheapest at the end
    # are `om;m1` (under 14 min) and `om;m2`: the fixed point between those two, by bisection in the test.
    on_m1 = split_with(10.5)
    result = detour_run(at_cap="replace", gap=1e-11, max_iterations=3000)
    assert by_links(result.routes, "flow") == pytest.approx({"om;m1": on_m1, "om;m2": DETOUR_TRIPS - on_m1}, rel=1e-9)


def test_a_route_that_takes_a_place_takes_its_number():
    # `om;m2` has the place of `od`, the second route of the set: number 1.
    assert by_links(detour_run(at_cap="replace").routes, "route") == {"om;m1": 0, "om;m2": 1}


@pytest.mark.parametrize(("at_cap", "counts"), [("keep", (1, 1, 0)), ("replace", (1, 0, 1))])
def test_the_record_counts_the_full_sets_the_routes_left_out_and_the_routes_replaced(at_cap, counts):
    # One pair, whose set is full; one new route found for it (`om;m2`): left out, or in the place of another.
    found = detour_run(at_cap=at_cap).record["found"]["route_sets"]
    assert (found["sets_at_cap"], found["routes_left_out"], found["routes_replaced"]) == counts


# Four links side by side, 10.0, 10.1, 10.2 and 10.3 min, 1 000 veh/h each, 3 000 veh/h, nest_scale 1, at most three
# routes. The set starts from the first three. At their SUE each carries about 1 000 and takes more than 11 min, the
# third the longest (the logit gives the costliest route the least flow, and their flows add a cost that rises with
# flow to free-flow times in that order). Link four, empty, takes 10.3 min: the cheapest, it takes the third's place.
# The third link, empty in its turn, then takes 10.2 min and is the cheapest again: let back, the two would take
# each other's place for ever.
FOUR_LINKS = [("one", 10.0, 1000.0), ("two", 10.1, 1000.0), ("three", 10.2, 1000.0), ("four", 10.3, 1000.0)]


def test_a_route_that_left_a_set_never_joins_it_again():
    # So the loop ends at the SUE of links one, two and four (by bisection in the test).
    result = run(parallel(FOUR_LINKS, 3000.0), method="msa", nest_scale=1.0, seed_routes=3, link_penalty=0.0, cap_routes=3, at_cap="replace", gap=1e-11, max_iterations=3000)
    expected = logit_root([FOUR_LINKS[0], FOUR_LINKS[1], FOUR_LINKS[3]], 3000.0, 1.0)
    assert by_links(result.routes, "flow") == pytest.approx(expected, rel=1e-9)


def test_the_links_times_are_taken_again_after_a_route_took_anothers_place():
    # The four links by Frank and Wolfe's step. The search comes at the first iteration whose residual on links one,
    # two and three, by hand from the iteration's flows, is at or under `search_gap` (0.001); link four then has link
    # three's flow, and the residual the loop goes on with is that on links one, two and four at the times of those
    # flows: by hand, the links' times, the logit's target (nest_scale 1) and sum |f - target| / 3 000 (0.0496).
    seen, _ = watched(parallel(FOUR_LINKS, 3000.0), method="frank_wolfe", nest_scale=1.0, seed_routes=3, link_penalty=0.0, cap_routes=3, at_cap="replace")

    def residual(flows, links):
        times = np.array([bpr(t0, f, c) for (_, t0, c), f in zip(links, flows)])
        return np.abs(flows - 3000.0 * np.exp(-times) / np.exp(-times).sum()).sum() / 3000.0

    flows, seen_residual = next((flows, gap) for _, flows, gap in seen if residual(flows, FOUR_LINKS[:3]) <= 1e-3)
    assert seen_residual == pytest.approx(residual(flows, [FOUR_LINKS[0], FOUR_LINKS[1], FOUR_LINKS[3]]), rel=1e-9)


# Links one (10 min) and two (12 min), 1 000 veh/h each, and three (20 min, no capacity); 2 000 veh/h, nest_scale 1,
# at most two routes, three looked at per search. The set starts from links one and two, whose SUE (by bisection:
# 12.63 and 12.94 min) stays under 20 min: link three, new at every search, costs more than the set's costliest route.
DEARER = [("one", 10.0, 1000.0), ("two", 12.0, 1000.0), ("three", 20.0, np.nan)]


def dearer_run(**settings):
    return run(parallel(DEARER, 2000.0), nest_scale=1.0, seed_routes=2, search_routes=3, cap_routes=2, at_cap="replace", **settings)


def test_with_replace_a_new_route_dearer_than_the_sets_costliest_takes_no_place():
    # The set stays links one and two: their SUE, by bisection in the test.
    assert by_links(dearer_run(gap=1e-11).routes, "flow") == pytest.approx(logit_root(DEARER[:2], 2000.0, 1.0), rel=1e-9)


@pytest.mark.parametrize("join_rule", ["new", "cheaper"])
def test_with_replace_a_new_route_that_takes_no_place_is_counted_as_left_out(join_rule):
    # Link three, the one route left out, however many searches find it and whatever the joining rule.
    assert dearer_run(join_rule=join_rule).record["found"]["route_sets"]["routes_left_out"] == 1


# Links one (10 min) and two (11 min), 1 000 veh/h each, `narrow` (12 min, 100 veh/h) and `flat` (12.5 min, no
# capacity); 2 000 veh/h, nest_scale 1, at most two routes, four looked at per search. The set starts from links one
# and two; at their SUE (by bisection: 12.03 and 12.19 min) `narrow`, empty, takes 12 min and the place of link two,
# and `flat` (12.5 min) costs more than what is then the set's costliest route (12.03 min): it is left out. With link
# two's 921 veh/h `narrow` takes far longer; at the SUE of links one and `narrow` (26.6 and 29.0 min) `flat` costs
# less than the set's costliest route, and takes the place of `narrow`.
LATER = [("one", 10.0, 1000.0), ("two", 11.0, 1000.0), ("narrow", 12.0, 100.0), ("flat", 12.5, np.nan)]


def test_with_replace_a_route_left_out_at_one_search_can_take_a_place_at_a_later_one():
    # So the loop ends at the SUE of links one and `flat` (by bisection in the test).
    result = run(parallel(LATER, 2000.0), nest_scale=1.0, seed_routes=2, search_routes=4, cap_routes=2, at_cap="replace", gap=1e-11)
    assert by_links(result.routes, "flow") == pytest.approx(logit_root([LATER[0], LATER[3]], 2000.0, 1.0), rel=1e-9)


def test_a_route_that_took_a_place_in_the_end_is_not_counted_as_left_out():
    # `flat` was left out at one search and joined at the next: no route is left out at the end.
    result = run(parallel(LATER, 2000.0), nest_scale=1.0, seed_routes=2, search_routes=4, cap_routes=2, at_cap="replace")
    assert result.record["found"]["route_sets"]["routes_left_out"] == 0


def test_with_replace_a_new_route_of_the_cost_of_the_sets_costliest_takes_no_place():
    # Links of 10, 12 and 12 min without capacities, at most two routes, three looked at per search, the set started
    # from link one: one of the links of 12 min joins, and the other, which costs the same and not less, takes no place.
    result = run(parallel([("one", 10.0, np.nan), ("two", 12.0, np.nan), ("three", 12.0, np.nan)], 100.0), seed_routes=1, search_routes=3, cap_routes=2, at_cap="replace")
    assert result.record["found"]["route_sets"]["routes_replaced"] == 0


# One route a pair: nothing to find an equilibrium between.
ONE_ROUTE = [("one", 10.0, 1000.0), ("two", 12.0, 2000.0)]


def test_at_a_cap_of_one_replace_is_taken_as_keep_and_every_trip_stays_on_the_route_the_set_starts_from():
    # All 2 000 veh/h on link one, the cheapest at free-flow times, although it then takes 10 * (1 + 0.15 * 2 ** 4) =
    # 34 min against link two's 12: the all-or-nothing loading.
    assert by_links(run(parallel(ONE_ROUTE, 2000.0), cap_routes=1, at_cap="replace").routes, "flow") == {"one": 2000.0}


def test_replace_at_a_cap_of_one_is_warned_of_once():
    case = parallel(ONE_ROUTE, 2000.0)
    with pytest.warns(omn.TableWarning, match="^replace_at_a_cap_of_one") as caught:
        omn.assign(case.network, case.demand, mode="car", routes="logit", cap_routes=1, at_cap="replace")
    assert len([one for one in caught if str(one.message).startswith("replace_at_a_cap_of_one")]) == 1


# Properties of the replacement on Sioux Falls: at most two routes a pair, a search at every iteration, so that many
# routes take another's place.
REPLACING = dict(cap_routes=2, at_cap="replace", search_gap=np.inf, gap=0.0)


@pytest.mark.parametrize("iterations", [2, 5, 30])
def test_a_pairs_route_flows_add_up_to_its_trips_after_routes_took_anothers_place(sioux_falls, iterations):
    # The flow of a route that leaves moves to the route that takes its place: none is lost.
    result = run(sioux_falls, max_iterations=iterations, **REPLACING)
    trips = sioux_falls.demand.table.groupby(["origin", "destination"])["trips_per_h"].sum()
    trips = trips[(trips > 0) & (trips.index.get_level_values(0) != trips.index.get_level_values(1))]
    assert result.routes.groupby(["origin", "destination"])["flow"].sum().to_dict() == pytest.approx(trips.to_dict(), rel=1e-12)


def test_the_links_carry_the_route_flows_after_routes_took_anothers_place(sioux_falls):
    # Each link's flow is the sum of the flows of the routes whose list of links names it.
    result = run(sioux_falls, max_iterations=30, **REPLACING)
    summed = Counter()
    for links, flow in zip(result.routes["links"], result.routes["flow"]):
        for link in links.split(";"):
            summed[link] += flow
    expected = {link: summed.get(link, 0.0) for link in result.links["link_id"]}
    assert result.links.set_index("link_id")["flow"].to_dict() == pytest.approx(expected, rel=1e-12, abs=1e-9)


def test_every_route_runs_from_its_origin_to_its_destination_after_routes_took_anothers_place(sioux_falls):
    # Each route's links, read from the links table: the first leaves the origin's node, each next leaves the node the
    # one before reaches, the last reaches the destination's node.
    result = run(sioux_falls, max_iterations=30, **REPLACING)
    ends = sioux_falls.network.links.set_index("link_id")[["upstream", "downstream"]]
    node = dict(zip(sioux_falls.network.zones["zone_id"], sioux_falls.network.zones["node_id"]))
    broken = []
    for origin, destination, links in zip(result.routes["origin"], result.routes["destination"], result.routes["links"]):
        path = ends.loc[links.split(";")]
        whole = path["upstream"].iloc[0] == node[origin] and path["downstream"].iloc[-1] == node[destination]
        if not whole or (path["downstream"].to_numpy()[:-1] != path["upstream"].to_numpy()[1:]).any():
            broken.append((origin, destination, links))
    assert broken == []


@pytest.mark.parametrize("threads", [2, 8])
def test_a_capped_sue_is_identical_at_any_number_of_threads(sioux_falls, threads):
    one, other = (run(sioux_falls, seed_routes=2, max_iterations=20, threads=t, **(REPLACING | {"cap_routes": 3})) for t in (1, threads))
    assert all(numbers(getattr(one, name)) == numbers(getattr(other, name)) for name in ("links", "link_classes", "routes", "skims", "iterations"))


# The sets a run starts from.

# A grid of three by three nodes, streets both ways, each link with its own time (no two routes cost the same).
GRID_PAIRS = [("z0", "z8"), ("z2", "z6"), ("z3", "z5"), ("z8", "z1")]


def grid():
    rng = np.random.default_rng(7)
    nodes = pd.DataFrame({"node_id": [f"n{i}" for i in range(9)], "x_m": [1000.0 * (i % 3) for i in range(9)], "y_m": [1000.0 * (i // 3) for i in range(9)]})
    sides = [(a, b) for a in range(9) for b in range(9) if (abs(a - b) == 3) or (abs(a - b) == 1 and a // 3 == b // 3)]
    links = pd.DataFrame(
        {"link_id": [f"n{a}>n{b}" for a, b in sides], "upstream": [f"n{a}" for a, _ in sides], "downstream": [f"n{b}" for _, b in sides], "modes": "car",
         "car_time_min": rng.uniform(2.0, 5.0, len(sides)), "capacity_veh_h": 1000.0}
    )  # fmt: skip
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": [f"z{i}" for i in range(9)], "node_id": [f"n{i}" for i in range(9)]}))
    demand = pd.DataFrame([(o, d, "everyone", "car", 100.0) for o, d in GRID_PAIRS], columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    return omn.Case("grid", network, omn.Demand.from_table(demand, network))


def searched(links, origin, destination, k, link_penalty):
    """The route-set search, written again with networkx: the cheapest loopless route, then `k` - 1 times the
    cheapest loopless route not yet in the set at link costs raised to c * (1 + link_penalty * n), n the routes of
    the set on the link. Each route as its link ids joined by `;`."""
    found = []
    for _ in range(k):
        uses = Counter(step for path in found for step in zip(path, path[1:]))
        graph = nx.DiGraph()
        for upstream, downstream, minutes in zip(links["upstream"], links["downstream"], links["car_time_min"]):
            graph.add_edge(upstream, downstream, weight=minutes * (1 + link_penalty * uses[(upstream, downstream)]))
        found.append(next(path for path in nx.shortest_simple_paths(graph, origin, destination, weight="weight") if path not in found))
    return {";".join(f"{a}>{b}" for a, b in zip(path, path[1:])) for path in found}


def test_a_set_started_with_three_routes_holds_the_three_routes_of_the_route_set_search():
    # Without congestion a set keeps the routes it starts with: per pair, those of the search written in the test.
    case = grid()
    result = run(case, congestion=False, seed_routes=3)
    expected = {(o, d): searched(case.network.links, f"n{o[1]}", f"n{d[1]}", 3, 0.2) for o, d in GRID_PAIRS}
    assert result.routes.groupby(["origin", "destination"])["links"].agg(set).to_dict() == expected


def test_a_set_asked_to_start_with_more_routes_than_the_cap_starts_with_the_cap():
    # Seven links side by side, 10 to 16 min, no congestion: four asked for the start, at most two held.
    result = run(parallel([(f"l{minutes}", float(minutes), np.nan) for minutes in range(10, 17)], 100.0), congestion=False, seed_routes=4, cap_routes=2)
    assert sorted(result.routes["links"]) == ["l10", "l11"]


def test_a_start_with_more_routes_than_the_cap_is_warned_of_once():
    case = parallel([(f"l{minutes}", float(minutes), np.nan) for minutes in range(10, 17)], 100.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        omn.assign(case.network, case.demand, mode="car", routes="logit", route_set="grown", congestion=False, seed_routes=4, cap_routes=2)
    assert len([one for one in caught if str(one.message).startswith("seed_above_cap")]) == 1


def test_a_cap_below_the_default_seed_lowers_the_seed_without_a_warning():
    # The same seven links, at most two held, the seed left at its default (3): the sets start from two routes, the
    # two cheapest links (10 and 11 min; link l10 raised by the link penalty of 0.2 costs 12), and the seed, which
    # the caller did not ask for, is not warned of.
    case = parallel([(f"l{minutes}", float(minutes), np.nan) for minutes in range(10, 17)], 100.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = omn.assign(case.network, case.demand, mode="car", routes="logit", route_set="grown", congestion=False, cap_routes=2)
    assert ([str(one.message) for one in caught if str(one.message).startswith("seed_above_cap")], sorted(result.routes["links"])) == ([], ["l10", "l11"])


def test_a_set_started_from_a_search_for_more_routes_than_the_cap_takes_the_cheapest():
    # Links of 10, 11 and 13 min, no congestion, three routes searched for, at most two held: the two cheapest.
    result = run(parallel([("one", 10.0, np.nan), ("two", 11.0, np.nan), ("three", 13.0, np.nan)], 2000.0), congestion=False, search_routes=3, cap_routes=2)
    assert sorted(result.routes["links"]) == ["one", "two"]


def test_the_routes_found_for_a_pair_are_taken_cheapest_first_whatever_their_order():
    # One pair, three routes of one link each given dearest first (3, 1 and 2 cost units), at most two held: the
    # links of 1 and 2 cost units, the second and the third.
    routes = RouteSet(3, [[]], np.ones(3))
    routes.add(np.zeros(3, dtype=int), np.ones(3, dtype=int), np.arange(3), arc_cost=np.array([3.0, 1.0, 2.0]), cap=2)
    assert sorted(routes.arcs.tolist()) == [1, 2]


# The rule a route found at a search joins by.

def test_under_the_rule_cheaper_a_route_dearer_than_every_route_of_the_set_does_not_join():
    # Links of 10 min (1 000 veh/h) and 12 min (no capacity), 100 veh/h, two routes looked at per search; the set
    # starts from link one. All 100 on it take 10 * (1 + 0.15 * 0.1 ** 4) = 10.00015 min, so link two (12 min),
    # the second cheapest at every search, costs more than the set's costliest route and never joins.
    result = run(parallel([("one", 10.0, 1000.0), ("two", 12.0, np.nan)], 100.0), seed_routes=1, search_routes=2, join_rule="cheaper")
    assert by_links(result.routes, "flow") == {"one": 100.0}


def test_under_the_rule_new_that_route_joins():
    # The same case under the default rule: link two joins, and the two links' SUE is the root (nest_scale 0.5).
    links = [("one", 10.0, 1000.0), ("two", 12.0, np.nan)]
    result = run(parallel(links, 100.0), seed_routes=1, search_routes=2, join_rule="new", gap=1e-11)
    assert by_links(result.routes, "flow") == pytest.approx(logit_root(links, 100.0, 0.5), rel=1e-9)


# Links one (10 min) and two (12 min), 1 000 veh/h each, and three (12.8 min, no capacity); 2 000 veh/h, nest_scale 1.
BETWEEN = [("one", 10.0, 1000.0), ("two", 12.0, 1000.0), ("three", 12.8, np.nan)]


def test_under_the_rule_cheaper_a_route_between_the_sets_cheapest_and_costliest_joins():
    # The set starts from links one and two (12 min comes before 12.8). Their SUE (by bisection: 12.63 min on one,
    # 12.94 on two) puts link three (12.8 min) between the set's cheapest and costliest routes, and it is the second
    # cheapest, so it joins: the SUE of the three links.
    result = run(parallel(BETWEEN, 2000.0), method="msa", seed_routes=2, search_routes=2, join_rule="cheaper", nest_scale=1.0, gap=1e-11, max_iterations=3000)
    assert by_links(result.routes, "flow") == pytest.approx(logit_root(BETWEEN, 2000.0, 1.0), rel=1e-9)


def test_under_the_rule_cheaper_a_route_of_the_cost_of_the_sets_costliest_joins():
    # Two links of 10 min without capacities, two routes looked at per search, the set started from one of them: the
    # other costs no more, joins, and the logit gives two routes of one cost half the 100 veh/h each.
    result = run(parallel([("one", 10.0, np.nan), ("two", 10.0, np.nan)], 100.0), seed_routes=1, search_routes=2, join_rule="cheaper")
    assert by_links(result.routes, "flow") == pytest.approx({"one": 50.0, "two": 50.0}, rel=1e-12)


def test_the_rule_cheaper_is_not_for_the_routes_a_set_starts_from():
    # Links of 10, 11 and 13 min, no congestion, two routes searched for: the set starts from the two cheapest, the
    # second among them although it costs more than the first.
    result = run(parallel([("one", 10.0, np.nan), ("two", 11.0, np.nan), ("three", 13.0, np.nan)], 2000.0), congestion=False, search_routes=2, join_rule="cheaper", seed_routes=0, cap_routes=0)
    assert sorted(result.routes["links"]) == ["one", "two"]


def test_with_one_route_a_search_the_rule_cheaper_changes_nothing(sioux_falls):
    # A pair's cheapest route costs no more than any route of its set, so it always joins (a property).
    new, cheaper = (run(sioux_falls, max_iterations=30, join_rule=rule, seed_routes=0, cap_routes=0) for rule in ("new", "cheaper"))
    assert numbers(new.routes) == numbers(cheaper.routes)


# The settings and the record.

def test_the_record_of_a_capped_sue_holds_the_settings_of_its_sets():
    settings = run(parallel(THREE_LINKS, 3000.0), cap_routes=2, at_cap="replace", join_rule="cheaper").record["settings"]
    assert {name: settings[name] for name in ("cap_routes", "at_cap", "join_rule")} == {"cap_routes": 2, "at_cap": "replace", "join_rule": "cheaper"}


def test_the_record_of_a_sue_without_a_cap_does_not_name_what_happens_at_the_cap():
    # `at_cap` is read only when a set can be full.
    assert "at_cap" not in run(parallel(THREE_LINKS, 3000.0), seed_routes=0, cap_routes=0).record["settings"]


@pytest.mark.parametrize("setting", [{"cap_routes": -1}, {"cap_routes": 2.5}, {"at_cap": "drop"}, {"join_rule": "better"}])
def test_a_setting_of_the_cap_out_of_its_range_is_refused(setting):
    case = parallel(THREE_LINKS, 3000.0)
    with pytest.raises(ValueError, match=next(iter(setting))):
        omn.assign(case.network, case.demand, mode="car", routes="logit", **setting)
