"""Route sets made by a recipe: the generators (`route_generators`), the filters and the order of taking. Every
expected set is worked out by hand on a network of three routes, found by networkx on a grid, or follows from a
property (the cheapest route is always in the set; a draw's distribution at closed form).

The hand network, for bikes at 15 km/h (250 m a minute), from O to D:
    A  O -> M -> D        1 000 m + 1 500 m            2 500 m   10.00 min
    B  O -> S -> M -> D   520 m + 520 m + 1 500 m      2 540 m   10.16 min   shares M -> D with A: 1 500 m, 0.6 of A
    C  O -> D             2 750 m                      2 750 m   11.00 min   shares nothing
"""

import math
import warnings

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import openmobinet as omn
from openmobinet import costs, route_sets
from openmobinet.graph import mode_graph
from test_route_penalty import brute_force, grid

A, B, C = "om;md", "os;sm;md", "od"
NODES = {"node_id": ["O", "S", "M", "D"], "x_m": [0.0, 500.0, 1000.0, 2500.0], "y_m": [0.0, 150.0, 0.0, 0.0]}


def ways(od_m=2750.0, modes="bike", trips_by="bike", **columns):
    """The hand network as a case with 60 trips an hour from O to D by `trips_by`; `od_m` is the length of the direct
    link, `columns` are more link columns (one value per link, in the order om, md, os, sm, od; `length_m` given
    there replaces the lengths)."""
    links = {
        "link_id": ["om", "md", "os", "sm", "od"],
        "upstream": ["O", "M", "O", "S", "O"],
        "downstream": ["M", "D", "S", "M", "D"],
        "modes": modes,
        "length_m": [1000.0, 1500.0, 520.0, 520.0, od_m],
        **columns,
    }
    zones = pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]})
    network = omn.Network.from_tables(pd.DataFrame(NODES), pd.DataFrame(links), zones)
    table = pd.DataFrame([("O", "D", "everyone", trips_by, 60.0)], columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    return omn.Case("hand", network, omn.Demand.from_table(table, network))


def links_of(network, k=6, **settings):
    return omn.routes(network, "O", "D", mode="bike", route_set_size=k, **settings)["links"].tolist()


def quietly(function, *args, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return function(*args, **settings)


def logsum(route_costs, nest_scale=0.5):
    return -nest_scale * math.log(sum(math.exp(-c / nest_scale) for c in route_costs))


THREE_CHEAPEST = {"route_generators": ["cheapest"], "route_candidates": 3}


# The defaults.
def test_the_settings_at_their_defaults_give_the_set_of_the_penalty_search():
    # Every setting of the recipe given at its default: the set a brute force picks by the penalty rule (0.2, 0).
    network = grid().network
    assert links_of(network, **route_sets.DEFAULTS) == brute_force(network, 6, 0.2, 0.0)


# The filters, on the three cheapest routes A, B, C.
@pytest.mark.parametrize(("max_overlap", "routes"), [(0.595, [A, C]), (0.61, [A, B])])
def test_a_route_that_shares_more_than_max_overlap_of_a_taken_routes_length_with_it_is_dropped(max_overlap, routes):
    # B has 1 500 m in common with A, 0.6 of A's 2 500 m: dropped at 0.595, taken at 0.61 (the share is of the length
    # of the route taken first, A: of B's own 2 540 m it would be 0.59, under 0.595). Two routes a set.
    assert links_of(ways().network, k=2, max_overlap=max_overlap, **THREE_CHEAPEST) == routes


def test_a_route_that_shares_exactly_max_overlap_with_a_taken_route_is_taken():
    # A is 1 500 + 1 500 m and B 760 + 760 + 1 500 m: B shares 1 500 m with A, exactly half of A. At 0.5 it is taken.
    network = ways(length_m=[1500.0, 1500.0, 760.0, 760.0, 3500.0]).network
    assert links_of(network, k=2, max_overlap=0.5, **THREE_CHEAPEST) == [A, B]


def test_the_overlap_is_judged_against_each_route_taken_and_not_against_all_of_them_together():
    # O -> M -> D (1 000 + 1 500 m), O -> N -> D (1 500 + 1 300 m) and, the dearest, O -> M -> N -> D (1 000 + 800 +
    # 1 300 m), which shares 1 000 m with the first (0.4 of it) and 1 300 m with the second (0.46 of it): under 0.5
    # of each, so it is taken, though the two shares together are 2 300 of its own 3 100 m.
    nodes = {"node_id": ["O", "M", "N", "D"], "x_m": [0.0, 900.0, 900.0, 2000.0], "y_m": [0.0, 300.0, -300.0, 0.0]}
    links = {"link_id": ["om", "md", "on", "nd", "mn"], "upstream": ["O", "M", "O", "N", "M"], "downstream": ["M", "D", "N", "D", "N"], "modes": "bike", "length_m": [1000.0, 1500.0, 1500.0, 1300.0, 800.0]}
    zones = pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]})
    network = omn.Network.from_tables(pd.DataFrame(nodes), pd.DataFrame(links), zones)
    assert links_of(network, max_overlap=0.5, **THREE_CHEAPEST) == ["om;md", "on;nd", "om;mn;nd"]


@pytest.mark.parametrize(("max_detour_cost", "routes"), [(0.0, [A]), (0.05, [A, B]), (0.2, [A, B, C])])
def test_a_route_dearer_than_the_cheapest_by_more_than_max_detour_cost_is_dropped(max_detour_cost, routes):
    # A costs 10 minutes: at 0 only routes of 10; at 0.05 up to 10.5 (B: 10.16); at 0.2 up to 12 (C: 11).
    assert links_of(ways().network, max_detour_cost=max_detour_cost, **THREE_CHEAPEST) == routes


@pytest.mark.parametrize("bound", ["max_detour_cost", "max_detour_length"])
def test_a_route_exactly_at_a_detour_bound_is_taken(bound):
    # Two links side by side of 2 500 and 5 000 m, 10 and 20 minutes: the second is exactly (1 + 1) times the first.
    assert links_of(two_links(second_m=5000.0), **{bound: 1.0}, **THREE_CHEAPEST) == ["one", "two"]


def test_the_bound_on_length_is_against_the_length_of_the_cheapest_route_and_not_of_the_shortest():
    # The direct link is 2 000 m at 8 km/h (15 minutes): the shortest route and the dearest. A bound of 0.1 is
    # against the cheapest route's 2 500 m: up to 2 750 m, so B (2 540 m) stays; against the shortest it would go.
    network = ways(od_m=2000.0, bike_speed_km_h=[15.0, 15.0, 15.0, 15.0, 8.0]).network
    assert links_of(network, max_detour_length=0.1, **THREE_CHEAPEST) == [A, B, C]


@pytest.mark.parametrize(("bound", "routes"), [("max_detour_length", [A, B]), ("max_detour_cost", [A, B, C])])
def test_the_bound_on_length_reads_the_length_and_not_the_cost(bound, routes):
    # The direct link is 4 000 m at 20 km/h: 12 minutes, 0.2 dearer than A and 0.6 longer. A bound of 0.5 on the
    # length drops it; the same bound on the cost keeps it.
    network = ways(od_m=4000.0, bike_speed_km_h=[15.0, 15.0, 15.0, 15.0, 20.0]).network
    assert links_of(network, **{bound: 0.5}, **THREE_CHEAPEST) == routes


def parallel_links():
    """O -> A of 2 000 m, then two links side by side from A to D (4 000 m and 4 100 m), and O -> D of 6 200 m."""
    nodes = {"node_id": ["O", "A", "D"], "x_m": [0.0, 2000.0, 6000.0], "y_m": [0.0, 0.0, 0.0]}
    links = {"link_id": ["oa", "ad1", "ad2", "od"], "upstream": ["O", "A", "A", "O"], "downstream": ["A", "D", "D", "D"], "modes": "bike", "length_m": [2000.0, 4000.0, 4100.0, 6200.0]}
    zones = pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]})
    return omn.Network.from_tables(pd.DataFrame(nodes), pd.DataFrame(links), zones)


@pytest.mark.parametrize(("parallel_routes", "routes"), [("kept", ["oa;ad1", "oa;ad2", "od"]), ("dropped", ["oa;ad1", "od"])])
def test_of_the_routes_through_the_same_nodes_only_the_cheapest_stays_when_parallel_routes_are_dropped(parallel_routes, routes):
    assert links_of(parallel_links(), parallel_routes=parallel_routes, **THREE_CHEAPEST) == routes


def two_parallel_and_two_more(**columns):
    """O -> D (5 000 m, the cheapest), O -> A then two links side by side to D (2 000 + 4 000 m and 2 000 + 4 100 m),
    and O -> B -> D (3 000 + 3 050 m); `columns` are more link columns, in the order oa, ad1, ad2, od, ob, bd."""
    nodes = {"node_id": ["O", "A", "B", "D"], "x_m": [0.0, 2000.0, 2500.0, 5000.0], "y_m": [0.0, 500.0, -500.0, 0.0]}
    links = {"link_id": ["oa", "ad1", "ad2", "od", "ob", "bd"], "upstream": ["O", "A", "A", "O", "O", "B"], "downstream": ["A", "D", "D", "D", "B", "D"],
             "modes": "bike", "length_m": [2000.0, 4000.0, 4100.0, 5000.0, 3000.0, 3050.0], **columns}  # fmt: skip
    zones = pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]})
    return omn.Network.from_tables(pd.DataFrame(nodes), pd.DataFrame(links), zones)


#: Stress is least on O -> A -> D by the second of the two links side by side; scenery on O -> B -> D.
STRESS, SCENERY = [1.0, 5.0, 1.0, 10.0, 5.0, 5.0], [5.0, 5.0, 5.0, 20.0, 1.0, 1.0]


def test_of_the_routes_through_the_same_nodes_the_cheapest_stays_also_when_the_dearer_was_found_first():
    # The label of stress finds oa;ad2 before the four cheapest routes find its cheaper twin oa;ad1: the twin stays.
    network = two_parallel_and_two_more(stress=STRESS)
    recipe = {"route_generators": ["labels", "cheapest"], "route_labels": ["stress"], "route_candidates": 4, "parallel_routes": "dropped"}
    assert links_of(network, **recipe) == ["od", "oa;ad1", "ob;bd"]


def test_the_route_that_stays_of_those_through_the_same_nodes_is_found_as_often_as_all_of_them():
    # oa;ad2 is found twice (the label of stress, the cheapest routes) and oa;ad1 once: the one that stays counts
    # three times, more than ob;bd (twice: the label of scenery, the cheapest routes). Two routes a set, the most
    # found first: the cheapest route od, then oa;ad1.
    network = two_parallel_and_two_more(stress=STRESS, scenery=SCENERY)
    recipe = {"route_generators": ["labels", "cheapest"], "route_labels": ["stress", "scenery"], "route_candidates": 4, "parallel_routes": "dropped", "route_selection": "frequent"}
    assert links_of(network, k=2, **recipe) == ["od", "oa;ad1"]


# The generators.
@pytest.mark.parametrize(("eliminations", "routes"), [(1, [A, C]), (2, [A, B, C])])
def test_link_elimination_closes_the_links_at_even_places_along_the_cheapest_route(eliminations, routes):
    # A costs 4 + 6 minutes. One link: the one in which the cost passes 5, M -> D; without it the cheapest is C.
    # Two links: where it passes 2.5 and 7.5, O -> M and M -> D; without O -> M the cheapest is B.
    assert links_of(ways().network, route_generators=["elimination"], route_eliminations=eliminations) == routes


def networkx_eliminations(network, n):
    """The routes of link elimination on a network of bike links from O to D, by networkx: the cheapest route, and
    the cheapest route without each of the links in which its cost passes (i + 1/2) / n of its whole; cheapest first."""
    links = network.links
    graph = nx.DiGraph()
    for row in links.itertuples():
        graph.add_edge(row.upstream, row.downstream, link=row.link_id, cost=row.length_m)

    def route(g):
        path = nx.shortest_path(g, "O", "D", weight="cost")
        return [(a, b) for a, b in zip(path, path[1:])]

    first = route(graph)
    along = np.cumsum([graph.edges[edge]["cost"] for edge in first])
    closed = sorted({int(np.searchsorted(along, (i + 0.5) / n * along[-1])) for i in range(n)})
    found = [first]
    for place in closed:
        without = graph.copy()
        without.remove_edge(*first[place])
        found.append(route(without))
    names = {";".join(graph.edges[edge]["link"] for edge in one): sum(graph.edges[edge]["cost"] for edge in one) for one in found}
    return sorted(names, key=names.get)


def test_link_elimination_on_a_grid_gives_the_routes_networkx_finds():
    network = grid().network
    assert links_of(network, k=6, route_generators=["elimination"], route_eliminations=5) == networkx_eliminations(network, 5)


def test_the_label_length_adds_the_shortest_route():
    # The direct link is 2 000 m at 8 km/h (15 minutes): the shortest route, and the dearest. A and B are never the
    # shortest, so the set is the cheapest route A and the shortest C.
    network = ways(od_m=2000.0, bike_speed_km_h=[15.0, 15.0, 15.0, 15.0, 8.0]).network
    assert links_of(network, route_generators=["labels"], route_labels=["length_m"]) == [A, C]


def test_a_label_of_a_link_column_adds_the_route_of_its_least_sum():
    # Stress: A 5 + 5, B 1 + 1 + 5, C 20. The route of least stress is B.
    network = ways(stress=[5.0, 5.0, 1.0, 1.0, 20.0]).network
    assert links_of(network, route_generators=["labels"], route_labels=["stress"]) == [A, B]


def test_the_label_time_adds_the_quickest_route_of_a_class_that_pays_for_more_than_time():
    # A class that pays 1 per minute and 1 per unit of stress: A 10 + 10, B 10.16 + 7, C 11 + 20. Its cheapest route
    # is B; its quickest, which the label adds, is A.
    network = ways(stress=[5.0, 5.0, 1.0, 1.0, 20.0]).network
    classes = omn.Classes({"c": {"coefficients": {"bike_ride_min": 1.0, "bike.stress": 1.0}}})
    found = omn.routes(network, "O", "D", mode="bike", classes=classes, route_generators=["labels"], route_labels=["time"])
    assert found["links"].tolist() == [B, A]


def test_a_label_route_never_takes_a_link_the_class_is_barred_from():
    # The route of least stress is B, by O -> S, which the class may not take: of the routes left the least is A's.
    network = ways(stress=[5.0, 5.0, 1.0, 1.0, 20.0], closed=[False, False, True, False, False]).network
    classes = omn.Classes({"c": {"barred": "closed"}})
    found = omn.routes(network, "O", "D", mode="bike", classes=classes, route_generators=["labels"], route_labels=["stress"])
    assert found["links"].tolist() == [A]


def test_a_label_whose_column_lacks_a_value_on_a_link_of_the_mode_is_left_out():
    network = ways(stress=[5.0, 5.0, 1.0, 1.0, float("nan")]).network
    found = quietly(omn.routes, network, "O", "D", mode="bike", route_generators=["labels"], route_labels=["stress"])
    assert found["links"].tolist() == [A]


def test_a_label_left_out_is_warned_of_once_and_counted_in_the_record_of_an_assignment():
    case = ways(stress=[5.0, 5.0, 1.0, 1.0, float("nan")])
    with pytest.warns(omn.TableWarning, match="^labels_left_out") as caught:
        result = omn.assign(case.network, case.demand, mode="bike", route_generators=["labels"], route_labels=["stress"])
    said = [one for one in caught if str(one.message).startswith("labels_left_out")]
    assert (len(said), result.record["warnings"]["labels_left_out"]) == (1, 1)


def test_a_label_left_out_is_counted_in_the_record_of_a_run():
    case = ways(stress=[5.0, 5.0, 1.0, 1.0, float("nan")])
    result = quietly(omn.run, case.network, case.demand, route_generators=["labels"], route_labels=["stress"])
    assert result.record["warnings"]["labels_left_out"] == 1


@pytest.mark.parametrize("setting", [{"route_labels": ["scenery"]}, {"draw_congestion_column": "scenery"}])
def test_a_column_that_the_links_lack_is_refused_also_when_no_generator_reads_it(setting):
    # Neither the labels nor the draws are named: the name is checked all the same, so that a name misspelt is found.
    case = ways()
    with pytest.raises(ValueError, match="scenery"):
        quietly(omn.assign, case.network, case.demand, mode="bike", **setting)
    with pytest.raises(ValueError, match="scenery"):
        omn.routes(case.network, "O", "D", mode="bike", **setting)


@pytest.mark.parametrize("setting", [{"route_labels": ["scenery"]}, {"draw_congestion_column": "scenery"}])
def test_a_skim_refuses_a_column_that_the_links_lack_also_when_no_generator_reads_it(setting):
    # The skims search their own sets (pairs without demand): the same check as an assignment's.
    with pytest.raises(ValueError, match="scenery"):
        quietly(omn.skim, ways().network, mode="bike", **setting)


def test_a_label_that_is_no_link_column_is_refused():
    with pytest.raises(ValueError, match="route_labels"):
        links_of(ways().network, route_generators=["labels"], route_labels=["scenery"])


def two_links(second_m=2750.0, **columns):
    """Two links side by side from O to D: 2 500 m (10 minutes by bike) and `second_m` (2 750 m: 11 minutes)."""
    nodes = {"node_id": ["O", "D"], "x_m": [0.0, 2500.0], "y_m": [0.0, 0.0]}
    links = {"link_id": ["one", "two"], "upstream": ["O", "O"], "downstream": ["D", "D"], "modes": "bike", "length_m": [2500.0, second_m], **columns}
    zones = pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]})
    return omn.Network.from_tables(pd.DataFrame(nodes), pd.DataFrame(links), zones)


def drawn_links(network, draws, **settings):
    """The link of the two that each of `draws` draws takes from O to D (0: the first)."""
    graph = mode_graph(network, "bike")
    cost = costs.free_flow_min(network, "bike")[graph.link_rows]
    recipe = {**route_sets.DEFAULTS, "route_draws": draws, **settings}
    search = route_sets.search_of(network, graph, cost, [graph.zone_node["O"]], [graph.zone_node["D"]], 2, 1, {}, (0.0, 0.0), recipe)
    return [int(route[0]) for route in route_sets.draw_routes(search)[0]]


def share_of_draws_on_the_first_link(network, draws, **settings):
    """Of `draws` draws on the two links, the share in which the first link is the cheaper."""
    return float(np.mean([link == 0 for link in drawn_links(network, draws, **settings)]))


def test_another_seed_draws_other_numbers():
    # 200 draws between two links of 10 and 11 minutes at a spread of 0.2: each draw takes the first link with a
    # probability of 0.63, so two seeds give the same 200 choices with a probability below 0.54^200.
    assert drawn_links(two_links(), 200, route_seed=1) != drawn_links(two_links(), 200, route_seed=2)


def normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def test_a_draw_multiplies_each_link_cost_by_a_lognormal_factor_of_the_spread():
    # Costs 10 and 30 minutes, each times exp(1.0 z): the first is the cheaper with probability
    # Phi(ln(30 / 10) / (1.0 * sqrt(2))) = 0.781. Over 20 000 draws the share is within 4 standard errors of it
    # (0.012); a normal factor 1 + z, cut at zero, would give 0.757.
    expected = normal_cdf(math.log(3.0) / math.sqrt(2.0))
    share = share_of_draws_on_the_first_link(two_links(second_m=7500.0), 20000, draw_spread=1.0)
    assert share == pytest.approx(expected, abs=4 * math.sqrt(expected * (1 - expected) / 20000))


def test_a_link_prone_to_congestion_is_drawn_with_a_wider_spread():
    # The first link has the value 1 in the column, the second 0; at `draw_congestion` 2 their spreads are 0.6 and
    # 0.2: the first is the cheaper with probability Phi(ln(1.1) / sqrt(0.6^2 + 0.2^2)) = 0.560 (0.632 without).
    expected = normal_cdf(math.log(1.1) / math.sqrt(0.6**2 + 0.2**2))
    share = share_of_draws_on_the_first_link(two_links(prone=[1.0, 0.0]), 4000, draw_spread=0.2, draw_congestion=2.0, draw_congestion_column="prone")
    assert share == pytest.approx(expected, abs=4 * math.sqrt(expected * (1 - expected) / 4000))


def test_draws_without_spread_give_the_cheapest_route_alone():
    assert links_of(ways().network, route_generators=["draws"], draw_spread=0.0) == [A]


def test_draws_with_a_wide_spread_find_every_route_of_the_hand_network():
    # At a spread of 1 each of the three routes is the cheapest of a draw with a probability above 0.1 (their costs
    # differ by a tenth, their factors by far more), so 200 draws miss one with a probability below 3 * 0.9^200.
    assert links_of(ways().network, route_generators=["draws"], draw_spread=1.0, route_draws=200) == [A, B, C]


def test_the_same_seed_gives_the_same_sets_on_a_new_network():
    recipe = {"route_generators": ["draws"], "draw_spread": 0.5, "route_seed": 7}
    assert links_of(grid().network, **recipe) == links_of(grid().network, **recipe)


@pytest.mark.parametrize("generator", ["penalty", "cheapest", "draws", "labels", "elimination"])
def test_the_first_route_of_a_set_is_the_pairs_cheapest_route_whatever_the_generator(generator):
    network = grid().network
    graph = nx.DiGraph()
    for row in network.links.itertuples():
        graph.add_edge(row.upstream, row.downstream, link=row.link_id, cost=row.length_m)
    path = nx.shortest_path(graph, "O", "D", weight="cost")
    cheapest = ";".join(graph.edges[a, b]["link"] for a, b in zip(path, path[1:]))
    assert links_of(network, route_generators=[generator], draw_spread=1.0, max_overlap=0.3)[0] == cheapest


def test_every_route_of_a_set_of_all_generators_is_a_loopless_route_of_the_pair_and_is_there_once():
    network = grid().network
    ends = network.links.set_index("link_id")[["upstream", "downstream"]]
    found = links_of(network, k=12, route_generators=["penalty", "cheapest", "draws", "labels", "elimination"], draw_spread=0.5)
    for route in found:
        links = route.split(";")
        nodes = [ends.loc[links[0], "upstream"], *ends.loc[links, "downstream"]]
        assert (nodes[0], nodes[-1], len(set(nodes))) == ("O", "D", len(nodes))
        assert all(ends.loc[a, "downstream"] == ends.loc[b, "upstream"] for a, b in zip(links, links[1:]))
    assert len(set(found)) == len(found)


def test_a_set_of_one_route_is_the_cheapest_route_whatever_the_recipe():
    assert links_of(ways().network, k=1, route_generators=["draws", "elimination"], draw_spread=1.0) == [A]


# The order of taking.
@pytest.mark.parametrize(("route_selection", "routes"), [("cheapest", [A, B]), ("frequent", [A, C])])
def test_frequent_takes_first_the_routes_the_generators_found_most_often(route_selection, routes):
    # The direct link is 2 000 m at 8 km/h (15 minutes). The three cheapest routes find A, B and C once each; the
    # label of length finds C again. Two routes a set: by cost A and B; by how often found A (always first) and C.
    network = ways(od_m=2000.0, bike_speed_km_h=[15.0, 15.0, 15.0, 15.0, 8.0]).network
    recipe = {"route_generators": ["cheapest", "labels"], "route_candidates": 3, "route_labels": ["length_m"], "route_selection": route_selection}
    assert links_of(network, k=2, **recipe) == routes


def test_frequent_takes_the_cheaper_first_of_routes_found_equally_often():
    # The three cheapest routes find B and C once each: of the two, B is the cheaper.
    assert links_of(ways().network, k=2, route_selection="frequent", **THREE_CHEAPEST) == [A, B]


def test_a_set_is_listed_cheapest_first_whatever_the_order_its_routes_were_taken_in():
    # As above with three routes a set: taken in the order A, C, B, listed by cost: A (10), B (10.16), C (15 minutes).
    network = ways(od_m=2000.0, bike_speed_km_h=[15.0, 15.0, 15.0, 15.0, 8.0]).network
    recipe = {"route_generators": ["cheapest", "labels"], "route_candidates": 3, "route_labels": ["length_m"], "route_selection": "frequent"}
    assert links_of(network, k=3, **recipe) == [A, B, C]


def test_the_cheapest_route_is_taken_first_even_when_another_route_was_found_more_often():
    # As above, with a label of stress whose least sum is C's too: C is found three times, A twice, B once. Two
    # routes a set: the cheapest route A, then C.
    network = ways(od_m=2000.0, bike_speed_km_h=[15.0, 15.0, 15.0, 15.0, 8.0], stress=[5.0, 5.0, 4.0, 4.0, 1.0]).network
    recipe = {"route_generators": ["cheapest", "labels"], "route_candidates": 3, "route_labels": ["length_m", "stress"], "route_selection": "frequent"}
    assert links_of(network, k=2, **recipe) == [A, C]


# Where route sets are made: each takes the recipe. At two routes a set the penalty search gives A and C (B, at 0.2
# more on the link it shares with A, costs 11.36 against C's 11), and the two cheapest routes are A and B (10 and
# 10.16 minutes): a place that does not pass the recipe on is seen by its set.
TWO_CHEAPEST = {"route_set_size": 2, "route_generators": ["cheapest"]}


def test_the_logit_loading_of_bikes_spreads_over_the_set_of_the_recipe():
    case = ways()
    flow = quietly(omn.assign, case.network, case.demand, mode="bike", **TWO_CHEAPEST).routes.set_index("links")["flow"]
    assert flow.to_dict() == pytest.approx({A: 60.0 / (1 + math.exp(-0.16 / 0.5)), B: 60.0 / (1 + math.exp(0.16 / 0.5))})


def cars():
    return ways(modes="car;bike", trips_by="car", car_speed_km_h=15.0, capacity_veh_h=1e9)


def test_the_route_based_sue_of_cars_is_on_the_sets_of_the_recipe():
    case = cars()
    result = quietly(omn.assign, case.network, case.demand, mode="car", routes="logit", route_set="fixed", max_iterations=2, **TWO_CHEAPEST)
    assert sorted(result.routes["links"]) == sorted([A, B])


def test_the_link_based_sue_starts_from_the_seed_routes_of_the_recipe():
    case = cars()
    result = quietly(omn.assign, case.network, case.demand, mode="car", routes="logit", route_set="grown", seed_routes=2, max_iterations=2, **TWO_CHEAPEST)
    assert sorted(result.routes["links"]) == sorted([A, B])


def test_the_search_of_the_link_based_sue_takes_the_routes_of_the_recipe():
    # Without a seed the sets are those the search finds, two routes a search: its two cheapest are A and B; with
    # three candidates and an overlap of at most 0.5 (B shares 0.6 of A) they are A and C.
    case = cars()
    recipe = {"search_routes": 2, "route_candidates": 3, "max_overlap": 0.5}
    result = quietly(omn.assign, case.network, case.demand, mode="car", routes="logit", route_set="grown", max_iterations=2, **recipe)
    assert sorted(result.routes["links"]) == sorted([A, C])


def test_the_skims_of_every_pair_take_the_logsum_over_the_set_of_the_recipe():
    skims = quietly(omn.skim, ways().network, mode="bike", **TWO_CHEAPEST)
    pair = skims[(skims["origin"] == "O") & (skims["destination"] == "D")]
    assert pair["logsum"].iloc[0] == pytest.approx(logsum([10.0, 10.16]))


def test_the_choice_of_mode_costs_a_mode_by_the_logsum_of_the_set_of_the_recipe():
    case = ways()
    result = quietly(omn.run, case.network, case.demand, **TWO_CHEAPEST)
    assert result.modes["logsum"].iloc[0] == pytest.approx(logsum([10.0, 10.16]))


def test_one_network_keeps_the_sets_of_each_recipe_and_of_each_size_apart():
    # The sets found are kept with the network: asked again by another recipe or at another size, the set is that one's.
    network = ways().network
    assert links_of(network, k=2, route_generators=["cheapest"]) == [A, B]
    assert links_of(network, k=2, route_generators=["cheapest"], route_candidates=3, max_overlap=0.5) == [A, C]
    assert links_of(network, k=3, route_generators=["cheapest"]) == [A, B, C]
    assert links_of(network, k=2, route_generators=["cheapest"]) == [A, B]


# A setting that nothing reads, or that binds nowhere, changes nothing: also among routes of equal cost.
def tied_grid(n=4, across_m=1000.0, up_m=1000.0):
    """An `n` by `n` grid of nodes with links both ways, `across_m` long one way and `up_m` the other, O at one corner
    and D at the opposite one: its shortest routes all cost the same (20 of them at 4 by 4)."""
    name = {(i, j): f"n{i}{j}" for i in range(n) for j in range(n)}
    name[(0, 0)], name[(n - 1, n - 1)] = "O", "D"
    nodes = {"node_id": list(name.values()), "x_m": [1000.0 * i for i, _ in name], "y_m": [1000.0 * j for _, j in name]}
    steps = [(one, name[(i + di, j + dj)], across_m if di else up_m) for (i, j), one in name.items() for di, dj in ((1, 0), (0, 1)) if (i + di, j + dj) in name]
    links = [(f"{a}-{b}", a, b, length) for one, other, length in steps for a, b in ((one, other), (other, one))]
    table = pd.DataFrame(links, columns=["link_id", "upstream", "downstream", "length_m"]).assign(modes="bike")
    zones = pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]})
    return omn.Network.from_tables(pd.DataFrame(nodes), table, zones)


@pytest.mark.parametrize(
    "idle",
    [{"route_seed": 2}, {"route_labels": ["time"]}, {"draw_spread": 0.9}, {"route_candidates": 6}, {"max_detour_cost": 1000.0}, {"max_detour_length": 1000.0},
     {"max_overlap": 0.999}, {"route_selection": "frequent"}, {"parallel_routes": "dropped"}],
)  # fmt: skip
def test_a_setting_that_is_not_read_or_does_not_bind_leaves_the_set_as_it_is_among_routes_of_equal_cost(idle):
    # Six routes of the 20 that tie: the same six, in the same order, with the setting as without. (No two routes of
    # this grid pass the same nodes, and none shares all its length with another.)
    assert links_of(tied_grid(), **idle) == links_of(tied_grid())


@pytest.mark.parametrize("idle", [{"route_candidates": 6}, {"max_detour_cost": 1000.0}])
def test_a_setting_that_does_not_bind_leaves_the_set_as_it_is_among_routes_of_fourteen_links_of_equal_cost(idle):
    # An 8 by 8 grid with links of 4.0 minutes one way and 4.4 the other: every shortest route has seven of each,
    # and which sum comes out a last digit lower depends on the order its fourteen links are added in.
    assert links_of(tied_grid(8, 1000.0, 1100.0), **idle) == links_of(tied_grid(8, 1000.0, 1100.0))


def test_a_set_of_one_route_among_routes_of_equal_cost_is_the_same_route_whatever_the_recipe():
    # A square: across then up, or up then across, 4.0 + 4.4 minutes either way.
    square = tied_grid(2, 1000.0, 1100.0)
    assert links_of(square, k=1, route_generators=["draws"], draw_spread=0.0) == links_of(square, k=1)


# The record and the settings.
def test_the_record_names_the_settings_of_the_recipe_that_the_sets_read():
    # Draws and the filters are read; the settings of the generators not named are not.
    case = ways()
    settings = quietly(omn.assign, case.network, case.demand, mode="bike", route_generators=["draws"], max_overlap=0.5).record["settings"]
    recipe = {name: settings[name] for name in settings if name in route_sets.DEFAULTS}
    assert recipe == {
        "route_generators": ["draws"], "route_draws": 20, "draw_spread": 0.2, "draw_congestion": 0.0, "route_seed": 1,
        "max_detour_cost": math.inf, "max_detour_length": math.inf, "max_overlap": 0.5, "parallel_routes": "kept", "route_selection": "cheapest",
    }  # fmt: skip


def test_the_record_does_not_name_a_setting_of_a_generator_that_is_not_named():
    # The seed is read by the draws alone: without them the record is that of a run without the setting.
    case = ways()
    settings = quietly(omn.assign, case.network, case.demand, mode="bike", route_seed=2, threads=1).record["settings"]
    assert [name for name in settings if name in route_sets.DEFAULTS] == []


@pytest.mark.parametrize(("grown", "named"), [({"seed_routes": 0, "cap_routes": 0}, False), ({"seed_routes": 2}, True), ({"seed_routes": 0, "cap_routes": 0, "search_routes": 2}, True), ({"seed_routes": 0, "cap_routes": 0, "skim_pairs": "all"}, True)])
def test_the_record_of_a_link_based_sue_names_the_recipe_only_when_a_search_reads_it(grown, named):
    # Sets that grow by each pair's cheapest route search no set of several routes: the filter is read by nothing.
    # With a seed, with two routes a search, or with the skims of every pair, it is read.
    case = cars()
    settings = quietly(omn.assign, case.network, case.demand, mode="car", routes="logit", route_set="grown", max_iterations=2, max_overlap=0.5, **grown).record["settings"]
    assert ("max_overlap" in settings) == named


def test_the_record_of_a_run_with_a_recipe_can_be_saved_and_opened(tmp_path):
    case = ways()
    result = quietly(omn.assign, case.network, case.demand, mode="bike", route_generators=["penalty", "labels"], max_detour_cost=0.5)
    result.save(tmp_path)
    assert omn.Result.open(tmp_path).record["settings"] == result.record["settings"]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("route_generators", ["random_walk"]), ("route_generators", []), ("route_generators", ["draws", "draws"]), ("route_candidates", -1),
        ("route_labels", [3]), ("route_draws", 0), ("draw_spread", -0.1), ("draw_spread", float("inf")), ("draw_congestion", float("nan")),
        ("draw_congestion_column", 3), ("route_seed", 1.5), ("route_eliminations", 0), ("max_detour_cost", -0.1), ("max_detour_length", "0.5"),
        ("max_overlap", 1.5), ("parallel_routes", "removed"), ("route_selection", "longest"),
    ],
)  # fmt: skip
def test_a_setting_of_the_recipe_that_cannot_be_used_is_refused(name, value):
    case = ways()
    with pytest.raises(ValueError, match=name):
        quietly(omn.assign, case.network, case.demand, mode="bike", **{name: value})
    with pytest.raises(ValueError, match=name):
        omn.routes(case.network, "O", "D", mode="bike", **{name: value})


def test_a_negative_link_cost_is_refused_by_the_name_of_its_link_under_a_recipe_too():
    # A class paid 10 per unit of stress: its cost of O -> M is 4 - 50, the first link below zero.
    network = ways(stress=[5.0, 5.0, 1.0, 1.0, 20.0]).network
    classes = omn.Classes({"c": {"coefficients": {"bike_ride_min": 1.0, "bike.stress": -10.0}}})
    with pytest.raises(ValueError, match="link 'om' is negative"):
        omn.routes(network, "O", "D", mode="bike", classes=classes, route_generators=["draws"])


def test_routes_refuses_a_setting_it_does_not_know():
    with pytest.raises(ValueError, match="max_overlaps"):
        omn.routes(ways().network, "O", "D", mode="bike", max_overlaps=0.5)


# Determinism.
def test_sets_of_draws_and_eliminations_are_identical_at_1_and_8_threads_and_over_two_runs_on_dotnet():
    recipe = {"route_generators": ["penalty", "draws", "elimination"], "max_overlap": 0.8, "max_detour_cost": 0.5}
    tables = []
    for threads in (1, 8, 8):
        case = omn.case("dotnet")  # a network of its own: a network keeps the sets it made
        tables.append(quietly(omn.assign, case.network, case.demand, case.classes, mode="bike", threads=threads, **recipe).routes)
    pd.testing.assert_frame_equal(tables[0], tables[1], check_exact=True)
    pd.testing.assert_frame_equal(tables[1], tables[2], check_exact=True)
