"""Route sets made by a recipe: the generators (`route_generators`), the filters and the order of taking. Every
expected set is worked out by hand on a network of three routes, found by networkx on a grid, or follows from a
property (the cheapest route is always in the set; a draw's distribution at closed form).

The hand network, for bikes at 15 km/h (250 m a minute), from O to D:
    A  O -> M -> D        1 000 m + 1 500 m            2 500 m   10.00 min
    B  O -> S -> M -> D   520 m + 520 m + 1 500 m      2 540 m   10.16 min   shares M -> D with A: 1 500 / 2 540 = 0.59 of B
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
    link, `columns` are more link columns (one value per link, in the order om, md, os, sm, od)."""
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
@pytest.mark.parametrize(("max_overlap", "routes"), [(0.5, [A, C]), (0.595, [A, B])])
def test_a_route_that_shares_more_than_max_overlap_of_its_length_with_a_route_taken_is_dropped(max_overlap, routes):
    # B has 1 500 of its own 2 540 m (0.5906) in common with A: dropped at 0.5, taken at 0.595 (the share is of B's
    # own length: of A's 2 500 m it would be 0.6). Two routes a set.
    assert links_of(ways().network, k=2, max_overlap=max_overlap, **THREE_CHEAPEST) == routes


@pytest.mark.parametrize(("max_detour_cost", "routes"), [(0.0, [A]), (0.05, [A, B]), (0.2, [A, B, C])])
def test_a_route_dearer_than_the_cheapest_by_more_than_max_detour_cost_is_dropped(max_detour_cost, routes):
    # A costs 10 minutes: at 0 only routes of 10; at 0.05 up to 10.5 (B: 10.16); at 0.2 up to 12 (C: 11).
    assert links_of(ways().network, max_detour_cost=max_detour_cost, **THREE_CHEAPEST) == routes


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


def test_a_label_whose_column_lacks_a_value_on_a_link_of_the_mode_is_left_out():
    network = ways(stress=[5.0, 5.0, 1.0, 1.0, float("nan")]).network
    assert links_of(network, route_generators=["labels"], route_labels=["stress"]) == [A]


def test_a_label_that_is_no_link_column_is_refused():
    with pytest.raises(ValueError, match="route_labels"):
        links_of(ways().network, route_generators=["labels"], route_labels=["scenery"])


def two_links(second_m=2750.0, **columns):
    """Two links side by side from O to D: 2 500 m (10 minutes by bike) and `second_m` (2 750 m: 11 minutes)."""
    nodes = {"node_id": ["O", "D"], "x_m": [0.0, 2500.0], "y_m": [0.0, 0.0]}
    links = {"link_id": ["one", "two"], "upstream": ["O", "O"], "downstream": ["D", "D"], "modes": "bike", "length_m": [2500.0, second_m], **columns}
    zones = pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]})
    return omn.Network.from_tables(pd.DataFrame(nodes), pd.DataFrame(links), zones)


def share_of_draws_on_the_first_link(network, draws, **settings):
    """Of `draws` draws on the two links, the share in which the first link is the cheaper."""
    graph = mode_graph(network, "bike")
    cost = costs.free_flow_min(network, "bike")[graph.link_rows]
    recipe = {**route_sets.DEFAULTS, "route_draws": draws, **settings}
    search = route_sets.search_of(network, graph, cost, [graph.zone_node["O"]], [graph.zone_node["D"]], 2, 1, {}, (0.0, 0.0), recipe)
    return float(np.mean([route[0] == 0 for route in route_sets.draw_routes(search)[0]]))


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


# Where route sets are made: each takes the recipe. The set of two routes at an overlap of at most 0.5 is A and C
# (10 and 11 minutes) where the two cheapest are A and B.
DISTINCT = {"route_set_size": 2, "max_overlap": 0.5, **THREE_CHEAPEST}


def test_the_logit_loading_of_bikes_spreads_over_the_set_of_the_recipe():
    case = ways()
    flow = quietly(omn.assign, case.network, case.demand, mode="bike", **DISTINCT).routes.set_index("links")["flow"]
    assert flow.to_dict() == pytest.approx({A: 60.0 / (1 + math.exp(-2.0)), C: 60.0 / (1 + math.exp(2.0))})


def cars():
    return ways(modes="car;bike", trips_by="car", car_speed_km_h=15.0, capacity_veh_h=1e9)


def test_the_route_based_sue_of_cars_is_on_the_sets_of_the_recipe():
    case = cars()
    result = quietly(omn.assign, case.network, case.demand, mode="car", routes="logit", route_set="fixed", max_iterations=2, **DISTINCT)
    assert sorted(result.routes["links"]) == sorted([A, C])


def test_the_link_based_sue_starts_from_the_seed_routes_of_the_recipe():
    case = cars()
    result = quietly(omn.assign, case.network, case.demand, mode="car", routes="logit", route_set="grown", seed_routes=2, max_iterations=2, **DISTINCT)
    assert sorted(result.routes["links"]) == sorted([A, C])


def test_the_search_of_the_link_based_sue_takes_the_routes_of_the_recipe():
    # Without a seed the sets are those the search finds: two routes a search, by the recipe A and C.
    case = cars()
    result = quietly(omn.assign, case.network, case.demand, mode="car", routes="logit", route_set="grown", search_routes=2, max_iterations=2, **DISTINCT)
    assert sorted(result.routes["links"]) == sorted([A, C])


def test_the_skims_of_every_pair_take_the_logsum_over_the_set_of_the_recipe():
    skims = quietly(omn.skim, ways().network, mode="bike", **DISTINCT)
    pair = skims[(skims["origin"] == "O") & (skims["destination"] == "D")]
    assert pair["logsum"].iloc[0] == pytest.approx(logsum([10.0, 11.0]))


def test_the_choice_of_mode_costs_a_mode_by_the_logsum_of_the_set_of_the_recipe():
    case = ways()
    result = quietly(omn.run, case.network, case.demand, **DISTINCT)
    assert result.modes["logsum"].iloc[0] == pytest.approx(logsum([10.0, 11.0]))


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
def test_sets_of_draws_and_eliminations_are_identical_at_1_and_4_threads_on_dotnet():
    recipe = {"route_generators": ["penalty", "draws", "elimination"], "max_overlap": 0.8, "max_detour_cost": 0.5}
    tables = []
    for threads in (1, 4):
        case = omn.case("dotnet")  # a network of its own: a network keeps the sets it made
        tables.append(quietly(omn.assign, case.network, case.demand, case.classes, mode="bike", threads=threads, **recipe).routes)
    pd.testing.assert_frame_equal(tables[0], tables[1], check_exact=True)
