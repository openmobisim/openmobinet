"""Validation tests of the routes of the car equilibria on Sioux Falls, DOTNET and Delft: a pair of zones whose car
trips all take one route takes a shortest route, by networkx, at the link times the route was chosen at.

Both hold for a run stopped by its gap, which each test checks first. DUE: the flows are a mix of the
all-or-nothing loads of the iterations, and the last move, of a step above zero, went towards a mix in which the
load made at the times of the iteration before the last has a share above zero. A pair with one route took it in
that load, so it is a shortest route at those times exactly, whatever the gap. Those times are the result's with
one iteration fewer: the iteration that stops takes no step. Link-based SUE: the iteration that stops looked for
new routes at the final times; a pair that still has one route had its cheapest route in its set already, so its
one route is a shortest route at the final times.

Every class of these cases prices a car link by a number above zero times its minutes (no toll priced, no other
link column, no barred link), so its cheapest route is its quickest, and minutes are compared.
"""

import warnings
from pathlib import Path

import networkx as nx
import pytest

import openmobinet as omn

pytestmark = pytest.mark.validation

SIOUX_FALLS = Path(__file__).parent / "fixtures" / "sioux_falls"
CASES = ["sioux_falls", "dotnet", "delft"]


def priced_by_minutes_alone(case):
    """True when every class prices a car link by a number above zero times its minutes alone."""
    table = case.classes.table()
    tolls = "toll_eur" in case.network.links.columns and (table["money_eur"] != 0).any()
    others = any(column.startswith("car.") for column in table.columns)
    return (table["car_drive_min"] > 0).all() and not tolls and not others and table["barred"].isna().all()


@pytest.fixture(scope="module", params=CASES)
def case(request):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        if request.param == "sioux_falls":
            found = omn.convert.from_tntp(SIOUX_FALLS / "SiouxFalls_net.tntp", SIOUX_FALLS / "SiouxFalls_trips.tntp", SIOUX_FALLS / "SiouxFalls_node.tntp")
        else:
            found = omn.case(request.param)
    assert priced_by_minutes_alone(found)
    return found


def assign(case, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return omn.assign(case.network, case.demand, case.classes, mode="car", **settings)


def car_minutes(result):
    """Each car link's time in the result, by link id."""
    links = result.links[result.links["mode"] == "car"]
    return dict(zip(links["link_id"], links["time_min"]))


def one_route_pairs(routes):
    """Of a table of car routes (origin, destination, class_id, links), each pair and class with a single route:
    its origin and destination, and its links."""
    single = routes[routes.groupby(["origin", "destination", "class_id"])["links"].transform("size") == 1]
    return {(o, d, c): links.split(";") for o, d, c, links in zip(single["origin"], single["destination"], single["class_id"], single["links"])}


def route_minutes(pairs, minutes):
    return {key: sum(minutes[link] for link in links) for key, links in pairs.items()}


def shortest_minutes(case, minutes, pairs):
    """networkx's least time of each pair's origin and destination, at the link times `minutes`: the quicker of
    parallel links, and no route leaving a node with `through = false` other than its origin."""
    links = case.network.links.set_index("link_id")
    graph = nx.DiGraph()
    for link, time in minutes.items():
        a, b = links.at[link, "upstream"], links.at[link, "downstream"]
        if not graph.has_edge(a, b) or time < graph[a][b]["minutes"]:
            graph.add_edge(a, b, minutes=time)
    closed = set(case.network.nodes["node_id"][~case.network.nodes["through"]])
    node = dict(zip(case.network.zones["zone_id"], case.network.zones["node_id"]))
    least = {}
    for origin in {o for o, _, _ in pairs}:
        start = node[origin]
        weight = lambda u, v, data, start=start: None if (u in closed and u != start) else data["minutes"]  # noqa: E731
        lengths = nx.single_source_dijkstra_path_length(graph, start, weight=weight)
        least.update({key: lengths[node[key[1]]] for key in pairs if key[0] == origin})
    return least


def test_at_the_due_a_pair_with_one_route_takes_a_shortest_route_at_the_times_of_the_iteration_before_the_last(case):
    result = assign(case, routes="shortest")
    assert result.record["found"]["stopped_by"] == "gap"
    before = assign(case, routes="shortest", max_iterations=result.record["found"]["iterations"] - 1)
    loads = result.loads["car"]
    ends = loads.pairs.drop_duplicates(["origin", "destination"])
    pairs = one_route_pairs(loads.routes(ends["origin"].tolist(), ends["destination"].tolist()))
    assert pairs  # at least one pair with one route: on none the comparison below would hold of anything
    minutes = car_minutes(before)
    print(f"DUE: {len(pairs)} pairs and classes with one route, {result.record['found']['iterations']} iterations")
    assert route_minutes(pairs, minutes) == pytest.approx(shortest_minutes(case, minutes, pairs), rel=1e-12)


def test_at_the_link_based_sue_a_pair_with_one_route_takes_a_shortest_route_at_the_final_times(case):
    result = assign(case, routes="logit", route_set="grown")
    assert result.record["found"]["stopped_by"] == "gap"
    pairs = one_route_pairs(result.routes[result.routes["mode"] == "car"])
    assert pairs  # at least one pair with one route: on none the comparison below would hold of anything
    minutes = car_minutes(result)
    print(f"SUE link-based: {len(pairs)} pairs and classes with one route, {result.record['found']['iterations']} iterations")
    assert route_minutes(pairs, minutes) == pytest.approx(shortest_minutes(case, minutes, pairs), rel=1e-12)
