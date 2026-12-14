"""Validation tests on the built-in cases DOTNET and Delft of the transit routes that walk at least as long as
walking straight (test_transit_routes_walking.py has the hand networks).

For every pair of zones with transit demand and class whose cheapest transit route walks, to, between and from its
stops, at least the minutes of the walk mode's shortest path, no transit journey costs less: the cost of that route
is the least cost that networkx finds over every journey with at least one ride, on a graph made here from the
tables (the walk links, the stops with the node each is joined to, and the lines' calls), not from the graphs the
package searches.
"""

import warnings

import networkx as nx
import numpy as np
import pytest

import openmobinet as omn

pytestmark = pytest.mark.validation

#: The wait for a line is this share of its headway (the default of a transit assignment).
WAIT_FACTOR = 0.5


def journeys(network, transit, price):
    """Every transit journey as a path of one graph, each arc at its cost for a class whose coefficients are `price`
    (one that is barred from no link).

    The walk links are laid out three times: walked before the first ride (`access`), between rides (`transfer`)
    and after the last (`egress`), each at its own price per minute, the link's length at the network's walking
    speed. A node no route passes through is left only before the first ride and entered only after the last. A
    stop is boarded from the node it is joined to, across its gap, and left to it; from where a rider alights, the
    stop's own lines are boarded without a walk. A first boarding costs the wait for that line, a later one the
    transfer and the wait, each the fare. Boarding leads to the call's departure and alighting leaves from a
    call's arrival, so nobody boards and alights without a ride between; and no arc leads from the first layer of
    walk links to the last, so a path from an `access` node to an `egress` node holds at least one ride.
    """
    nodes, links, stops = network.nodes, network.links, transit.stops
    assert not {"walk_time_min", "walk_speed_km_h"} & set(links.columns)  # a link is walked at the network's speed
    minutes_per_m = 60.0 / 1000.0 / network.walk_speed
    through = dict(zip(nodes["node_id"], nodes["through"]))
    walked = links[["walk" in modes.split(";") for modes in links["modes"]]]
    arcs = []
    for a, b, minutes in zip(walked["upstream"], walked["downstream"], walked["length_m"] * minutes_per_m):
        if through[b]:
            arcs.append((("access", a), ("access", b), price["transit_access_min"] * minutes))
        if through[a] and through[b]:
            arcs.append((("transfer", a), ("transfer", b), price["transit_transfer_walk_min"] * minutes))
        if through[a]:
            arcs.append((("egress", a), ("egress", b), price["transit_egress_min"] * minutes))
    for stop, node, gap in zip(stops["stop_id"], stops["node_id"], stops["gap_m"] * minutes_per_m):
        arcs.append((("access", node), ("first platform", stop), price["transit_access_min"] * gap))
        arcs.append((("transfer", node), ("later platform", stop), price["transit_transfer_walk_min"] * gap))
        arcs.append((("alighted", stop), ("transfer", node), price["transit_transfer_walk_min"] * gap))
        arcs.append((("alighted", stop), ("egress", node), price["transit_egress_min"] * gap))
        arcs.append((("alighted", stop), ("later platform", stop), 0.0))
    lines = transit.lines.set_index("line_id")
    for line, calls in transit.line_stops.sort_values(["line_id", "sequence"]).groupby("line_id", sort=False):
        at, ride = calls["stop_id"].tolist(), calls["time_to_next_min"].tolist()
        wait, fare = WAIT_FACTOR * lines.at[line, "headway_min"], price["transit_fare_eur"] * lines.at[line, "fare_eur"]
        for call, stop in enumerate(at):
            if call < len(at) - 1:
                arcs.append((("first platform", stop), ("leaves", line, call), price["transit_first_wait_min"] * wait + fare))
                later = price["transit_transfers"] + price["transit_transfer_wait_min"] * wait + fare
                arcs.append((("later platform", stop), ("leaves", line, call), later))
                arcs.append((("leaves", line, call), ("arrives", line, call + 1), price["transit_in_vehicle_min"] * ride[call]))
            if call > 0:
                arcs.append((("arrives", line, call), ("alighted", stop), 0.0))
                if call < len(at) - 1:
                    arcs.append((("arrives", line, call), ("leaves", line, call), 0.0))
    graph = nx.DiGraph()
    for a, b, cost in sorted(arcs, key=lambda arc: -arc[2]):  # of two arcs between the same nodes the cheaper stays
        graph.add_edge(a, b, weight=float(cost))
    return graph


@pytest.fixture(scope="module", params=["dotnet", "delft"])
def long_walks(request):
    """A built-in case and the rows (pair with transit demand, class) whose cheapest transit route walks at least as
    long as walking straight, each with the cost of that route."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        case = omn.case(request.param)
        transit = omn.assign_transit(case.network, case.transit, case.demand, case.classes, wait_factor=WAIT_FACTOR).skims
        on_foot = omn.skim(case.network, case.classes, mode="walk")
    straight = on_foot.rename(columns={"time_min": "straight_min"})[["origin", "destination", "class_id", "straight_min"]]
    reached = np.isfinite(transit["cost"]) & (transit["origin"] != transit["destination"])
    rows = transit[reached].merge(straight, on=["origin", "destination", "class_id"])
    walked = rows["access_walk_min"] + rows["transfer_walk_min"] + rows["egress_walk_min"]
    # Within rounding: on a regular grid such a route walks exactly as long as walking straight.
    return case, rows[walked >= rows["straight_min"] * (1 - 1e-9)]


def test_the_cases_have_rows_whose_cheapest_transit_route_walks_as_long_as_walking_straight(long_walks):
    """(Without one the test below would hold of nothing.)"""
    assert len(long_walks[1]) > 0


def test_no_transit_journey_costs_less_than_a_cheapest_route_that_walks_as_long_as_walking_straight(long_walks):
    case, rows = long_walks
    zone_node = case.network.zones.set_index("zone_id")["node_id"]
    graphs, least = {}, {}
    expected = []
    for origin, destination, class_id in zip(rows["origin"], rows["destination"], rows["class_id"]):
        assert case.classes[class_id]["barred"] is None
        coefficients = case.classes[class_id]["coefficients"]
        price = {name: value for name, value in coefficients.items() if name.startswith("transit_")}  # the fare's among them
        key = tuple(sorted(price.items()))  # classes with the same prices share a graph and its least costs
        if key not in graphs:
            graphs[key] = journeys(case.network, case.transit, price)
        if (key, origin, destination) not in least:
            ends = ("access", zone_node[origin]), ("egress", zone_node[destination])
            least[key, origin, destination] = nx.bidirectional_dijkstra(graphs[key], *ends)[0]
        expected.append(least[key, origin, destination])
    assert rows["cost"].to_numpy() == pytest.approx(expected, rel=1e-9)
