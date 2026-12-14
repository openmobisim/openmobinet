"""Route sets that differ: the settings `link_penalty` and `path_size_penalty`. Every expected route set comes from a
brute force over every loopless route (networkx) or by hand.

The rule (`logit.route_set`): the first route is the cheapest; each next route is the cheapest of the others at link
costs raised by the routes already in the set. A link that n of them take costs c * (1 + link_penalty * n) +
path_size_penalty * (its length / the first route's length) * n / (n + 1). The set is listed cheapest first at the
links' own costs.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import openmobinet as omn


def case_of(nodes, links, trips=60.0, modes="bike"):
    """A case with zones O and D on the nodes of those names and `trips` per hour from O to D by `modes`."""
    zones = pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["O", "D"]})
    network = omn.Network.from_tables(pd.DataFrame(nodes), pd.DataFrame(links), zones)
    table = pd.DataFrame([("O", "D", "everyone", modes, trips)], columns=["origin", "destination", "class_id", "modes", "trips_per_h"])
    return omn.Case("hand", network, omn.Demand.from_table(table, network))


def quietly(function, *args, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        return function(*args, **settings)


# A side-step, at 15 km/h (250 m a minute), for bikes and cars alike (cars at 15 km/h on every link).
# Route A, O -> M -> D: 1 250 m + 1 250 m, 10 minutes. Route B, O -> S -> M -> D: 650 m + 650 m + 1 250 m,
# 10.2 minutes; it shares M -> D (5 of A's 10 minutes) with A. Route C, O -> D: 2 750 m, 11 minutes, shares nothing.
# With two routes a pair: no penalty takes A and B. A link penalty of 0.3 raises M -> D to 6.5 minutes once A is in
# the set: B then costs 11.7 > 11, and the set is A and C. A link penalty of 0.1 keeps B (10.7 < 11).
SIDE_STEP_NODES = {"node_id": ["O", "S", "M", "D"], "x_m": [0.0, 600.0, 1200.0, 2400.0], "y_m": [0.0, 200.0, 0.0, 0.0]}


def side_step_links():
    return {
        "link_id": ["om", "md", "os", "sm", "od"],
        "upstream": ["O", "M", "O", "S", "O"],
        "downstream": ["M", "D", "S", "M", "D"],
        "modes": "car;bike",
        "length_m": [1250.0, 1250.0, 650.0, 650.0, 2750.0],
        "car_speed_km_h": 15.0,
        "capacity_veh_h": 1e9,
    }


def side_step():
    return case_of(SIDE_STEP_NODES, side_step_links())


def logsum(costs, nest_scale=0.5):
    return -nest_scale * math.log(sum(math.exp(-c / nest_scale) for c in costs))


@pytest.mark.parametrize(("link_penalty", "routes"), [(0.0, ["om;md", "os;sm;md"]), (0.1, ["om;md", "os;sm;md"]), (0.3, ["om;md", "od"])])
def test_a_link_penalty_picks_the_second_route_at_the_raised_costs(link_penalty, routes):
    found = omn.routes(side_step().network, "O", "D", mode="bike", route_set_size=2, link_penalty=link_penalty)
    assert found["links"].tolist() == routes


def test_the_set_is_listed_cheapest_first_at_its_own_costs():
    # Three routes at a link penalty of 0.3: A, C, then B (11.7 at raised costs); at their own costs B comes second.
    found = omn.routes(side_step().network, "O", "D", mode="bike", route_set_size=3, link_penalty=0.3)
    assert found["links"].tolist() == ["om;md", "os;sm;md", "od"]
    assert found["time_min"].tolist() == pytest.approx([10.0, 10.2, 11.0])


@pytest.mark.parametrize(("path_size_penalty", "routes"), [(2.0, ["om;md", "os;sm;md"]), (4.0, ["om;md", "od"])])
def test_a_path_size_penalty_raises_a_shared_link_by_its_share_of_the_first_route(path_size_penalty, routes):
    # M -> D is half of A's length, taken once: B costs 10.2 + q * 0.5 * 1/2 = 10.2 + q / 4: 10.7 at q = 2, 11.2 at 4.
    found = omn.routes(side_step().network, "O", "D", mode="bike", route_set_size=2, link_penalty=0.0, path_size_penalty=path_size_penalty)
    assert found["links"].tolist() == routes


def test_the_logit_loading_of_bikes_spreads_over_the_set_that_differs():
    # Set A and C at a link penalty of 0.3: P_A = 1 / (1 + exp(-(11 - 10) / 0.5)).
    result = quietly(omn.assign, side_step().network, side_step().demand, mode="bike", route_set_size=2, link_penalty=0.3)
    flow = result.routes.set_index("links")["flow"]
    share = 1 / (1 + math.exp(-2.0))
    assert flow["om;md"] == pytest.approx(60.0 * share)
    assert flow["od"] == pytest.approx(60.0 * (1 - share))


def test_the_route_set_of_cars_takes_the_penalty_too():
    # The same network for cars, by logit without congestion: at a link penalty of 0.3 the set is A and C.
    case = side_step()
    table = case.demand.table.assign(modes="car")
    demand = omn.Demand.from_table(table, case.network)
    result = quietly(omn.assign, case.network, demand, mode="car", routes="logit", route_set="fixed", congestion=False, route_set_size=2, link_penalty=0.3)
    assert sorted(result.routes["links"]) == ["od", "om;md"]


@pytest.mark.parametrize(("link_penalty", "costs"), [(0.0, [10.0, 10.2]), (0.3, [10.0, 11.0])])
def test_the_mode_loop_costs_a_mode_by_the_logsum_of_the_set_that_differs(link_penalty, costs):
    case = side_step()
    result = quietly(omn.run, case.network, case.demand, route_set_size=2, link_penalty=link_penalty)
    assert result.modes["logsum"].iloc[0] == pytest.approx(logsum(costs))


def grid():
    """A 4 by 4 grid of nodes 1 km apart with links both ways whose lengths differ a little (no two routes tie), O at
    one corner and D at the other."""
    rng = np.random.default_rng(5)
    name = {(i, j): f"n{i}{j}" for i in range(4) for j in range(4)}
    name[(0, 0)], name[(3, 3)] = "O", "D"
    nodes = {"node_id": list(name.values()), "x_m": [1000.0 * i for i, _ in name], "y_m": [1000.0 * j for _, j in name]}
    links = []
    for (i, j), a in name.items():
        for di, dj in ((1, 0), (0, 1)):
            if (i + di, j + dj) in name:
                b = name[(i + di, j + dj)]
                for up, down in ((a, b), (b, a)):
                    links.append((f"{up}-{down}", up, down, 1000.0 + float(rng.integers(0, 400))))
    table = pd.DataFrame(links, columns=["link_id", "upstream", "downstream", "length_m"]).assign(modes="bike")
    return case_of(nodes, table.to_dict("list"))


def brute_force(network, k, link_penalty, path_size_penalty):
    """The set the rule picks, trying every loopless route from O to D (networkx), at bike times (time-only cost)."""
    links = network.links
    per_minute = 60.0 / (1000.0 * network.bike_speed)  # minutes per metre
    graph = nx.DiGraph()
    for row in links.itertuples():
        graph.add_edge(row.upstream, row.downstream, link=row.link_id, cost=row.length_m * per_minute, length=row.length_m)
    every = [[graph.edges[a, b]["link"] for a, b in zip(path, path[1:])] for path in nx.all_simple_paths(graph, "O", "D")]
    cost = {row.link_id: row.length_m * per_minute for row in links.itertuples()}
    length = dict(zip(links["link_id"], links["length_m"]))
    picked = []
    while len(picked) < k and every:
        first = sum(length[a] for a in picked[0]) if picked else 0.0

        def raised(route):
            total = 0.0
            for a in route:
                n = sum(a in other for other in picked)
                total += cost[a] * (1 + link_penalty * n) + (path_size_penalty * length[a] / first * n / (n + 1) if first else 0.0)
            return total

        best = min(every, key=raised)
        every.remove(best)
        picked.append(best)
    return [";".join(route) for route in sorted(picked, key=lambda route: sum(cost[a] for a in route))]


@pytest.mark.parametrize(("link_penalty", "path_size_penalty"), [(0.0, 0.0), (0.2, 0.0), (1.0, 0.0), (0.0, 1.0), (0.2, 2.0)])
def test_the_set_on_a_grid_is_the_one_a_brute_force_picks(link_penalty, path_size_penalty):
    network = grid().network
    found = omn.routes(network, "O", "D", mode="bike", route_set_size=6, link_penalty=link_penalty, path_size_penalty=path_size_penalty)
    assert found["links"].tolist() == brute_force(network, 6, link_penalty, path_size_penalty)


def test_the_default_link_penalty_is_0_2_and_the_path_size_penalty_0():
    # The user's values (PARAMETERS.md): routes() takes an assignment's defaults.
    network = grid().network
    by_default = omn.routes(network, "O", "D", mode="bike", route_set_size=6)
    assert by_default["links"].tolist() == brute_force(network, 6, 0.2, 0.0)


@pytest.mark.parametrize("name", ["link_penalty", "path_size_penalty"])
@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_a_penalty_below_zero_or_not_a_finite_number_is_refused(name, value):
    case = side_step()
    with pytest.raises(ValueError, match=name):
        quietly(omn.assign, case.network, case.demand, mode="bike", **{name: value})
    with pytest.raises(ValueError, match=name):
        omn.routes(case.network, "O", "D", mode="bike", **{name: value})


def test_an_all_or_nothing_assignment_records_no_penalty():
    case = side_step()
    settings = quietly(omn.assign, case.network, case.demand, mode="bike", routes="shortest").record["settings"]
    assert "link_penalty" not in settings and "path_size_penalty" not in settings


def test_one_network_keeps_the_sets_of_each_penalty_apart():
    # The routes found are kept with the network: asked again at another penalty, the set is that penalty's.
    network = side_step().network
    assert omn.routes(network, "O", "D", mode="bike", route_set_size=2, link_penalty=0.0)["links"].tolist() == ["om;md", "os;sm;md"]
    assert omn.routes(network, "O", "D", mode="bike", route_set_size=2, link_penalty=0.3)["links"].tolist() == ["om;md", "od"]
    assert omn.routes(network, "O", "D", mode="bike", route_set_size=2, link_penalty=0.0)["links"].tolist() == ["om;md", "os;sm;md"]


@pytest.mark.parametrize("link_penalty", [0.0, 0.3])
def test_the_mode_loop_costs_cars_at_due_by_the_routes_the_due_used_whatever_the_penalty(link_penalty):
    # Cars at DUE without congestion to speak of: every load of the DUE takes the 10 min route, which is the only
    # route the DUE uses, so the cost of the mode, its least cost, is that route's, whatever the penalty of a route set.
    case = side_step()
    demand = omn.Demand.from_table(case.demand.table.assign(modes="car"), case.network)
    result = quietly(omn.run, case.network, demand, routes={"car": "shortest"}, max_routes=2, link_penalty=link_penalty)
    assert result.modes["cost"].iloc[0] == pytest.approx(10.0, abs=1e-6)


def test_a_run_records_the_route_set_settings_of_cars_and_bikes():
    # A car under DUE is costed in the mode choice by the cheapest of at most `max_routes` of the routes it used: its
    # record says how many, as a bike's does; a bike by the logit also names its scale, a car under the DUE (no
    # logsum) none.
    case = side_step()
    settings = quietly(omn.run, case.network, case.demand, routes={"car": "shortest"}, max_routes=2, link_penalty=0.3).record["settings"]
    named = {mode: {name: settings[mode].get(name) for name in ("max_routes", "nest_scale")} for mode in ("car", "bike")}
    assert named == {"car": {"max_routes": 2, "nest_scale": None}, "bike": {"max_routes": 2, "nest_scale": 0.5}}


def test_a_route_based_sue_records_its_route_set_as_fixed():
    # The record names `route_set` always under logit routes, so a reader can tell the route-based SUE (sets made once,
    # "fixed") from the link-based one ("grown") by the record alone.
    case = side_step()
    settings = quietly(omn.run, case.network, case.demand, routes={"car": "logit"}, route_set="fixed").record["settings"]
    assert settings["car"]["route_set"] == "fixed"


def test_bikes_on_logit_routes_record_their_route_set_as_fixed():
    # Without congestion a set never grows (SPEC): the bike's set is made once, and its record says so.
    case = side_step()
    settings = quietly(omn.run, case.network, case.demand, routes={"car": "shortest"}).record["settings"]
    assert settings["bike"]["route_set"] == "fixed"


def test_walking_is_costed_by_its_shortest_path_alone():
    # Walkers take their shortest path: with three walk routes of 2 500, 2 550 and 2 750 m
    # at 5 km/h and the default 6 routes, walking's cost is the shortest's 30 minutes (coefficient 1), not a logsum.
    links = {**side_step_links(), "modes": "walk", "walk_speed_km_h": 5.0}
    case = case_of(SIDE_STEP_NODES, links, modes="walk")
    result = quietly(omn.run, case.network, case.demand)
    assert result.modes["cost"].iloc[0] == pytest.approx(30.0, abs=1e-9)


def test_walking_asked_by_logit_is_costed_by_its_shortest_path_and_warned_once():
    # Walking never has an alternative: of the three routes of 30, 30.6 and 33 minutes, the walkers asked to choose
    # by logit take the shortest, and walking's cost is its 30 minutes (not the three routes' logsum); said once.
    links = {**side_step_links(), "modes": "walk", "walk_speed_km_h": 5.0}
    case = case_of(SIDE_STEP_NODES, links, modes="walk")
    with pytest.warns(omn.TableWarning, match="^walking_by_logit") as caught:
        result = omn.run(case.network, case.demand, routes={"walk": "logit"})
    said = [one for one in caught if str(one.message).startswith("walking_by_logit")]
    assert (result.modes["cost"].iloc[0], len(said)) == (pytest.approx(30.0, abs=1e-9), 1)


@pytest.mark.parametrize("value", [True, "0.2"])
def test_a_penalty_that_is_not_a_number_is_refused(value):
    case = side_step()
    with pytest.raises(ValueError, match="link_penalty"):
        quietly(omn.assign, case.network, case.demand, mode="bike", link_penalty=value)
