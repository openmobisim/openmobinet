"""The parts of a transit journey in the skims: the optimal strategy's expected parts (`strategy_access_walk_min`,
`strategy_first_wait_min`, `strategy_in_vehicle_min`, `strategy_transfer_walk_min`, `strategy_transfer_wait_min`,
`strategy_transfers`, `strategy_egress_walk_min`, `strategy_fare_eur`, and `strategy_time_min`, their minutes added)
and the parts along the pair's cheapest route (of both, the waits and the walks each added here): hand values on the
small networks of test_transit.py, and properties on DOTNET (each pair's cost is the sum of its parts at their
coefficients; the expected minutes ridden and the transfers are those the lines' volumes give). (The validation
test on the network of Spiess and Florian's paper is in test_transit_parts_validation.py.)
"""

import math
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest
from test_map import journeys, read, transit_run
from test_transit import JOURNEY, PRICED, network_of, one_transfer, run, transit_of

import openmobinet as omn
from openmobinet import _core

matplotlib.use("Agg")

PARTS = ["in_vehicle_min", "wait_min", "walk_min", "transfers", "time_min"]
ROW = [("O", "D", "everyone", "transit", 100.0)]


def skim(result, column):
    return result.skims[column].tolist()


#: The parts of a journey (of the cheapest route, and of the strategy as `strategy_<part>`) that make each of `PARTS`.
ROUTE = {"wait_min": ["first_wait_min", "transfer_wait_min"], "walk_min": ["access_walk_min", "transfer_walk_min", "egress_walk_min"]}


def part(result, column, routes="strategies"):
    """A part of `PARTS` of each pair: under optimal strategies the strategy's expected value, under the logit that
    along the cheapest route (of both, the waits added, the walks added)."""
    skims = result.skims
    prefix = "strategy_" if routes == "strategies" else ""
    return skims[[prefix + name for name in ROUTE.get(column, [column])]].sum(axis=1, min_count=1).tolist()


# The journey with one transfer of test_transit.py, by hand: line A rides 10 min and line B 8 (18 min in vehicles);
# the first wait is 0.5 x 10 = 5 min and the second 0.5 x 20 = 10 (15 min); the walk between the lines' stops is
# 3 min and the walk to zone D 5 (8 min, none before the first stop: zone O is on its node); one transfer; 41 min.
ONE_TRANSFER = {"in_vehicle_min": 18.0, "wait_min": 15.0, "walk_min": 8.0, "transfers": 1.0, "time_min": 41.0}


@pytest.mark.parametrize("column", PARTS)
def test_each_expected_part_of_the_journey_with_one_transfer_by_hand(column):
    assert part(run(*one_transfer(), JOURNEY, PRICED), column) == pytest.approx([ONE_TRANSFER[column]], rel=1e-12)


@pytest.mark.parametrize("column", PARTS)
def test_with_one_route_the_logits_parts_are_the_routes_by_hand(column):
    result = run(*one_transfer(), JOURNEY, PRICED, routes="logit", route_set_size=1)
    assert part(result, column, "logit") == pytest.approx([ONE_TRANSFER[column]], rel=1e-12)


def walks(stop_off_its_node, **settings):
    """The journey with one transfer, zone O now 240 m (3 min on foot) before stop S1, and one stop (or none)
    96 m north of its node: a gap of 1.2 min walked on the way to it or from it."""
    points = {"n0": -240, "n1": 0, "n2": 5000, "n3": 5240, "n4": 9000, "n5": 9400}
    network = network_of(points, [("n0", "n1", False), ("n1", "n2", False), ("n2", "n3", False), ("n4", "n5", False)], {"O": "n0", "D": "n5"})
    stops = {"S1": 0, "S2": 5000, "S3": 5240, "S4": 9000}
    stop_table = pd.DataFrame({"stop_id": list(stops), "x_m": [float(x) for x in stops.values()], "y_m": [96.0 if s == stop_off_its_node else 0.0 for s in stops]})
    lines = pd.DataFrame({"line_id": ["A", "B"], "headway_min": [10.0, 20.0]})
    calls = pd.DataFrame({"line_id": ["A", "A", "B", "B"], "sequence": [0, 1, 0, 1], "stop_id": list(stops), "time_to_next_min": [10.0, np.nan, 8.0, np.nan]})
    transit = omn.Transit.from_tables(lines, calls, stop_table, network)
    return run(network, transit, JOURNEY, PRICED, **settings)


# The access walk of 3 min, the transfer walk of 3 and the egress walk of 5: 11 min; a stop's gap adds 1.2 min, at
# whichever walk it belongs to (S1 the access walk, S2 and S3 the transfer walk, S4 the egress walk).
@pytest.mark.parametrize("stop, minutes", [(None, 11.0), ("S1", 12.2), ("S2", 12.2), ("S3", 12.2), ("S4", 12.2)])
@pytest.mark.parametrize("routes", ["strategies", "logit"])
def test_the_minutes_walked_are_the_access_transfer_and_egress_walks_and_the_stops_gaps(stop, minutes, routes):
    assert part(walks(stop, routes=routes, route_set_size=1), "walk_min", routes) == pytest.approx([minutes], rel=1e-12)


def stop_network(lines):
    """Zones O and D on the nodes of stops S1, S2 and S3, 5 km apart on a line; `lines` as `transit_of` takes them."""
    network = network_of({"n1": 0, "n2": 5000, "n3": 9000}, [("n1", "n2", False), ("n2", "n3", False)], {"O": "n1", "D": "n3"})
    return network, transit_of(network, {"S1": 0, "S2": 5000, "S3": 9000}, lines)


@pytest.mark.parametrize("routes", ["strategies", "logit"])
def test_staying_on_board_through_a_stop_is_no_transfer(routes):
    network, transit = stop_network({"A": (10.0, 0.0, ["S1", "S2", "S3"], [10.0, 8.0])})
    assert part(run(network, transit, JOURNEY, PRICED, routes=routes, route_set_size=1), "transfers", routes) == [0.0]


@pytest.mark.parametrize("routes", ["strategies", "logit"])
def test_a_change_at_one_stop_is_one_transfer_and_no_walk(routes):
    # Line A from S1 to S2, line B from S2 to S3: the second wait at the same stop, nothing walked. (Under the logit
    # the one route: a second, walking 4 km from S2, would carry a share of about 1e-77 and its walk with it.)
    network, transit = stop_network({"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S2", "S3"], [8.0])})
    result = run(network, transit, JOURNEY, PRICED, routes=routes, route_set_size=1)
    assert (part(result, "transfers", routes), part(result, "walk_min", routes)) == ([1.0], [0.0])


# Common lines: line A every 10 min rides 10 min, line B every 20 min rides 12 min, both from S1 to S2. Waiting for
# A alone costs w x 10 + 10 minutes; B's 12 min are below that at a wait factor w of 0.5 and of 1, so the traveller
# boards the first of the two to come: a wait of w / (1/10 + 1/20) min, on A with a chance of (1/10) / (3/20).
def common_lines(**settings):
    network = network_of({"n1": 0, "n2": 9000}, [("n1", "n2", True)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S1": 0, "S2": 9000}, {"A": (10.0, 0.0, ["S1", "S2"], [10.0]), "B": (20.0, 0.0, ["S1", "S2"], [12.0])})
    return run(network, transit, ROW, **settings)


@pytest.mark.parametrize("wait_factor", [0.5, 1.0])
def test_the_wait_for_common_lines_is_the_wait_factor_over_their_combined_frequency(wait_factor):
    assert part(common_lines(wait_factor=wait_factor), "wait_min") == pytest.approx([wait_factor / (1 / 10 + 1 / 20)], rel=1e-12)


def test_the_minutes_in_vehicles_of_common_lines_are_the_frequency_weighted_mean_of_their_rides():
    assert part(common_lines(), "in_vehicle_min") == pytest.approx([(10 / 10 + 12 / 20) / (1 / 10 + 1 / 20)], rel=1e-12)


# Under the logit the same two lines are two routes: A with a wait of 5 min and a ride of 10 (15 min), B with a wait
# of 10 and a ride of 12 (22 min). The skims give the parts along the cheaper, A, whatever the scale of the logit.
@pytest.mark.parametrize("nest_scale", [0.5, 4.0])
@pytest.mark.parametrize("column, on_a", [("wait_min", 5.0), ("in_vehicle_min", 10.0), ("time_min", 15.0)])
def test_the_logits_parts_are_those_of_the_cheapest_of_the_two_routes(nest_scale, column, on_a):
    assert part(common_lines(routes="logit", route_set_size=2, nest_scale=nest_scale), column, "logit") == pytest.approx([on_a], rel=1e-12)


def test_each_logit_routes_time_is_its_wait_and_its_ride():
    assert common_lines(routes="logit", route_set_size=2).routes["time_min"].tolist() == pytest.approx([15.0, 22.0], rel=1e-12)


@pytest.mark.parametrize("routes", ["strategies", "logit"])
def test_a_pair_without_a_journey_has_no_parts(routes):
    """Two zones 240 m apart are joined on foot only (test_transit.py): no journey with a ride, so no part."""
    network = network_of({"n1": 0, "n2": 240, "n3": 9000}, [("n1", "n2", True), ("n2", "n3", False)], {"O": "n1", "D": "n2"})
    transit = transit_of(network, {"S2": 240, "S3": 9000}, {"A": (10.0, 0.0, ["S2", "S3"], [8.0])})
    skims = run(network, transit, JOURNEY, PRICED, routes=routes).skims
    names = ["access_walk_min", "first_wait_min", "in_vehicle_min", "transfer_walk_min", "transfer_wait_min", "transfers", "egress_walk_min", "fare_eur", "time_min"]
    columns = [f"strategy_{name}" for name in names] + names
    assert np.isnan(skims[columns].to_numpy()).all()


def test_the_record_gives_the_mean_time_of_a_transit_trip():
    assert run(*one_transfer(), JOURNEY, PRICED).record["found"]["modes"]["transit"]["mean_trip_time_min"] == pytest.approx(41.0, rel=1e-12)


# Every part of a journey, each at its own price (PRICED), with fares. Zone O is 240 m (3 min on foot) before stop S1.
# From S1 lines A1 (every 10 min, 2 euros, riding 10 min) and A2 (every 20 min, 1 euro, riding 12 min) go to S2; from
# S2 it is 400 m (5 min) on foot to S3, where line B leaves every 20 min (1.5 euros) for S4 in 8 min; from S4 it is
# 160 m (2 min) to zone D. The three walks differ, so that a walk counted as another shows. At S1, waiting for A1
# alone would cost 1.5 x 0.5 x 10 + 10 + 0.6 x 2 = 18.7 before S2; A2's ride and fare, 12 + 0.6 x 1 = 12.6, are below
# that, so the strategy boards the first of the two to come: a combined frequency of 1/10 + 1/20 = 3/20 per min, A1
# two thirds of the boardings and A2 one third. By hand:
#   access walk 3 min                         first wait 0.5 / (3/20) = 10/3 min
#   in vehicles 2/3 x 10 + 1/3 x 12 + 8 = 56/3 min                transfer walk 5 min
#   transfer wait 0.5 x 20 = 10 min            transfers 1                  egress walk 2 min
#   fares 2/3 x 2 + 1/3 x 1 + 1.5 = 19/6 euros                    in all 3 + 10/3 + 56/3 + 5 + 10 + 2 = 42 min
EACH_PART = {
    "access_walk_min": 3.0, "first_wait_min": 10 / 3, "in_vehicle_min": 56 / 3, "transfer_walk_min": 5.0, "transfer_wait_min": 10.0,
    "transfers": 1.0, "egress_walk_min": 2.0, "fare_eur": 19 / 6, "time_min": 42.0,
}  # fmt: skip


def priced_journey():
    points = {"n0": -240, "n1": 0, "n2": 5000, "n3": 5400, "n4": 9000, "n5": 9160}
    network = network_of(points, [("n0", "n1", False), ("n1", "n2", False), ("n2", "n3", False), ("n4", "n5", False)], {"O": "n0", "D": "n5"})
    lines = {"A1": (10.0, 2.0, ["S1", "S2"], [10.0]), "A2": (20.0, 1.0, ["S1", "S2"], [12.0]), "B": (20.0, 1.5, ["S3", "S4"], [8.0])}
    transit = transit_of(network, {"S1": 0, "S2": 5000, "S3": 5400, "S4": 9000}, lines)
    return run(network, transit, JOURNEY, PRICED).skims


@pytest.mark.parametrize("column", list(EACH_PART))
def test_each_expected_part_of_a_strategy_over_common_lines_with_fares_by_hand(column):
    assert priced_journey()[f"strategy_{column}"].tolist() == pytest.approx([EACH_PART[column]], rel=1e-12)


def test_the_strategys_cost_is_its_eight_parts_each_at_its_own_coefficient():
    """Every coefficient of PRICED differs from the others, so a part counted under another's coefficient shows; the
    fares are paid at `transit_fare_eur`."""
    skims = priced_journey()
    coefficient = {
        "access_walk_min": "transit_access_min", "first_wait_min": "transit_first_wait_min", "in_vehicle_min": "transit_in_vehicle_min",
        "transfer_walk_min": "transit_transfer_walk_min", "transfer_wait_min": "transit_transfer_wait_min", "transfers": "transit_transfers",
        "egress_walk_min": "transit_egress_min", "fare_eur": "transit_fare_eur",
    }  # fmt: skip
    by_parts = sum(PRICED[name] * skims[f"strategy_{column}"] for column, name in coefficient.items())
    assert by_parts.tolist() == pytest.approx(skims["strategy_cost"].tolist(), rel=1e-12)


@pytest.fixture(scope="module")
def dotnet():
    return omn.case("dotnet")


#: A class whose parts summed into one column of the skims share one coefficient: the three walks, the two waits.
SHARED = {
    "transit_access_min": 2.0,
    "transit_transfer_walk_min": 2.0,
    "transit_egress_min": 2.0,
    "transit_first_wait_min": 1.5,
    "transit_transfer_wait_min": 1.5,
    "transit_in_vehicle_min": 1.0,
    "transit_transfers": 7.0,
    "asc_transit": 0.25,
}


@pytest.mark.parametrize("routes", ["strategies", "logit"])
def test_every_pairs_cost_is_its_parts_at_their_coefficients_without_the_asc(dotnet, routes):
    """Whichever way transit is assigned, the skims hold the optimal strategy's expected cost and parts, and those
    are read here: each pair's `strategy_cost` is its parts at the coefficients of SHARED (DOTNET's lines have no
    fares). The ASC of 0.25 is part of no cost."""
    classes = omn.Classes({class_id: {"coefficients": SHARED} for class_id in dotnet.classes.ids})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        skims = omn.assign_transit(dotnet.network, dotnet.transit, dotnet.demand, classes, routes=routes, route_set_size=1).skims
    c = SHARED
    parts = c["transit_in_vehicle_min"] * skims["strategy_in_vehicle_min"] + c["transit_transfers"] * skims["strategy_transfers"]
    parts += c["transit_first_wait_min"] * (skims["strategy_first_wait_min"] + skims["strategy_transfer_wait_min"])
    parts += c["transit_access_min"] * (skims["strategy_access_walk_min"] + skims["strategy_transfer_walk_min"] + skims["strategy_egress_walk_min"])
    assert len(skims) > 1000 and parts.to_numpy() == pytest.approx(skims["strategy_cost"].to_numpy(), rel=1e-12)


#: A class with a different coefficient on each part of a journey, and fares.
EACH = {
    "transit_access_min": 2.0, "transit_first_wait_min": 1.5, "transit_in_vehicle_min": 1.0, "transit_transfer_walk_min": 2.5,
    "transit_transfer_wait_min": 1.7, "transit_transfers": 7.0, "transit_egress_min": 2.2, "transit_fare_eur": 0.6, "asc_transit": 0.25,
}  # fmt: skip


def test_every_pairs_cost_is_its_cheapest_routes_parts_at_their_coefficients(dotnet):
    """Each of the eight parts at its own coefficient, the ASC of 0.25 in none, over every pair with transit demand."""
    classes = omn.Classes({class_id: {"coefficients": EACH} for class_id in dotnet.classes.ids})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        skims = omn.assign_transit(dotnet.network, dotnet.transit, dotnet.demand, classes).skims
    names = ["access_walk_min", "first_wait_min", "in_vehicle_min", "transfer_walk_min", "transfer_wait_min", "transfers", "egress_walk_min", "fare_eur"]
    coefficients = [EACH[name] for name in ("transit_access_min", "transit_first_wait_min", "transit_in_vehicle_min", "transit_transfer_walk_min", "transit_transfer_wait_min", "transit_transfers", "transit_egress_min", "transit_fare_eur")]
    reached = np.isfinite(skims["cost"].to_numpy())
    by_parts = skims[names].to_numpy()[reached] @ np.array(coefficients)
    assert reached.sum() > 1000 and by_parts == pytest.approx(skims["cost"].to_numpy()[reached], rel=1e-12)


def one_pair_at_a_time(case, count=20):
    """The first `count` pairs of DOTNET's transit demand, each assigned alone with one trip: its skims' row and the
    lines' table of its trip."""
    table = case.demand.table
    pairs = table[table["modes"].str.contains("transit") & (table["origin"] != table["destination"])].drop_duplicates(["origin", "destination"]).head(count)
    out = []
    for origin, destination, class_id in zip(pairs["origin"], pairs["destination"], pairs["class_id"]):
        demand = omn.Demand.from_table(pd.DataFrame([(origin, destination, class_id, "transit", 1.0)], columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), case.network)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", omn.TableWarning)
            result = omn.assign_transit(case.network, case.transit, demand, case.classes)
        out.append((result.skims.iloc[0], result.lines))
    return out


def test_the_expected_minutes_in_vehicles_are_the_lines_riders_times_their_riding_minutes(dotnet):
    """By the linearity of an expected value: one traveller's expected minutes ridden are the sum over the lines'
    segments of the riders on it (the share of the traveller who rides it) times its minutes."""
    minutes = dotnet.transit.line_stops.set_index(["line_id", "sequence"])["time_to_next_min"]
    found, by_volume = [], []
    for row, lines in one_pair_at_a_time(dotnet):
        found.append(row["strategy_in_vehicle_min"])
        by_volume.append(float((lines["flow"] * minutes.reindex(pd.MultiIndex.from_frame(lines[["line_id", "sequence"]])).fillna(0.0).to_numpy()).sum()))
    assert min(found) > 0 and found == pytest.approx(by_volume, rel=1e-9)


def test_the_expected_transfers_are_the_lines_boardings_but_the_first(dotnet):
    found, by_volume = [], []
    for row, lines in one_pair_at_a_time(dotnet):
        found.append(row["strategy_transfers"])
        by_volume.append(float(lines["boardings"].sum()) - 1.0)
    assert max(found) > 0 and found == pytest.approx(by_volume, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("routes", ["strategies", "logit"])
def test_the_parts_are_identical_at_1_and_8_threads(dotnet, routes):
    def parts(threads):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", omn.TableWarning)
            skims = omn.assign_transit(dotnet.network, dotnet.transit, dotnet.demand, dotnet.classes, routes=routes, threads=threads).skims
        return skims.loc[:, "cost":].to_numpy().tobytes()

    assert parts(1) == parts(8)


@pytest.mark.parametrize("routes", ["strategies", "logit"])
def test_the_skims_of_a_run_hold_transits_parts_whichever_way_it_is_assigned(routes):
    network, transit = one_transfer()
    demand = omn.Demand.from_table(pd.DataFrame(JOURNEY, columns=["origin", "destination", "class_id", "modes", "trips_per_h"]), network)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        skims = omn.run(network, demand, omn.Classes({"everyone": {"coefficients": PRICED}}), transit, routes={"transit": routes}).skims
    transit_skims = omn.Result({}, skims=skims[skims["mode"] == "transit"])
    assert [part(transit_skims, column, routes)[0] for column in PARTS] == pytest.approx(list(ONE_TRANSFER.values()), rel=1e-12)


# The line case of test_map.py: from zone A the traveller boards line L at stop sa (a wait of 0.5 x 10 min) and rides
# three segments of 2 min to sd at zone D: 11 min. Every other way walks 1 km (12.5 min) more.
def test_a_saved_runs_page_shows_transits_time_by_strategies_from_the_skims(tmp_path):
    net, transit, result = transit_run()
    result.save(tmp_path / "saved")
    _, arrays = read(omn.Result.open(tmp_path / "saved").map(tmp_path / "run.html", net, transit))
    assert [time for mode, _, time, _, _ in journeys(arrays, "A", "D") if mode == 3] == pytest.approx([11.0], rel=1e-12)


def test_a_saved_runs_page_shows_a_transit_routes_time_from_the_routes_table(tmp_path):
    net, transit, result = transit_run(routes={"transit": "logit"})
    result.save(tmp_path / "saved")
    _, arrays = read(omn.Result.open(tmp_path / "saved").map(tmp_path / "run.html", net, transit))
    busiest = max((j for j in journeys(arrays, "A", "D") if j[0] == 3), key=lambda j: j[1])
    assert busiest[2] == pytest.approx(11.0, rel=1e-12)


def test_the_choice_tree_shows_transits_time_by_strategies_beside_its_share():
    texts = [t.get_text() for t in omn.plot.choice_tree(transit_run()[2], "A", "D").texts]
    assert [text.split(" · ")[-1] for text in texts if text.startswith("transit")] == ["11.0 min"]


def test_the_choice_tree_shows_each_transit_routes_time_under_the_logit():
    texts = [t.get_text() for t in omn.plot.choice_tree(transit_run(routes={"transit": "logit"})[2], "A", "D").texts]
    assert [text for text in texts if text.startswith("route 1")][0].endswith(" · 11.0 min")


def line_network():
    """The kernel's network of one line: stop 0, the line's node 2 (boarded every 10 min), its node 3 after a ride of
    7 min, stop 1. Arcs: board, ride, alight."""
    def floats(values):
        return np.asarray(values, dtype="<f8").tobytes()

    graph = _core.Graph(4, np.array([0, 2, 3], "<u4").tobytes(), np.array([2, 3, 1], "<u4").tobytes(), bytes([1] * 4))
    pair = (np.array([0], "<u4").tobytes(), np.array([1], "<u4").tobytes(), floats([1.0]))
    return graph, floats([0.0, 7.0, 0.0]), floats([0.1, np.inf, np.inf]), floats([0.5, 0.0, 0.0, 0.0]), pair, floats


def test_the_kernel_returns_each_pairs_expected_extras_when_asked():
    # The riding minutes (7) and the wait (a constant of 0.5 at stop 0, over a frequency of 0.1 per min: 5 min).
    graph, cost, frequency, wait, pair, floats = line_network()
    found = _core.strategies(graph, cost, frequency, wait, *pair, 1, extras=[cost, floats([0.0] * 3)], extra_waits=[floats([0.0] * 4), wait])
    assert [np.frombuffer(extra, "<f8").tolist() for extra in found[2]] == [[7.0], [5.0]]


def test_the_kernel_refuses_extras_without_one_value_per_node_each():
    graph, cost, frequency, wait, pair, floats = line_network()
    with pytest.raises(ValueError, match="extras"):
        _core.strategies(graph, cost, frequency, wait, *pair, 1, extras=[cost], extra_waits=[])
