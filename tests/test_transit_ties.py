"""The tie rule of the optimal strategies through the public interface (`tie_tolerance`): at a stop, a line that
costs less than that share more than the stop's least expected cost is boarded too, and the boardings are shared by
frequency. The hand values are on two lines between two stops; the kernel's own tests (`crates/core/src/strategies.rs`)
hold the lines that lead back to the stop.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import openmobinet as omn

DEMAND_COLUMNS = ["origin", "destination", "class_id", "modes", "trips_per_h"]


def two_lines(slow):
    """Zones O and D on two stops 5 km apart, and two lines between them: FAST (10 min, every 20 min) and SLOW
    (`slow` min, every 10 min); 90 trips per hour from O to D by transit, a time-only class. Waiting for FAST alone
    costs 0.5 * 20 + 10 = 20 min. Returns the network, the lines and the demand."""
    nodes = pd.DataFrame({"node_id": ["n1", "n2"], "x_m": [0.0, 5000.0], "y_m": 0.0})
    links = pd.DataFrame({"link_id": ["w"], "upstream": ["n1"], "downstream": ["n2"], "modes": "walk"})
    network = omn.Network.from_tables(nodes, links, pd.DataFrame({"zone_id": ["O", "D"], "node_id": ["n1", "n2"]}))
    stops = pd.DataFrame({"stop_id": ["S1", "S2"], "x_m": [0.0, 5000.0], "y_m": 0.0})
    lines = pd.DataFrame({"line_id": ["FAST", "SLOW"], "headway_min": [20.0, 10.0]})
    calls = pd.DataFrame({"line_id": ["FAST", "FAST", "SLOW", "SLOW"], "sequence": [0, 1, 0, 1], "stop_id": ["S1", "S2"] * 2, "time_to_next_min": [10.0, np.nan, slow, np.nan]})
    transit = omn.Transit.from_tables(lines, calls, stops, network)
    demand = omn.Demand.from_table(pd.DataFrame([("O", "D", "everyone", "transit", 90.0)], columns=DEMAND_COLUMNS), network)
    return network, transit, demand


def assigned(slow, **settings):
    """The transit assignment of `two_lines`."""
    network, transit, demand = two_lines(slow)
    return omn.assign_transit(network, transit, demand, **settings)


def boardings(result):
    """The boardings per hour of FAST and of SLOW at the first stop."""
    lines = result.lines.set_index(["line_id", "stop_id"])["boardings"]
    return [lines["FAST", "S1"], lines["SLOW", "S1"]]


def test_two_lines_that_tie_exactly_share_the_boardings_by_their_frequencies():
    # SLOW rides 20 min, as much as waiting for FAST alone costs: a tie. By frequency, 1 to 2: 30 and 60.
    assert boardings(assigned(20.0)) == pytest.approx([30.0, 60.0], rel=1e-12)


def test_a_tie_changes_no_cost():
    # (0.5 + 10 / 20 + 20 / 10) / (1 / 20 + 1 / 10) = 3 / 0.15 = 20 min, as for FAST alone.
    assert assigned(20.0).skims["strategy_cost"].tolist() == pytest.approx([20.0], rel=1e-12)


def test_a_line_within_the_default_tolerance_of_1_percent_is_boarded_too():
    # SLOW rides 20.1 min, less than 1 % above 20: (0.5 + 10 / 20 + 20.1 / 10) / (3 / 20) = 3.01 / 0.15 min.
    assert assigned(20.1).skims["strategy_cost"].tolist() == pytest.approx([3.01 / 0.15], rel=1e-12)


def test_a_line_beyond_the_tolerance_is_not_boarded():
    # SLOW rides 20.3 min, more than 1 % above 20: all 90 board FAST.
    assert boardings(assigned(20.3)) == pytest.approx([90.0, 0.0], abs=1e-12)


def test_the_tolerance_is_a_setting():
    # At 2 % a ride of 20.3 min is within it: 30 and 60 again.
    assert boardings(assigned(20.3, tie_tolerance=0.02)) == pytest.approx([30.0, 60.0], rel=1e-12)


def test_at_a_tolerance_of_0_only_a_line_that_lowers_the_cost_is_boarded():
    # The tie of 20 min again, with the rule off: all 90 board FAST (Spiess and Florian 1989, p. 94).
    assert boardings(assigned(20.0, tie_tolerance=0.0)) == pytest.approx([90.0, 0.0], abs=1e-12)


@pytest.mark.parametrize("value", [-0.01, float("nan"), "0.01", True])
def test_a_tolerance_that_is_not_a_number_of_zero_or_more_is_refused(value):
    with pytest.raises(ValueError, match="tie_tolerance"):
        assigned(20.0, tie_tolerance=value)


def test_a_run_takes_the_tolerance_for_its_transit():
    # The tie of 20 min in `omn.run`, where transit is the demand's only mode: off, all 90 board FAST.
    network, transit, demand = two_lines(20.0)
    assert boardings(omn.run(network, demand, transit=transit, tie_tolerance=0.0)) == pytest.approx([90.0, 0.0], abs=1e-12)


#: Weights of the parts of a transit journey in tenths, chosen for this test: written as decimals (0.3) and computed
#: as products (0.1 * 3 is 0.30000000000000004), they differ in the last digit of the three weights of 0.3 and of 0.7.
TENTHS = {
    "transit_access_min": 4,
    "transit_first_wait_min": 3,
    "transit_in_vehicle_min": 1,
    "transit_egress_min": 3,
    "transit_transfer_walk_min": 4,
    "transit_transfer_wait_min": 3,
    "transit_transfers": 7,
}
WRITTEN = {name: float(f"0.{tenths}") for name, tenths in TENTHS.items()}
COMPUTED = {name: 0.1 * tenths for name, tenths in TENTHS.items()}


def dotnet_loads(weights, **settings):
    """The boardings, alightings and riders of every call of DOTNET's lines, every class at `weights`."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", omn.TableWarning)
        dotnet = omn.case("dotnet")
    classes = dotnet.classes.to_dict()
    for one in classes.values():
        one["coefficients"].update(weights)
    result = omn.assign_transit(dotnet.network, dotnet.transit, dotnet.demand, omn.Classes(classes), **settings)
    return result.lines[["boardings", "alightings", "flow"]].to_numpy()


def test_weights_that_differ_in_their_last_digit_give_the_same_loads_on_dotnet():
    # With these weights DOTNET has stops where two lines tie. Without the rule the last digit of a weight decides
    # which is boarded, and a call's count differs by more than 1 per hour (the test would hold nothing otherwise);
    # with it, a property: the loads do not hang on that digit.
    assert np.abs(dotnet_loads(WRITTEN, tie_tolerance=0.0) - dotnet_loads(COMPUTED, tie_tolerance=0.0)).max() > 1.0
    assert dotnet_loads(WRITTEN) == pytest.approx(dotnet_loads(COMPUTED), rel=1e-9, abs=1e-9)
