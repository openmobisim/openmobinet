"""Validation test of the transit assignment through the public tables: the example network of Spiess and Florian
(1989), "Optimal strategies: a new assignment model for transit networks", Transportation Research Part B 23(2),
83-102. Zones on the nodes of stops O and D, no walking, a time-only class: the expected time is 27.75 min and the
lines carry the paper's volumes.
"""

import pytest

from test_transit import network_of, run, transit_of

pytestmark = pytest.mark.validation


@pytest.fixture(scope="module")
def paper():
    # The four stops 100 km apart, so that no walk between them is worth a thought.
    points = {"O": 0, "X": 100_000, "Y": 200_000, "D": 300_000}
    network = network_of(points, [("O", "X", True), ("X", "Y", True), ("Y", "D", True)], {"O": "O", "D": "D"})
    lines = {
        "1": (12.0, 0.0, ["O", "D"], [25.0]),
        "2": (12.0, 0.0, ["O", "X", "Y"], [7.0, 6.0]),
        "3": (30.0, 0.0, ["X", "Y", "D"], [4.0, 4.0]),
        "4": (6.0, 0.0, ["Y", "D"], [10.0]),
    }
    return run(network, transit_of(network, points, lines), [("O", "D", "everyone", "transit", 1.0)])


def test_the_expected_time_from_o_to_d_is_27_75_min(paper):
    assert paper.skims["strategy_cost"].tolist() == pytest.approx([27.75], rel=1e-12)


def test_the_lines_carry_the_papers_volumes_per_traveller(paper):
    # Half on line 1; half on line 2 on both its segments; none on line 3 from X to Y; a twelfth on line 3 from Y to
    # D; five twelfths on line 4.
    flow = paper.lines.set_index(["line_id", "stop_id"])["flow"]
    found = [flow[("1", "O")], flow[("2", "O")], flow[("2", "X")], flow[("3", "X")], flow[("3", "Y")], flow[("4", "Y")]]
    assert found == pytest.approx([0.5, 0.5, 0.5, 0.0, 1 / 12, 5 / 12], abs=1e-12)
