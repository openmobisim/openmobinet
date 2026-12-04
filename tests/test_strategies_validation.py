"""Validation test of the strategies kernel: the example network of Spiess and Florian (1989), "Optimal strategies:
a new assignment model for transit networks", Transportation Research Part B 23(2), 83-102, against the expected
time and the line volumes the paper gives.

Stops O, X, Y, D (0 to 3). Line 1 runs every 12 min from O to D in 25 min; line 2 every 12 min from O to X in 7 min
and on to Y in 6; line 3 every 30 min from X to Y in 4 min and on to D in 4; line 4 every 6 min from Y to D in 10.
The wait at a stop is half the combined headway of the lines waited for.
"""

import pytest

from test_strategies import Lines

pytestmark = pytest.mark.validation


@pytest.fixture(scope="module")
def paper():
    return Lines(4, [(12.0, [0, 3], [25.0]), (12.0, [0, 1, 2], [7.0, 6.0]), (30.0, [1, 2, 3], [4.0, 4.0]), (6.0, [2, 3], [10.0])])


def test_the_expected_time_from_o_to_d_is_27_75_min(paper):
    _, expected = paper.strategies([0], [3], [1.0])
    assert expected[0] == pytest.approx(27.75, rel=1e-12)


def test_the_expected_time_from_y_to_d_is_11_5_min(paper):
    _, expected = paper.strategies([2], [3], [1.0])
    assert expected[0] == pytest.approx(11.5, rel=1e-12)


def test_a_rider_on_line_2_at_x_expects_17_5_min(paper):
    # Line 2's node at X is the second node of the second line: after the 4 stops and line 1's 2 nodes, node 7.
    _, expected = paper.strategies([7], [3], [1.0])
    assert expected[0] == pytest.approx(17.5, rel=1e-12)


def test_the_volumes_per_traveller_are_the_papers(paper):
    # Half on line 1; half on line 2 on both its segments; none on line 3 from X to Y; a twelfth on line 3 from Y
    # to D; five twelfths on line 4.
    volume, _ = paper.strategies([0], [3], [1.0])
    riding = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0)]
    assert [volume[paper.riding[one]] for one in riding] == pytest.approx([0.5, 0.5, 0.5, 0.0, 1 / 12, 5 / 12], abs=1e-12)
