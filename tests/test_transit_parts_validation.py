"""Validation test of the expected parts of a transit journey on the example network of Spiess and Florian (1989),
"Optimal strategies: a new assignment model for transit networks", Transportation Research Part B 23(2), 83-102,
as test_transit_validation.py builds it (zones on the nodes of stops O and D, no walking, a time-only class): the
expected time of 27.75 min from O to D is the minutes waited and the minutes ridden, each worked out by hand from
the paper's strategy.
"""

import pytest
from test_transit_validation import paper  # noqa: F401 (the fixture: the paper's network assigned)

pytestmark = pytest.mark.validation

# The paper's strategy from O: board the first of lines 1 and 2 to come (every 12 min each: a combined headway of
# 6 min, a wait of 3 min). Half ride line 1 to D, 25 min. Half ride line 2 to X (7 min) and on to Y (6 min), alight
# and board the first of lines 3 and 4 to come (every 30 and 6 min: a combined frequency of 1/30 + 1/6 = 1/5 per min,
# a wait of 2.5 min); a sixth of them ride line 3 to D, 4 min, and five sixths line 4, 10 min: 9 min from Y.
#   ridden:  0.5 x 25 + 0.5 x (7 + 6 + 9) = 23.5 min
#   waited:  for the first line 3 min; for a later line half the travellers 2.5 min, 1.25 min (4.25 min in all)
#   walked:  nothing (the zones are on the stops' nodes)        transfers: half the travellers change once, 0.5
#   fares:   none                                               in all:  23.5 + 4.25 = 27.75 min, the paper's expected time
PAPER = {
    "access_walk_min": 0.0, "first_wait_min": 3.0, "in_vehicle_min": 23.5, "transfer_walk_min": 0.0, "transfer_wait_min": 1.25,
    "transfers": 0.5, "egress_walk_min": 0.0, "fare_eur": 0.0, "time_min": 27.75,
}  # fmt: skip


@pytest.mark.parametrize("column", list(PAPER))
def test_each_expected_part_of_the_papers_strategy_by_hand(paper, column):  # noqa: F811
    assert paper.skims[f"strategy_{column}"].tolist() == pytest.approx([PAPER[column]], rel=1e-12, abs=1e-12)
