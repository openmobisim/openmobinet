"""The reader that makes transit lines from a timetable (`cases/make/timetable.py`, part of the script that makes the
built-in cases), on a small feed written here. Every expected value is worked out by hand from that feed.

The feed, with a window from 07:00 up to, not including, 08:00 (25 200 to 28 800 s):

    route R1, short name "5", a bus      trips a, b: stops P, Q, R      trip c: stops R, Q, P
    route R2, short name "5", a tram     trip d: stops P, R
    route R3, no short name, type 7      trip e: stops Q, R             (leaves at 08:00: outside the window)

    a: P 07:00, Q 07:04 (arrives 07:03), R arrives 07:10
    b: P 07:30, Q 07:36 (arrives 07:35), R arrives 07:40
    c: R 07:00, Q 07:05, P arrives 07:09
    d: P 07:00, R arrives 07:20
"""

import importlib.util
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "cases" / "make" / "timetable.py"
spec = importlib.util.spec_from_file_location("timetable", SCRIPT)
timetable = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timetable)

WINDOW = (25_200, 28_800)


def feed(dates=("20260101",)):
    def call(trip, sequence, stop, arrival, departure):
        return {"trip_id": trip, "stop_sequence": str(sequence), "stop_id": stop, "arrival_time": arrival, "departure_time": departure}

    return {
        "routes": [
            {"route_id": "R1", "route_short_name": "5", "route_long_name": "Five", "route_type": "3"},
            {"route_id": "R2", "route_short_name": "5", "route_long_name": "", "route_type": "0"},
            {"route_id": "R3", "route_short_name": "", "route_long_name": "Ferry", "route_type": "7"},
        ],
        "trips": [{"trip_id": t, "route_id": r} for t, r in [("a", "R1"), ("b", "R1"), ("c", "R1"), ("d", "R2"), ("e", "R3")]],
        "stop_times": [
            # Trip b first and its calls out of order: the reader sorts by stop_sequence.
            call("b", 3, "R", "07:40:00", "07:40:00"), call("b", 1, "P", "07:30:00", "07:30:00"), call("b", 2, "Q", "07:35:00", "07:36:00"),
            call("a", 1, "P", "07:00:00", "07:00:00"), call("a", 2, "Q", "07:03:00", "07:04:00"), call("a", 3, "R", "07:10:00", "07:11:00"),
            call("c", 1, "R", "07:00:00", "07:00:00"), call("c", 2, "Q", "07:05:00", "07:05:00"), call("c", 3, "P", "07:09:00", "07:09:00"),
            call("d", 1, "P", "07:00:00", "07:00:00"), call("d", 2, "R", "07:20:00", "07:20:00"),
            call("e", 1, "Q", "08:00:00", "08:00:00"), call("e", 2, "R", "08:10:00", "08:10:00"),
        ],  # fmt: skip
        "stops": [
            {"stop_id": "X", "stop_name": "nobody calls here", "stop_lon": "4.0", "stop_lat": "52.0"},
            {"stop_id": "R", "stop_name": "r", "stop_lon": "4.3", "stop_lat": "52.3"},
            {"stop_id": "P", "stop_name": "p", "stop_lon": "4.1", "stop_lat": "52.1"},
            {"stop_id": "Q", "stop_name": "q", "stop_lon": "4.2", "stop_lat": "52.2"},
        ],
        "calendar_dates": [{"service_id": "s", "date": date, "exception_type": "1"} for date in dates],
    }


def made():
    stops, lines, line_stops, left_out = timetable.make_lines(feed(), *WINDOW)
    return stops, lines.set_index("line_id"), line_stops, left_out


def test_a_line_is_one_route_with_one_sequence_of_stops_that_leaves_in_the_window():
    # Three sequences of name "5" leave at 07:00: R1 over P, Q, R; R1 over R, Q, P; R2 over P, R. They are numbered
    # by the route's id, then by the stops' ids.
    _, _, line_stops, _ = made()
    assert {line: its["stop_id"].tolist() for line, its in line_stops.groupby("line_id")} == {"5:1": ["P", "Q", "R"], "5:2": ["R", "Q", "P"], "5:3": ["P", "R"]}


def test_a_sequence_without_a_departure_in_the_window_is_left_out_and_counted():
    assert made()[3] == 1  # R3 leaves at 08:00, where the window has ended


def test_the_headway_is_the_windows_minutes_over_the_departures():
    # 60 min: two departures of 5:1, one of 5:2, one of 5:3.
    assert made()[1]["headway_min"].tolist() == [30.0, 60.0, 60.0]


def test_the_headway_follows_the_length_of_the_window():
    # From 07:00 to 09:00, 120 min: two departures of 5:1 give 60 min.
    _, lines, _, _ = timetable.make_lines(feed(), 25_200, 32_400)
    assert lines.set_index("line_id").loc["5:1", "headway_min"] == 60.0


def test_a_route_without_a_short_name_is_named_by_its_id():
    # With the window open until 09:00, route R3 has its departure of 08:00.
    _, lines, _, _ = timetable.make_lines(feed(), 25_200, 32_400)
    assert lines["line_id"].tolist() == ["5:1", "5:2", "5:3", "R3:1"]


def test_a_route_type_that_has_no_kind_is_other():
    _, lines, _, _ = timetable.make_lines(feed(), 25_200, 32_400)
    assert lines.set_index("line_id").loc["R3:1", "kind"] == "other"


def test_a_date_on_which_a_service_is_taken_out_is_no_service_date():
    taken_out = feed()
    taken_out["calendar_dates"].append({"service_id": "s", "date": "20260102", "exception_type": "2"})
    assert timetable.service_dates(taken_out) == {"20260101"}


def test_the_riding_time_is_the_mean_to_the_next_departure_and_on_the_last_segment_to_the_arrival():
    # 5:1, P to Q: 4 and 6 min to Q's departure, mean 5. Q to R: 6 and 4 min to R's arrival, mean 5.
    _, _, line_stops, _ = made()
    assert line_stops[line_stops["line_id"] == "5:1"]["time_to_next_min"].tolist()[:2] == [5.0, 5.0]


def test_the_last_call_of_a_line_has_no_riding_time():
    _, _, line_stops, _ = made()
    assert line_stops.groupby("line_id")["time_to_next_min"].last(skipna=False).isna().all()


def test_the_kind_follows_the_routes_type():
    assert made()[1]["kind"].tolist() == ["bus", "bus", "tram"]


def test_a_line_is_named_by_its_routes_long_name_or_else_its_short_name():
    assert made()[1]["name"].tolist() == ["Five", "Five", "5"]


def test_the_stops_are_those_the_lines_call_at_in_the_feeds_order():
    stops = made()[0]
    assert stops[["stop_id", "lon_deg", "lat_deg"]].to_numpy().tolist() == [["R", 4.3, 52.3], ["P", 4.1, 52.1], ["Q", 4.2, 52.2]]


def test_a_feed_of_two_service_dates_is_refused():
    with pytest.raises(ValueError, match="2 service dates"):
        timetable.make_lines(feed(dates=("20260101", "20260102")), *WINDOW)


def test_a_calendar_period_of_more_than_one_day_counts_as_two_dates():
    several = {**feed(dates=()), "calendar": [{"service_id": "s", "start_date": "20260101", "end_date": "20260102"}]}
    assert timetable.service_dates(several) == {"20260101", "20260102"}


def test_a_time_past_midnight_is_read_in_seconds():
    assert timetable.clock_s("25:01:02") == 90_062


def test_the_feed_is_read_from_its_zipped_text_files(tmp_path):
    with zipfile.ZipFile(tmp_path / "feed.zip", "w") as archive:
        archive.writestr("routes.txt", "\ufeffroute_id,route_type\nR1,3\n")
        archive.writestr("notes.md", "not a table")
    assert timetable.read_timetable(tmp_path / "feed.zip") == {"routes": [{"route_id": "R1", "route_type": "3"}]}
