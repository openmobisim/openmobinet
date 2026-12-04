"""Transit lines by frequency from a timetable in the GTFS form, for one service day and one window of it.

A line is one route with one sequence of stops. Its departures are those from its first stop inside the window
(from `window_start_s` up to, not including, `window_end_s`, seconds after midnight); a sequence without one is
left out. `headway_min` is the window's minutes divided by the departures. `time_to_next_min` is the mean over
those departures of the time from the departure at a stop to the departure at the next, and on the last segment
to the arrival. `line_id` is the route's short name (else its id), a colon and the sequence's number among those of
that name, in order of first departure (among equal first departures in the order of the route's id, then of the
stops' ids). `kind` follows the route's type. Every trip of the feed is taken as running, and every call as open to
boarding and alighting: calendar exceptions, `pickup_type` and `drop_off_type` are not read.
"""

import csv
import io
import zipfile

import pandas as pd

KIND = {"0": "tram", "1": "metro", "2": "rail", "3": "bus"}  # a line's kind by its route's type; else "other"


def clock_s(text):
    """Seconds after midnight of a timetable's time, `hh:mm:ss` (the hours may pass 24)."""
    hours, minutes, seconds = text.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds)


def read_timetable(path):
    """The feed's tables by name (`routes`, `trips`, `stop_times`, ...), each a list of rows, a row a dict."""
    with zipfile.ZipFile(path) as feed:
        names = [name for name in feed.namelist() if name.endswith(".txt")]
        return {name[:-4]: list(csv.DictReader(io.TextIOWrapper(feed.open(name), "utf-8-sig"))) for name in names}


def service_dates(feed):
    """The dates the feed's services run on: those added in `calendar_dates`, and every `calendar` period's first
    and last day."""
    dates = {row["date"] for row in feed.get("calendar_dates", []) if row["exception_type"] == "1"}
    for row in feed.get("calendar", []):
        dates.update((row["start_date"], row["end_date"]))
    return dates


def make_lines(feed, window_start_s, window_end_s):
    """`stops`, `lines`, `line_stops` (DataFrames) and the number of stop sequences left out for want of a
    departure in the window."""
    dates = service_dates(feed)
    if len(dates) != 1:
        raise ValueError(f"the timetable names {len(dates)} service dates ({', '.join(sorted(dates))}); one is expected")
    route_of_trip = {row["trip_id"]: row["route_id"] for row in feed["trips"]}
    route = {row["route_id"]: row for row in feed["routes"]}
    calls = {}  # trip -> its calls: (sequence, stop, arrival, departure)
    for row in feed["stop_times"]:
        call = (int(row["stop_sequence"]), row["stop_id"], clock_s(row["arrival_time"]), clock_s(row["departure_time"]))
        calls.setdefault(row["trip_id"], []).append(call)
    patterns = {}  # (route, the stops in order) -> its trips' calls, for the trips departing in the window
    for trip, rows in calls.items():
        rows.sort()
        runs = patterns.setdefault((route_of_trip[trip], tuple(call[1] for call in rows)), [])
        if window_start_s <= rows[0][3] < window_end_s:
            runs.append(rows)
    kept = {key: runs for key, runs in patterns.items() if runs}

    def label(key):
        return route[key[0]]["route_short_name"] or key[0]

    ordered = sorted(kept, key=lambda key: (label(key), min(rows[0][3] for rows in kept[key]), key))
    lines, line_stops, number = [], [], {}
    for key in ordered:
        runs, stops = kept[key], key[1]
        number[label(key)] = number.get(label(key), 0) + 1
        line_id = f"{label(key)}:{number[label(key)]}"
        one = route[key[0]]
        lines.append(
            {
                "line_id": line_id,
                "name": one.get("route_long_name") or label(key),
                "kind": KIND.get(one["route_type"], "other"),
                "headway_min": (window_end_s - window_start_s) / 60.0 / len(runs),
            }
        )
        last = len(stops) - 1
        for i, stop in enumerate(stops):
            # To the next stop's departure; on the last segment to its arrival.
            seconds = [rows[i + 1][2 if i + 1 == last else 3] - rows[i][3] for rows in runs] if i < last else []
            minutes = sum(seconds) / len(seconds) / 60.0 if seconds else None
            line_stops.append({"line_id": line_id, "sequence": i, "stop_id": stop, "time_to_next_min": minutes})
    used = {row["stop_id"] for row in line_stops}
    stops = [
        {"stop_id": r["stop_id"], "name": r.get("stop_name"), "lon_deg": float(r["stop_lon"]), "lat_deg": float(r["stop_lat"])}
        for r in feed["stops"]
        if r["stop_id"] in used
    ]
    return pd.DataFrame(stops), pd.DataFrame(lines), pd.DataFrame(line_stops), len(patterns) - len(kept)
