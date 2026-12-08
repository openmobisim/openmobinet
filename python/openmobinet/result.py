"""What a model returns: its tables and its record, saved to and opened from a folder."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from openmobinet import tables as checks
from openmobinet.cases import to_toml

#: The tables a result can hold; a model fills those it makes.
TABLES = ("links", "link_classes", "iterations", "routes", "skims", "modes", "lines", "mode_logsums")
RECORD_FILE = "run_record.toml"
#: The form of a saved result, written into its record: 2 since no cost holds the mode's alternative-specific
#: constant (ASC). A folder whose record has none was saved by openmobinet 0.1.0, whose costs held it.
FORMAT = 2
#: What `Result.summary` shows of each mode: the record's name, then the quantity, its unit and a factor (or None).
SUMMARY_OF_MODE = {
    "trips_assigned_per_h": ("trips", "trips/h", None),
    "share": ("share", "%", 100.0),
    "hours_travelled_per_h": ("hours travelled", "h/h", None),
    "km_travelled_per_h": ("kilometres travelled", "km/h", None),
    "mean_trip_time_min": ("mean time of a trip", "min", None),
    "boardings_per_h": ("boardings", "boardings/h", None),
}
#: What `Result.summary` shows of the whole run.
SUMMARY = {
    "gap": ("gap of cars", ""),
    "mode_gap": ("mode gap", ""),
    "iterations": ("iterations", ""),
    "stopped_by": ("stopped by", ""),
    "trips_inside_one_zone_per_h": ("trips inside one zone", "trips/h"),
    "trips_without_route_per_h": ("trips without a route", "trips/h"),
}


class _Table:
    """A table of a result: a DataFrame, None, or how to make it (a function of no argument, such as the skims),
    which is then made on its first reading and kept."""

    def __init__(self, name):
        self.name = f"_{name}"

    def __get__(self, result, owner=None):
        if result is None:
            return self
        value = getattr(result, self.name)
        if callable(value):
            value = value()
            setattr(result, self.name, value)
        return value

    def __set__(self, result, value):
        setattr(result, self.name, value)


class Result:
    """The tables of a run (`links`, `link_classes`, `iterations`, `routes`, `skims`, `modes`, `lines`; None for
    a table the model does not make) and its `record`: the version, the settings the run used, the classes, the
    counts of the network and the demand, every warning with its count, then what the run found and its run time.

    Kept in memory only, so that a result opened from a folder has none of them: `network` and `transit`, what
    the model ran on, and `loads`, per mode what its routes are found again from (`openmobinet.loads`): for a
    mode assigned to shortest routes (all-or-nothing, DUE, system optimum) the loads its flows are made of
    (`routes_between`), for a mode assigned by the logit its route sets, and after `omn.run` with transit lines the
    transit routes of the choice of mode.
    """

    def __init__(self, record, **tables):
        unknown = set(tables) - set(TABLES)
        if unknown:
            raise ValueError(f"result: {sorted(unknown)} are not tables of a result; the tables are {', '.join(TABLES)}")
        self.record = record
        #: The network and the transit lines the model ran on, kept in memory only (a result opened from a folder
        #: has neither): `map` draws on them when no other is given.
        self.network, self.transit = None, None
        self.loads = {}
        for name in TABLES:
            setattr(self, name, tables.get(name))

    def __repr__(self):
        held = []
        for name in TABLES:
            value = getattr(self, f"_{name}")
            if callable(value):
                held.append(f"{name} (made when read)")
            elif value is not None:
                held.append(f"{name} ({len(value)} rows)")
        return f"Result({', '.join(held)})"

    def summary(self):
        """A table of what the run found (`quantity`, `mode`, `value`, `unit`), read from its record: per mode the
        trips assigned, the mode's share, the hours and kilometres travelled on links other than connectors and the
        mean time of a trip; the gap of cars (the relative gap; under logit routes the residual of the route flows);
        the mode gap; the iterations and what stopped them, the trips inside one zone, the trips without a route and the run time."""
        found = self.record.get("found", {})
        rows = []
        for mode, of_mode in found.get("modes", {}).items():
            for name, (quantity, unit, scale) in SUMMARY_OF_MODE.items():
                if name in of_mode:
                    value = of_mode[name] * scale if scale is not None else of_mode[name]
                    rows.append((quantity, mode, value, unit))
        loop = "mode loop: " if self.record.get("model") == "run" else ""
        for name, (quantity, unit) in SUMMARY.items():
            if name in found:
                rows.append((loop + quantity if name in ("iterations", "stopped_by") else quantity, "", found[name], unit))
        car = found.get("modes", {}).get("car", {})
        if loop and "stopped_by" in car:
            rows.append(("car equilibrium: stopped by", "car", car["stopped_by"], ""))
        if "seconds" in self.record:
            rows.append(("run time", "", self.record["seconds"], "s"))
        # The type `object` keeps counts as whole numbers and words beside real numbers.
        return pd.DataFrame(rows, columns=["quantity", "mode", "value", "unit"], dtype=object)

    def routes_between(self, origin, destination, class_id=None, mode="car"):
        """The routes the trips of a mode assigned to shortest routes take from zone `origin` to zone
        `destination`, per class with trips (or of the class `class_id` alone), the default mode car.

        At a user equilibrium (or a system optimum) the flows are a weighted sum of the all-or-nothing loads of
        the iterations; each load sends the pair's trips on its shortest route at the costs of that load. The
        pair's route is found again for each load (one shortest-route tree from the origin), and the distinct routes
        are returned with the summed weights of the loads that took them. Without congestion there is one load,
        at the final costs. Columns: `origin`, `destination`, `class_id`, `mode`, `route` (0 the route of most
        weight), `links` (ids joined by `;`), `length_m`, `time_min` and `cost` (the class's cost at the final
        times, without the ASC, as `omn.shortest_route` and the skims give it), `weight` (a pair's
        weights add up to 1) and `flow` (the pair's trips times the weight; they add up to the pair's trips). A pair
        without trips of the mode has no rows.

        The loads are kept in memory only: a result opened from a folder has none. A mode assigned by the logit
        has its routes in the `routes` table.
        """
        if mode not in self.loads or not hasattr(self.loads[mode], "routes"):
            if self.routes is not None and mode in set(self.routes["mode"]):
                raise ValueError(f"routes_between: {mode} was assigned by the logit; its routes are in the result's routes table")
            raise ValueError(f"routes_between: this result keeps no loads of {mode} (a result opened from a folder keeps none; a mode not assigned to shortest routes has none)")
        return self.loads[mode].routes([origin], [destination], class_id)

    def map(self, path, network=None, transit=None, mode=None, color=None, width=None, title=None, source=None, max_pairs=2000):
        """Write an interactive map of the result: one self-contained HTML page at `path`. Prints the page's
        address as a clickable link and returns its path. It is drawn on the network and the transit lines the
        model ran on; a result opened from a folder keeps neither, so `network` (and `transit`) are given then.

        On the page a mode is chosen (default the first of car, bike, walk in the `links` table) and its links are
        ribbons by flow, volume over capacity, time or any link column (default: cars by volume over capacity,
        width by flow); `mode`, `color` and `width` set what it opens on. With transit lines, they are drawn
        with their riders per hour (the `lines` table). Zones, centroids and connectors can be hidden; pointing at
        a link or a zone shows its row and the pairs whose routes use it. The `max_pairs` busiest pairs of zones
        are held with their trips per mode and every mode's routes drawn on the map: of the routes a road mode's
        assignment used (a DUE's found again from the result's `loads`, as `routes_between` finds them; a logit's
        route set), the pair's `max_routes` of lowest cost at the final times, each with its trips, the pair's card
        saying when the assignment used more; and transit's: under the logit its routes, under optimal strategies
        the cheapest routes whose logsum is transit's in the choice of mode, each ride along its line's stops.
        A result opened from a folder keeps no loads (a logit's routes are in its `routes` table): the page says
        so. The footer shows the network's `credit` unless `source` is given.
        """
        from openmobinet import map as page

        network = self.network if network is None else network
        transit = self.transit if transit is None else transit
        if network is None:
            raise ValueError("map: this result keeps no network (it was opened from a folder): give the network it was run on, result.map(path, network)")
        return page.write(path, network, transit=transit, result=self, mode=mode, color=color, width=width, title=title, source=source, max_pairs=max_pairs)

    def save(self, folder):
        """Write each table as `<name>.parquet` and the record as `run_record.toml` into `folder` (made when
        missing). A table the result does not hold has no file: a `<name>.parquet` of such a table that the folder
        holds from before (a result saved there earlier) is removed, so that the folder opens as this result. No
        other file of the folder is touched."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name in TABLES:
            table, path = getattr(self, name), folder / f"{name}.parquet"
            if table is not None:
                table.to_parquet(path, index=False)
            else:
                path.unlink(missing_ok=True)
        (folder / RECORD_FILE).write_text(to_toml({**self.record, "format": FORMAT}), encoding="utf-8")

    @classmethod
    def open(cls, folder):
        """The result saved in `folder`. A result saved by openmobinet 0.1.0, whose costs held the mode's ASC, is
        read as this version gives it (`without_asc`), with a warning."""
        folder = Path(folder)
        with open(folder / RECORD_FILE, "rb") as file:
            record = tomllib.load(file)
        tables = {name: pd.read_parquet(folder / f"{name}.parquet") for name in TABLES if (folder / f"{name}.parquet").exists()}
        if record.pop("format", None) is None:  # the form of the files, not part of the run's record
            tables = without_asc(record, tables)
            about = "result folder(s) saved by openmobinet 0.1.0, whose costs held the mode's ASC: it is taken out on reading"
            checks.warn({}, "result_of_version_0_1", [str(folder)], about)
        return cls(record, **tables)


for _name in TABLES:
    setattr(Result, _name, _Table(_name))


def without_asc(record, tables):
    """The tables of a result saved by openmobinet 0.1.0, as this version gives them: the class's ASC of the mode
    (`is_<mode>`, from the record's classes) taken out of the `cost` of `skims` and `routes`, and the `modes`
    table's `cost` split into `logsum` (without the ASC) and `asc`."""
    classes = record.get("classes", {})

    def asc_of(table):
        return np.array(
            [classes.get(str(c), {}).get("coefficients", {}).get(f"is_{m}", 0.0) for c, m in zip(table["class_id"], table["mode"])], dtype=float
        )

    tables = dict(tables)
    for name in ("skims", "routes"):
        table = tables.get(name)
        if table is not None and {"cost", "class_id", "mode"} <= set(table.columns):
            tables[name] = table.assign(cost=table["cost"].to_numpy(dtype=float) - asc_of(table))
    modes = tables.get("modes")
    if modes is not None and "cost" in modes.columns and "logsum" not in modes.columns:
        asc = asc_of(modes)
        at = modes.columns.get_loc("cost")
        logsum = modes["cost"].to_numpy(dtype=float) - asc
        modes = modes.drop(columns="cost")
        modes.insert(at, "logsum", logsum)
        modes.insert(at + 1, "asc", asc)
        tables["modes"] = modes
    return tables
