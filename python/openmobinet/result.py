"""What a model returns: its tables and its record, saved to and opened from a folder."""

import tomllib
from pathlib import Path

import pandas as pd

from openmobinet.cases import to_toml

#: The tables a result can hold; a model fills those it makes.
TABLES = ("links", "link_classes", "iterations", "routes", "skims", "modes", "lines")
RECORD_FILE = "run_record.toml"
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


class Result:
    """The tables of a run (`links`, `link_classes`, `iterations`, `routes`, `skims`, `modes`, `lines`; None for
    a table the model does not make) and its `record`: the version, the settings the run used, the classes, the
    counts of the network and the demand, every warning with its count, then what the run found and its run time.
    """

    def __init__(self, record, **tables):
        unknown = set(tables) - set(TABLES)
        if unknown:
            raise ValueError(f"result: {sorted(unknown)} are not tables of a result; the tables are {', '.join(TABLES)}")
        self.record = record
        for name in TABLES:
            setattr(self, name, tables.get(name))

    def __repr__(self):
        held = [f"{name} ({len(getattr(self, name))} rows)" for name in TABLES if getattr(self, name) is not None]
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

    def save(self, folder):
        """Write each table as `<name>.parquet` and the record as `run_record.toml` into `folder` (made when
        missing)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name in TABLES:
            table = getattr(self, name)
            if table is not None:
                table.to_parquet(folder / f"{name}.parquet", index=False)
        (folder / RECORD_FILE).write_text(to_toml(self.record), encoding="utf-8")

    @classmethod
    def open(cls, folder):
        """The result saved in `folder`."""
        folder = Path(folder)
        with open(folder / RECORD_FILE, "rb") as file:
            record = tomllib.load(file)
        tables = {name: pd.read_parquet(folder / f"{name}.parquet") for name in TABLES if (folder / f"{name}.parquet").exists()}
        return cls(record, **tables)
