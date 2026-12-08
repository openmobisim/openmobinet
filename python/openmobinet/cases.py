"""A case: a network, its demand, its classes and the run settings it fixes, read from and written to a folder.

A case folder holds `nodes.parquet`, `links.parquet`, `zones.parquet`, `demand.parquet` and `case.toml`. The file
`case.toml` holds `format = 1`, `name`, optionally `credit` (the credit the data's licence asks of a map, read
into the network's `credit`), `[parameters]` (the network's `bike_speed` and `walk_speed`, and any run
setting the case fixes), one `[classes."<class_id>"]` table per class with its `coefficients`, and `[source]`, a
sentence per table saying where it comes from. A folder may also hold the transit lines (`stops.parquet`,
`lines.parquet` and `line_stops.parquet`, the three together), `zone_points.parquet` (the zone of each point where
trips of the case's source start or end; read by no model) and other files, such as its licence.

The package holds two built-in cases, `dotnet` and `delft`, read by `case(name)`.
"""

import json
import math
import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from openmobinet import tables
from openmobinet.classes import Classes
from openmobinet.demand import Demand
from openmobinet.network import Network

FORMAT = 1
NETWORK_PARAMETERS = ("bike_speed", "walk_speed")
#: The parameters of `case.toml` that the case's transit lines take.
TRANSIT_PARAMETERS = ("stop_gap_max",)
#: The three tables of a case's transit lines, as `Transit.from_tables` takes them.
TRANSIT_TABLES = ("lines", "line_stops", "stops")
#: The folder of the built-in cases, one folder per case.
BUILT_IN = Path(__file__).parent / "data" / "cases"


class Case:
    """A network with its demand and classes.

    `name` is the case's name; `network` a `Network`; `demand` a `Demand` on that network; `classes` a `Classes`
    (default: one time-only class, `everyone`); `transit` the transit lines (a `Transit`, or None); `settings` a dict of the
    run settings the case fixes; `source` a dict with a sentence per table saying where it comes from;
    `zone_points` a table (`lon_deg`, `lat_deg`, `zone_id`, `trip_ends`) of the points where the trips of the
    case's source start or end, each with its zone, or None. `warnings` adds up the network's and the demand's,
    and counts the demand rows of a class that `classes` does not know (warning `rows_of_unknown_class`: those rows
    are left out of a run).
    """

    def __init__(
        self, name, network, demand, classes=None, transit=None, settings=None, source=None, zone_points=None
    ):
        self.name = str(name)
        self.network = network
        self.demand = demand
        self.classes = Classes() if classes is None else classes
        self.transit = transit
        self.settings = dict(settings or {})
        self.source = dict(source or {})
        self.zone_points = zone_points
        self.warnings = dict(network.warnings)
        for warning, count in demand.warnings.items():
            self.warnings[warning] = self.warnings.get(warning, 0) + count
        about = "demand row(s) of a class the case's classes do not have, left out of a run"
        tables.warn(self.warnings, "rows_of_unknown_class", demand.unknown_classes(self.classes.ids), about)

    def __repr__(self):
        return f"Case({self.name!r}: {self.network!r}, {self.demand!r}, {self.classes!r})"


def case(name):
    """A built-in case: `dotnet` (a synthetic city) or `delft` (the city of Delft), each with its transit lines.

    Each is made from the openmobisim example case of the same name (Zenodo, doi:10.5281/zenodo.24585967), its
    trip-end points grouped into at most 50 zones; its sources and licences are in `case.source` and in the file
    `LICENCE.md` of its folder.
    """
    known = sorted(folder.name for folder in BUILT_IN.iterdir() if (folder / "case.toml").is_file())
    if name not in known:
        raise ValueError(f"case '{name}' is not a built-in case; the built-in cases are {', '.join(known)}")
    return read_case(BUILT_IN / name)


def read_case(folder):
    """The case stored in `folder`: its four Parquet tables and `case.toml`, its transit lines when the folder
    holds their three tables, and `zone_points.parquet` when there is one. Other files of the folder are not read."""
    folder = Path(folder)
    with open(folder / "case.toml", "rb") as file:
        document = tomllib.load(file)
    if document.get("format", FORMAT) != FORMAT:
        raise ValueError(f"case.toml: format {document['format']} is not known; this version reads format {FORMAT}")
    settings = dict(document.get("parameters", {}))
    parameters = {name: settings.pop(name) for name in NETWORK_PARAMETERS if name in settings}
    network = Network.from_tables(
        folder / "nodes.parquet", folder / "links.parquet", folder / "zones.parquet", **parameters, credit=document.get("credit")
    )
    demand = Demand.from_table(folder / "demand.parquet", network)
    classes = Classes(document["classes"]) if "classes" in document else Classes()
    name = document.get("name", folder.name)
    points = pd.read_parquet(folder / "zone_points.parquet") if (folder / "zone_points.parquet").is_file() else None
    from openmobinet.transit import Transit  # here, not above: the results' module, which transit needs, reads this one

    transit = None
    if all((folder / f"{table}.parquet").is_file() for table in TRANSIT_TABLES):
        limits = {name: settings.pop(name) for name in TRANSIT_PARAMETERS if name in settings}
        transit = Transit.from_tables(*(folder / f"{table}.parquet" for table in TRANSIT_TABLES), network, **limits)
    return Case(name, network, demand, classes, transit, settings, document.get("source", {}), points)


def write_case(case, folder):
    """Write `case` into `folder` (made when missing): its four tables as Parquet files and `case.toml`, and its
    `zone_points` and its transit lines when it has them (of the lines, the stops joined to the network). A case
    without zone points or without transit lines has no file of them: a `zone_points.parquet`, or a
    `lines.parquet`, `line_stops.parquet` and `stops.parquet`, that the folder holds from before (a case written
    there earlier) are removed, so that the folder reads back as this case. No other file of the folder is
    touched."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    case.network.nodes.to_parquet(folder / "nodes.parquet", index=False)
    case.network.links.to_parquet(folder / "links.parquet", index=False)
    case.network.zones.to_parquet(folder / "zones.parquet", index=False)
    case.demand.table.to_parquet(folder / "demand.parquet", index=False)
    if case.zone_points is not None:
        case.zone_points.to_parquet(folder / "zone_points.parquet", index=False)
    else:
        (folder / "zone_points.parquet").unlink(missing_ok=True)
    if case.transit is not None:
        case.transit.lines.to_parquet(folder / "lines.parquet", index=False)
        case.transit.line_stops.to_parquet(folder / "line_stops.parquet", index=False)
        # A stop's node and the gap to it are found again when the case is read.
        case.transit.stops.drop(columns=["node_id", "gap_m"]).to_parquet(folder / "stops.parquet", index=False)
    else:
        for table in TRANSIT_TABLES:
            (folder / f"{table}.parquet").unlink(missing_ok=True)
    limits = {} if case.transit is None else {"stop_gap_max": case.transit.stop_gap_max}
    document = {
        "format": FORMAT,
        "name": case.name,
        "credit": case.network.credit,
        "parameters": {**case.network.parameters, **limits, **case.settings},
        "classes": case.classes.to_dict(),
        "source": case.source,
    }
    (folder / "case.toml").write_text(to_toml(document), encoding="utf-8")


# A small TOML writer: Python reads TOML (tomllib) but does not write it.


def to_toml(document):
    """The text of a TOML file holding `document`: a dict of texts, numbers, true/false, lists of them, and dicts
    (written as tables). A value None is left out (TOML has no empty value)."""
    lines = []
    _write_table(lines, [], document)
    return "\n".join(lines).strip() + "\n"


def _write_table(lines, path, table):
    plain = {key: value for key, value in table.items() if value is not None and not isinstance(value, dict)}
    inner = {key: value for key, value in table.items() if isinstance(value, dict)}
    if path and (plain or not inner):
        lines.append("")
        lines.append("[" + ".".join(_toml_key(part) for part in path) + "]")
    for key, value in plain.items():
        lines.append(f"{_toml_key(key)} = {_toml_value(value)}")
    for key, value in inner.items():
        _write_table(lines, [*path, key], value)


def _toml_key(key):
    key = str(key)
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else _toml_text(key)


def _toml_text(text):
    # A JSON string is a TOML basic string, but for the character DEL, which TOML wants escaped.
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


def _toml_value(value):
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, str):
        return _toml_text(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(one) for one in value) + "]"
    raise ValueError(f"case.toml: cannot write the value {value!r}")
