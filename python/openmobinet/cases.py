"""A case: a network, its demand, its classes and the run settings it fixes, read from and written to a folder.

A case folder holds `nodes.parquet`, `links.parquet`, `zones.parquet`, `demand.parquet` and `case.toml`. The file
`case.toml` holds `format = 1`, `name`, `[parameters]` (the network's `bike_speed` and `walk_speed`, and any run
setting the case fixes), one `[classes."<class_id>"]` table per class with its `coefficients`, and `[source]`, a
sentence per table saying where it comes from.
"""

import json
import math
import re
import tomllib
from pathlib import Path

import numpy as np

from openmobinet import tables
from openmobinet.classes import Classes
from openmobinet.demand import Demand
from openmobinet.network import Network

FORMAT = 1
NETWORK_PARAMETERS = ("bike_speed", "walk_speed")


class Case:
    """A network with its demand and classes.

    `name` is the case's name; `network` a `Network`; `demand` a `Demand` on that network; `classes` a `Classes`
    (default: one time-only class, `everyone`); `transit` the transit lines (none yet); `settings` a dict of the
    run settings the case fixes; `source` a dict with a sentence per table saying where it comes from. `warnings`
    adds up the network's and the demand's, and counts the demand rows of a class that `classes` does not know
    (warning `rows_of_unknown_class`: those rows are left out of a run).
    """

    def __init__(self, name, network, demand, classes=None, transit=None, settings=None, source=None):
        self.name = str(name)
        self.network = network
        self.demand = demand
        self.classes = Classes() if classes is None else classes
        self.transit = transit
        self.settings = dict(settings or {})
        self.source = dict(source or {})
        self.warnings = dict(network.warnings)
        for warning, count in demand.warnings.items():
            self.warnings[warning] = self.warnings.get(warning, 0) + count
        about = "demand row(s) of a class the case's classes do not have, left out of a run"
        tables.warn(self.warnings, "rows_of_unknown_class", demand.unknown_classes(self.classes.ids), about)

    def __repr__(self):
        return f"Case({self.name!r}: {self.network!r}, {self.demand!r}, {self.classes!r})"


def read_case(folder):
    """The case stored in `folder` (its four Parquet tables and `case.toml`)."""
    folder = Path(folder)
    with open(folder / "case.toml", "rb") as file:
        document = tomllib.load(file)
    if document.get("format", FORMAT) != FORMAT:
        raise ValueError(f"case.toml: format {document['format']} is not known; this version reads format {FORMAT}")
    settings = dict(document.get("parameters", {}))
    parameters = {name: settings.pop(name) for name in NETWORK_PARAMETERS if name in settings}
    network = Network.from_tables(
        folder / "nodes.parquet", folder / "links.parquet", folder / "zones.parquet", **parameters
    )
    demand = Demand.from_table(folder / "demand.parquet", network)
    classes = Classes(document["classes"]) if "classes" in document else Classes()
    name = document.get("name", folder.name)
    return Case(name, network, demand, classes, None, settings, document.get("source", {}))


def write_case(case, folder):
    """Write `case` into `folder` (made when missing): its four tables as Parquet files and `case.toml`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    case.network.nodes.to_parquet(folder / "nodes.parquet", index=False)
    case.network.links.to_parquet(folder / "links.parquet", index=False)
    case.network.zones.to_parquet(folder / "zones.parquet", index=False)
    case.demand.table.to_parquet(folder / "demand.parquet", index=False)
    document = {
        "format": FORMAT,
        "name": case.name,
        "parameters": {**case.network.parameters, **case.settings},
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
