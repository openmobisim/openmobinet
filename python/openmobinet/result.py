"""What a model returns: its tables and its record, saved to and opened from a folder."""

import tomllib
from pathlib import Path

import pandas as pd

from openmobinet.cases import to_toml

#: The tables a result can hold; a model fills those it makes.
TABLES = ("links", "link_classes", "iterations", "routes", "skims", "modes", "lines")
RECORD_FILE = "run_record.toml"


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
