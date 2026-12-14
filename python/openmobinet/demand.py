"""The demand: trips per hour from zone to zone, per class of travellers and set of modes they may use."""

import copy

import numpy as np
import pandas as pd

from openmobinet import tables

DEMAND_COLUMNS = ("origin", "destination", "class_id", "modes", "trips_per_h")
TEXT_COLUMNS = ("origin", "destination", "class_id", "modes")


class Demand:
    """The demand table of a network: one row per origin, destination, class and set of modes.

    Build one with `Demand.from_table`. `warnings` holds the count of each warning met while reading the table.
    """

    def __init__(self, table, network):
        self.warnings = {}
        self.network = network
        self._table = _read_demand(table, network, self.warnings)

    @classmethod
    def from_table(cls, table, network):
        """The demand of `table` (a DataFrame or the path of a Parquet or CSV file) on the zones of `network`.

        A row from or to a zone the network does not have is left out (warning `rows_of_unknown_zone`); so is a
        row whose trips per hour are negative, missing or not finite (warning `rows_with_invalid_trips`), while a row
        of zero trips is kept; a row from a zone to itself is kept, never assigned, and counted (warning
        `rows_inside_one_zone`; `run` chooses its mode only with `intrazonal_trips = "chosen"`).
        """
        return cls(table, network)

    def __repr__(self):
        return f"Demand({len(self._table)} rows, {self._table['trips_per_h'].sum():g} trips per hour)"

    @property
    def table(self):
        """The demand table (a copy)."""
        return self._table.copy()

    def summary(self):
        """A table with one row per class and set of modes, then one for all rows: the rows, the trips per hour,
        the zones with trips (as origin or destination), and the trips per hour inside one zone."""
        frame = self._table
        rows = [
            _summary_row(class_id, modes, part)
            for (class_id, modes), part in frame.groupby(["class_id", "modes"], sort=False, dropna=False)
        ]
        rows.append(_summary_row("all", "all", frame))
        columns = ["class_id", "modes", "rows", "trips_per_h", "zones_with_trips", "intrazonal_trips_per_h"]
        return pd.DataFrame(rows, columns=columns)

    def matrix(self, *, class_id=None):
        """The trips per hour as a zones-by-zones table (origins as rows, destinations as columns), of all classes
        or of one, every zone of the network in its table order."""
        frame = self._table
        if class_id is not None:
            frame = frame[frame["class_id"] == str(class_id)]
        zones = list(self.network.zones["zone_id"])
        matrix = pd.DataFrame(0.0, index=pd.Index(zones, name="origin"), columns=pd.Index(zones, name="destination"))
        if len(frame) > 0:
            totals = frame.groupby(["origin", "destination"])["trips_per_h"].sum().unstack(fill_value=0.0)
            matrix = totals.reindex(index=matrix.index, columns=matrix.columns, fill_value=0.0).astype(float)
        return matrix

    def scale(self, factor):
        """A new demand with every row's trips per hour multiplied by `factor`. Its rows are the original's, already
        read: with a factor of zero or more it keeps the counts of the original's warnings and does not show them
        again. Any other factor gives rows that are not trips per hour, so the table is read again, as `from_table`
        reads one (warning `rows_with_invalid_trips`)."""
        factor = float(factor)
        if not (np.isfinite(factor) and factor >= 0):
            table = self._table.copy()
            table["trips_per_h"] = table["trips_per_h"] * factor
            return Demand(table, self.network)
        scaled = copy.copy(self)
        scaled.warnings = dict(self.warnings)
        scaled._table = self.table  # a copy
        scaled._table["trips_per_h"] *= factor
        return scaled

    def replace(self, table):
        """A new demand on the same network from another table (read as `from_table` reads a table)."""
        return Demand(table, self.network)

    def unknown_classes(self, class_ids):
        """The class of each row whose `class_id` is not in `class_ids`, one entry per row (empty: none)."""
        rows = self._table[~self._table["class_id"].isin(list(class_ids))]
        return [f"class '{class_id}'" for class_id in rows["class_id"]]


def _read_demand(source, network, counts):
    frame = tables.read_table(source, "demand", TEXT_COLUMNS)
    tables.require(frame, "demand", DEMAND_COLUMNS)
    for column in TEXT_COLUMNS:
        frame[column] = tables.as_text(frame[column])
    frame["trips_per_h"] = tables.as_number(frame, "demand", "trips_per_h")
    tables.warn_unread(counts, frame, "demand", DEMAND_COLUMNS)
    zones = set(network.zones["zone_id"])
    known = frame["origin"].isin(zones) & frame["destination"].isin(zones)
    # One example per row left out: its origin when that is unknown, else its destination.
    unknown = [
        f"zone '{origin if origin not in zones else destination}'"
        for origin, destination in zip(frame["origin"][~known], frame["destination"][~known])
    ]
    about = "demand row(s) from or to a zone the network does not have, left out"
    tables.warn(counts, "rows_of_unknown_zone", unknown, about)
    frame = frame[known].reset_index(drop=True)
    trips = frame["trips_per_h"].to_numpy(dtype=float)
    valid = np.isfinite(trips) & (trips >= 0)
    invalid = [f"{o} to {d} ({value:g} trips/h)" for o, d, value in zip(frame["origin"][~valid], frame["destination"][~valid], trips[~valid])]
    about = "demand row(s) whose trips per hour are negative, missing or not finite, left out"
    tables.warn(counts, "rows_with_invalid_trips", invalid, about)
    frame = frame[valid].reset_index(drop=True)
    inside = frame[(frame["origin"] == frame["destination"]) & (frame["trips_per_h"] > 0)]
    about = "demand row(s) with trips from a zone to itself, kept but never assigned"
    tables.warn(counts, "rows_inside_one_zone", [f"zone '{zone}'" for zone in inside["origin"]], about)
    return frame


def _summary_row(class_id, modes, part):
    with_trips = part[part["trips_per_h"] > 0]
    zones = set(with_trips["origin"]) | set(with_trips["destination"])
    inside = part["trips_per_h"][part["origin"] == part["destination"]].sum()
    return (class_id, modes, len(part), float(part["trips_per_h"].sum()), len(zones), float(inside))
