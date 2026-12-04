"""Reading tables: files or DataFrames, required columns, identifiers as text, numbers, flags, and warnings.

Every table is a pandas DataFrame, or the path of a Parquet or CSV file. A problem that does not stop the work is
counted under a warning's name and shown once; only a problem that makes the work impossible (a required column
missing, an identifier repeated, a value that cannot be read) raises a ``ValueError`` naming the table and column.
"""

import difflib
import inspect
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# How alike a column's name must be to a known column's name, from 0 (anything) to 1 (the same, letter case aside),
# to be taken for a misspelling of it (difflib's ratio: twice the matching letters over the letters of both names).
# At 0.85, `capcity_veh_h`, `lenght_m` and `Link_ID` are caught, and `link_type` or `vdf_length_mi` are not.
SPELLING_CUTOFF = 0.85

TRUE_WORDS = ("true", "yes", "1")
FALSE_WORDS = ("false", "no", "0")


class TableWarning(UserWarning):
    """A problem in an input table that does not stop the work: it is counted, shown once, and the work goes on."""


def warn(counts, name, examples, about):
    """Count the cases `examples` of the warning `name` in the dict `counts` and show the warning once.

    `examples` holds one identifier per case. The message starts with the warning's name, then gives the count, what
    the cases are (`about`) and the first identifier. Nothing happens when there is no case.
    """
    examples = list(examples)
    if not examples:
        return
    counts[name] = counts.get(name, 0) + len(examples)
    message = f"{name}: {len(examples)} {about}; for example {examples[0]}"
    warnings.warn(message, TableWarning, stacklevel=_caller_level())


def _caller_level():
    """The `stacklevel` of the first caller outside this package, so that a warning names the user's own line."""
    package = str(Path(__file__).parent) + os.sep
    frame, level = inspect.currentframe().f_back, 1
    while frame is not None and frame.f_code.co_filename.startswith(package):
        frame, level = frame.f_back, level + 1
    return level


def read_table(source, table, text_columns=()):
    """A copy of `source` as a DataFrame: a DataFrame, or the path of a Parquet or CSV file.

    `table` is the table's name, used in error messages. A CSV file's `text_columns` (its identifiers) are read as
    text, so that "007" stays "007"; pandas reads the other columns as it sees them. A missing value is NaN in every
    column (Parquet gives None in a column of mixed values, such as true/false with missing values).
    """
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() == ".parquet":
            frame = pd.read_parquet(path)
        elif path.suffix.lower() == ".csv":
            frame = pd.read_csv(path, dtype={column: str for column in text_columns}, encoding="utf-8-sig")
        else:
            raise ValueError(f"{table}: cannot read {path.name}: a table is a .parquet or .csv file")
    else:
        raise ValueError(f"{table}: expected a DataFrame or the path of a .parquet or .csv file, got {type(source)}")
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].where(frame[column].notna(), np.nan)
    return frame


def require(frame, table, columns):
    """Raise a ValueError naming the table and the column when one of `columns` is missing."""
    for column in columns:
        if column not in frame.columns:
            raise ValueError(f"{table}: the column '{column}' is missing")


def unique(frame, table, column):
    """Raise a ValueError naming the table, the column and the value when an identifier is repeated."""
    repeated = frame[column][frame[column].duplicated() & frame[column].notna()]
    if len(repeated) > 0:
        raise ValueError(f"{table}: the identifier '{repeated.iloc[0]}' of the column '{column}' is repeated")
    if frame[column].isna().any():
        raise ValueError(f"{table}: the column '{column}' has an empty identifier")


def as_text(values):
    """The values as text; a missing value or an empty text stays missing. A whole number written as a real (1.0)
    becomes "1"."""

    def one(value):
        if pd.isna(value) or (isinstance(value, str) and value.strip() == ""):
            return None
        if isinstance(value, (float, np.floating)) and float(value).is_integer():
            return str(int(value))
        return str(value)

    values = pd.Series(values)
    if isinstance(values.dtype, pd.StringDtype):  # text already: only a blank text changes, to missing
        return values.mask(values.str.strip() == "").astype("str")
    return pd.Series([one(value) for value in values], index=values.index, dtype="str")


def as_number(frame, table, column):
    """The column as real numbers, missing values as NaN; a value that is not a number raises a ValueError."""
    numbers = pd.to_numeric(frame[column], errors="coerce").astype(float)
    bad = numbers.isna() & frame[column].notna()
    if bad.any():
        value = frame[column][bad].iloc[0]
        raise ValueError(f"{table}: the column '{column}' holds '{value}', which is not a number")
    return numbers


def as_flag(frame, table, column, default):
    """The column as true or false: booleans, 1 and 0, or the words true/false (yes/no); missing: `default`."""

    def one(value):
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        word = as_text([value]).iloc[0]  # 1.0 is read as "1"; an empty cell is missing
        if pd.isna(word):
            return default
        word = word.strip().lower()
        if word in TRUE_WORDS:
            return True
        if word in FALSE_WORDS:
            return False
        raise ValueError(f"{table}: the column '{column}' holds '{value}', which is neither true nor false")

    return pd.Series([one(value) for value in frame[column]], index=frame.index, dtype=bool)


def mode_list(text):
    """The modes of a `modes` cell: "car;bike" gives ["car", "bike"]; a missing cell gives []."""
    if text is None or pd.isna(text):
        return []
    return [mode.strip() for mode in str(text).split(";") if mode.strip()]


def has_mode(modes, mode):
    """For each `modes` cell of a column, whether it names `mode`, as a boolean array."""
    codes, cells = pd.factorize(pd.Series(modes))  # each distinct cell is read once; a missing cell has the code -1
    named = np.array([mode in mode_list(cell) for cell in cells] + [False], dtype=bool)
    return named[codes]


def unread_columns(frame, known):
    """The columns that are not known but look like a misspelling of a known one, as (column, known name) pairs."""
    found = []
    for column in frame.columns:
        if column in known:
            continue
        close = difflib.get_close_matches(str(column).lower(), known, n=1, cutoff=SPELLING_CUTOFF)
        if close:
            found.append((column, close[0]))
    return found


def warn_unread(counts, frame, table, known):
    """Count and show the warning `columns_unread` for the misspelt columns of one table."""
    found = unread_columns(frame, known)
    examples = [f"'{column}' (did you mean '{name}'?)" for column, name in found]
    warn(counts, "columns_unread", examples, f"column(s) of {table} not read, each like a known column misspelt")
