"""Classes of travellers: per class the cost coefficients, the car equivalent and the links the class may not use.

The cost of a route for a class is the sum over its links of coefficient times attribute (positive is worse;
utility is minus cost). The coefficients are named as openmobisim names them (times in minutes, money in euros), with
two differences: openmobisim's one coefficient on euros is two here, each with one job (`transit_fare_eur` prices a
transit fare; `cost_per_eur`, the cost units a euro is worth, turns cost units into euros in the appraisal), and its
constants are named `asc_<mode>`. A toll is a link column like any other, priced by the class's coefficient on it
(`car.toll_eur`).
"""

import copy
import math
import tomllib

import pandas as pd

#: The coefficients, in openmobisim's order (its one coefficient on euros as two, its constants named
#: `asc_<mode>`), then the path-size coefficients of bike, walk and transit.
COEFFICIENTS = (
    "car_drive_min",
    "bike_ride_min",
    "walk_min",
    "transit_in_vehicle_min",
    "transit_access_min",
    "transit_egress_min",
    "transit_first_wait_min",
    "transit_transfer_wait_min",
    "transit_transfer_walk_min",
    "transit_transfers",
    "transit_fare_eur",
    "cost_per_eur",
    "car_ln_path_size",
    "asc_car",
    "asc_bike",
    "asc_walk",
    "asc_transit",
    "bike_ln_path_size",
    "walk_ln_path_size",
    "transit_ln_path_size",
)
#: The coefficients that are 1 in a class giving no coefficient at all (time-only: cost is minutes); others are 0.
TIME_ONLY = (
    "car_drive_min",
    "bike_ride_min",
    "walk_min",
    "transit_in_vehicle_min",
    "transit_access_min",
    "transit_egress_min",
    "transit_first_wait_min",
    "transit_transfer_wait_min",
    "transit_transfer_walk_min",
)
#: The modes whose links can carry an attribute of a class's cost, as `<mode>.<link column>`.
LINK_MODES = ("car", "bike", "walk")
CLASS_KEYS = ("coefficients", "car_equivalent", "barred")


class Classes:
    """The classes of travellers, each with its coefficients, its car equivalent and its barred links.

    `Classes()` is one class, `everyone`, time-only. `Classes({"<class_id>": {...}, ...})` takes per class
    `coefficients` (a dict of the names of `COEFFICIENTS` or `<mode>.<link column>`; a name not given is 0; none
    given at all: time-only), `car_equivalent` (default 1: a vehicle of the class counts as this many cars) and
    `barred` (the name of a true/false link column: the links the class may not use).
    """

    def __init__(self, classes=None):
        if classes is None:
            classes = {"everyone": {}}
        if len(classes) == 0:
            raise ValueError("classes: no class is given; a run needs at least one")
        self._classes = {str(class_id): _read_class(str(class_id), given) for class_id, given in classes.items()}

    @classmethod
    def from_toml(cls, path):
        """The classes of the `[classes]` table of a TOML file, laid out as in a case's `case.toml`."""
        with open(path, "rb") as file:
            document = tomllib.load(file)
        if "classes" not in document:
            raise ValueError(f"classes: the file {path} has no [classes] table")
        return cls(document["classes"])

    def __repr__(self):
        return f"Classes({', '.join(self._classes)})"

    def __len__(self):
        return len(self._classes)

    def __iter__(self):
        return iter(self._classes)

    def __contains__(self, class_id):
        return class_id in self._classes

    def __getitem__(self, class_id):
        """One class as a dict: `coefficients` (every name, 0 when not given), `car_equivalent`, `barred`."""
        return copy.deepcopy(self._classes[class_id])

    @property
    def ids(self):
        """The class identifiers, in the order given."""
        return list(self._classes)

    def table(self):
        """The classes as a table: one row per class, its car equivalent, its barred column, every coefficient."""
        rows = []
        for class_id, one in self._classes.items():
            rows.append({"class_id": class_id, "car_equivalent": one["car_equivalent"], "barred": one["barred"]})
            rows[-1].update(one["coefficients"])
        return pd.DataFrame(rows).fillna({name: 0.0 for name in self._attribute_names()})

    def to_dict(self):
        """The classes as the dict `Classes(...)` takes; `barred` is left out where it is none."""
        out = {}
        for class_id, one in self._classes.items():
            out[class_id] = {"car_equivalent": one["car_equivalent"], "coefficients": dict(one["coefficients"])}
            if one["barred"] is not None:
                out[class_id]["barred"] = one["barred"]
        return out

    def _attribute_names(self):
        return sorted({name for one in self._classes.values() for name in one["coefficients"]} - set(COEFFICIENTS))


def _read_class(class_id, given):
    given = {} if given is None else dict(given)
    for key in given:
        if key not in CLASS_KEYS:
            raise ValueError(f"classes: class '{class_id}' has the key '{key}'; the keys are {', '.join(CLASS_KEYS)}")
    named = given.get("coefficients") or {}
    coefficients = dict.fromkeys(COEFFICIENTS, 0.0)
    if not named:
        coefficients.update(dict.fromkeys(TIME_ONLY, 1.0))
    for name, value in named.items():
        if name not in COEFFICIENTS and not _is_link_attribute(name):
            known = "a name of openmobinet.classes.COEFFICIENTS, or <mode>.<link column> with mode car, bike or walk"
            raise ValueError(f"classes: class '{class_id}' has the coefficient '{name}'; a coefficient is {known}")
        coefficients[name] = _number(value, class_id, name)
    barred = given.get("barred")
    car_equivalent = _number(given.get("car_equivalent", 1.0), class_id, "car_equivalent")
    if car_equivalent < 0:
        raise ValueError(f"classes: class '{class_id}': car_equivalent is {car_equivalent:g}; it is zero or more")
    return {
        "coefficients": coefficients,
        "car_equivalent": car_equivalent,
        "barred": None if barred is None or barred == "" else str(barred),
    }


def _is_link_attribute(name):
    """Whether `name` is `<mode>.<link column>`, for example `bike.stress_m`."""
    mode, dot, column = str(name).partition(".")
    return dot == "." and mode in LINK_MODES and column != ""


def _number(value, class_id, name):
    if isinstance(value, bool):
        raise ValueError(f"classes: class '{class_id}': '{name}' is {value}, not a number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"classes: class '{class_id}': '{name}' is {value!r}, not a number") from None
    if not math.isfinite(number):
        raise ValueError(f"classes: class '{class_id}': '{name}' is {value!r}, not a finite number")
    return number
