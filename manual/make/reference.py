"""The manual's page Functions (`manual/reference.md`), written from the package's docstrings: every public function,
class, method and property, with its signature, its docstring and the page of the manual that explains it. A test
(`tests/test_reference.py`) checks that the page is up to date and names every public object.

Usage: python reference.py      writes `manual/reference.md`
"""

import inspect
from pathlib import Path

import openmobinet as omn

PAGE = Path(__file__).resolve().parent.parent / "reference.md"

# The groups of the page, in order: a heading, the pages that explain them, and the objects of the package's top level
# (functions and classes) or a module whose public functions and classes all belong to the group.
GROUPS = [
    ("Cases", ["cases"], ["case", "read_case", "write_case", "Case"]),
    ("Networks", ["tables", "zones", "changing-a-network", "map"], ["Network"]),
    ("Demand", ["tables", "changing-a-network"], ["Demand"]),
    ("Classes of travellers", ["classes-and-costs"], ["Classes"]),
    ("Transit", ["transit", "tables"], ["Transit", "assign_transit"]),
    ("Assignment and the choice of mode", ["assignments", "mode-choice"], ["assign", "run"]),
    ("Routes and skims", ["route-sets", "skims", "results"], ["skim", "routes", "route_stats", "shortest_route"]),
    ("Results", ["results", "map"], ["Result"]),
    ("Warnings", ["tables"], ["TableWarning"]),
    ("Converters", ["cases"], "convert"),
    ("Figures", ["figures"], "plot"),
    ("Accessibility (an add-on)", ["accessibility"], "accessibility"),
    ("Appraisal (an add-on)", ["appraisal"], "appraisal"),
    ("Optimisation (an add-on)", ["optimisation"], "optimize"),
]
TITLES = {"cases": "The built-in cases", "tables": "The tables", "zones": "Zones, centroids and connectors",
          "changing-a-network": "Changing a network", "map": "The interactive map", "classes-and-costs": "Classes and costs",
          "transit": "Transit", "assignments": "Assignments", "mode-choice": "The choice of mode", "route-sets": "Route sets",
          "skims": "Skims", "results": "Reading results", "figures": "Figures", "accessibility": "Accessibility",
          "appraisal": "Appraisal", "optimisation": "Optimisation"}

INTRO = """# Functions

Every public function, class, method, property and table of openmobinet, with its call and its docstring (the text
`help()` shows), grouped as the manual's pages; each group names the pages that explain it. A method is called on an
object of its class, written in lower case (`network.close(link_ids)` on a network made by `omn.Network` or
`omn.case(...).network`); a class's own functions on the class (`omn.Result.open(folder)`). The settings of the
models (`assign`, `assign_transit`, `run`, `skim`) are on the page [Parameters](parameters), each with its unit, its
default and its source; the columns of the input tables on [The tables](tables), those of the results on
[Reading results](results). This page is written from the docstrings by `manual/make/reference.py`.
"""


def arguments(obj):
    """The arguments of a call, without annotations (so that every Python prints them alike) and without `self`."""
    try:
        found = inspect.signature(obj)
    except (TypeError, ValueError):
        return ""
    bare = [p.replace(annotation=inspect.Parameter.empty) for p in found.parameters.values() if p.name != "self"]
    text = str(found.replace(parameters=bare, return_annotation=inspect.Signature.empty))
    return text.replace("=<factory>", "")  # a dataclass field made by a factory: no default to show


def entry(name, call, doc, level, kind=None):
    """One object: a heading, its call in a code block (none for a property or a table) and its docstring."""
    lines = [f"{'#' * level} `omn.{name}`" + (f" ({kind})" if kind else ""), ""]
    if call:
        lines += ["```python", call, "```", ""]
    return lines + [doc, ""]


def members(cls):
    """A class's public methods, properties and tables, in the order of its source: (name, call, docstring, kind)."""
    instance = cls.__name__.lower()
    found = []
    for name, value in vars(cls).items():
        if name.startswith("_"):
            continue
        if isinstance(value, property):
            found.append((name, None, inspect.getdoc(value.fget) or "", "a property"))
        elif isinstance(value, (classmethod, staticmethod)):
            method = getattr(cls, name)
            found.append((name, f"omn.{cls.__name__}.{name}{arguments(method)}", inspect.getdoc(method) or "", None))
        elif inspect.isfunction(value):
            found.append((name, f"{instance}.{name}{arguments(value)}", inspect.getdoc(value) or "", None))
        elif hasattr(value, "__get__"):  # a descriptor: the tables of a result
            doc = f"The table `{name}` of a result; its columns are on the page [Reading results](results)."
            found.append((name, None, doc, "a table"))
    return found


def objects(what):
    """The objects of a group: the names given, or a module's public functions and classes in the order of its source."""
    if isinstance(what, list):
        return [(name, getattr(omn, name)) for name in what]
    module = getattr(omn, what)
    public = [
        (f"{what}.{name}", value)
        for name, value in vars(module).items()
        if not name.startswith("_") and (inspect.isfunction(value) or inspect.isclass(value)) and value.__module__ == module.__name__
    ]
    return sorted(public, key=lambda item: inspect.getsourcelines(item[1])[1])


def page():
    """The page's text."""
    lines = [INTRO]
    for heading, explained, what in GROUPS:
        pages = ", ".join(f"[{TITLES[name]}]({name})" for name in explained)
        lines += [f"## {heading}", "", f"Explained on {'the page' if len(explained) == 1 else 'the pages'} {pages}.", ""]
        for name, obj in objects(what):
            is_class = inspect.isclass(obj)
            lines += entry(name, f"omn.{name}{arguments(obj)}", inspect.getdoc(obj) or "", 3, "a class" if is_class else None)
            if is_class and not issubclass(obj, Warning):
                for member, call, doc, kind in members(obj):
                    lines += entry(f"{name}.{member}", call, doc, 4, kind)
    return "\n".join(lines).rstrip("\n") + "\n"


if __name__ == "__main__":
    PAGE.write_text(page(), encoding="utf-8", newline="\n")  # the same bytes on every system
    print(f"written {PAGE}")
