"""The manual's page Functions (`manual/reference.md`), written from the package's docstrings: every public function,
class, method and property, with its signature, its docstring and the page of the manual that explains it. A test
(`tests/test_reference.py`) checks that the page is up to date and names every public object.

Usage: python reference.py      writes `manual/reference.md`
"""

import inspect
from pathlib import Path

import openmobinet as omn

PAGE = Path(__file__).resolve().parent.parent / "reference.md"

# The groups of the page, in order: a heading, the page that explains them, and the objects of the package's top level
# (functions and classes) or a module whose public functions and classes all belong to the group.
GROUPS = [
    ("Cases", ["cases"], ["case", "read_case", "write_case", "Case"]),
    ("Networks", ["tables", "zones", "changing-a-network", "map"], ["Network"]),
    ("Demand", ["tables"], ["Demand"]),
    ("Classes of travellers", ["classes-and-costs"], ["Classes"]),
    ("Transit", ["transit"], ["Transit", "assign_transit"]),
    ("Assignment and the choice of mode", ["assignments", "mode-choice"], ["assign", "run"]),
    ("Routes and skims", ["route-sets", "skims"], ["skim", "routes", "shortest_route"]),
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

Every public function, class, method and property of openmobinet, with its signature and its docstring (the text
`help()` shows), grouped as the manual's pages; each group names the page that explains it. The settings of the
models (`assign`, `assign_transit`, `run`, `skim`) are on the page [Parameters](parameters), each with its unit, its
default and its source; the columns of the input tables on [The tables](tables), those of the results on
[Reading results](results). This page is written from the docstrings by `manual/make/reference.py`.
"""


def signature(name, obj):
    """The call as a user writes it: `omn.<name>(arguments)`."""
    try:
        found = inspect.signature(obj)
    except (TypeError, ValueError):
        return f"omn.{name}"
    bare = [p.replace(annotation=inspect.Parameter.empty) for p in found.parameters.values()]  # the same on every Python
    arguments = str(found.replace(parameters=bare, return_annotation=inspect.Signature.empty))
    return f"omn.{name}{arguments.replace('(self, ', '(').replace('(self)', '()')}"


def entry(name, obj, level, kind=None):
    """One object: a heading, its call in a code block (not for a property) and its docstring."""
    lines = [f"{'#' * level} `omn.{name}`" + (f" ({kind})" if kind else ""), ""]
    if kind != "a property":
        lines += ["```python", signature(name, obj), "```", ""]
    doc = inspect.getdoc(obj.fget if isinstance(obj, property) else obj) or ""
    return lines + [doc, ""]


def members(cls):
    """A class's public methods and properties, in the order of its source."""
    found = []
    for name, value in vars(cls).items():
        if name.startswith("_"):
            continue
        if isinstance(value, property):
            found.append((name, value, "a property"))
        elif isinstance(value, (classmethod, staticmethod)):
            found.append((name, getattr(cls, name), None))
        elif inspect.isfunction(value):
            found.append((name, value, None))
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
            lines += entry(name, obj, 3)
            if inspect.isclass(obj) and not issubclass(obj, Warning):
                for member, value, kind in members(obj):
                    lines += entry(f"{name}.{member}", value, 4, kind)
    return "\n".join(lines).rstrip("\n") + "\n"


if __name__ == "__main__":
    PAGE.write_text(page(), encoding="utf-8")
    print(f"written {PAGE}")
