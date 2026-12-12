"""The manual's page Functions is written from the docstrings by `manual/make/reference.py`: the page in the repository
must be what the script writes now (a docstring changed without the page fails here), and it must name every public
object of the package."""

import importlib.util
import inspect
from pathlib import Path

import openmobinet as omn

MAKE = Path(__file__).resolve().parent.parent / "manual" / "make" / "reference.py"


def maker():
    spec = importlib.util.spec_from_file_location("reference", MAKE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_functions_page_is_up_to_date():
    make = maker()
    assert make.PAGE.read_text(encoding="utf-8") == make.page(), "run `python manual/make/reference.py`"


def test_the_functions_page_names_every_public_object():
    text = maker().page()
    names = []
    for name in omn.__all__:
        obj = getattr(omn, name)
        if inspect.ismodule(obj):
            names += [f"{name}.{n}" for n, v in vars(obj).items() if not n.startswith("_") and (inspect.isfunction(v) or inspect.isclass(v)) and v.__module__ == obj.__name__]  # fmt: skip
        elif name != "__version__":
            names.append(name)
    assert [n for n in names if f"### `omn.{n}`" not in text] == []
