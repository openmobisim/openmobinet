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


def test_the_functions_page_names_every_public_member_of_every_class():
    # Every name of a class's own namespace that does not start with an underscore: methods, properties, the tables of
    # a result (descriptors), class methods.
    text = maker().page()
    classes = [(name, getattr(omn, name)) for name in omn.__all__ if inspect.isclass(getattr(omn, name))]
    for module in [getattr(omn, name) for name in omn.__all__ if inspect.ismodule(getattr(omn, name))]:
        classes += [(f"{module.__name__.split('.')[-1]}.{n}", v) for n, v in vars(module).items() if inspect.isclass(v) and not n.startswith("_") and v.__module__ == module.__name__]  # fmt: skip
    missing = [f"{name}.{member}" for name, cls in classes if not issubclass(cls, Warning) for member in vars(cls) if not member.startswith("_") and f"`omn.{name}.{member}`" not in text]  # fmt: skip
    assert missing == []


def test_every_public_function_and_class_of_the_package_is_in_all():
    # Every name reachable as `omn.<name>` that does not start with an underscore and is a function or a class
    # defined in the package (a module aside, and nothing imported from outside it) is public, so `omn.__all__`,
    # from which the page is written, must list it.
    public = [name for name, value in vars(omn).items() if not name.startswith("_") and not inspect.ismodule(value)
              and (inspect.isfunction(value) or inspect.isclass(value)) and value.__module__.split(".")[0] == "openmobinet"]  # fmt: skip
    assert [name for name in public if name not in omn.__all__] == []
