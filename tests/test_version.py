"""The package's version: one source, the Cargo workspace, seen the same from Python and from the extension."""

import tomllib
from pathlib import Path

from packaging.version import Version  # PyPA's reference implementation of PEP 440 (a dependency of pytest)

import openmobinet
from openmobinet import _core

WORKSPACE = Path(__file__).resolve().parents[1] / "Cargo.toml"


def test_version_is_the_workspace_version_in_the_form_the_wheel_carries():
    with WORKSPACE.open("rb") as f:
        cargo = tomllib.load(f)["workspace"]["package"]["version"]
    # The wheel carries the normal form of PEP 440: `0.1.0-dev` becomes `0.1.0.dev0`.
    assert openmobinet.__version__ == str(Version(cargo))


def test_the_extension_reports_the_same_version():
    assert _core.version() == openmobinet.__version__
