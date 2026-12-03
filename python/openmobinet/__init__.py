"""openmobinet: a static, multimodal network model of cars, bikes, walkers and transit."""

from openmobinet import _core, convert
from openmobinet.cases import Case, read_case, write_case
from openmobinet.classes import Classes
from openmobinet.demand import Demand
from openmobinet.network import Network
from openmobinet.tables import TableWarning

#: The package's version, in the form the wheel carries (PEP 440); its one source is the Cargo workspace.
__version__ = _core.version()

__all__ = [
    "Case",
    "Classes",
    "Demand",
    "Network",
    "TableWarning",
    "__version__",
    "convert",
    "read_case",
    "write_case",
]
