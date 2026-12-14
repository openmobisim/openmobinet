"""openmobinet: a static, multimodal network model of cars, bikes, walkers and transit."""

from openmobinet import _core, accessibility, appraisal, convert, optimize, plot
from openmobinet.assign import assign
from openmobinet.cases import Case, case, read_case, write_case
from openmobinet.classes import Classes
from openmobinet.demand import Demand
from openmobinet.logit import routes
from openmobinet.network import Network
from openmobinet.result import Result
from openmobinet.route_sets import route_stats
from openmobinet.run import run
from openmobinet.skim import shortest_route, skim
from openmobinet.tables import TableWarning
from openmobinet.transit import Transit, assign_transit

#: The package's version, in the form the wheel carries (PEP 440); its one source is the Cargo workspace.
__version__ = _core.version()

__all__ = [
    "Case",
    "Classes",
    "Demand",
    "Network",
    "Result",
    "TableWarning",
    "Transit",
    "__version__",
    "accessibility",
    "appraisal",
    "assign",
    "assign_transit",
    "case",
    "convert",
    "optimize",
    "plot",
    "read_case",
    "route_stats",
    "routes",
    "run",
    "shortest_route",
    "skim",
    "write_case",
]
