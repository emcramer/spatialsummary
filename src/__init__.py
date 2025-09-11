from importlib.metadata import version

__version__ = version("spatialsf")

# Import the submodules to make them available
from . import gr
from . import tl
from . import sim