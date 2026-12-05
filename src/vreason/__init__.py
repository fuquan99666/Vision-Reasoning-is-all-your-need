"""Vision-language inference framework with pluggable experiment methods.

Public entry point: ``python -m vreason`` (see :mod:`vreason.cli`). Importing
the package registers the built-in config sections, methods and plugins;
heavy GPU dependencies stay lazy inside the backends.
"""

__version__ = "0.2.0"

from . import methods as _methods  # noqa: F401  (registers method config)
from . import plugins as _plugins  # noqa: F401  (registers plugin config)
