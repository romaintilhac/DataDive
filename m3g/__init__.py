"""M3G — Modelling Mantle Magmatism for Geochemists."""

from .composition import Composition
from .database import CompositionDatabase, DatabaseManager
from .updater import DatabaseUpdater, ValidationReport

__version__ = "0.1.1"

__all__ = [
    "Composition",
    "CompositionDatabase",
    "DatabaseManager",
    "DatabaseUpdater",
    "ValidationReport",
    "__version__",
]
