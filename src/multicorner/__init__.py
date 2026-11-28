"""multicorner: corner-first evolutionary multi-objective optimization.

The main entry point is :func:`multicorner.run`, which runs the Corner Tables
algorithm. See the README and ``docs/`` for a description of the method.
"""
from .corner_tables import (
    TOLERANCE,
    WINDOW,
    Result,
    Table,
    angular_knn_truncation,
    constrained_fronts,
    run,
    select_by_fronts,
)

__version__ = "0.1.0"

__all__ = [
    "run",
    "Result",
    "Table",
    "WINDOW",
    "TOLERANCE",
    "constrained_fronts",
    "angular_knn_truncation",
    "select_by_fronts",
    "__version__",
]
