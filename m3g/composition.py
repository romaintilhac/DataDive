"""Individual composition record."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd


@dataclass
class Composition:
    """A single composition identified by type, name and reference."""

    type: str
    name: str
    reference: str
    data: pd.Series
    metadata: dict[str, Any] = field(default_factory=dict)

    def get(self, variables: str | Iterable[str] | None = None) -> pd.Series:
        """Return all variables or a selected ordered subset."""
        if variables is None:
            return self.data.copy()
        if isinstance(variables, str):
            variables = [variables]
        variables = list(variables)
        missing = [v for v in variables if v not in self.data.index]
        if missing:
            raise KeyError(f"Variables not available: {missing}")
        return self.data.loc[variables].copy()

    def to_numpy(self, variables: str | Iterable[str] | None = None,
                 *, dtype=float) -> np.ndarray:
        """Return values as a NumPy vector."""
        return self.get(variables).to_numpy(dtype=dtype)

    def __getitem__(self, variable: str):
        return self.data[variable]

    def __repr__(self) -> str:
        return (
            f"Composition(type={self.type!r}, name={self.name!r}, "
            f"reference={self.reference!r}, n_variables={len(self.data)})"
        )
