"""Abstract base classes and protocols enforcing SOLID contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd


class DataReader(ABC):
    """Abstraction for loading tabular datasets from a persistence medium."""

    @abstractmethod
    def read(self, source: Path | str) -> pd.DataFrame:
        """Read a dataset into a pandas DataFrame."""


class DataWriter(ABC):
    """Abstraction for persisting tabular datasets to a persistence medium."""

    @abstractmethod
    def write(self, df: pd.DataFrame, destination: Path | str, *, index: bool = False) -> Path:
        """Persist a DataFrame and return the resolved output path."""


class Preprocessor(ABC):
    """Abstraction for stateful or stateless DataFrame transformations."""

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply transformation logic to a DataFrame without mutating input."""


class BaseTrainer(ABC):
    """Abstraction for model training, evaluation, and diagnostic reporting."""

    @abstractmethod
    def run(self, data: pd.DataFrame, **kwargs: Any) -> dict[str, Any]:
        """Execute training and evaluation and return summary metrics/artifacts."""


class ActionStrategy(ABC):
    """Strategy interface mapping delay predictions and hub context to business actions."""

    @abstractmethod
    def determine_action(self, flagged: bool, segment: str | None) -> str:
        """Return the operational follow-up action label for a single shipment."""
