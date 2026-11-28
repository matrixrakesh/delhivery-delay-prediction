"""CSV repository and schema-validated data ingestion utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from delhivery_delay.config.settings import SchemaConfig
from delhivery_delay.core.exceptions import DataIngestionError, DataValidationError
from delhivery_delay.core.interfaces import DataReader, DataWriter
from delhivery_delay.core.logging import get_logger

logger = get_logger(__name__)


class CSVDataRepository(DataReader, DataWriter):
    """Repository handling CSV file reads, writes, and required-column validation."""

    def read(self, source: Path | str) -> pd.DataFrame:
        """Read a CSV file into a DataFrame with structured error handling."""
        path = Path(source)
        if not path.exists():
            raise DataIngestionError(f"Dataset file not found: {path}")
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            raise DataIngestionError(f"Failed to read CSV '{path}': {exc}") from exc
        logger.debug(
            "Loaded CSV dataset",
            extra={"extra_fields": {"path": str(path), "rows": len(df), "cols": len(df.columns)}},
        )
        return df

    def write(self, df: pd.DataFrame, destination: Path | str, *, index: bool = False) -> Path:
        """Write a DataFrame to CSV, creating parent directories automatically."""
        path = Path(destination)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=index)
        except Exception as exc:
            raise DataIngestionError(f"Failed to write CSV '{path}': {exc}") from exc
        logger.debug(
            "Saved CSV dataset",
            extra={"extra_fields": {"path": str(path), "rows": len(df)}},
        )
        return path

    @staticmethod
    def validate_columns(df: pd.DataFrame, required_columns: Iterable[str], dataset_name: str) -> None:
        """Verify that all required columns are present and the DataFrame is non-empty."""
        if df.empty:
            raise DataValidationError(f"{dataset_name} dataset is empty.")
        missing = sorted(set(required_columns) - set(df.columns))
        if missing:
            raise DataValidationError(
                f"{dataset_name} is missing required columns: {', '.join(missing)}"
            )

    def load_raw_shipments(self, path: Path, schema: SchemaConfig | None = None) -> pd.DataFrame:
        """Load and schema-check raw shipment records."""
        cfg = schema or SchemaConfig()
        df = self.read(path)
        self.validate_columns(df, cfg.required_raw_columns, "raw_shipments")
        return df

    def load_hubs(self, path: Path, schema: SchemaConfig | None = None) -> pd.DataFrame:
        """Load and schema-check hub master records."""
        cfg = schema or SchemaConfig()
        df = self.read(path)
        self.validate_columns(df, cfg.required_hub_columns, "hubs")
        return df
