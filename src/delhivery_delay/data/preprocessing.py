"""Data cleaning and feature engineering components shared across training and inference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from delhivery_delay.config.settings import SchemaConfig
from delhivery_delay.core.exceptions import DataValidationError
from delhivery_delay.core.interfaces import Preprocessor
from delhivery_delay.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CleaningResult:
    """Container holding the cleaned shipment DataFrame and learned/applied imputation medians."""

    data: pd.DataFrame
    medians: dict[str, float]


class ShipmentCleaner(Preprocessor):
    """Cleans raw shipment records without mutating inputs or clobbering provided medians."""

    def __init__(
        self,
        medians: dict[str, float] | None = None,
        schema: SchemaConfig | None = None,
    ) -> None:
        """Initialize cleaner with optional pre-computed training medians and schema config."""
        self.medians: dict[str, float] | None = dict(medians) if medians is not None else None
        self.schema = schema or SchemaConfig()

    def fit_transform(self, raw: pd.DataFrame) -> CleaningResult:
        """Clean raw shipments, computing medians from the dataset if none were supplied."""
        if raw.empty:
            raise DataValidationError("Cannot clean an empty shipment DataFrame.")

        clean_df = raw.drop_duplicates().reset_index(drop=True).copy()
        clean_df["service_type"] = clean_df["service_type"].astype("string").str.strip().str.title()
        clean_df["payment_mode"] = clean_df["payment_mode"].astype("string").fillna("Unknown")

        cleaned_value_inr = (
            clean_df["declared_value"]
            .astype("string")
            .str.replace("\u20b9", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        clean_df["declared_value_inr"] = pd.to_numeric(cleaned_value_inr, errors="coerce").astype(
            float
        )
        clean_df = clean_df.drop(columns=["declared_value"])

        try:
            clean_df["dispatch_time"] = pd.to_datetime(clean_df["dispatch_time"], errors="raise")
        except (ValueError, TypeError) as exc:
            raise DataValidationError(f"Invalid dispatch_time value: {exc}") from exc
        clean_df.loc[
            clean_df["parcel_weight_kg"] > self.schema.sentinel_weight_threshold_kg,
            "parcel_weight_kg",
        ] = np.nan

        if self.medians is None:
            computed_medians = {
                col: round(float(clean_df[col].median()), 2)
                for col in self.schema.median_columns
            }
            self.medians = computed_medians
        else:
            missing_keys = set(self.schema.median_columns) - set(self.medians)
            if missing_keys:
                raise DataValidationError(
                    f"Provided medians missing columns: {', '.join(sorted(missing_keys))}"
                )
            computed_medians = dict(self.medians)

        for col in self.schema.median_columns:
            clean_df[col] = clean_df[col].fillna(computed_medians[col])

        return CleaningResult(data=clean_df, medians=computed_medians)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply cleaning logic and return only the cleaned DataFrame."""
        return self.fit_transform(df).data


class FeatureEngineer(Preprocessor):
    """Derives canonical model features and merges hub attributes onto cleaned shipments."""

    def __init__(self, hubs: pd.DataFrame, schema: SchemaConfig | None = None) -> None:
        """Initialize feature engineer with reference hub metadata."""
        self.hubs = hubs.copy()
        self.schema = schema or SchemaConfig()

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create SLA, temporal, monetary, and hub features without using ``delivery_hours``."""
        feat_df = df.copy()
        feat_df["promised_hours"] = feat_df["service_type"].map(self.schema.promised_hours)
        if feat_df["promised_hours"].isna().any():
            unknown = sorted(feat_df.loc[feat_df["promised_hours"].isna(), "service_type"].dropna().unique())
            raise DataValidationError(f"Unsupported service_type values: {unknown}")

        feat_df["is_cod"] = (feat_df["payment_mode"] == "COD").astype(int)
        feat_df["is_weekend"] = (feat_df["dispatch_time"].dt.day_of_week >= 5).astype(int)
        feat_df["dispatch_hour"] = feat_df["dispatch_time"].dt.hour.astype(int)
        feat_df["log_declared_value"] = np.log1p(feat_df["declared_value_inr"])

        merged = feat_df.merge(self.hubs, on="hub_id", how="left", validate="many_to_one")
        if len(merged) != len(feat_df):
            raise DataValidationError("Hub merge altered shipment row count.")
        if merged["hub_tier"].isna().any():
            missing_hubs = sorted(merged.loc[merged["hub_tier"].isna(), "hub_id"].unique())
            raise DataValidationError(f"Unknown hub_id values encountered: {missing_hubs}")

        return merged


class PreprocessingPipeline:
    """Composes ``ShipmentCleaner`` and ``FeatureEngineer`` into a single reusable pipeline."""

    def __init__(
        self,
        hubs: pd.DataFrame,
        medians: dict[str, float] | None = None,
        schema: SchemaConfig | None = None,
    ) -> None:
        self.schema = schema or SchemaConfig()
        self.cleaner = ShipmentCleaner(medians=medians, schema=self.schema)
        self.engineer = FeatureEngineer(hubs=hubs, schema=self.schema)

    def run(self, raw_shipments: pd.DataFrame, *, add_target: bool = False) -> CleaningResult:
        """Execute cleaning and feature engineering, optionally deriving ``is_delayed``."""
        cleaned = self.cleaner.fit_transform(raw_shipments)
        featured = self.engineer.transform(cleaned.data)

        if add_target:
            if "delivery_hours" not in featured.columns:
                raise DataValidationError("Cannot compute 'is_delayed' without 'delivery_hours'.")
            featured["is_delayed"] = (
                featured["delivery_hours"] > featured["promised_hours"]
            ).astype(int)

        null_count = int(featured[list(self.schema.features)].isna().sum().sum())
        if null_count > 0:
            raise DataValidationError(f"Preprocessed features contain {null_count} missing values.")

        logger.debug(
            "Completed preprocessing pipeline",
            extra={"extra_fields": {"rows": len(featured), "add_target": add_target}},
        )
        return CleaningResult(data=featured, medians=cleaned.medians)
