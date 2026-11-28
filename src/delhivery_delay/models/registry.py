"""Model artifact persistence, loading, and reload parity verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from delhivery_delay.config.settings import PathConfig
from delhivery_delay.core.exceptions import ModelNotFoundError
from delhivery_delay.core.logging import get_logger
from delhivery_delay.data.ingestion import CSVDataRepository

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelBundle:
    """Complete serialized inference bundle required for scoring new shipments."""

    model: Pipeline
    threshold: float
    feature_order: list[str]
    medians: dict[str, float]


class ModelArtifactStore:
    """Manages saving, loading, and validating packaged model artifacts."""

    def __init__(self, repository: CSVDataRepository | None = None) -> None:
        self.repository = repository or CSVDataRepository()

    def save_bundle(
        self,
        *,
        model: Pipeline,
        threshold: float,
        feature_order: list[str],
        medians: dict[str, float],
        paths: PathConfig,
        X_test: pd.DataFrame | None = None,
    ) -> pd.DataFrame | None:
        """Persist model pickle and metadata CSVs, optionally verifying reload parity."""
        paths.ensure_directories()
        joblib.dump(model, paths.model_pkl)
        self.repository.write(pd.DataFrame({"threshold": [float(threshold)]}), paths.threshold_csv)
        self.repository.write(pd.DataFrame({"feature": feature_order}), paths.feature_order_csv)
        self.repository.write(
            pd.DataFrame(
                {
                    "column": list(medians.keys()),
                    "median": [round(float(v), 4) for v in medians.values()],
                }
            ),
            paths.impute_values_csv,
        )

        reload_report: pd.DataFrame | None = None
        if X_test is not None and not X_test.empty:
            reloaded: Pipeline = joblib.load(paths.model_pkl)
            max_diff = float(
                np.abs(
                    reloaded.predict_proba(X_test)[:, 1] - model.predict_proba(X_test)[:, 1]
                ).max()
            )
            reload_report = pd.DataFrame(
                {
                    "metric": [
                        "test_rows_scored",
                        "reload_max_abs_probability_diff",
                        "threshold",
                    ],
                    "value": [len(X_test), max_diff, float(threshold)],
                }
            ).round(4)
            self.repository.write(reload_report, paths.outputs_dir / "part_d_reload_check.csv")
            logger.info(
                "Verified packaged model reload parity",
                extra={"extra_fields": {"max_abs_diff": max_diff, "threshold": threshold}},
            )
        return reload_report

    def load_bundle(self, paths: PathConfig) -> ModelBundle:
        """Load serialized model, threshold, feature list, and imputation medians."""
        required_files: tuple[Path, ...] = (
            paths.model_pkl,
            paths.threshold_csv,
            paths.feature_order_csv,
            paths.impute_values_csv,
        )
        missing = [str(p) for p in required_files if not p.exists()]
        if missing:
            raise ModelNotFoundError(
                f"Model artifacts missing ({', '.join(missing)}). Run training pipeline first."
            )

        try:
            model: Pipeline = joblib.load(paths.model_pkl)
        except Exception as exc:
            raise ModelNotFoundError(f"Failed to load model '{paths.model_pkl}': {exc}") from exc

        threshold = float(self.repository.read(paths.threshold_csv)["threshold"].iloc[0])
        feature_order = self.repository.read(paths.feature_order_csv)["feature"].tolist()
        imp_df = self.repository.read(paths.impute_values_csv)
        medians = {str(row["column"]): float(row["median"]) for _, row in imp_df.iterrows()}

        return ModelBundle(
            model=model,
            threshold=threshold,
            feature_order=feature_order,
            medians=medians,
        )
