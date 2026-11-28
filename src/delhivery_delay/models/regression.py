"""Delivery-hours regression training, model selection, and diagnostics (Part B)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

from delhivery_delay.config.settings import ModelConfig, PathConfig, SchemaConfig
from delhivery_delay.core.exceptions import ModelTrainingError
from delhivery_delay.core.interfaces import BaseTrainer
from delhivery_delay.core.logging import get_logger
from delhivery_delay.data.ingestion import CSVDataRepository
from delhivery_delay.models.factory import ModelFactory

logger = get_logger(__name__)


@dataclass(frozen=True)
class RegressionArtifacts:
    """Structured results from the delivery-time regression experiment suite."""

    best_model_name: str
    best_depth: int | None
    checks: pd.DataFrame
    tree_depth: pd.DataFrame
    gb_learning_rate: pd.DataFrame
    cv_scores: pd.DataFrame
    metrics: pd.DataFrame


class DeliveryTimeRegressorTrainer(BaseTrainer):
    """Trains, compares, cross-validates, and evaluates delivery-hours regressors."""

    def __init__(
        self,
        model_config: ModelConfig | None = None,
        schema: SchemaConfig | None = None,
        repository: CSVDataRepository | None = None,
    ) -> None:
        self.model_config = model_config or ModelConfig()
        self.schema = schema or SchemaConfig()
        self.repository = repository or CSVDataRepository()

    @staticmethod
    def compute_metrics(y_true: pd.Series, pred: np.ndarray) -> dict[str, float]:
        """Compute MAE, MSE, RMSE, and R2 for regression predictions."""
        mse = float(mean_squared_error(y_true, pred))
        return {
            "MAE": float(mean_absolute_error(y_true, pred)),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(y_true, pred)),
        }

    def run(self, data: pd.DataFrame, **kwargs: Any) -> dict[str, Any]:
        """Execute the full Part B regression benchmark and return structured outputs."""
        artifacts = self.train_and_evaluate(data)
        return {
            "best_model_name": artifacts.best_model_name,
            "best_depth": artifacts.best_depth,
            "artifacts": artifacts,
        }

    def train_and_evaluate(self, data: pd.DataFrame) -> RegressionArtifacts:
        """Run split, leakage check, depth/LR diagnostics, CV, and test evaluation."""
        features = list(self.schema.features)
        if "delivery_hours" not in data.columns:
            raise ModelTrainingError("Input modelling table lacks 'delivery_hours' target.")

        X, y = data[features], data["delivery_hours"]
        cfg = self.model_config

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=cfg.temp_split_size, random_state=cfg.random_state
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=cfg.test_within_temp_size, random_state=cfg.random_state
        )

        scaler = StandardScaler().fit(X_train)
        train_scaled = scaler.transform(X_train)
        test_scaled = scaler.transform(X_test)
        checks = pd.DataFrame(
            {
                "metric": [
                    "train_rows",
                    "val_rows",
                    "test_rows",
                    "train_scaled_max_abs_mean",
                    "test_scaled_max_abs_mean",
                ],
                "value": [
                    len(X_train),
                    len(X_val),
                    len(X_test),
                    float(np.abs(train_scaled.mean(axis=0)).max()),
                    float(np.abs(test_scaled.mean(axis=0)).max()),
                ],
            }
        ).round(4)

        rows: list[dict[str, Any]] = [
            {
                "model": "mean_baseline",
                "split": "val",
                **self.compute_metrics(y_val, np.full(len(y_val), float(y_train.mean()))),
            }
        ]

        depth_rows: list[dict[str, Any]] = []
        best_depth: int | None = None
        best_val_rmse = float("inf")
        for depth in cfg.tree_depth_candidates:
            tree = ModelFactory.create_regressor(
                "decision_tree", random_state=cfg.random_state, max_depth=depth
            )
            tree.fit(X_train, y_train)
            train_rmse = float(np.sqrt(mean_squared_error(y_train, tree.predict(X_train))))
            val_rmse_d = float(np.sqrt(mean_squared_error(y_val, tree.predict(X_val))))
            depth_rows.append(
                {
                    "max_depth": "unlimited" if depth is None else depth,
                    "train_rmse": train_rmse,
                    "val_rmse": val_rmse_d,
                }
            )
            if val_rmse_d < best_val_rmse - 1e-12:
                best_val_rmse, best_depth = val_rmse_d, depth
        tree_depth_df = pd.DataFrame(depth_rows).round(4)

        candidates = {
            "linear_regression": ModelFactory.create_regressor("linear_regression"),
            "decision_tree": ModelFactory.create_regressor(
                "decision_tree", random_state=cfg.random_state, max_depth=best_depth
            ),
            "random_forest": ModelFactory.create_regressor(
                "random_forest", random_state=cfg.random_state
            ),
            "gradient_boosting": ModelFactory.create_regressor(
                "gradient_boosting", random_state=cfg.random_state, learning_rate=0.1
            ),
        }

        val_rmse_map: dict[str, float] = {}
        for name, estimator in candidates.items():
            estimator.fit(X_train, y_train)
            score = self.compute_metrics(y_val, estimator.predict(X_val))
            val_rmse_map[name] = score["RMSE"]
            rows.append({"model": name, "split": "val", **score})

        lr_rows: list[dict[str, Any]] = []
        for lr_rate in cfg.gb_learning_rates:
            gbr = ModelFactory.create_regressor(
                "gradient_boosting", random_state=cfg.random_state, learning_rate=lr_rate
            )
            gbr.fit(X_train, y_train)
            pred = gbr.predict(X_val)
            lr_rows.append(
                {
                    "learning_rate": lr_rate,
                    "val_rmse": float(np.sqrt(mean_squared_error(y_val, pred))),
                    "val_r2": float(r2_score(y_val, pred)),
                }
            )
        gb_lr_df = pd.DataFrame(lr_rows).round(4)

        ranking = sorted(val_rmse_map, key=lambda key: val_rmse_map[key])
        top2 = ranking[:2]
        x_tv, y_tv = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
        kf = KFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
        cv_rows = []
        for name in top2:
            r2s = cross_val_score(candidates[name], x_tv, y_tv, cv=kf)
            cv_rows.append(
                {"model": name, "mean_r2": float(r2s.mean()), "std_r2": float(r2s.std())}
            )
        cv_df = pd.DataFrame(cv_rows).round(4)

        final_name = ranking[0]
        rows.append(
            {
                "model": final_name,
                "split": "test",
                **self.compute_metrics(y_test, candidates[final_name].predict(X_test)),
            }
        )
        metrics_df = pd.DataFrame(rows)[["model", "split", "MAE", "MSE", "RMSE", "R2"]].round(4)

        logger.info(
            "Completed regression training and evaluation",
            extra={
                "extra_fields": {
                    "best_depth": best_depth,
                    "final_model": final_name,
                    "val_ranking": ranking,
                }
            },
        )
        return RegressionArtifacts(
            best_model_name=final_name,
            best_depth=best_depth,
            checks=checks,
            tree_depth=tree_depth_df,
            gb_learning_rate=gb_lr_df,
            cv_scores=cv_df,
            metrics=metrics_df,
        )

    def save_artifacts(self, artifacts: RegressionArtifacts, paths: PathConfig) -> dict[str, Path]:
        """Persist all Part B regression diagnostic CSV files."""
        paths.ensure_directories()
        return {
            "checks": self.repository.write(
                artifacts.checks, paths.outputs_dir / "part_b_checks.csv"
            ),
            "tree_depth": self.repository.write(
                artifacts.tree_depth, paths.outputs_dir / "part_b_tree_depth.csv"
            ),
            "gb_learning_rate": self.repository.write(
                artifacts.gb_learning_rate, paths.outputs_dir / "part_b_gb_learning_rate.csv"
            ),
            "cv": self.repository.write(artifacts.cv_scores, paths.outputs_dir / "part_b_cv.csv"),
            "metrics": self.repository.write(
                artifacts.metrics, paths.outputs_dir / "part_b_metrics.csv"
            ),
        }
