"""Delay-risk classification training, feature selection, tuning, and threshold calibration (Part C)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from delhivery_delay.config.settings import ModelConfig, PathConfig, SchemaConfig
from delhivery_delay.core.exceptions import ModelTrainingError
from delhivery_delay.core.interfaces import BaseTrainer
from delhivery_delay.core.logging import get_logger
from delhivery_delay.data.ingestion import CSVDataRepository
from delhivery_delay.models.factory import ModelFactory

logger = get_logger(__name__)


@dataclass(frozen=True)
class ClassificationArtifacts:
    """Outputs, selected hyperparameters, calibrated threshold, and fitted pipeline."""

    final_pipeline: Pipeline
    threshold: float
    chosen_search: str
    best_params: dict[str, Any]
    X_test: pd.DataFrame
    y_test: pd.Series
    models_comparison: pd.DataFrame
    feature_scores: pd.DataFrame
    selectk_sweep: pd.DataFrame
    tuning_results: pd.DataFrame
    threshold_sweep: pd.DataFrame
    final_test: pd.DataFrame
    final_config: pd.DataFrame


class DelayClassifierTrainer(BaseTrainer):
    """Trains delay-risk classifiers, selects features, tunes RF, and calibrates alert threshold."""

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
    def confusion_metrics(y_true: pd.Series, pred: np.ndarray) -> dict[str, float | int]:
        """Compute confusion matrix counts and standard binary classification metrics."""
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        return {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "accuracy": float(accuracy_score(y_true, pred)),
            "precision": float(precision_score(y_true, pred, zero_division=0)),
            "recall": float(recall_score(y_true, pred, zero_division=0)),
            "f1": float(f1_score(y_true, pred, zero_division=0)),
        }

    def run(self, data: pd.DataFrame, **kwargs: Any) -> dict[str, Any]:
        """Execute Part C classification workflow and return summary dictionary."""
        artifacts = self.train_and_evaluate(data)
        return {
            "threshold": artifacts.threshold,
            "chosen_search": artifacts.chosen_search,
            "best_params": artifacts.best_params,
            "artifacts": artifacts,
        }

    def train_and_evaluate(self, data: pd.DataFrame) -> ClassificationArtifacts:
        """Perform stratified split, baseline comparison, SelectKBest, tuning, and calibration."""
        features = list(self.schema.features)
        if "is_delayed" not in data.columns:
            raise ModelTrainingError("Input modelling table lacks 'is_delayed' target.")

        X, y = data[features], data["is_delayed"]
        cfg = self.model_config

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=cfg.temp_split_size, random_state=cfg.random_state, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=cfg.test_within_temp_size,
            random_state=cfg.random_state,
            stratify=y_temp,
        )

        model_rows = [
            {
                "model": "blind_all_on_time",
                **self.confusion_metrics(y_val, np.zeros(len(y_val), dtype=int)),
            }
        ]

        logit = ModelFactory.create_classifier("logistic_regression").fit(X_train, y_train)
        model_rows.append(
            {"model": "logistic_regression", **self.confusion_metrics(y_val, logit.predict(X_val))}
        )

        best_d: int | None = None
        best_f1 = -1.0
        for depth in cfg.clf_tree_depth_candidates:
            tree = ModelFactory.create_classifier(
                "decision_tree", random_state=cfg.random_state, max_depth=depth
            ).fit(X_train, y_train)
            val_f1 = float(f1_score(y_val, tree.predict(X_val)))
            if val_f1 > best_f1 + 1e-12:
                best_d, best_f1 = depth, val_f1

        best_tree = ModelFactory.create_classifier(
            "decision_tree", random_state=cfg.random_state, max_depth=best_d
        ).fit(X_train, y_train)
        model_rows.append(
            {
                "model": f"decision_tree_depth_{best_d}",
                **self.confusion_metrics(y_val, best_tree.predict(X_val)),
            }
        )

        rf_default = ModelFactory.create_classifier(
            "random_forest", random_state=cfg.random_state
        ).fit(X_train, y_train)
        model_rows.append(
            {
                "model": "random_forest_default",
                **self.confusion_metrics(y_val, rf_default.predict(X_val)),
            }
        )
        models_df = pd.DataFrame(model_rows).round(4)

        sk_all = SelectKBest(f_classif, k="all").fit(X_train, y_train)
        fs = pd.DataFrame(
            {
                "feature": features,
                "f_score": sk_all.scores_,
                "rf_importance": rf_default.feature_importances_,
            }
        )
        fs["f_rank"] = fs["f_score"].rank(ascending=False, method="first").astype(int)
        fs["is_noise"] = fs["feature"].isin(self.schema.noise_columns)
        feature_scores_df = fs[["feature", "f_score", "f_rank", "rf_importance", "is_noise"]].round(
            4
        )

        sel_rows = []
        for k in cfg.select_k_candidates:
            pipe = ModelFactory.create_delay_pipeline(select_k=k, random_state=cfg.random_state)
            pipe.fit(X_train, y_train)
            sel_rows.append({"k": k, "val_f1": float(f1_score(y_val, pipe.predict(X_val)))})
        selectk_df = pd.DataFrame(sel_rows).round(4)

        k_sel = cfg.select_k
        selector = SelectKBest(f_classif, k=k_sel).fit(X_train, y_train)
        xt_train, xt_val = selector.transform(X_train), selector.transform(X_val)

        gs = GridSearchCV(
            ModelFactory.create_classifier("random_forest", random_state=cfg.random_state),
            cfg.rf_param_grid,
            cv=cfg.cv_folds,
        ).fit(xt_train, y_train)
        rs = RandomizedSearchCV(
            ModelFactory.create_classifier("random_forest", random_state=cfg.random_state),
            cfg.rf_param_grid,
            n_iter=9,
            cv=cfg.cv_folds,
            random_state=cfg.random_state,
        ).fit(xt_train, y_train)
        default7 = ModelFactory.create_classifier(
            "random_forest", random_state=cfg.random_state
        ).fit(xt_train, y_train)

        default_params: dict[str, Any] = {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_leaf": 1,
        }
        candidates = {
            "grid_search": (
                gs.best_params_,
                float(gs.best_score_),
                len(gs.cv_results_["params"]),
                cfg.cv_folds,
                float(f1_score(y_val, gs.best_estimator_.predict(xt_val))),
            ),
            "randomized_search": (
                rs.best_params_,
                float(rs.best_score_),
                len(rs.cv_results_["params"]),
                cfg.cv_folds,
                float(f1_score(y_val, rs.best_estimator_.predict(xt_val))),
            ),
            "default_forest_same_7_features": (
                default_params,
                np.nan,
                1,
                0,
                float(f1_score(y_val, default7.predict(xt_val))),
            ),
        }

        tune_rows = []
        for name, (params_dict, cv_acc, n_cand, folds, vf1) in candidates.items():
            serialized_params = json.dumps(
                {
                    key: (None if params_dict[key] is None else int(params_dict[key]))
                    for key in sorted(params_dict)
                }
            )
            tune_rows.append(
                {
                    "search": name,
                    "candidates": n_cand,
                    "cv_folds": folds,
                    "total_fits": (n_cand * folds) if folds else 1,
                    "best_params": serialized_params,
                    "best_cv_accuracy": cv_acc,
                    "val_f1": vf1,
                }
            )
        tuning_df = pd.DataFrame(tune_rows).round(4)

        priority = ["default_forest_same_7_features", "grid_search", "randomized_search"]
        best_val = tuning_df["val_f1"].max()
        chosen = next(
            name
            for name in priority
            if tuning_df.loc[tuning_df["search"] == name, "val_f1"].iloc[0] == best_val
        )
        chosen_params = dict(candidates[chosen][0])

        final_pipeline = ModelFactory.create_delay_pipeline(
            select_k=k_sel,
            random_state=cfg.random_state,
            n_estimators=int(chosen_params["n_estimators"]),
            max_depth=chosen_params["max_depth"],
            min_samples_leaf=int(chosen_params["min_samples_leaf"]),
        ).fit(X_train, y_train)

        p_val = final_pipeline.predict_proba(X_val)[:, 1]
        th_rows = [
            {
                "threshold": t,
                **self.confusion_metrics(y_val, (p_val >= t).astype(int)),
            }
            for t in cfg.threshold_candidates
        ]
        threshold_df = pd.DataFrame(th_rows).round(4)
        qualifying = threshold_df.loc[threshold_df["recall"] >= cfg.recall_target, "threshold"]
        selected_threshold = float(qualifying.max()) if len(qualifying) else 0.1

        p_test = final_pipeline.predict_proba(X_test)[:, 1]
        final_test_df = pd.DataFrame(
            [
                {
                    "threshold": selected_threshold,
                    **self.confusion_metrics(y_test, (p_test >= selected_threshold).astype(int)),
                }
            ]
        ).round(4)
        final_config_df = pd.DataFrame(
            [
                {
                    "selector_k": k_sel,
                    "n_estimators": chosen_params["n_estimators"],
                    "max_depth": (
                        "unlimited"
                        if chosen_params["max_depth"] is None
                        else chosen_params["max_depth"]
                    ),
                    "min_samples_leaf": chosen_params["min_samples_leaf"],
                    "threshold": selected_threshold,
                    "chosen_from": chosen,
                }
            ]
        )

        logger.info(
            "Completed delay classification training and calibration",
            extra={
                "extra_fields": {
                    "chosen_search": chosen,
                    "threshold": selected_threshold,
                    "params": chosen_params,
                }
            },
        )
        return ClassificationArtifacts(
            final_pipeline=final_pipeline,
            threshold=selected_threshold,
            chosen_search=chosen,
            best_params=chosen_params,
            X_test=X_test,
            y_test=y_test,
            models_comparison=models_df,
            feature_scores=feature_scores_df,
            selectk_sweep=selectk_df,
            tuning_results=tuning_df,
            threshold_sweep=threshold_df,
            final_test=final_test_df,
            final_config=final_config_df,
        )

    def save_artifacts(
        self, artifacts: ClassificationArtifacts, paths: PathConfig
    ) -> dict[str, Path]:
        """Persist all Part C classification diagnostic CSV files."""
        paths.ensure_directories()
        return {
            "models": self.repository.write(
                artifacts.models_comparison, paths.outputs_dir / "part_c_models.csv"
            ),
            "feature_scores": self.repository.write(
                artifacts.feature_scores, paths.outputs_dir / "part_c_feature_scores.csv"
            ),
            "selectk": self.repository.write(
                artifacts.selectk_sweep, paths.outputs_dir / "part_c_selectk.csv"
            ),
            "tuning": self.repository.write(
                artifacts.tuning_results, paths.outputs_dir / "part_c_tuning.csv"
            ),
            "thresholds": self.repository.write(
                artifacts.threshold_sweep, paths.outputs_dir / "part_c_thresholds.csv"
            ),
            "final_test": self.repository.write(
                artifacts.final_test, paths.outputs_dir / "part_c_final_test.csv"
            ),
            "final_config": self.repository.write(
                artifacts.final_config, paths.outputs_dir / "part_c_final_config.csv"
            ),
        }
