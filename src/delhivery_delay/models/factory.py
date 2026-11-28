"""Factory pattern for constructing configured scikit-learn estimators and pipelines."""

from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from delhivery_delay.core.exceptions import ModelTrainingError


class ModelFactory:
    """Centralized Factory for regression, classification, and clustering estimators."""

    @staticmethod
    def create_regressor(name: str, *, random_state: int = 42, **params: Any) -> BaseEstimator:
        """Instantiate a configured regression estimator or pipeline by name."""
        if name == "linear_regression":
            return Pipeline([("scaler", StandardScaler()), ("model", LinearRegression(**params))])
        if name == "decision_tree":
            return DecisionTreeRegressor(random_state=random_state, **params)
        if name == "random_forest":
            defaults: dict[str, Any] = {"n_estimators": 100, "random_state": random_state}
            defaults.update(params)
            return RandomForestRegressor(**defaults)
        if name == "gradient_boosting":
            defaults = {
                "n_estimators": 100,
                "learning_rate": 0.1,
                "random_state": random_state,
            }
            defaults.update(params)
            return GradientBoostingRegressor(**defaults)
        raise ModelTrainingError(f"Unsupported regressor type: '{name}'")

    @staticmethod
    def create_classifier(name: str, *, random_state: int = 42, **params: Any) -> BaseEstimator:
        """Instantiate a configured classification estimator or pipeline by name."""
        if name == "logistic_regression":
            return Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(**params))])
        if name == "decision_tree":
            defaults: dict[str, Any] = {"criterion": "gini", "random_state": random_state}
            defaults.update(params)
            return DecisionTreeClassifier(**defaults)
        if name == "random_forest":
            defaults = {"n_estimators": 100, "random_state": random_state}
            defaults.update(params)
            return RandomForestClassifier(**defaults)
        raise ModelTrainingError(f"Unsupported classifier type: '{name}'")

    @staticmethod
    def create_delay_pipeline(
        *,
        select_k: int,
        random_state: int = 42,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
    ) -> Pipeline:
        """Create the canonical SelectKBest + RandomForest delay-risk pipeline."""
        return Pipeline(
            [
                ("selector", SelectKBest(f_classif, k=select_k)),
                (
                    "model",
                    RandomForestClassifier(
                        random_state=random_state,
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        min_samples_leaf=min_samples_leaf,
                    ),
                ),
            ]
        )

    @staticmethod
    def create_clusterer(
        *, n_clusters: int = 3, random_state: int = 42, n_init: int = 10
    ) -> KMeans:
        """Create a configured KMeans hub clusterer."""
        return KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
