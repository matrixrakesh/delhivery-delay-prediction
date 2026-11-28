"""Batch and real-time shipment delay prediction service."""

from __future__ import annotations

import pandas as pd

from delhivery_delay.config.settings import AppSettings
from delhivery_delay.core.exceptions import PredictionError
from delhivery_delay.core.interfaces import ActionStrategy
from delhivery_delay.core.logging import get_logger
from delhivery_delay.data.ingestion import CSVDataRepository
from delhivery_delay.data.preprocessing import PreprocessingPipeline
from delhivery_delay.inference.strategies import OperationalActionStrategy
from delhivery_delay.models.registry import ModelArtifactStore, ModelBundle

logger = get_logger(__name__)


class DelayPredictor:
    """Scores raw shipment records using packaged artifacts and hub segments."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        artifact_store: ModelArtifactStore | None = None,
        repository: CSVDataRepository | None = None,
        action_strategy: ActionStrategy | None = None,
    ) -> None:
        self.settings = settings or AppSettings.get_instance()
        self.artifact_store = artifact_store or ModelArtifactStore()
        self.repository = repository or CSVDataRepository()
        self.action_strategy: ActionStrategy = action_strategy or OperationalActionStrategy()
        self._bundle: ModelBundle | None = None
        self._hubs: pd.DataFrame | None = None
        self._segments: pd.DataFrame | None = None

    def load_dependencies(self, *, force_reload: bool = False) -> None:
        """Load packaged model bundle, hubs table, and hub segment mapping."""
        if self._bundle is None or force_reload:
            self._bundle = self.artifact_store.load_bundle(self.settings.paths)
        if self._hubs is None or force_reload:
            self._hubs = self.repository.load_hubs(
                self.settings.paths.hubs_csv, self.settings.schema
            )
        segments_path = self.settings.paths.outputs_dir / "hub_segments.csv"
        if self._segments is None or force_reload:
            if segments_path.exists():
                self._segments = self.repository.read(segments_path)[["hub_id", "segment"]]
            else:
                self._segments = pd.DataFrame(columns=["hub_id", "segment"])

    def predict_dataframe(self, raw_shipments: pd.DataFrame) -> pd.DataFrame:
        """Preprocess raw shipment rows, score probabilities, and assign actions."""
        self.load_dependencies()
        assert self._bundle is not None
        assert self._hubs is not None
        assert self._segments is not None

        if raw_shipments.empty:
            raise PredictionError("Cannot predict on an empty shipment DataFrame.")

        prep = PreprocessingPipeline(
            hubs=self._hubs,
            medians=self._bundle.medians,
            schema=self.settings.schema,
        )
        cleaned_result = prep.run(raw_shipments, add_target=False)
        featured = cleaned_result.data

        missing_features = set(self._bundle.feature_order) - set(featured.columns)
        if missing_features:
            raise PredictionError(
                f"Engineered features missing expected columns: {sorted(missing_features)}"
            )

        X = featured[self._bundle.feature_order]
        if int(X.isna().sum().sum()) != 0:
            raise PredictionError("Missing values remain in inference feature matrix.")

        probabilities = self._bundle.model.predict_proba(X)[:, 1]
        out = featured[["shipment_id", "hub_id"]].copy()
        out["delay_probability"] = probabilities.round(4)
        out["flagged"] = (out["delay_probability"] >= self._bundle.threshold).astype(int)
        out = out.merge(self._segments, on="hub_id", how="left")
        out["segment"] = out["segment"].fillna("Unknown")
        out["action"] = [
            self.action_strategy.determine_action(
                bool(row.flagged), None if row.segment == "Unknown" else str(row.segment)
            )
            for row in out.itertuples(index=False)
        ]
        result = out[["shipment_id", "hub_id", "segment", "delay_probability", "flagged", "action"]]

        logger.info(
            "Scored shipment batch",
            extra={
                "extra_fields": {
                    "rows": len(result),
                    "flagged": int(result["flagged"].sum()),
                }
            },
        )
        return result

    def score_csv(self, input_path: str | None = None, output_path: str | None = None) -> pd.DataFrame:
        """Load raw new shipments CSV, score them, and persist action recommendations."""
        src = input_path or self.settings.paths.new_shipments_csv
        dst = output_path or (self.settings.paths.outputs_dir / "new_shipment_actions.csv")
        raw = self.repository.load_raw_shipments(src, self.settings.schema)
        scored = self.predict_dataframe(raw)
        self.repository.write(scored, dst)
        return scored
