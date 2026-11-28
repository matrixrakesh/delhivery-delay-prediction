"""End-to-end pipeline orchestrator implementing the Facade pattern."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from delhivery_delay.analytics.eda import ExploratoryAnalyzer
from delhivery_delay.config.settings import AppSettings
from delhivery_delay.core.logging import get_logger
from delhivery_delay.data.generator import SyntheticDataGenerator
from delhivery_delay.data.ingestion import CSVDataRepository
from delhivery_delay.data.preprocessing import PreprocessingPipeline
from delhivery_delay.inference.predictor import DelayPredictor
from delhivery_delay.models.classification import DelayClassifierTrainer
from delhivery_delay.models.clustering import HubSegmenter
from delhivery_delay.models.regression import DeliveryTimeRegressorTrainer
from delhivery_delay.models.registry import ModelArtifactStore

logger = get_logger(__name__)


@dataclass(frozen=True)
class PipelineSummary:
    """Summary of artifacts and key metrics produced by a full pipeline run."""

    rows_cleaned: int
    delayed_count: int
    best_regressor: str
    classifier_search: str
    classifier_threshold: float
    hub_segments_count: int
    new_shipments_scored: int
    new_shipments_flagged: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to a JSON-friendly dictionary."""
        return {
            "rows_cleaned": self.rows_cleaned,
            "delayed_count": self.delayed_count,
            "best_regressor": self.best_regressor,
            "classifier_search": self.classifier_search,
            "classifier_threshold": self.classifier_threshold,
            "hub_segments_count": self.hub_segments_count,
            "new_shipments_scored": self.new_shipments_scored,
            "new_shipments_flagged": self.new_shipments_flagged,
        }


class DelayPredictionPipeline:
    """Facade coordinating data generation, EDA, model training, packaging, and scoring."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or AppSettings.get_instance()
        self.repository = CSVDataRepository()
        self.generator = SyntheticDataGenerator(self.settings.data_gen)
        self.eda_analyzer = ExploratoryAnalyzer(self.repository, self.settings.schema)
        self.regressor_trainer = DeliveryTimeRegressorTrainer(
            self.settings.model, self.settings.schema, self.repository
        )
        self.classifier_trainer = DelayClassifierTrainer(
            self.settings.model, self.settings.schema, self.repository
        )
        self.segmenter = HubSegmenter(self.settings.model, self.repository)
        self.artifact_store = ModelArtifactStore(self.repository)
        self.predictor = DelayPredictor(self.settings, self.artifact_store, self.repository)

    def generate_data(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Generate and persist synthetic CSV datasets."""
        self.settings.paths.ensure_directories()
        hubs, raw_shipments, new_shipments = self.generator.generate_all()
        self.repository.write(hubs, self.settings.paths.hubs_csv)
        self.repository.write(raw_shipments, self.settings.paths.raw_shipments_csv)
        self.repository.write(new_shipments, self.settings.paths.new_shipments_csv)
        return hubs, raw_shipments, new_shipments

    def run_training(self) -> PipelineSummary:
        """Execute Stages A–D and model packaging using persisted input datasets."""
        paths = self.settings.paths
        paths.ensure_directories()

        raw_shipments = self.repository.load_raw_shipments(
            paths.raw_shipments_csv, self.settings.schema
        )
        hubs = self.repository.load_hubs(paths.hubs_csv, self.settings.schema)

        # Stage A: Clean, engineer features, and run EDA
        prep = PreprocessingPipeline(hubs=hubs, schema=self.settings.schema)
        cleaned = prep.run(raw_shipments, add_target=True)
        modelling_table = cleaned.data
        self.repository.write(modelling_table, paths.modelling_table_csv)

        eda_report = self.eda_analyzer.analyze(raw_shipments, modelling_table, cleaned.medians)
        self.eda_analyzer.save_report(eda_report, paths)

        # Stage B: Delivery-time regression
        reg_artifacts = self.regressor_trainer.train_and_evaluate(modelling_table)
        self.regressor_trainer.save_artifacts(reg_artifacts, paths)

        # Stage C: Delay-risk classification & threshold calibration
        clf_artifacts = self.classifier_trainer.train_and_evaluate(modelling_table)
        self.classifier_trainer.save_artifacts(clf_artifacts, paths)

        # Stage D (1/3): Hub segmentation
        seg_artifacts = self.segmenter.segment(modelling_table, hubs)
        self.segmenter.save_artifacts(seg_artifacts, paths)

        # Stage D (2/3): Package final classification pipeline & verify reload parity
        self.artifact_store.save_bundle(
            model=clf_artifacts.final_pipeline,
            threshold=clf_artifacts.threshold,
            feature_order=list(self.settings.schema.features),
            medians=cleaned.medians,
            paths=paths,
            X_test=clf_artifacts.X_test,
        )

        # Stage D (3/3): Score new shipments
        actions = self.predictor.score_csv()

        summary = PipelineSummary(
            rows_cleaned=len(modelling_table),
            delayed_count=int(modelling_table["is_delayed"].sum()),
            best_regressor=reg_artifacts.best_model_name,
            classifier_search=clf_artifacts.chosen_search,
            classifier_threshold=clf_artifacts.threshold,
            hub_segments_count=len(seg_artifacts.hub_segments),
            new_shipments_scored=len(actions),
            new_shipments_flagged=int(actions["flagged"].sum()),
        )
        logger.info("Pipeline completed", extra={"extra_fields": summary.to_dict()})
        return summary

    def run_all(self) -> PipelineSummary:
        """Generate fresh synthetic datasets, train all stages, package, and score."""
        self.generate_data()
        return self.run_training()
