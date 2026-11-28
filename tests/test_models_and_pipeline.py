"""Integration tests for the OOP end-to-end training, packaging, and scoring pipeline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from delhivery_delay.config.settings import AppSettings, PathConfig  # noqa: E402
from delhivery_delay.inference.strategies import (  # noqa: E402
    OperationalActionStrategy,
    SimpleThresholdActionStrategy,
)
from delhivery_delay.pipeline.orchestrator import DelayPredictionPipeline  # noqa: E402


class TestPipelineIntegration(unittest.TestCase):
    """Run full pipeline in an isolated temporary directory and verify outputs."""

    def test_action_strategies(self) -> None:
        op = OperationalActionStrategy()
        self.assertEqual(op.determine_action(False, "Escalate"), "No action")
        self.assertEqual(op.determine_action(True, "Escalate"), "Escalate to hub manager")
        self.assertEqual(op.determine_action(True, "Watch"), "Proactive customer call")

        simple = SimpleThresholdActionStrategy()
        self.assertEqual(simple.determine_action(False, "Escalate"), "No action")
        self.assertEqual(simple.determine_action(True, "Escalate"), "Flagged for review")

    def test_end_to_end_pipeline_in_temp_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            settings = AppSettings(
                environment="test",
                log_level="WARNING",
                log_format="text",
                paths=PathConfig(
                    base_dir=base,
                    data_dir=base / "data",
                    models_dir=base / "models",
                    outputs_dir=base / "outputs",
                ),
            )
            pipeline = DelayPredictionPipeline(settings)
            summary = pipeline.run_all()

            self.assertEqual(summary.rows_cleaned, 1200)
            self.assertEqual(summary.delayed_count, 278)
            self.assertEqual(summary.best_regressor, "linear_regression")
            self.assertEqual(summary.hub_segments_count, 24)
            self.assertEqual(summary.new_shipments_scored, 48)
            self.assertEqual(summary.new_shipments_flagged, 8)
            self.assertTrue((base / "models" / "delay_model.pkl").exists())
            self.assertTrue((base / "outputs" / "new_shipment_actions.csv").exists())
            self.assertTrue((base / "outputs" / "part_d_reload_check.csv").exists())


if __name__ == "__main__":
    unittest.main()
