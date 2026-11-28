"""Unit tests for data cleaning, median preservation, and feature engineering."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from delhivery_delay.core.exceptions import DataValidationError  # noqa: E402
from delhivery_delay.data.generator import SyntheticDataGenerator  # noqa: E402
from delhivery_delay.data.preprocessing import (  # noqa: E402
    FeatureEngineer,
    PreprocessingPipeline,
    ShipmentCleaner,
)


class TestPreprocessing(unittest.TestCase):
    """Verify cleaning logic, median imputation bugfix, and feature generation."""

    def setUp(self) -> None:
        self.hubs = SyntheticDataGenerator().build_hubs()
        self.sample_raw = pd.DataFrame(
            [
                {
                    "shipment_id": "SHP1",
                    "hub_id": "HUB01",
                    "service_type": "  express ",
                    "payment_mode": None,
                    "parcel_weight_kg": 999.0,
                    "distance_km": np.nan,
                    "declared_value": "\u20b91,200",
                    "n_stops": 50,
                    "rain_flag": 1,
                    "sale_event_flag": 0,
                    "dispatch_time": "2026-07-04 19:15",  # Saturday
                    "label_print_batch": 1234,
                    "scanner_build_no": 12,
                    "tape_roll_no": 200,
                    "sticker_serial_mod": 0.45,
                    "shelf_slot_no": 88,
                },
                {
                    "shipment_id": "SHP1",
                    "hub_id": "HUB01",
                    "service_type": "  express ",
                    "payment_mode": None,
                    "parcel_weight_kg": 999.0,
                    "distance_km": np.nan,
                    "declared_value": "\u20b91,200",
                    "n_stops": 50,
                    "rain_flag": 1,
                    "sale_event_flag": 0,
                    "dispatch_time": "2026-07-04 19:15",
                    "label_print_batch": 1234,
                    "scanner_build_no": 12,
                    "tape_roll_no": 200,
                    "sticker_serial_mod": 0.45,
                    "shelf_slot_no": 88,
                },
            ]
        )

    def test_cleaner_respects_provided_medians_and_deduplicates(self) -> None:
        provided = {"distance_km": 250.5, "parcel_weight_kg": 3.25, "declared_value_inr": 900.0}
        cleaner = ShipmentCleaner(medians=provided)
        result = cleaner.fit_transform(self.sample_raw)

        self.assertEqual(len(result.data), 1)
        self.assertEqual(result.medians, provided)
        self.assertEqual(result.data.loc[0, "service_type"], "Express")
        self.assertEqual(result.data.loc[0, "payment_mode"], "Unknown")
        self.assertEqual(float(result.data.loc[0, "distance_km"]), 250.5)
        self.assertEqual(float(result.data.loc[0, "parcel_weight_kg"]), 3.25)
        self.assertEqual(float(result.data.loc[0, "declared_value_inr"]), 1200.0)

    def test_feature_engineer_derives_expected_columns(self) -> None:
        provided = {"distance_km": 200.0, "parcel_weight_kg": 2.0, "declared_value_inr": 1000.0}
        pipeline = PreprocessingPipeline(hubs=self.hubs, medians=provided)
        res = pipeline.run(self.sample_raw, add_target=False)
        row = res.data.iloc[0]

        self.assertEqual(int(row["promised_hours"]), 36)
        self.assertEqual(int(row["is_cod"]), 0)
        self.assertEqual(int(row["is_weekend"]), 1)
        self.assertEqual(int(row["dispatch_hour"]), 19)
        self.assertEqual(int(row["hub_tier"]), 1)
        self.assertAlmostEqual(float(row["log_declared_value"]), float(np.log1p(1200.0)))

    def test_unknown_hub_raises_validation_error(self) -> None:
        bad = self.sample_raw.drop_duplicates().copy()
        bad["hub_id"] = "HUB999"
        bad["parcel_weight_kg"] = 2.0
        bad["distance_km"] = 100.0
        cleaned = ShipmentCleaner().fit_transform(bad).data
        with self.assertRaises(DataValidationError):
            FeatureEngineer(self.hubs).transform(cleaned)

    def test_dotenv_loading_and_json_logging(self) -> None:
        import json
        import logging
        import os
        import tempfile

        from delhivery_delay.config.settings import AppSettings
        from delhivery_delay.core.logging import JsonLogFormatter

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / ".env").write_text(
                "DELHIVERY_ENV=staging\nDELHIVERY_API_PORT=9123\n", encoding="utf-8"
            )
            prev_env = os.environ.pop("DELHIVERY_ENV", None)
            prev_port = os.environ.pop("DELHIVERY_API_PORT", None)
            try:
                loaded = AppSettings.from_env(base_dir=base)
                self.assertEqual(loaded.environment, "staging")
                self.assertEqual(loaded.api.port, 9123)
            finally:
                os.environ.pop("DELHIVERY_ENV", None)
                os.environ.pop("DELHIVERY_API_PORT", None)
                if prev_env is not None:
                    os.environ["DELHIVERY_ENV"] = prev_env
                if prev_port is not None:
                    os.environ["DELHIVERY_API_PORT"] = prev_port

        record = logging.LogRecord(
            name="delhivery_delay.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello",
            args=(),
            exc_info=None,
        )
        record.extra_fields = {"shipment_id": "SHP1"}
        parsed = json.loads(JsonLogFormatter().format(record))
        self.assertEqual(parsed["message"], "hello")
        self.assertEqual(parsed["shipment_id"], "SHP1")


if __name__ == "__main__":
    unittest.main()
